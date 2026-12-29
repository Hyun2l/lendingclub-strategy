"""21단계(탐색): 피처 엔지니어링 x 모델 8종을 같은 시점 학습 조건에서 비교한다.

연도 Y(2013~2016)마다 Y년 1월 1일까지 확정된 대출로 학습하고, Y년 발행 36개월 종결 대출로 평가한다.
확률적 모델은 시드 0~2. 지표: AUC, Brier, ECE, 선별 가치(기대수익 순위, 무작위 대비), 등급 안 선별 효과(상위 50%).
이미 본 2013~2016년 구간이므로 결과는 참고용이며, test 프로토콜(v1)의 모델은 바꾸지 않는다.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from lc import evaluate, experiment, models, returns
from lc.config import FEE, RESULTS, SEEDS
from lc.models import LOGIT_CATS, as_codes, fit_lgbm_pd, onehot_logit

d, X, E = experiment.load(extended=True)
num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
FE = list(E.columns)
print('피처 엔지니어링', len(FE), '개:', FE, flush=True)
LGB_GRID = [dict(num_leaves=nl, min_child_samples=mc) for nl in (15, 63, 255) for mc in (50, 500)]


def ece(p, y, bins=10):
    q = pd.qcut(pd.Series(p).rank(method='first'), bins, labels=False)
    g = pd.DataFrame({'p': p, 'y': y, 'q': q.to_numpy()}).groupby('q')
    return float((g.size() / len(p) * (g['p'].mean() - g['y'].mean()).abs()).sum())


def brinson_sel(e, a):
    w = e['funded_amnt'].to_numpy()
    alloc = sel = 0.0
    bench = returns.pooled_irr(e, fee=FEE)
    for _, ix in e.groupby('grade', observed=True).indices.items():
        wb = w[ix].sum() / w.sum()
        sa = ix[a[ix]]
        ws = w[sa].sum() / w[a].sum() if len(sa) else 0.0
        rb = returns.pooled_irr(e.iloc[ix], fee=FEE)
        rs = returns.pooled_irr(e.iloc[sa], fee=FEE) if len(sa) >= 30 else rb
        alloc += (ws - wb) * (rb - bench)
        sel += wb * (rs - rb)
    return alloc, sel


def logit_frame(idx):
    return X.loc[idx, num].join(d.loc[idx, LOGIT_CATS].astype(str)).join(E.loc[idx])


rows = []
for S in experiment.yearly(d, X):
    # LightGBM은 전체 열을 쓴다. HistGB·RF는 학습 기간에 값이 없거나 하나뿐인 열을 처리하지 못해 S.Xt를 쓴다
    Y, ytr, ev, tri, evi = S.year, S.y, S.ev, S.train.index, S.ev_index
    Xt, Xe = X.loc[tri], X.loc[evi]
    XtF, XeF = Xt.join(E.loc[tri]), Xe.join(E.loc[evi])
    preds = {}

    # 로지스틱 3종(결정적이라 시드 1개)
    Lt, Le = logit_frame(tri), logit_frame(evi)
    preds[('로지스틱 원본', 0)] = onehot_logit(num, LOGIT_CATS).fit(Lt, ytr).predict_proba(Le)[:, 1]
    preds[('로지스틱 +피처', 0)] = onehot_logit(num + FE, LOGIT_CATS).fit(Lt, ytr).predict_proba(Le)[:, 1]
    preds[('로지스틱 WOE', 0)], n_woe = models.woe_scorecard(S.train.join(E.loc[tri]), ytr, d.loc[evi].join(E.loc[evi]), list(X) + FE)
    print(Y, '로지스틱 완료', f'WOE 변수 {n_woe}개', experiment.elapsed(), flush=True)

    # LightGBM 튜닝: 학습 표본 안에서 무작위 20%를 검증으로 써서 설정 선택(AUC)
    u = np.random.default_rng(Y).random(len(tri)) < 0.2
    aucs = [roc_auc_score(ytr[u], fit_lgbm_pd(Xt[~u], ytr[~u], 0, **cfg).predict_proba(Xt[u])[:, 1]) for cfg in LGB_GRID]
    best = LGB_GRID[int(np.argmax(aucs))]
    print(Y, '튜닝 선택', best, round(max(aucs), 4), flush=True)

    Xt_codes, Xe_codes = as_codes(S.Xt), as_codes(S.Xe)
    for s in SEEDS:
        preds[('LightGBM 기본', s)] = fit_lgbm_pd(Xt, ytr, s).predict_proba(Xe)[:, 1]
        preds[('LightGBM +피처', s)] = fit_lgbm_pd(XtF, ytr, s).predict_proba(XeF)[:, 1]
        preds[('LightGBM 튜닝', s)] = fit_lgbm_pd(Xt, ytr, s, **best).predict_proba(Xe)[:, 1]
        preds[('HistGradientBoosting', s)] = models.fit_hist_gb(S.Xt, ytr, s).predict_proba(S.Xe)[:, 1]
        preds[('RandomForest', s)] = models.fit_random_forest(Xt_codes, ytr, s).predict_proba(Xe_codes)[:, 1]
        print(Y, '시드', s, '완료', experiment.elapsed(), flush=True)

    yev, rnd = ev['bad'].to_numpy(), evaluate.random_excess_table(ev)
    for (nm, s), p in preds.items():
        score = evaluate.expected_excess(p, ev['r'].to_numpy(), S.lgd, ev['tb'].to_numpy())
        table = evaluate.excess_table(ev, score)
        al, se = brinson_sel(ev, score >= np.quantile(score, 0.5))
        rows.append({'연도': Y, '모델': nm, '시드': s, 'AUC': roc_auc_score(yev, p), 'Brier': brier_score_loss(yev, p), 'ECE': ece(p, yev),
                     '선별 가치': float((table - rnd).to_numpy().mean()), '상위50% 초과IRR': table[0.5].mean(), '등급 배분': al, '등급 안 선별': se})
    pd.DataFrame(rows).round(5).to_csv(RESULTS / '21_fe_models_rows.csv', index=False)

R = pd.DataFrame(rows)
by_year = R.groupby(['모델', '연도'])[['AUC', '선별 가치', '등급 안 선별']].mean()
S = R.groupby('모델').agg(AUC=('AUC', 'mean'), Brier=('Brier', 'mean'), ECE=('ECE', 'mean'), 선별가치=('선별 가치', 'mean'),
                         등급안선별=('등급 안 선별', 'mean'), 등급배분=('등급 배분', 'mean'))
seed_rng = R.groupby(['모델', '연도'])['선별 가치'].agg(lambda x: x.max() - x.min()).groupby('모델').max()
S['선별가치 시드폭(최대)'] = seed_rng
base = by_year.xs('LightGBM 기본', level='모델')['선별 가치']
S['기본보다 나은 연도'] = [int((by_year.xs(m, level='모델')['선별 가치'] > base).sum()) for m in S.index]
S = S.sort_values('선별가치', ascending=False)
S.round(5).to_csv(RESULTS / '21_fe_models_summary.csv')
by_year.round(5).to_csv(RESULTS / '21_fe_models_by_year.csv')
pd.set_option('display.width', 220)
print(S.round(4).to_string())
print(by_year['선별 가치'].unstack().round(4).to_string())
print(f'총 {experiment.elapsed()}')
