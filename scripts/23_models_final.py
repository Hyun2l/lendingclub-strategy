"""23단계(탐색): 결측 방침(22·22b단계에서 확정)을 적용한 최종 모델 비교. Ridge, Lasso, Elastic Net과 중복 변수 처리 포함.

공통: 시점 학습 2013~2016, 평가는 연도별 36개월 종결 대출, 투자자 수수료 1%.
결측 방침: 트리 모델은 결측 그대로. 선형 모델은 학습 가용률 50% 미만 변수 제외, 1~99% 분위로 자르기, 중앙값 대치,
범주형은 원-핫(근속 연수 결측은 별도 범주).

선형 모델(규제 강도 C는 학습 데이터 안의 무작위 20% 검증에서 로그 손실 최소로 선택, 평가 연도는 쓰지 않음)
- L2 기준: C=1 고정(sklearn 기본값)
- 중복 제거 + L2: 순위상관 0.9 이상 쌍에서 IV가 낮은 쪽을 뺌
- Ridge(L2, C 선택) / Lasso(L1, C 선택) / Elastic Net(l1_ratio 0.5, C 선택)
- L2 + 피처 엔지니어링 / WOE 스코어카드
트리 모델(시드 0~2): LightGBM 기본, LightGBM + 피처, LightGBM 튜닝, HistGradientBoosting, RandomForest

판정 기준(미리 정함)
1) 중복 변수·규제: 'L2 기준'보다 선별 가치가 0.1%p 넘게 높거나 AUC가 0.002 넘게 높은 연도가 3개 이상이면 채택, 아니면 기준 유지.
2) 모델 비교: 'LightGBM 기본'보다 위 기준으로 3개 연도 이상 나은 모델이 있으면 '도전자'로 기록한다.
   test 프로토콜(v1)의 모델은 바꾸지 않는다(이미 본 구간에서의 탐색이므로).
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from lc import evaluate, experiment, models, woe
from lc.config import RESULTS, SEEDS
from lc.models import Linear, as_codes, choose_C, fit_lgbm_pd

d, X, E = experiment.load(extended=True)
LGB_GRID = [dict(num_leaves=nl, min_child_samples=mc) for nl in (15, 63, 255) for mc in (50, 500)]


def redundant_columns(train, Xt, y):
    """학습 데이터에서 순위상관 0.9 이상인 쌍 중 IV가 낮은 쪽."""
    num = [c for c in Xt.columns if pd.api.types.is_numeric_dtype(Xt[c]) and Xt[c].notna().mean() >= 0.5]
    iv = woe.WOE(n_bins=10).fit(train[num], y, num).iv_table()
    corr = Xt[num].sample(min(100000, len(Xt)), random_state=0).rank().corr().abs()
    drop = set()
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if corr.loc[a, b] >= 0.9 and a not in drop and b not in drop:
                drop.add(a if iv.get(a, 0) < iv.get(b, 0) else b)
    return drop


def tune_lgbm(Xt, y, seed):
    """학습 표본 안의 무작위 20%에서 AUC가 가장 높은 설정."""
    u = np.random.default_rng(seed).random(len(Xt)) < 0.2
    aucs = [roc_auc_score(y[u], fit_lgbm_pd(Xt[~u], y[~u], 0, **cfg).predict_proba(Xt[u])[:, 1]) for cfg in LGB_GRID]
    return LGB_GRID[int(np.argmax(aucs))]


rows, chosen = [], []
for S in experiment.yearly(d, X):
    Y, ytr, ev, Xt, Xe = S.year, S.y, S.ev, S.Xt, S.Xe
    XtF, XeF = Xt.join(E.loc[Xt.index]), Xe.join(E.loc[Xe.index])
    preds = {}

    # ---- 선형 모델 ----
    preds[('L2 기준(C=1)', 0)] = Linear('l2', 1.0).fit(Xt, ytr).predict(Xe)
    drop = redundant_columns(S.train, Xt, ytr)
    keepc = [c for c in Xt.columns if c not in drop]
    preds[('중복 제거 + L2', 0)] = Linear('l2', 1.0).fit(Xt[keepc], ytr).predict(Xe[keepc])
    for name, pen, l1r in [('Ridge(C 선택)', 'l2', None), ('Lasso(C 선택)', 'l1', None), ('Elastic Net(C 선택)', 'elasticnet', 0.5)]:
        C = choose_C(Xt, ytr, pen, l1r)
        m = Linear(pen, C, l1r).fit(Xt, ytr)
        preds[(name, 0)] = m.predict(Xe)
        nz, tot = m.nonzero()
        chosen.append({'연도': Y, '모델': name, 'C': C, '0이 아닌 계수': nz, '전체 계수': tot})
    chosen.append({'연도': Y, '모델': '중복 제거 + L2', 'C': 1.0, '0이 아닌 계수': len(drop), '전체 계수': len(Xt.columns)})
    preds[('L2 + 피처', 0)] = Linear('l2', 1.0).fit(XtF, ytr).predict(XeF)
    preds[('WOE 스코어카드', 0)], _ = models.woe_scorecard(S.train, ytr, d.loc[S.ev_index], list(Xt.columns))
    print(Y, '선형 완료', experiment.elapsed(), chosen[-4:], flush=True)

    # ---- 트리 모델 ----
    best = tune_lgbm(Xt, ytr, Y)
    chosen.append({'연도': Y, '모델': 'LightGBM 튜닝', 'C': str(best)})
    Xt_codes, Xe_codes = as_codes(Xt), as_codes(Xe)
    for s in SEEDS:
        preds[('LightGBM 기본', s)] = fit_lgbm_pd(Xt, ytr, s).predict_proba(Xe)[:, 1]
        preds[('LightGBM + 피처', s)] = fit_lgbm_pd(XtF, ytr, s).predict_proba(XeF)[:, 1]
        preds[('LightGBM 튜닝', s)] = fit_lgbm_pd(Xt, ytr, s, **best).predict_proba(Xe)[:, 1]
        preds[('HistGradientBoosting', s)] = models.fit_hist_gb(Xt, ytr, s).predict_proba(Xe)[:, 1]
        preds[('RandomForest', s)] = models.fit_random_forest(Xt_codes, ytr, s).predict_proba(Xe_codes)[:, 1]
        print(Y, '트리 시드', s, experiment.elapsed(), flush=True)

    rnd = evaluate.random_excess_table(ev)
    rows += [{'연도': Y, '모델': nm, '시드': s, **evaluate.model_metrics(ev, p, S.lgd, rnd)} for (nm, s), p in preds.items()]
    pd.DataFrame(rows).round(5).to_csv(RESULTS / '23_models_rows.csv', index=False)
    pd.DataFrame(chosen).to_csv(RESULTS / '23_models_chosen.csv', index=False)

R = pd.DataFrame(rows)
Yr = R.groupby(['모델', '연도'])[['AUC', '선별 가치', '등급 안 선별', 'Brier']].mean()
noise = R[R['모델'] == 'LightGBM 기본'].groupby('연도')['선별 가치'].agg(lambda x: x.max() - x.min())
print('LightGBM 기본의 연도별 시드 폭(선별 가치)', noise.round(4).to_dict())


def compare(base_name):
    base = Yr.xs(base_name, level='모델')
    out = []
    for m in R['모델'].unique():
        t = Yr.xs(m, level='모델')
        out.append({'모델': m, 'AUC': t['AUC'].mean(), '선별 가치': t['선별 가치'].mean(), '등급 안 선별': t['등급 안 선별'].mean(),
                    'Brier': t['Brier'].mean(), f'{base_name}보다 나은 연도': evaluate.years_better(t, base), '나쁜 연도': evaluate.years_better(base, t)})
    return pd.DataFrame(out).sort_values('선별 가치', ascending=False)


S_lin = compare('L2 기준(C=1)')
S_all = compare('LightGBM 기본')
S_lin.round(5).to_csv(RESULTS / '23_models_vs_linear_baseline.csv', index=False)
S_all.round(5).to_csv(RESULTS / '23_models_vs_lgbm.csv', index=False)
Yr.round(5).to_csv(RESULTS / '23_models_by_year.csv')
pd.set_option('display.width', 230)
print(S_all.round(4).to_string(index=False))
print(S_lin[S_lin['모델'].isin(['L2 기준(C=1)', '중복 제거 + L2', 'Ridge(C 선택)', 'Lasso(C 선택)', 'Elastic Net(C 선택)', 'L2 + 피처', 'WOE 스코어카드'])].round(4).to_string(index=False))
print(Yr['선별 가치'].unstack().round(4).to_string())
print(pd.DataFrame(chosen).to_string(index=False))
print(f'총 {experiment.elapsed()}')
