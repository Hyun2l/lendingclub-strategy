"""22단계: 결측 처리 방식 비교(모델 비교보다 먼저 결정).

시점 학습 2013~2016, 평가는 연도별 36개월 종결 대출. 처리 기준값은 학습 데이터에서만 정한다.
LightGBM(시드 0~2): native / median / median_flags / typed_tree
로지스틱: median / median_flags / typed_linear / WOE(결측을 별도 구간으로)

판정 기준(미리 정함): 같은 모델 안에서, 가장 단순한 방식(LightGBM=native, 로지스틱=median)보다
선별 가치가 0.1%p 넘게 높거나 AUC가 0.002 넘게 높은 연도가 4개 중 3개 이상인 방식이 있으면 그 방식을 택한다.
없으면 가장 단순한 방식을 택한다.
"""
import _path  # noqa: F401
import pandas as pd
from lc import evaluate, experiment, models
from lc.config import RESULTS, SEEDS
from lc.missing import MissingPolicy

d, X = experiment.load()


def logit_pd(Xt, y, Xe):
    cats = [c for c in models.LOGIT_CATS if c in Xt.columns]  # 학습 기간에 한 값뿐인 범주(예: 2013년 신청 유형)는 빠져 있음
    num = [c for c in Xt.columns if c not in cats and pd.api.types.is_numeric_dtype(Xt[c])]
    Xt, Xe = (x.astype({c: str for c in cats}) for x in (Xt, Xe))
    return models.onehot_logit(num, cats).fit(Xt[num + cats], y).predict_proba(Xe[num + cats])[:, 1]


rows = []
for S in experiment.yearly(d, X):
    preds = {}
    for strat in ['native', 'median', 'median_flags', 'typed_tree']:
        pol = MissingPolicy(strat).fit(S.Xt)
        Xt, Xe = pol.transform(S.Xt), pol.transform(S.Xe)
        for s in SEEDS:
            preds[('LightGBM', strat, s)] = models.fit_lgbm_pd(Xt, S.y, s).predict_proba(Xe)[:, 1]
        print(S.year, 'LightGBM', strat, experiment.elapsed(), flush=True)
    for strat in ['median', 'median_flags', 'typed_linear']:
        pol = MissingPolicy(strat).fit(S.Xt)
        preds[('로지스틱', strat, 0)] = logit_pd(pol.transform(S.Xt), S.y, pol.transform(S.Xe))
    preds[('로지스틱', 'WOE', 0)], _ = models.woe_scorecard(S.train, S.y, d.loc[S.ev_index], list(S.Xt))
    print(S.year, '로지스틱 완료', experiment.elapsed(), flush=True)
    rnd = evaluate.random_excess_table(S.ev)
    rows += [{'연도': S.year, '모델': model, '결측 처리': strat, '시드': s, **evaluate.model_metrics(S.ev, p, S.lgd, rnd)}
             for (model, strat, s), p in preds.items()]
    pd.DataFrame(rows).round(5).to_csv(RESULTS / '22_missing_rows.csv', index=False)

R = pd.DataFrame(rows)
Y_ = R.groupby(['모델', '결측 처리', '연도'])[['AUC', '선별 가치', '등급 안 선별', 'Brier']].mean()
summ = []
for model, simplest in [('LightGBM', 'native'), ('로지스틱', 'median')]:
    base = Y_.loc[(model, simplest)]
    for strat in R.loc[R['모델'] == model, '결측 처리'].unique():
        t = Y_.loc[(model, strat)]
        summ.append({'모델': model, '결측 처리': strat, 'AUC': t['AUC'].mean(), '선별 가치': t['선별 가치'].mean(),
                     '등급 안 선별': t['등급 안 선별'].mean(), 'Brier': t['Brier'].mean(),
                     '단순 방식보다 확실히 나은 연도': evaluate.years_better(t, base), '확실히 나쁜 연도': evaluate.years_better(base, t)})
S = pd.DataFrame(summ)
S.round(5).to_csv(RESULTS / '22_missing_summary.csv', index=False)
pd.set_option('display.width', 220)
print(S.round(4).to_string(index=False))
print(Y_['AUC'].unstack().round(4).to_string())
print(Y_['선별 가치'].unstack().round(4).to_string())
for model, simplest in [('LightGBM', 'native'), ('로지스틱', 'median')]:
    cand = S[(S['모델'] == model) & (S['단순 방식보다 확실히 나은 연도'] >= 3)]
    pick = cand.sort_values('선별 가치', ascending=False)['결측 처리'].iloc[0] if len(cand) else simplest
    print(f'판정: {model} -> {pick}')
print(f'총 {experiment.elapsed()}')
