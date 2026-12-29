"""22b단계: 로지스틱 결측 처리 비교 재실행. 22단계에서 로지스틱이 2016년에 무너진 원인(학습 때 거의 없던 변수가
평가 때 나타나 표준화 값이 최대 290까지 튐)을 막는 두 규칙을 넣었다.
- 가용성 규칙: 학습 데이터에서 값이 50% 미만인 숫자 변수는 선형 모델에서 쓰지 않는다
- 극단값 제한: 숫자 변수를 학습 데이터의 1%~99% 분위로 자른다
원래 22단계 설명:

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
from lc.config import RESULTS
from lc.missing import MissingPolicy

d, X = experiment.load()


def logit_pd(Xt, y, Xe):
    cats = [c for c in models.LOGIT_CATS if c in Xt.columns]  # 학습 기간에 한 값뿐인 범주(예: 2013년 신청 유형)는 빠져 있음
    num = [c for c in Xt.columns if c not in cats and pd.api.types.is_numeric_dtype(Xt[c])]
    Xt, Xe = (x.astype({c: str for c in cats}) for x in (Xt, Xe))
    lo, hi = Xt[num].quantile(0.01), Xt[num].quantile(0.99)
    Xt[num], Xe[num] = Xt[num].clip(lo, hi, axis=1), Xe[num].clip(lo, hi, axis=1)
    return models.onehot_logit(num, cats).fit(Xt[num + cats], y).predict_proba(Xe[num + cats])[:, 1]


rows = []
for S in experiment.yearly(d, X):
    avail = [c for c in S.Xt if not pd.api.types.is_numeric_dtype(S.Xt[c]) or S.Xt[c].notna().mean() >= 0.5]
    print(S.year, '가용성 규칙으로 제외', S.Xt.shape[1] - len(avail), '개', flush=True)
    preds = {}
    for strat in ['median', 'median_flags', 'typed_linear']:
        pol = MissingPolicy(strat).fit(S.Xt[avail])
        preds[('로지스틱', strat, 0)] = logit_pd(pol.transform(S.Xt[avail]), S.y, pol.transform(S.Xe[avail]))
    preds[('로지스틱', 'WOE', 0)], _ = models.woe_scorecard(S.train, S.y, d.loc[S.ev_index], list(S.Xt))
    print(S.year, '로지스틱 완료', experiment.elapsed(), flush=True)
    rnd = evaluate.random_excess_table(S.ev)
    rows += [{'연도': S.year, '모델': model, '결측 처리': strat, '시드': s, **evaluate.model_metrics(S.ev, p, S.lgd, rnd)}
             for (model, strat, s), p in preds.items()]
    pd.DataFrame(rows).round(5).to_csv(RESULTS / '22b_missing_logit_rows.csv', index=False)

R = pd.DataFrame(rows)
Y_ = R.groupby(['모델', '결측 처리', '연도'])[['AUC', '선별 가치', '등급 안 선별', 'Brier']].mean()
summ = []
base = Y_.loc[('로지스틱', 'median')]
for strat in R['결측 처리'].unique():
    t = Y_.loc[('로지스틱', strat)]
    summ.append({'모델': '로지스틱', '결측 처리': strat, 'AUC': t['AUC'].mean(), '선별 가치': t['선별 가치'].mean(),
                 '등급 안 선별': t['등급 안 선별'].mean(), 'Brier': t['Brier'].mean(),
                 '단순 방식보다 확실히 나은 연도': evaluate.years_better(t, base), '확실히 나쁜 연도': evaluate.years_better(base, t)})
S = pd.DataFrame(summ)
S.round(5).to_csv(RESULTS / '22b_missing_logit_summary.csv', index=False)
pd.set_option('display.width', 220)
print(S.round(4).to_string(index=False))
print(Y_['AUC'].unstack().round(4).to_string())
print(Y_['선별 가치'].unstack().round(4).to_string())
cand = S[S['단순 방식보다 확실히 나은 연도'] >= 3]
print('판정: 로지스틱 ->', cand.sort_values('선별 가치', ascending=False)['결측 처리'].iloc[0] if len(cand) else 'median')
print(f'총 {experiment.elapsed()}')
