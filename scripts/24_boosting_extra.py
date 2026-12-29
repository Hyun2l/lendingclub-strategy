"""24단계(탐색): XGBoost, CatBoost, Lasso + 피처를 23단계와 같은 조건으로 추가 비교한다.
23단계와 같은 전처리·피처·평가 함수를 쓴다(src/lc). 기준 모델 LightGBM 기본도 같은 시드로 다시 돌려 짝 비교한다.
판정 기준(23단계와 같음): 'LightGBM 기본'보다 선별 가치 0.1%p 초과 또는 AUC 0.002 초과로 나은 연도가 3개 이상이면 도전자.
Lasso + 피처는 'Lasso(C 선택)'(23단계 선형 채택안)과 같은 기준으로 비교한다.
"""
import _path  # noqa: F401
import pandas as pd
from lc import evaluate, experiment, models
from lc.config import RESULTS, SEEDS
from lc.models import Linear, as_text, categorical, choose_C

d, X, E = experiment.load(extended=True)
rows = []
for S in experiment.yearly(d, X):
    Y, ytr, ev, Xt, Xe = S.year, S.y, S.ev, S.Xt, S.Xe
    XtF, XeF = Xt.join(E.loc[Xt.index]), Xe.join(E.loc[Xe.index])
    Xt_text, Xe_text = as_text(Xt), as_text(Xe)
    preds = {('Lasso(C 선택)', 0): Linear('l1', choose_C(Xt, ytr, 'l1')).fit(Xt, ytr).predict(Xe),
             ('Lasso + 피처', 0): Linear('l1', choose_C(XtF, ytr, 'l1')).fit(XtF, ytr).predict(XeF)}
    print(Y, 'Lasso 완료', experiment.elapsed(), flush=True)
    for s in SEEDS:
        preds[('LightGBM 기본', s)] = models.fit_lgbm_pd(Xt, ytr, s).predict_proba(Xe)[:, 1]
        preds[('XGBoost', s)] = models.fit_xgb(Xt, ytr, s).predict_proba(Xe)[:, 1]
        preds[('CatBoost', s)] = models.fit_catboost(Xt_text, ytr, s, categorical(Xt)).predict_proba(Xe_text)[:, 1]
        print(Y, '시드', s, experiment.elapsed(), flush=True)
    rnd = evaluate.random_excess_table(ev)
    rows += [{'연도': Y, '모델': nm, '시드': s, **evaluate.model_metrics(ev, p, S.lgd, rnd)} for (nm, s), p in preds.items()]
    pd.DataFrame(rows).round(5).to_csv(RESULTS / '24_boosting_rows.csv', index=False)

R = pd.DataFrame(rows)
Yr = R.groupby(['모델', '연도'])[['AUC', '선별 가치', '등급 안 선별', 'Brier']].mean()


def compare(base_name, names):
    base = Yr.xs(base_name, level='모델')
    out = []
    for m in names:
        t = Yr.xs(m, level='모델')
        out.append({'모델': m, '기준': base_name, 'AUC': t['AUC'].mean(), '선별 가치': t['선별 가치'].mean(), '등급 안 선별': t['등급 안 선별'].mean(),
                    'Brier': t['Brier'].mean(),
                    '나은 연도': evaluate.years_better(t, base), '나쁜 연도': evaluate.years_better(base, t)})
    return pd.DataFrame(out)


S = pd.concat([compare('LightGBM 기본', ['LightGBM 기본', 'XGBoost', 'CatBoost']), compare('Lasso(C 선택)', ['Lasso + 피처'])])
S.round(5).to_csv(RESULTS / '24_boosting_summary.csv', index=False)
Yr.round(5).to_csv(RESULTS / '24_boosting_by_year.csv')
pd.set_option('display.width', 220)
print(S.round(4).to_string(index=False))
print(Yr['선별 가치'].unstack().round(4).to_string())
print(Yr['AUC'].unstack().round(4).to_string())
print(Yr['Brier'].unstack().round(4).to_string())
print(f'총 {experiment.elapsed()}')
