"""48단계(보고만): v2.4 선택이 특정 모델(LightGBM) 덕인지 확인한다. 선택안(PICK)은 바꾸지 않는다.

v2.4는 p의 크기가 아니라 그달 안의 p 순서로 고른다. 그래서 순서를 잘 매기는 모델이 더 나을 수 있다.
같은 시점 학습(2013~16, 36개월 종결 대출, 그해 1월 1일까지 확정된 대출로 학습)으로 모델 다섯 개의 p를 만들고,
46단계와 같은 건별 Sharpe(대출별 IRR, 약정 IRR 상한, 수수료 1%, 거절 = 0)를 V1·V2·V4 × 승인 10~90%로 계산한다.
모델: LightGBM 기본(46단계와 같음), XGBoost(24단계 설정), RandomForest·HistGradientBoosting(23단계 설정), L2 로지스틱(23단계 'L2 기준').
트리 모델은 시드 3개 평균 p. 불확실성: 발행월 6개월 블록 부트스트랩 2000회(seed 2026), 같은 인덱스로 LightGBM과 짝지은 차이.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from lc import experiment, models
from lc.config import QS, RESULTS, SEEDS
from lc.portfolio import LoanSharpe, top_share, v2_4_scores, within_month_auc

log = experiment.Log()
d, X = experiment.load()
MODELS = ['LightGBM 기본', 'XGBoost', 'RandomForest', 'HistGradientBoosting', 'L2 로지스틱']
EV, AUC = [], []
for S in experiment.yearly(d, X):
    ev, y, Xt, Xe = S.ev, S.y, S.Xt, S.Xe
    ev['lgd'] = S.lgd
    Xt_codes, Xe_codes = models.as_codes(Xt), models.as_codes(Xe)
    P = {m: [] for m in MODELS}
    for s in SEEDS:
        P['LightGBM 기본'].append(models.fit_lgbm_pd(Xt, y, s).predict_proba(Xe)[:, 1])
        P['XGBoost'].append(models.fit_xgb(Xt, y, s).predict_proba(Xe)[:, 1])
        P['RandomForest'].append(models.fit_random_forest(Xt_codes, y, s).predict_proba(Xe_codes)[:, 1])
        P['HistGradientBoosting'].append(models.fit_hist_gb(Xt, y, s).predict_proba(Xe)[:, 1])
    P['L2 로지스틱'].append(models.Linear('l2', 1.0).fit(Xt, y).predict(Xe))
    for m in MODELS:
        ev[f'p|{m}'] = np.mean(P[m], axis=0)
        AUC.append({'연도': S.year, '모델': m, 'AUC': roc_auc_score(ev['bad'], ev[f'p|{m}']), '평균 p': ev[f'p|{m}'].mean(), '실제 부도율': ev['bad'].mean()})
    EV.append(ev)
    log(f'{S.year}: 학습 {len(S.train):,}건, 평가 {len(ev):,}건, {experiment.elapsed()}')
ev = pd.concat(EV, ignore_index=True)
loans = LoanSharpe(ev, experiment.loan_excess(ev))

rows, BS = [], {}
for m in MODELS:
    p = ev[f'p|{m}'].to_numpy()
    for nm, score in v2_4_scores(ev, p).items():
        for q in QS:
            a = top_share(ev, score, q)
            rows.append({'모델': m, '전략': nm, '승인비율': q, '건별 Sharpe': loans.value(a)})
            if nm == 'V2 부도확률 낮은 순' and q == 0.4:
                BS[m] = loans.bootstrap(a)
    log(f'{m}: 그달 안 AUC {within_month_auc(ev, p):.4f}, {experiment.elapsed()}')
G = pd.DataFrame(rows)
s_all = loans.value(np.ones(len(ev), bool))

summ = []
for m in MODELS:
    g = G[G['모델'] == m]
    best = g.loc[g['건별 Sharpe'].idxmax()]
    v2 = g[g['전략'] == 'V2 부도확률 낮은 순'].set_index('승인비율')['건별 Sharpe']
    d40 = BS[m] - BS['LightGBM 기본']
    lo, hi = np.quantile(d40, [0.025, 0.975]) if m != 'LightGBM 기본' else (np.nan, np.nan)
    a = pd.DataFrame(AUC)
    summ.append({'모델': m, 'AUC(연도 평균)': a[a['모델'] == m]['AUC'].mean(), '그달 안 AUC': within_month_auc(ev, ev[f'p|{m}'].to_numpy()),
                 'V2 40% Sharpe': v2[0.4], 'V2 40% - LightGBM 95% 하한': lo, 'V2 40% - LightGBM 95% 상한': hi,
                 'V2 최고 승인비율': v2.idxmax(), 'V2 최고 Sharpe': v2.max(),
                 '28개 중 1위': f"{best['전략']} {best['승인비율']:.0%}", '1위 Sharpe': best['건별 Sharpe']})
S = pd.DataFrame(summ)
log(f'\n전부 승인 건별 Sharpe {s_all:.4f}')
pd.set_option('display.width', 250)
log('\n== 모델별 요약\n' + S.round(4).to_string(index=False))
log('\n== V2 부도확률 낮은 순: 승인비율 × 모델\n' + G[G['전략'] == 'V2 부도확률 낮은 순'].pivot(index='승인비율', columns='모델', values='건별 Sharpe')[MODELS].round(4).to_string())
log('\n== 모델별 전략 최고값\n' + G.groupby(['모델', '전략'])['건별 Sharpe'].max().unstack().loc[MODELS].round(4).to_string())
log(f'\n총 {experiment.elapsed()}')
G.round(5).to_csv(RESULTS / '48_model_grid.csv', index=False)
S.round(5).to_csv(RESULTS / '48_model_summary.csv', index=False)
pd.DataFrame(AUC).round(5).to_csv(RESULTS / '48_model_auc.csv', index=False)
log.save(RESULTS / '48_model_check.log')
