"""28단계(점검): funded_amnt_inv(투자자가 실제로 넣은 금액)를 빼도 결과가 같은가.

배경: 지난 팀 발표(4조)의 시점 구분에서 이 컬럼은 투자 모집이 끝난 뒤에야 확정되는 정보(t_inv)다.
투자자가 대출을 고르는 순간에는 알 수 없으므로 약한 누수 후보다. 기본 101개 특성에 들어 있다(중요도 48위).
test 프로토콜(v1)은 바꾸지 않고, 민감도 결과로만 기록한다.

방법: 25단계와 같은 시점 학습 2013~16, LightGBM 시드 3개, 발행월 짝 부트스트랩 1만 번.
판정(사전 고정): 차이의 95% 구간이 0을 포함하면 '결과에 영향 없음'.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from lc import evaluate, experiment
from lc.config import RESULTS, SEEDS
from lc.models import fit_lgbm_pd

d, X = experiment.load()
rows = []
for S in experiment.yearly(d, X):
    ev, r, tb = S.ev, S.ev['r'].to_numpy(), S.ev['tb'].to_numpy()
    rnd = evaluate.random_excess_table(ev)
    for nm, cols in [('기본 101개', list(S.Xt)), ('funded_amnt_inv 제외', [c for c in S.Xt if c != 'funded_amnt_inv'])]:
        P = [fit_lgbm_pd(S.Xt[cols], S.y, s).predict_proba(S.Xe[cols])[:, 1] for s in SEEDS]
        f = np.mean([(evaluate.excess_table(ev, evaluate.expected_excess(p, r, S.lgd, tb)) - rnd).mean(axis=1) for p in P], axis=0)
        auc = np.mean([roc_auc_score(ev['bad'], p) for p in P])
        rows.append(pd.DataFrame({'연도': S.year, '모델': nm, 'ym': rnd.index, 'f': f, 'AUC': auc}))
    print(S.year, experiment.elapsed(), flush=True)

M = pd.concat(rows)
W = M.pivot_table(index=['연도', 'ym'], columns='모델', values='f')
diff = (W['funded_amnt_inv 제외'] - W['기본 101개']).to_numpy()
bs = diff[np.random.default_rng(2026).integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
lo, hi = np.quantile(bs, [0.025, 0.975])
out = M.groupby(['모델', '연도'])[['f', 'AUC']].mean().unstack().round(4)
out.to_csv(RESULTS / '28_drop_funded_inv.csv')
print(out.to_string())
print(f'차이(제외 - 기본) {diff.mean():+.5f}, 95% 구간 [{lo:+.5f}, {hi:+.5f}]')
print('판정:', '결과에 영향 없음' if lo <= 0 <= hi else '실제 차이 있음')
