"""24b단계(진단): CatBoost 2016년 부도확률 수준 붕괴의 원인 점검.
학습 가용률 50% 미만 컬럼을 넣을 때와 뺄 때(가용성 규칙)를 같은 시드로 비교한다. 결과: results/24b_catboost_diag.log
"""
import _path  # noqa: F401
from sklearn.metrics import brier_score_loss, roc_auc_score
from lc import evaluate, experiment, models
from lc.models import as_text, categorical

d, X = experiment.load()
S = next(experiment.yearly(d, X, [2016]))
ytr, ev = S.y, S.ev
rnd = evaluate.random_excess_table(ev)
avail = S.Xt.notna().mean()
low = [c for c in S.Xt if avail[c] < 0.5]
print('학습 가용률 50% 미만 컬럼', len(low))
# 가설 점검: 학습에서 '값이 있는' 대출과 '없는' 대출의 부도율
has = S.Xt[low].notna().any(axis=1).to_numpy()
print('새 컬럼 있음: 부도율', ytr[has].mean().round(4), 'n', has.sum(), '| 없음:', ytr[~has].mean().round(4))
y = ev['bad'].to_numpy()
for name, cols in [('전체 컬럼', list(S.Xt)), ('가용성 규칙', [c for c in S.Xt if avail[c] >= 0.5])]:
    Xt, Xe = S.Xt[cols], S.Xe[cols]
    p = models.fit_catboost(as_text(Xt), ytr, 0, categorical(Xt)).predict_proba(as_text(Xe))[:, 1]
    score = evaluate.expected_excess(p, ev['r'].to_numpy(), S.lgd, ev['tb'].to_numpy())
    sv = (evaluate.excess_table(ev, score) - rnd).to_numpy().mean()
    print(name, '평균 PD', round(p.mean(), 4), 'AUC', round(roc_auc_score(y, p), 4), 'Brier', round(brier_score_loss(y, p), 4), 'SV', round(sv, 4))
