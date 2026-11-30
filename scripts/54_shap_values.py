"""54단계(그림용 계산): 17단계와 같은 조건(2016-01-01 시점 학습 LightGBM, 시드 0~4)으로
2016년 36개월 종결 대출의 SHAP 기여를 구해 6,000건 표본을 저장한다. test는 쓰지 않는다.
사용: python scripts/54_shap_values.py results/54_shap.npz"""
import sys; sys.path.insert(0, 'scripts')
import _path  # noqa
import numpy as np, pandas as pd
from lc import data, asof, models
d = data.parse(data.load()); d = d[~d['policy_fail']]
feats = data.feature_columns(d); X = data.model_frame(d, feats)
tr = asof.training_set(d, '2016-01-01')
ev = d[(d['issue_year'] == 2016) & d['resolved'] & (d['term_m'] == 36)]
C = []
for s in range(5):
    m = models.fit_lgbm_pd(X.loc[tr.index], d.loc[tr.index, 'bad'].to_numpy(), seed=s)
    C.append(m.booster_.predict(X.loc[ev.index], pred_contrib=True)[:, :-1])
C = np.mean(C, axis=0)
rng = np.random.default_rng(0); idx = rng.choice(len(ev), 6000, replace=False)
V = X.loc[ev.index].iloc[idx]
num = {c: pd.to_numeric(V[c], errors='coerce').to_numpy(dtype=float) if pd.api.types.is_numeric_dtype(V[c]) else np.full(len(idx), np.nan) for c in feats}
np.savez(sys.argv[1], contrib=C[idx], meanabs=np.abs(C).mean(axis=0), feats=np.array(feats),
         vals=np.column_stack([num[c] for c in feats]), iscat=np.array([not pd.api.types.is_numeric_dtype(V[c]) for c in feats]))
print(len(tr), len(ev))
