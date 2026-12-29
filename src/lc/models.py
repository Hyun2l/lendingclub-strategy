"""부도확률 모델. 튜닝보다 재현성과 해석을 우선해 파라미터를 고정한다."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import woe
from .config import SEEDS

LGB_PARAMS = dict(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.6, min_child_samples=200, reg_lambda=5, cat_smooth=50, n_jobs=-1, verbose=-1)


def early_stop_mask(n, seed, valid_frac=0.15):
    """조기 종료에 쓸 학습 표본의 일부(평가 연도는 쓰지 않는다)."""
    return np.random.default_rng(seed).random(n) < valid_frac


def fit_lgbm_pd(X, y, seed=0, valid_frac=0.15, **params):
    """params로 LGB_PARAMS의 값을 바꿀 수 있다."""
    u = early_stop_mask(len(X), seed, valid_frac)
    m = lgb.LGBMClassifier(random_state=seed, **{**LGB_PARAMS, **params})
    m.fit(X[~u], y[~u], eval_set=[(X[u], y[u])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def lgbm_pd(Xt, yt, Xe):
    """시드 3개로 학습한 LightGBM 부도확률의 평균."""
    return np.mean([fit_lgbm_pd(Xt, yt, s).predict_proba(Xe)[:, 1] for s in SEEDS], axis=0)


def fit_xgb(X, y, seed):
    import xgboost as xgb  # 비교 실험(24, 25, 48단계)에만 필요해 requirements.txt에 없다
    u = early_stop_mask(len(X), seed)
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.6,
                          min_child_weight=20, reg_lambda=5, tree_method='hist', enable_categorical=True, max_cat_to_onehot=1,
                          eval_metric='logloss', early_stopping_rounds=50, random_state=seed, n_jobs=-1)
    m.fit(X[~u], y[~u], eval_set=[(X[u], y[u])], verbose=False)
    return m


def fit_catboost(X, y, seed, cat_cols):
    """X의 범주형은 as_text로 바꾼 값이어야 한다."""
    from catboost import CatBoostClassifier  # 비교 실험(24단계)에만 필요해 requirements.txt에 없다
    u = early_stop_mask(len(X), seed)
    m = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=5, od_type='Iter', od_wait=50,
                           random_seed=seed, verbose=0, thread_count=-1, cat_features=cat_cols)
    m.fit(X[~u], y[~u], eval_set=(X[u], y[u]))
    return m


def fit_hist_gb(X, y, seed):
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True,
                                          categorical_features='from_dtype', random_state=seed).fit(X, y)


def fit_random_forest(X, y, seed):
    """X의 범주형은 as_codes로 바꾼 값이어야 한다."""
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features='sqrt', max_samples=0.3,
                                  n_jobs=-1, random_state=seed).fit(X, y)


def categorical(X):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


def as_codes(X):
    return X.assign(**{c: X[c].cat.codes.astype('float32') for c in categorical(X)})


def as_text(X):
    return X.assign(**{c: X[c].astype(str).fillna('NA') for c in categorical(X)})


LOGIT_CATS = ['grade', 'sub_grade', 'home_ownership', 'verification_status', 'purpose', 'initial_list_status', 'application_type', 'emp_length']


def onehot_logit(num, cats, **params):
    """중앙값 대치·표준화한 숫자와 원-핫 범주형을 쓰는 로지스틱."""
    pre = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
                             ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=0.005), cats)])
    return make_pipeline(pre, LogisticRegression(**{'max_iter': 3000, **params}))


class Linear:
    """선형 모델 전처리(결측 방침) + 로지스틱. 기준값은 학습 데이터에서만."""

    def __init__(self, penalty='l2', C=1.0, l1_ratio=None):
        self.penalty, self.C, self.l1_ratio = penalty, C, l1_ratio

    def _prep(self, X, fit=False):
        X = X.copy()
        if fit:
            self.cats = [c for c in LOGIT_CATS if c in X.columns]
            num = [c for c in X.columns if c not in self.cats and pd.api.types.is_numeric_dtype(X[c])]
            self.num = [c for c in num if X[c].notna().mean() >= 0.5 and X[c].nunique(dropna=True) > 1]   # 가용성 규칙
            self.lo, self.hi = X[self.num].quantile(0.01), X[self.num].quantile(0.99)
        X[self.num] = X[self.num].astype(float).clip(self.lo, self.hi, axis=1)
        for c in self.cats:
            X[c] = X[c].astype(str)
        return X[self.num + self.cats]

    def fit(self, X, y):
        Xp = self._prep(X, fit=True)
        params = {'C': self.C}
        if self.penalty != 'l2':
            params.update(solver='saga', max_iter=300, tol=1e-3, l1_ratio=1.0 if self.penalty == 'l1' else self.l1_ratio)
        self.m = onehot_logit(self.num, self.cats, **params).fit(Xp, y)
        return self

    def predict(self, X):
        return self.m.predict_proba(self._prep(X))[:, 1]

    def nonzero(self):
        return int((np.abs(self.m[-1].coef_) > 1e-8).sum()), int(self.m[-1].coef_.size)


def choose_C(X, y, penalty, l1_ratio=None, seed=0):
    """학습 데이터 안의 무작위 20% 검증에서 로그 손실이 가장 작은 규제 강도."""
    u = np.random.default_rng(seed).random(len(X)) < 0.2
    best, best_ll = None, np.inf
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        p = Linear(penalty, C, l1_ratio).fit(X[~u], y[~u]).predict(X[u])
        ll = log_loss(y[u], np.clip(p, 1e-6, 1 - 1e-6))
        if ll < best_ll:
            best, best_ll = C, ll
    return best


def woe_scorecard(train, y, apply, cols):
    """IV 0.02 이상 변수의 WOE로 학습한 로지스틱. (부도확률, 쓴 변수 수)를 돌려준다."""
    W = woe.WOE(n_bins=10).fit(train[cols], y, cols)
    keep = [c for c, v in W.iv_table().items() if v >= 0.02]
    m = LogisticRegression(max_iter=3000).fit(W.transform(train[cols], keep), y)
    return m.predict_proba(W.transform(apply[cols], keep))[:, 1], len(keep)


LOGIT_COLS = ['loan_amnt', 'r', 'term_m', 'fico_range_low', 'dti', 'annual_inc', 'open_acc', 'total_acc',
              'inq_last_6mths', 'revol_util']


def fit_logit_pd(d, y):
    """해석용 기준 모델: 수업 실습 변수 + 금리·만기·리볼빙 사용률."""
    X = d[LOGIT_COLS].astype(float)
    med = X.median()
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    m.fit(X.fillna(med), y)
    m.medians_ = med
    return m


def predict_logit(m, d):
    return m.predict_proba(d[LOGIT_COLS].astype(float).fillna(m.medians_))[:, 1]
