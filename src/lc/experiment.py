"""실험 script가 함께 쓰는 단계: 데이터 준비, 연도별 시점 학습, 기록."""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import asof, data, features, models, returns
from .config import FEE

YEARS = range(2013, 2017)
_START = time.time()


def elapsed():
    return f'{(time.time() - _START) / 60:.1f}분'


class Log:
    """화면에 찍으면서 모아 두었다가 파일로 저장한다."""

    def __init__(self):
        self.lines = []

    def __call__(self, text):
        print(text, flush=True)
        self.lines.append(text)

    def save(self, path):
        path.write_text('\n'.join(self.lines))


def load(extended=False):
    """(대출, 모델 입력 X). extended=True면 추가 피처 표 E도 돌려준다. 신용정책 미충족 대출은 뺀다."""
    raw = data.load()
    d = data.parse(raw)
    d = d[~d['policy_fail']]
    X = data.model_frame(d, data.feature_columns(d))
    if extended:
        return d, X, features.extended(d, raw.loc[d.index, 'earliest_cr_line'])
    return d, X


@dataclass
class YearSplit:
    """연도 Y의 평가 한 번: Y년 1월 1일까지 확정된 대출로 학습하고 Y년 발행 36개월 종결 대출로 평가한다."""
    year: int
    train: pd.DataFrame
    y: np.ndarray
    ev: pd.DataFrame       # 국채 수익률 tb를 붙인 평가 대출(index 0부터)
    ev_index: pd.Index     # 평가 대출의 원래 index
    Xt: pd.DataFrame       # 학습 기간에 값이 둘 이상인 열만
    Xe: pd.DataFrame
    lgd: float


def yearly(d, X, years=YEARS):
    for Y in years:
        train = asof.training_set(d, f'{Y}-01-01')
        cols = [c for c in X.columns if X.loc[train.index, c].nunique(dropna=True) > 1]
        ev_index = d.index[(d['issue_year'] == Y) & d['resolved'] & (d['term_m'] == 36)]
        yield YearSplit(Y, train, train['bad'].to_numpy(), returns.attach_treasury(d.loc[ev_index]).reset_index(drop=True), ev_index,
                        X.loc[train.index, cols], X.loc[ev_index, cols], asof.loss_given_default(train))


def walk_forward(d, X, log=print):
    """2013~16년 평가 대출에 시점 학습 LightGBM의 p, LGD, 기대 초과수익 s_er, 국채 재투자 만기 금액 fv를 붙인다."""
    parts = []
    for S in yearly(d, X):
        ev = S.ev
        ev['p'] = models.lgbm_pd(S.Xt, S.y, S.Xe)
        ev['lgd'] = S.lgd
        ev['train_bad_rate'] = S.train['bad'].mean()
        parts.append(ev)
        log(f'{S.year}: 학습 {len(S.train):,}건, 평가 {len(ev):,}건, LGD {S.lgd:.3f}, {elapsed()}')
    ev = pd.concat(parts, ignore_index=True)
    ev['s_er'] = (1 - ev['p']) * ev['r'] - ev['p'] * ev['lgd'] - ev['tb']
    ev['fv'] = ev['funded_amnt'] * (1 + returns.reinvested_return(ev, ev['tb'].to_numpy())) ** (ev['term_m'] / 12) * (1 - FEE)
    return ev


def loan_excess(ev, log=print):
    """대출별 (약정 IRR 상한을 둔 IRR - 국채). v2.4 주 지표가 쓰는 값이다."""
    raw = returns.loan_irr(ev, fee=FEE).to_numpy()
    irr = np.minimum(raw, (1 + ev['r'].to_numpy() / 12) ** 12 - 1)  # 상한의 이유는 docs/test_protocol_v2_4.md 6절
    log(f'약정 IRR 상한에 걸린 대출 {(raw > irr).sum():,}건, 원래 최댓값 {raw.max():.1f}')
    log(f'대출 {len(ev):,}건 | 대출별 IRR 평균 {irr.mean():.4f}, 중앙값 {np.median(irr):.4f}, 최소 {irr.min():.3f}'
        f' | 부도 대출 평균 {irr[ev["bad"] == 1].mean():.3f}')
    return irr - ev['tb'].to_numpy(float)
