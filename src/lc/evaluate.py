"""승인 결정(approve: 0/1 배열)의 성과를 여러 기준으로 잰다."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import returns
from .config import FEE, QS


def loan_sharpe(excess, approve):
    """수업식 Sharpe: 승인하면 대출의 초과수익, 거절하면 국채(초과수익 0). 대출 단위 단면 평균/표준편차."""
    x = np.where(np.asarray(approve, bool), np.asarray(excess, float), 0.0)
    s = x.std(ddof=1)
    return x.mean() / s if s > 0 else 0.0


def loan_sigma(p, r, lgd):
    """대출 한 건의 수익을 '정상이면 r, 부도면 -LGD'인 2점 분포로 본 표준편차."""
    p = np.asarray(p, float)
    return np.sqrt(p * (1 - p)) * (np.asarray(r, float) + np.asarray(lgd, float))


def risk_adjusted_score(p, r, lgd, tb):
    """V4 점수: 기대 초과수익 s = (1-p)r - p*LGD - tb 를 loan_sigma로 나눈 값(대출 한 건의 Sharpe 근사)."""
    p = np.asarray(p, float)
    s = (1 - p) * np.asarray(r, float) - p * np.asarray(lgd, float) - np.asarray(tb, float)
    return s / np.maximum(loan_sigma(p, r, lgd), 1e-9)


def cohort_irr(d, approve, fee=0.01):
    """발행월별로 승인 대출을 한 포트폴리오로 묶은 생애 IRR과 그 달의 국채 수익률."""
    a = np.asarray(approve, bool)
    rows = []
    for ym, idx in d.groupby('ym').indices.items():
        sel = idx[a[idx]]
        tb = d['tb'].to_numpy()[idx].mean()
        v = returns.pooled_irr(d.iloc[sel], fee=fee) if len(sel) else tb  # 전부 거절하면 국채
        rows.append((ym, v, tb, len(sel) / len(idx)))
    return pd.DataFrame(rows, columns=['ym', 'irr', 'tb', 'approve_rate']).set_index('ym')


def excess_table(e, score):
    """점수 상위 q를 승인할 때의 (발행월 묶음 IRR - 국채). 행은 발행월, 열은 승인비율."""
    cols = {}
    for q in QS:
        c = cohort_irr(e, score >= np.quantile(score, 1 - q), fee=FEE)
        cols[q] = c['irr'] - c['tb']
    return pd.DataFrame(cols)


def random_excess_table(e, draws=5):
    """무작위 승인의 excess_table(평균). 선별 가치 = excess_table - 이 표."""
    return sum(excess_table(e, np.random.default_rng(100 + k).random(len(e))) for k in range(draws)) / draws


def within_grade_selection(e, approve):
    """등급 배분 효과를 뺀, 등급 안에서 고른 효과(대출 금액 가중)."""
    w = e['funded_amnt'].to_numpy()
    sel = 0.0
    for ix in e.groupby('grade', observed=True).indices.values():
        chosen = ix[approve[ix]]
        rb = returns.pooled_irr(e.iloc[ix], fee=FEE)
        rs = returns.pooled_irr(e.iloc[chosen], fee=FEE) if len(chosen) >= 30 else rb
        sel += w[ix].sum() / w.sum() * (rs - rb)
    return sel


def expected_excess(p, r, lgd, tb):
    """기대 초과수익 s = (1-p)r - p*LGD - tb."""
    return (1 - p) * r - p * lgd - tb


def model_metrics(ev, p, lgd, random_table):
    """부도확률 p 하나의 채점: AUC, Brier, 선별 가치, 승인 50%에서 등급 안 선별."""
    score = expected_excess(p, ev['r'].to_numpy(), lgd, ev['tb'].to_numpy())
    return {'AUC': roc_auc_score(ev['bad'], p), 'Brier': brier_score_loss(ev['bad'], p),
            '선별 가치': float((excess_table(ev, score) - random_table).to_numpy().mean()),
            '등급 안 선별': within_grade_selection(ev, score >= np.quantile(score, 0.5))}


def years_better(a, b):
    """연도별 표 a가 b보다 확실히 나은 연도 수(선별 가치 0.1%p 초과 또는 AUC 0.002 초과)."""
    return int(((a['선별 가치'] - b['선별 가치'] > 0.001) | (a['AUC'] - b['AUC'] > 0.002)).sum())


def summarize(d, approve, fee=0.01):
    """한 전략의 요약 지표."""
    a = np.asarray(approve, bool)
    c = cohort_irr(d, a, fee)
    ex = c['irr'] - c['tb']
    le = (returns.reinvested_return(d, d['tb']) - d['tb']).to_numpy()[a]
    tail = np.sort(le)[:max(1, int(0.05 * len(le)))] if len(le) else np.array([np.nan])
    sd = ex.std(ddof=1)
    return {
        '승인비율': a.mean(),
        '과제식_Sharpe(부도=0, rf5%)': loan_sharpe(returns.class_return(d) - 0.05, a),
        '대출별_Sharpe(국채재투자)': loan_sharpe(returns.reinvested_return(d, d['tb']) - d['tb'], a),
        '코호트_평균IRR': c['irr'].mean(),
        '코호트_초과수익': ex.mean(),
        '코호트_표준편차': c['irr'].std(ddof=1),
        '최저_코호트IRR': c['irr'].min(),
        '코호트_Sharpe': ex.mean() / sd if sd > 0 else np.nan,
        '국채이하_코호트수': int((ex < 0).sum()),
        '승인_부도율': d['bad'].to_numpy()[a].mean() if a.any() else np.nan,
        '하위5%_평균(CVaR)': tail.mean(),
    }
