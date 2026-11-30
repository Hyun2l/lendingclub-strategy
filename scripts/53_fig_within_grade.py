"""53단계(그림): 같은 세부등급 안에서 남는 정보. 12·19단계 결과 파일만 읽어 그린다.
사용: python scripts/53_fig_within_grade.py docs/notes/final_report/fig/fig_within.png"""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/AppleSDGothicNeo.ttc')
plt.rcParams['font.family'] = 'Apple SD Gothic Neo'; plt.rcParams['axes.unicode_minus'] = False
A = pd.read_csv('results/12_within_grade_signal.csv').set_index('변수')
Q = pd.read_csv('results/19_capacity_quintiles.csv'); Q = Q[Q['연도'] == '통합'].set_index('변수')
B, O, G = '#1F5FC4', '#E07F2A', '#8C8C8C'
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=144, gridspec_kw=dict(width_ratios=[1.15, 1]))
rows = [('r', 'int_rate'), ('fico_avg', 'fico_range_avg'), ('revol_util', 'revol_util'), ('dti', 'dti'), ('annual_inc', 'annual_inc')]
y = range(len(rows))[::-1]
for yi, (c, lab) in zip(y, rows):
    o, w = abs(A.loc[c, '전체 AUC-0.5']), abs(A.loc[c, '세부등급 안 AUC-0.5'])
    a1.barh(yi + 0.19, o, 0.36, color=G, label='전체 표본' if yi == 4 else None)
    a1.barh(yi - 0.19, w, 0.36, color=B, label='같은 세부등급 안' if yi == 4 else None)
    a1.text(max(o, w) + 0.004, yi, f'{w / o:.0%} 남음', va='center', fontsize=10.5, color='#333333')
nz = abs(A.loc['noise', '세부등급 안 AUC-0.5'])
a1.axvline(nz, color='#444444', lw=0.9, ls=':')
a1.text(nz + 0.002, -0.75, 'random noise', fontsize=9.5, color='#444444')
a1.set_yticks(list(y)); a1.set_yticklabels([l for _, l in rows], fontsize=11.5)
a1.set_xlim(0, 0.19); a1.set_ylim(-0.9, 4.6)
a1.set_xlabel('변수 하나의 부도 변별력 |AUC - 0.5|', fontsize=11)
a1.set_title('(a) 2007–2012년 종결 대출', fontsize=12, loc='left')
a1.legend(loc='lower right', frameon=False, fontsize=10.5)
x = range(1, 6)
for c, lab, col, m in [('연소득', 'annual_inc', B, 'o'), ('부채비율', 'dti', O, 's')]:
    v = [Q.loc[c, f'Q{i}'] * 100 for i in x]
    a2.plot(list(x), v, '-' + m, color=col, lw=2.2, ms=6, label=lab)
    d1, d5 = Q.loc[c, 'Q1 부도율'] * 100, Q.loc[c, 'Q5 부도율'] * 100
    r1, r5 = Q.loc[c, 'Q1 금리'] * 100, Q.loc[c, 'Q5 금리'] * 100
    print(lab, f'부도율 {d1:.1f}->{d5:.1f}, 금리 {r1:.2f}->{r5:.2f}')
inc, dti = Q.loc['연소득'], Q.loc['부채비율']
a2.text(1.0, 4.42, f"평균 금리: 하위 20% {inc['Q1 금리']*100:.2f}%, 상위 20% {inc['Q5 금리']*100:.2f}% (annual_inc)\n"
        f"부도율: 하위 20% {inc['Q1 부도율']*100:.1f}%, 상위 20% {inc['Q5 부도율']*100:.1f}% (annual_inc)",
        fontsize=9.5, color='#333333', va='bottom')
a2.set_xticks(list(x)); a2.set_xticklabels(['하위\n20%', '', '중간', '', '상위\n20%'], fontsize=10.5)
a2.set_xlabel('같은 연도·세부등급 안 5분위', fontsize=11)
a2.set_ylabel('IRR (%, 수수료 차감)', fontsize=11)
a2.set_ylim(4.3, 5.85)
a2.set_title('(b) 2013–16년 36개월 대출', fontsize=12, loc='left')
a2.legend(loc='upper left', frameon=False, fontsize=10.5)
for ax in (a1, a2):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(axis='x' if ax is a1 else 'y', color='#E5E5E5', lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=144)
