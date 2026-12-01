# LendingClub 대출 승인 전략: 금리표 너머의 위험 찾기

**금리가 같으면 위험도 같을까요?**
같은 해, 같은 세부 신용등급 대출을 소득으로 나눠 보면 평균 금리는 양쪽 모두 약 12%로 같은데, 소득 하위 20%는 16.4%가, 상위 20%는 12.9%가 돈을 갚지 못했습니다. 금리표가 담지 못한 위험이 있다는 뜻입니다.

그래서 P2P 대출 투자자가 매달 신청서를 받을 때, 신청 당시 정보만으로 "못 갚을 확률"을 예측하고 그 확률이 낮은 대출부터 40%만 승인하는 규칙을 만들었습니다.

최종 보고서: [LC_final_report.pdf](docs/notes/final_report/LC_final_report.pdf)

![같은 40%를 골라도 무엇으로 고르느냐에 따라 위험 대비 수익이 3배](docs/notes/final_report/fig/fig_hero.png)

같은 40%를 승인할 때 위험 대비 수익은 무작위 0.039, 금리 낮은 순 0.101, 제안 규칙 0.126이었고, 돈을 못 돌려받는 비율은 14.8%에서 7.6%로 절반이 됐습니다.

> 위험 대비 수익(Sharpe): 대출 하나에서 얻는 수익을 그 수익이 흔들리는 정도로 나눈 값입니다. 높을수록 같은 위험에서 더 법니다.

![승인 비율별 건별 Sharpe](docs/notes/final_report/fig/fig_curve.png)

승인 비율을 30–60%로 바꿔도 결과가 거의 같고, 규칙을 미리 정해 두고 마지막에 한 번만 확인한 새 데이터(점선)에서도 같았습니다.

**역할:** 파이프라인 구조 설계와 검증, 데이터 정리와 누수 제거, 실제 현금흐름 기준 수익률(IRR), 신청 당시 정보만 쓰는 학습, 최종 평가까지 이 저장소의 코드를 모두 작성했습니다. 최종 보고서는 4명이 함께 썼습니다. 서울대 ABS 핀테크 과정 6인 팀 과제입니다.

**한계:** 분석 기간(2013–16년 발행)에 경기침체가 없었고, 마지막 확인 데이터도 같은 시기의 다른 대출입니다. 못 갚을 확률의 순서는 믿을 만했지만 확률 값 자체는 정확하지 않았습니다. 1달러당 수익을 중시하는 투자자에게는 기대수익이 높은 순으로 고르는 규칙이 낫습니다.

---

## 자세히

<details>
<summary>왜 무작위를 비교 기준으로 삼았나</summary>

"전부 승인하면 국채보다 못하다"는 선행 연구의 계산 방식을 따르면 같은 결론이 나왔습니다. 하지만 수익률을 실제 현금흐름(IRR)으로 바꾸자 48개 발행월 모두 국채보다 높아져 결론이 뒤집혔습니다. 그래서 비교 기준을 국채가 아니라 같은 비율을 무작위로 고른 경우로 바꿨습니다.
</details>

<details>
<summary>최종 결과</summary>

- 최종 보고서: [`docs/notes/final_report/LC_final_report.pdf`](docs/notes/final_report/LC_final_report.pdf) (워드 편집본 `docs/notes/LC_final_report-3.docx`)
- 제안: 매달 시점 학습 LightGBM으로 추정한 부도확률이 낮은 대출부터 30–60%(대표 40%)를 승인하고, 나머지 자금은 3년 국채에 둡니다.
- 공식 test(2026-11-26, 1회 실행, 프로토콜 v2.4.1): 건별 Sharpe 0.126(train 0.124). 같은 비율 무작위 대비 +0.087, 금리 낮은 순 대비 +0.025로 두 판정 모두 통과했습니다. 결과는 `results/test_v2_4/`에 있습니다.
</details>

<details>
<summary>만든 방법</summary>

파이프라인 구조를 설계하고, 각 단계의 데이터 누수 점검과 모든 수치 검증을 직접 했습니다. 구현은 Claude의 도움을 받았습니다. 단계별 결정은 `docs/decisions.md`, 실험별 주장·실패·정정은 `docs/research_log.md`에 있습니다.
</details>

<details>
<summary>데이터 준비</summary>

데이터는 용량 때문에 저장소에 포함X.
1. 배포받은 `lending_club_2020_train.csv`를 `data/raw/`에 넣는다.
2. 미 국채 3년·5년 월별 금리는 `data/external/GS3.csv`, `GS5.csv`에 포함되어 있습니다(출처: FRED).
3. `python scripts/prepare_data.py`를 실행하면 `data/processed/lc_train.parquet`가 만들어집니다.

환경: Python 3.11, `pip install -r requirements.txt`
</details>

<details>
<summary>실행 순서</summary>

```
python scripts/prepare_data.py
python -m pytest tests
python scripts/02_check_data.py
python scripts/03_returns.py
python scripts/04_baselines.py
python scripts/05_inspect_test.py <test 파일>
python scripts/06_asof_demo.py
python scripts/46_sharpe_v2_4.py              # 28개 후보 건별 Sharpe(train)
python scripts/47_test_evaluate_v2_4.py <test 파일>   # 공식 test 판정(이미 1회 실행함)
```
</details>

<details>
<summary>폴더</summary>

| 위치 | 내용 |
|---|---|
| `src/lc/` | 공통 코드(데이터 정리, 수익률, 기준선, 시점 학습) |
| `scripts/` | 단계별 실행 스크립트 |
| `tests/` | 손계산 예시로 확인하는 테스트 (`pytest`) |
| `results/` | 공통 파이프라인 결과 |
| `notebooks/` | 탐색 노트북과 초기 실험 |
| `notebooks/evidence/` | 방향을 정하기 위한 증거 실험. 요약은 `RESULTS.md` |
| `docs/notes/` | 최종 보고서(`final_report/`), 팀 보고서·강의노트·치트시트 PDF |
| `docs/test_protocol_*.md` | 버전별 test 평가 규칙(최종 v2.4.1) |
</details>

<details>
<summary>진행 단계 (55단계 기록)</summary>

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 저장소 구조, 초기 실험 보관 | 완료 |
| 2 | 데이터 정리: 누수 제거, 표본 정의 | 완료 |
| 3 | 수익률 함수, 국채 연결 | 완료 |
| 4 | 기준선 전략 표 | 완료 |
| 5 | test 점검 코드 | 완료 |
| 6 | 그 시점 정보만 쓰는 학습 틀 | 완료 |
| 7 | 기본 모델 비교 | 완료 (baseline-models 브랜치) |
| 8 | 비교 기준 바꾸기 | 완료 (rf-alternatives 브랜치) |
| 9 | 부도확률 보정 | 완료 (calibration 브랜치) |
| 10 | 은행 관점 RAROC 시험 | 완료 (raroc 브랜치) |
| 11 | 새 비교 방법 검증 | 완료 (novel-metrics 브랜치) |
| 12~13 | EDA와 피처 엔지니어링 | 완료 (feature-engineering 브랜치) |
| 14 | 비교 방법 재검증 | 완료 (validate-methods 브랜치) |
| 15 | test 평가 규칙 고정 | 완료 (test-protocol 브랜치, 태그 test-protocol-v1) |
| 16~17 | 결측 검증 시트, 피처 중요도·정리 문서 | 완료 |
| 18~19 | 후보 A 심화 검증(탐색) | 완료 (within-grade 브랜치) |
| 20~22 | EDA, 결측 처리 방침 확정 | 완료 (eda-fe-models 브랜치) |
| 23~24 | 모델 비교(선형·트리·부스팅 3종, 탐색) | 완료 (eda-fe-models 브랜치) |
| 25~26 | 짝 부트스트랩, 종결 편향 시뮬레이션(검증) | 완료 (eda-fe-models 브랜치) |
| 27~29 | 컬럼 사전 최신화, funded_amnt_inv 민감도, 같은 금액 투자 민감도 | 완료 (eda-fe-models 브랜치) |
| 30 | 발행월별 포트폴리오 Sharpe 검증(팀원 제안서) | 완료 (eda-fe-models 브랜치) |
| 31 | 절충 규칙 3종(탐색) | 완료 (eda-fe-models 브랜치) |
| 32 | Sharpe 정의 세 가지의 크기, Sharpe로 고른 승인비율 | 완료 (eda-fe-models 브랜치) |
| 33 | Sortino, NPV, 등급 중립 롱숏, 등급별 Sharpe | 완료 (eda-fe-models 브랜치) |
| 34 | 근본 가정 재점검 6가지, 단순 규칙 동점 진단 | 완료 (eda-fe-models 브랜치) |
| 35 | test 프로토콜 v2 고정과 예행연습 | 완료 (eda-fe-models 브랜치, 태그 test-protocol-v2) |
| 36~39 | 팀 보고서, 외부 검증 대응, 발행월 컷 재검증, test 프로토콜 v2.1 | 완료 (태그 test-protocol-v2.1) |
| 40~45 | test 프로토콜 v2.2–v2.3.1, 파레토·모형 없는 기준선 점검 | 완료 (태그 test-protocol-v2.2–v2.3.1) |
| 46~49 | 건별 Sharpe 채택(v2.4), 금리 낮은 순 2차 판정 추가(v2.4.1), 모형 점검 | 완료 (태그 test-protocol-v2.4.1) |
| 50~52 | 생존 모형, 승인비율 규칙 안정성, 연도별 점검(채택 안 함) | 완료 |
| 공식 test | v2.4.1 그대로 1회 실행, 두 판정 통과 | 완료 (`results/test_v2_4/`) |
| 53~55 | 최종 보고서 그림(등급 안 정보, SHAP, Sharpe 곡선) | 완료 |
</details>
