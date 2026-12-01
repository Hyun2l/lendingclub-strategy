# LendingClub Loan Approval: Beyond the Interest-Rate Table

LendingClub 대출 데이터로 매달 어떤 대출을 승인할지 정하는 규칙을 만들었습니다. 이 저장소의 코드는 모두 제가 작성했습니다.

Report: [LC_final_report.pdf](docs/notes/final_report/LC_final_report.pdf)

![Same 40% approved, different selection rule](docs/notes/final_report/fig/fig_hero.png)

같은 40%를 승인해도 승인 시점 정보만으로 학습한 LightGBM의 부도확률이 낮은 순으로 고르면, 건별 Sharpe가 무작위의 약 3배(0.126 vs 0.039)였고 승인 대출 부도율은 14.8%에서 7.6%로 내려갔습니다.

![Per-loan Sharpe by approval rate](docs/notes/final_report/fig/fig_curve.png)

승인 비율 30–60%에서 성능이 평평하고, 기준을 미리 고정한 뒤 한 번만 연 test(점선)가 train과 거의 겹칩니다.

**Role:** 파이프라인 구조 설계와 검증, 데이터 정리와 누수 제거, IRR 수익률, 시점 학습, test 평가까지 이 저장소의 코드를 모두 작성했습니다. 최종 보고서는 4명이 함께 썼습니다. 서울대 ABS 핀테크 과정 6인 팀 과제입니다.

**Limitations:** 분석 기간(2013–16년 발행)에 경기침체가 없었고, test도 같은 발행월의 다른 대출입니다. 부도확률의 순서는 믿을 만했지만 크기(calibration)는 불안정했습니다. 1달러당 수익을 중시하는 투자자에게는 기대수익이 높은 순으로 고르는 규칙이 낫습니다.

---

## Details

<details>
<summary>Why a random benchmark</summary>

"전부 승인하면 국채보다 못하다"는 선행 연구의 계산 방식을 따르면 같은 결론이 나왔습니다. 하지만 수익률을 실제 현금흐름(IRR)으로 바꾸자 48개 발행월 모두 국채보다 높아져 결론이 뒤집혔습니다. 그래서 비교 기준을 국채가 아니라 같은 비율을 무작위로 고른 경우로 바꿨습니다.
</details>

<details>
<summary>Final result</summary>

- 최종 보고서: [`docs/notes/final_report/LC_final_report.pdf`](docs/notes/final_report/LC_final_report.pdf) (워드 편집본 `docs/notes/LC_final_report-3.docx`)
- 제안: 매달 시점 학습 LightGBM으로 추정한 부도확률이 낮은 대출부터 30–60%(대표 40%)를 승인하고, 나머지 자금은 3년 국채에 둡니다.
- 공식 test(2026-11-26, 1회 실행, 프로토콜 v2.4.1): 건별 Sharpe 0.126(train 0.124). 같은 비율 무작위 대비 +0.087, 금리 낮은 순 대비 +0.025로 두 판정 모두 통과했습니다. 결과는 `results/test_v2_4/`에 있습니다.
</details>

<details>
<summary>How it was built</summary>

파이프라인 구조를 설계하고, 각 단계의 데이터 누수 점검과 모든 수치 검증을 직접 했습니다. 구현은 Claude의 도움을 받았습니다. 단계별 결정은 `docs/decisions.md`, 실험별 주장·실패·정정은 `docs/research_log.md`에 있습니다.
</details>

<details>
<summary>Data and setup</summary>

데이터는 용량 때문에 저장소에 포함X.
1. 배포받은 `lending_club_2020_train.csv`를 `data/raw/`에 넣는다.
2. 미 국채 3년·5년 월별 금리는 `data/external/GS3.csv`, `GS5.csv`에 포함되어 있습니다(출처: FRED).
3. `python scripts/prepare_data.py`를 실행하면 `data/processed/lc_train.parquet`가 만들어집니다.

환경: Python 3.11, `pip install -r requirements.txt`
</details>

<details>
<summary>How to run</summary>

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
<summary>Repository layout</summary>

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
<summary>Progress log (55 steps)</summary>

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
