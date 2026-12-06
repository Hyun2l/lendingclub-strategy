# LendingClub Loan Approval Strategy: finding the risk the rate table misses

[English](README.md) · [한국어](README.ko.md)

**If two loans carry the same interest rate, do they carry the same risk?**
Splitting loans from the same year and the same sub-grade by borrower income, the average rate is about 12% on both sides — yet 16.4% of the bottom income quintile failed to repay against 12.9% of the top. There is risk the rate table does not capture.

So, for a P2P investor receiving a month of applications, this project builds a rule that estimates the probability of default from information available at application time and approves only the safest 40%.

Team final report (Korean): [LC_final_report.pdf](docs/notes/final_report/LC_final_report.pdf)

![Same 40% approved, three times the risk-adjusted return depending on how you choose](docs/notes/final_report/fig/fig_hero_en.png)

Approving the same 40%, risk-adjusted return was 0.039 for random selection, 0.101 for lowest interest rate, and 0.126 for the proposed rule, while the share of money not repaid fell from 14.8% to 7.6%.

> Risk-adjusted return (Sharpe): the return from one loan divided by how much that return fluctuates. Higher means more earned at the same risk.

![Per-loan Sharpe by approval share](docs/notes/final_report/fig/fig_curve_en.png)

Changing the approval share anywhere between 30% and 60% gives almost the same result, and so does the held-out data (dashed) that was checked once, after the rule had been fixed in advance.

**Role:** I built the shared pipeline (data cleaning and leakage removal, returns from actual cash flows (IRR), training restricted to information available at approval) and the pre-registration process, and ran the final test. The per-loan Sharpe selection rule (stages 46–48) was adopted from a teammate's version. The final report was written by three of us. Six-person team project, Seoul National University ABS FinTech programme.

**Limitations:** no recession occurred in the period analysed (loans issued 2013–16), and the final held-out data is other loans from the same period. The ordering of default probabilities was reliable, but the probability values themselves were not accurate. An investor who cares about return per dollar is better served by ordering on expected return.

---

## Details

<details>
<summary>Why random selection was used as the benchmark</summary>

Following the return calculation used in prior work, "approving everything does worse than treasuries" reproduced. But switching the return measure to actual cash flows (IRR) made all 48 issue months beat treasuries, reversing the conclusion. The benchmark was therefore changed from treasuries to selecting the same share at random.
</details>

<details>
<summary>Final result</summary>

- Final report: [`docs/notes/final_report/LC_final_report.pdf`](docs/notes/final_report/LC_final_report.pdf) (editable Word version `docs/notes/LC_final_report-3.docx`)
- Proposal: each month, approve 30–60% (40% as the representative choice) of applications ordered by the default probability estimated by a point-in-time LightGBM, and hold the remaining capital in 3-year treasuries.
- Official test (2026-11-26, run once, protocol v2.4.1): per-loan Sharpe 0.126 (train 0.124). Against random selection at the same share +0.087, and against lowest interest rate +0.025, so both verdicts passed. Results are in `results/test_v2_4/`.
- Decisions by stage are in `docs/decisions.md`; claims, failures and corrections per experiment are in `docs/research_log.md`.
</details>

<details>
<summary>Preparing the data</summary>

The data is not included in the repository because of its size.
1. Put the distributed `lending_club_2020_train.csv` in `data/raw/`.
2. Monthly US treasury rates for 3 and 5 years are included in `data/external/GS3.csv` and `GS5.csv` (source: FRED).
3. Running `python scripts/prepare_data.py` produces `data/processed/lc_train.parquet`.

Environment: Python 3.11, `pip install -r requirements.txt`
</details>

<details>
<summary>Run order</summary>

```
python scripts/prepare_data.py
python -m pytest tests
python scripts/02_check_data.py
python scripts/03_returns.py
python scripts/04_baselines.py
python scripts/05_inspect_test.py <test file>
python scripts/06_asof_demo.py
python scripts/46_sharpe_v2_4.py                     # per-loan Sharpe for 28 candidates (train)
python scripts/47_test_evaluate_v2_4.py <test file>  # official test verdict (already run once)
```
</details>

<details>
<summary>Folders</summary>

| Location | Contents |
|---|---|
| `src/lc/` | shared code (data cleaning, returns, baselines, point-in-time training) |
| `scripts/` | stage-by-stage run scripts |
| `tests/` | tests checked against hand-computed examples (`pytest`) |
| `results/` | results of the shared pipeline |
| `notebooks/` | exploratory notebooks and early experiments |
| `notebooks/evidence/` | evidence experiments used to choose a direction; summary in `RESULTS.md` |
| `docs/notes/` | final report (`final_report/`), team report, lecture notes and cheat sheets |
| `docs/test_protocol_*.md` | test evaluation rules by version (final v2.4.1) |
</details>

<details>
<summary>Progress (55 stages)</summary>

| Stage | Contents | Status |
|---|---|---|
| 1 | Repository structure, early experiments archived | done |
| 2 | Data cleaning: leakage removal, sample definition | done |
| 3 | Return functions, treasury linkage | done |
| 4 | Baseline strategy table | done |
| 5 | Test inspection code | done |
| 6 | Point-in-time training framework | done |
| 7 | Basic model comparison | done (baseline-models branch) |
| 8 | Changing the benchmark | done (rf-alternatives branch) |
| 9 | Default probability calibration | done (calibration branch) |
| 10 | RAROC from a bank's perspective | done (raroc branch) |
| 11 | Validating the new comparison method | done (novel-metrics branch) |
| 12–13 | EDA and feature engineering | done (feature-engineering branch) |
| 14 | Re-validating the comparison method | done (validate-methods branch) |
| 15 | Fixing the test evaluation rules | done (test-protocol branch, tag test-protocol-v1) |
| 16–17 | Missingness verification sheet, feature importance and cleanup | done |
| 18–19 | Deeper validation of candidate A (exploratory) | done (within-grade branch) |
| 20–22 | EDA, missingness policy fixed | done (eda-fe-models branch) |
| 23–24 | Model comparison (linear, tree, 3 boosting; exploratory) | done (eda-fe-models branch) |
| 25–26 | Paired bootstrap, resolution-bias simulation (validation) | done (eda-fe-models branch) |
| 27–29 | Column dictionary refresh, funded_amnt_inv and equal-amount sensitivity | done (eda-fe-models branch) |
| 30 | Portfolio Sharpe by issue month (teammate's proposal) | done (eda-fe-models branch) |
| 31 | Three compromise rules (exploratory) | done (eda-fe-models branch) |
| 32 | Magnitude of three Sharpe definitions, approval share chosen by Sharpe | done (eda-fe-models branch) |
| 33 | Sortino, NPV, grade-neutral long-short, Sharpe by grade | done (eda-fe-models branch) |
| 34 | Six re-checks of fundamental assumptions, simple-rule tie diagnosis | done (eda-fe-models branch) |
| 35 | Test protocol v2 fixed, dry run | done (eda-fe-models branch, tag test-protocol-v2) |
| 36–39 | Team report, response to external review, issue-month cut re-check, protocol v2.1 | done (tag test-protocol-v2.1) |
| 40–45 | Protocols v2.2–v2.3.1, Pareto and model-free baseline checks | done (tags test-protocol-v2.2–v2.3.1) |
| 46–49 | Per-loan Sharpe adopted (v2.4), rate-ordering second verdict added (v2.4.1), model checks | done (tag test-protocol-v2.4.1) |
| 50–52 | Survival model, approval-share rule stability, year-by-year checks (not adopted) | done |
| Official test | v2.4.1 as fixed, run once, both verdicts passed | done (`results/test_v2_4/`) |
| 53–55 | Final report figures (within-grade information, SHAP, Sharpe curve) | done |
</details>

## Development

Implemented with assistance from Claude Code.
