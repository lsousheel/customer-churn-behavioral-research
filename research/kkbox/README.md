# KKBox longitudinal churn study

Status: analysis completed on 60,000 sampled users. The new final paper is `reports/final_submission/kkbox_final_paper.pdf` (with an HTML version and explanation notes). The earlier `churn_research_paper.pdf` remains the Iranian Churn companion study.

## Protocol fixed before inspecting KKBox associations

- Use the official refreshed `train_v2.csv` labels (March 2017 expiry cohort). Draw 60,000 users without stratification, using seed 42 after sorting identifiers. Preserve natural churn prevalence; never balance the evaluation set.
- Build features only from records dated on or before February 28, 2017. Compare January 4–31 with February 1–28: two equal 28-day windows. Future expiry dates recorded in historical transactions are permissible contract information; future transaction events and future listening are not.
- Preserve all sampled users. Distinguish no recorded transactions from zero activity. No log means no recorded listening, not proof of dissatisfaction or tracking completeness. Report coverage and anomalous values.
- Hold out 20% of users, use 20% for validation, and train on 60%, stratified by outcome with fixed seeds. No user may cross partitions. This is a retrospective user holdout within one cohort, NOT out-of-time validation. February labels cannot all have matured before March prediction starts, so treating adjacent cohorts as a deployment simulation without a maturity gap would be misleading.
- Compare a prevalence-only predictor, transaction-only XGBoost, transaction plus recent activity XGBoost, and transaction plus levels and changes XGBoost. Fixed settings; choose a classification threshold using validation F1 only. Report test log loss, Brier score, ROC-AUC, average precision, precision, recall and F1. Use paired user bootstrap intervals for incremental effects. Keep unfavorable or null results.
- Investigate: (1) recorded listening decline versus stable/growing activity among previously active users, (2) renewal setting alongside activity, (3) cancellation events alongside renewal outcomes. Use denominators and uncertainty, and examine exceptions such as high-activity churners and inactive renewers. Feature importance describes prediction, not causal effect.
- Threshold for decline: at least 50% reduction in active days, among users with at least 4 active days in the earlier window. This fixed rule is descriptive; it is not a clinically or psychologically validated cutoff.
- Psychological explanations (habit disruption, perceived value, switching, inertia) remain competing hypotheses. No mental-state columns, interviews, randomized intervention or causal identification are available. A follow-up survey and randomized retention experiment are needed.
- Before model fitting, add a duration-free model as a sensitivity to the fixed 0–86,400 second daily plausibility bound. This bound is a cleaning assumption; multi-device use or logging conventions could also produce large values. Investigate a robust-SE logistic association of decline with churn among previously active users, adjusted for prior active days, renewal setting, latest-day cancellation, plan duration and relative expiry/transaction dates. This is an exploratory conditional association, not causal adjustment sufficient for identification.
- AI reliability: every numerical claim must trace to generated output. No invented results, citations, survey evidence, or Claude/Anthropic comparison. AI assistance is disclosed.

## Sources

- [Official competition data](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)
- [Official organizer task definition](https://www.wsdm-conference.org/2018/call-for-participants.html)
- `WSDMChurnLabeller.scala`, downloaded from the authenticated competition API: the code uses renewal gap <30 days for renewal and >=30 for churn, including cancellation-dependent expiry adjustments. It is more precise about the boundary than the organizer's phrase “within 30 days.” The supplied labels are used rather than reimplementing this logic.
- [Gregory (2018), Predicting Customer Churn: Extreme Gradient Boosting with Temporal Data](https://arxiv.org/abs/1802.03396).

## Access and reproduction

Accept the competition rules using the Kaggle account configured in `~/.kaggle/kaggle.json`. Do not commit credentials, raw data, row-level derivatives or trained KKBox models. The downloader strips authorization when redirected to a different host and stores archive SHA-256 hashes. Do not redistribute competition data.

Run `python -m src.kkbox_download train_v2.csv.7z transactions.csv.7z user_logs.csv.7z`. Archives remain compressed; extraction streams through the official 7-Zip console into bounded pandas chunks. The implementation expects `.tools/7zr.exe` downloaded from the official 7-Zip distribution, or an equivalent executable set with `SEVENZIP`.

Then run:

```powershell
.venv\Scripts\python.exe -m src.kkbox_prepare
.venv\Scripts\python.exe -m src.kkbox_research
.venv\Scripts\python.exe -m unittest discover -s tests -v
# An authoring environment with pandas and ReportLab:
python research/build_kkbox_submission.py
```

The modeling runtime uses the existing research lock; duckdb and py7zr were installed while evaluating extraction options but are not used by the final implementation. The native 7-Zip console is the additional extraction dependency. Cached filtered extracts assume the fixed 60,000-user sampling protocol; use a new output directory if changing the cohort or date windows.

## Executed results and exploratory follow-up

Scanned 392,106,543 listening records and 21,547,746 transactions, retaining 1,458,737 listening records in the two windows and 932,586 transactions for sampled users. The sample contains 5,442 churners. There are 147 users without recorded transactions and 11,724 without logs in either window. Original source archives are retained compressed; no full listening CSV was written.

The full model's test AUC is 0.9130 and log loss 0.1684. The recent-activity variant has slightly lower observed log loss, 0.1677. The full-versus-recent log-loss difference has a paired 95% interval spanning zero, so the added change-feature bundle does not establish incremental predictive benefit. The recent variant includes 56-day listening recency as well as recent-window levels.

The first subgroup results prompted an explicitly exploratory follow-up: held-out user-bootstrap risk differences within renewal settings (1,000 draws, seed 2027), renewal-setting composition, and a joint activity/renewal table. The aggregate decline risk-difference interval crosses zero, while within-setting differences are positive. The crude inactivity/frequent-activity comparison reverses within renewal settings; the inactive auto-renew-off subgroup has only 31 users. These follow-up findings are not independent confirmation or causal effects. The builder traces these claims to CSV outputs.

`method.json`, `data_audit.json`, `metrics.csv`, `bootstrap_intervals.json`, `segments.csv`, `adjusted_associations.csv`, and the follow-up tables document the analysis. `claims_audit.json` and `source_manifest.json` support the paper. Raw identifiers, individual predictions and models remain local and ignored by version control if a repository is initialized.
