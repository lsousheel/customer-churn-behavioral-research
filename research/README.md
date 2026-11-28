# Behavioral churn research extension

## Research question

How are complaints, service failures and usage associated with churn, and which behavioral explanations remain plausible after checking exposure, repeated profiles and activity status?

Open `reports/behavioral_research/research_report.html` for the self-contained report, figures, tables, literature links, limitations and follow-up study design. The source is UCI Iranian Churn, DOI 10.24432/C5JW3Z (CC BY 4.0). Provenance is recorded with the raw data and generated outputs.

The final narrative is available in `reports/final_submission/churn_research_paper.pdf` and `.html`. It corrects the original project's metric claims, evaluates dataset suitability, and includes AI reliability and hallucination controls without asserting a Claude comparison. `explanation_notes.html` provides a short explanation and responses to likely questions. `claims_audit.json` records key verified values and unsupported claims excluded from the narrative.

To rebuild the paper after regenerating the analysis, run `python research/build_submission.py` in an authoring environment with pandas and reportlab. The tested authoring environment was the Codex bundled runtime; ReportLab is an authoring dependency, not part of the model-training lock. The builder embeds Windows Times fonts when available and uses standard PDF fonts otherwise. Inspect PDF pagination after any content or environment change.

## Reproduce on Windows

From the actual repository root (the inner `customer-churn-project-main` directory):

```powershell
uv venv --python 3.12 .venv-research
uv pip sync --python .venv-research\Scripts\python.exe requirements-research.lock.txt
.venv-research\Scripts\python.exe -m src.behavioral_research
.venv-research\Scripts\python.exe -m unittest discover -s tests -v
```

The existing `.venv` used for the completed run also supports the same commands. The research lock captures the tested environment, including packages used by the original project. It is separate from the original unpinned requirements.

## Analysis design

- This is exploratory research. Basic complaint, plan and status outcome summaries were inspected before implementation. The failure/usage aggregation reversal was noticed in the first full analysis and subsequently investigated. There was no preregistration or external confirmation sample.
- Group identical operational predictor profiles without using churn labels. The first of five shuffled stratified group folds (seed 42) is the holdout. Run five-fold stratified group CV (seed 7) inside development data. Keep every profile together in each split; conflicting outcomes stay in one group.
- Compare fixed logistic regression and XGBoost settings, plus XGBoost without complaints and with activity status. No holdout-based tuning. The main model excludes activity status, derived customer value and redundant age group. Source documentation does not establish that status is leakage; its exclusion is an interpretability choice tested by sensitivity.
- Define lower usage by development median call seconds; define high failures by development 75th percentile. No outcome-optimized cutoffs. Examine full, development, holdout and deduplicated segment rates.
- Fit an adjusted binomial GLM and a separate interaction GLM. Cluster-robust standard errors use operational profiles. Benjamini-Hochberg adjustment treats nine main coefficients and two interaction terms as separate exploratory test families. These corrections do not account for every exploratory modeling decision.
- Bootstrap whole profiles 1,000 times for AUC, paired AUC difference, complaint risk difference and failure-stratum differences. The fitted models are fixed during bootstrap. Segment Wilson intervals are descriptive and assume independent rows; cluster intervals and deduplication checks accompany key conclusions.
- Sensitivity checks include exact-row deduplication, adding activity status and excluding the seven charge-band records above the documented range. Repeated profiles may be distinct customers; deduplication is a sensitivity analysis, not an assertion about identity.

## Outputs

- `research_report.html`: shareable report with embedded figures, no server required.
- `segment_rates.csv`: subgroup counts, churn rates and descriptive intervals.
- `adjusted_odds_ratios.csv`, `interaction_tests.csv`, `association_sensitivity.csv`: adjusted associations, multiple-testing corrections and sensitivity checks.
- `failure_exposure_contrasts.csv`: aggregate and usage-stratified risk differences, including holdout and duplicate-removal checks.
- `model_metrics.csv`, `development_cv.csv`, `contrasts.json`: model evaluation and cluster-bootstrap comparisons.
- `reduced_profile_sensitivity.json`: after removing complaints, eight reduced predictor profiles overlap across the original split. Excluding 15 affected holdout records leaves 622 records; the paired AUC difference remains positive. The main ten-feature profiles have no overlap. This audit was added during final narrative review and is now reproduced by the analysis entry point.
- `permutation_importance.csv`: held-out model diagnostic; shuffle SD is not a confidence interval.
- `holdout_predictions.csv`, `split_iranian_grouped.npz`: row-level traceability and reusable splits. Source-row indices are zero-based pandas row positions, not physical line numbers in the raw CSV.
- `provenance_and_audit.json`: source, checksum, feature list, cutoffs, audit and software versions.
- `iranian_operational_xgb.joblib`: fitted operational model. It accepts a numeric DataFrame with the ten listed operational columns after header whitespace normalization. It does not accept arbitrary raw customer records.

Existing Telco, SaaS and BankChurners scripts, models and figures are preserved. This module is a separate research entry point rather than a fourth option in the original training CLI.

## Interpretation boundary

Complaint records, usage and churn are observed. Trust, frustration, habit, perceived value and switching effort are unobserved hypotheses. Associations and feature-removal experiments cannot establish intervention effects. The report proposes a prospective survey and randomized support follow-up to distinguish rival explanations. Findings are specific to this sample and do not establish previously unknown psychological laws.
