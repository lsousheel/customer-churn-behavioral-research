"""Build the final KKBox narrative strictly from computed analysis artifacts."""
import base64
import html
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'reports/kkbox_research'
OUT = ROOT / 'reports/final_submission'


def main():
    audit = json.loads((RESULT / 'data_audit.json').read_text())
    method = json.loads((RESULT / 'method.json').read_text())
    ci = json.loads((RESULT / 'bootstrap_intervals.json').read_text())
    metrics = pd.read_csv(RESULT / 'metrics.csv').set_index('model')
    segments = pd.read_csv(RESULT / 'segments.csv')
    adjusted = pd.read_csv(RESULT / 'adjusted_associations.csv').set_index('term')
    importance = pd.read_csv(RESULT / 'permutation_importance.csv')
    risk_differences = pd.read_csv(RESULT / 'decline_risk_differences.csv')
    composition = pd.read_csv(RESULT / 'renewal_composition.csv').set_index('segment')
    joint = pd.read_csv(RESULT / 'activity_renewal_joint.csv')
    manifest = json.loads((ROOT / 'data/raw/kkbox/manifest.json').read_text())
    test = segments[segments.partition.eq('holdout')]
    def segment(group, label):
        return test[(test.group == group) & (test.segment == label)].iloc[0]
    decline = segment('All renewal settings', 'Decline >=50%')
    stable = segment('All renewal settings', 'No >=50% decline')
    inactive = segment('Exceptions and contract events', 'No recent listening')
    frequent = segment('Exceptions and contract events', 'Frequent recent listening (>=20 days)')
    effect = adjusted.loc['decline']
    full = metrics.loc['changes']
    delta = full.log_loss - metrics.loc['recent', 'log_loss']
    for name, filename in [('Study', 'times.ttf'), ('Study-Bold', 'timesbd.ttf'), ('Study-Italic', 'timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(Path('C:/Windows/Fonts') / filename)))
    pdfmetrics.registerFontFamily('Study', normal='Study', bold='Study-Bold', italic='Study-Italic', boldItalic='Study-Bold')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Text', fontName='Study', fontSize=11, leading=14, spaceAfter=8))
    styles.add(ParagraphStyle(name='Head', fontName='Study-Bold', fontSize=17, leading=20, spaceAfter=12))
    styles.add(ParagraphStyle(name='Sub', fontName='Study-Bold', fontSize=12, leading=15, spaceBefore=7, spaceAfter=7))
    styles.add(ParagraphStyle(name='TitleStudy', fontName='Study-Bold', fontSize=25, leading=29, spaceAfter=15))
    styles.add(ParagraphStyle(name='CellStudy', fontName='Study', fontSize=9, leading=11))
    story, browser = [], []
    def p(text):
        story.append(Paragraph(text, styles['Text']))
        browser.append('<p>' + text + '</p>')
    def heading(text, title=False):
        story.append(Paragraph(text, styles['TitleStudy' if title else 'Head']))
        browser.append(('<h1>' if title else '<h2>') + text + ('</h1>' if title else '</h2>'))
    def sub(text):
        story.append(Paragraph(text, styles['Sub']))
        browser.append('<h3>' + text + '</h3>')
    def page():
        story.append(PageBreak()); browser.append('<hr>')
    def table(headers, rows, widths):
        cells = [[Paragraph(html.escape(str(cell)), styles['CellStudy']) for cell in row] for row in [headers] + rows]
        t = Table(cells, colWidths=[w * inch for w in widths], repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eff2')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                              ('TOPPADDING', (0, 0), (-1, -1), 6),
                              ('LINEBELOW', (0, 0), (-1, 0), .6, colors.HexColor('#365866')),
                              ('LINEBELOW', (0, 1), (-1, -1), .25, colors.HexColor('#d4dce0'))]))
        story.extend([t, Spacer(1, 10)])
        browser.append('<table><thead><tr>' + ''.join('<th>' + html.escape(str(c)) + '</th>' for c in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + html.escape(str(c)) + '</td>' for c in row) + '</tr>' for row in rows) + '</tbody></table>')
    def figure(name, caption):
        path = RESULT / name
        story.append(Image(str(path), width=6.7 * inch, height=3.77 * inch))
        browser.append('<img alt="' + html.escape(caption) + '" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '">')
        p('<i>' + caption + '</i>')
    def pct(x): return f'{100*x:.1f}%'
    def interval(bounds): return f'[{bounds[0]:.6f}, {bounds[1]:.6f}]'
    def joint_row(activity, setting):
        return joint[(joint.activity == activity) & (joint.auto_renew == setting)].iloc[0]

    heading('Beyond churn scores: behavioral change, subscription mechanics and the limits of explanation', True)
    p('<b>Final research extension | KKBox music subscriptions</b><br/>Customer Churn Research Project | 28 November 2026')
    sub('Abstract')
    p(f'This study extends an existing multi-dataset churn project by asking whether changes in listening behavior add information beyond payment and subscription history. A reproducible random sample of 60,000 users was drawn from {audit["label_rows"]:,} labeled KKBox accounts. Listening in January 4-31 and February 1-28, 2017 was linked to the supplied March expiry-cohort churn labels. Every feature event was restricted to February 28 or earlier. Fixed XGBoost models were trained on 36,000 users, classification thresholds selected on 12,000 validation users, and evaluated on 12,000 distinct held-out users.')
    p(f'The full model achieved ROC-AUC {full.roc_auc:.4f}, average precision {full.average_precision:.4f} and log loss {full.log_loss:.4f}. Adding prior-window levels and changes to the recent-activity model changed log loss by {delta:+.4f}, with paired bootstrap 95% interval {interval(ci["changes_minus_recent_log_loss"])}. Negative differences favor the full model. This comparison tests the incremental feature bundle; it does not isolate a causal effect of reduced listening.')
    p(f'Among held-out users with at least four prior active days, churn occurred in {int(decline.churners):,}/{int(decline.n):,} users with at least a 50% decline in active days ({pct(decline.rate)}), compared with {int(stable.churners):,}/{int(stable.n):,} other eligible users ({pct(stable.rate)}). Subscription settings and cancellation records provide competing explanations. The study measures behavioral precursors and associations, not frustration, trust or motivation.')
    sub('Contribution')
    p('The contribution is a reproducible, cutoff-safe comparison of contract information, engagement levels and engagement change, accompanied by exception analysis and explicit limits on psychological interpretation. The additional change-feature bundle does not establish an improvement over recent activity: its log-loss interval crosses zero. The evaluation is retrospective within a single cohort. No future-month deployment performance, intervention benefit or novel causal discovery is claimed.')

    page(); heading('1. Project evolution and dataset suitability')
    p('The original project compared Telco, SaaS and BankChurners with predictive models and feature explanations. Its saved XGBoost results are retained: Telco ROC-AUC 0.8241 and F1 0.6097; SaaS ROC-AUC 0.7691 and F1 0.4286; BankChurners ROC-AUC 0.9934 and F1 0.9085. These are existing project evaluations with different data and validation designs. They are not directly comparable evidence that one domain is easier or one model is universally better.')
    p('An intermediate UCI Iranian Churn analysis examined complaints, usage and service failures in 3,150 records. It found 300 exact duplicate rows and used grouped validation to keep repeated operational profiles together. Its operational model ROC-AUC was 0.9680. Complaints were strongly associated with churn, but 59.6% of churners had no recorded complaint. Those findings motivated an explicit focus on behavioral change and exceptions. The earlier paper and detailed sensitivity checks remain available as a companion study; the datasets are not pooled.')
    table(['Dataset', 'Value for this question', 'Main limitation'], [
        ['Original snapshots / Iranian Churn', 'Compare risk indicators; examine complaint and usage associations.', 'Limited individual event chronology; psychological constructs unmeasured.'],
        ['KKBox (selected)', 'Link dated listening with transactions and renewal outcomes in a customer subscription setting.', 'Historical, one service, one evaluation cohort; no reasons for leaving or direct mental-state measures.'],
        ['OULAD (alternative)', 'Dated learning activity and educational disengagement outcomes.', 'Useful longitudinal data, but changes the domain from customer subscriptions to education.']
    ], [1.45, 2.65, 2.6])
    sub('How good is KKBox for this project?')
    p('It is a strong fit for studying recorded behavior before subscription non-renewal: timestamps permit explicit observation windows and transaction fields expose contract mechanics. Its scale supports meaningful subgroup denominators. Authentic operational data, however, is not the same as a representative or unbiased dataset. Cohort selection, logging quality, unmeasured competing services, historical market conditions and unknown ingestion delays limit inference. It is suitable for a careful academic behavioral study, insufficient by itself for psychological diagnosis or production deployment.')
    p('A web application is not necessary to substantiate the research. The accompanying self-contained HTML report makes the evidence easy to inspect; the PDF, executable analysis and audit files provide the submission record.')

    page(); heading('2. Data provenance, coverage and cleaning')
    table(['Audit item', 'Observed value'], [
        ['Official label users / churners', f'{audit["label_rows"]:,} / {audit["label_churn_count"]:,} ({pct(audit["label_churn_count"]/audit["label_rows"])})'],
        ['Random sample / churners', f'{audit["sample_rows"]:,} / {audit["sample_churn_count"]:,} ({pct(audit["sample_churn_count"]/audit["sample_rows"])})'],
        ['Transaction rows scanned / retained', f'{audit["transactions"]["source_rows"]:,} / {audit["transactions"]["retained_rows"]:,}'],
        ['Listening rows scanned / retained', f'{audit["listening"]["source_rows"]:,} / {audit["listening"]["retained_rows"]:,}'],
        ['Users without recorded transactions', f'{audit["users_without_transactions"]:,}'],
        ['Users without logs in either 28-day window', f'{audit["users_without_window_logs"]:,}'],
        ['Exact duplicate transactions / listening rows', f'{audit["transaction_exact_duplicates"]:,} / {audit["log_exact_duplicates"]:,}'],
        ['Repeated user-date listening rows before deduplication', f'{audit["log_duplicate_user_dates"]:,}'],
        ['Retained daily duration rows outside 0-86,400 seconds', f'{audit["invalid_daily_seconds_rows"]:,}']
    ], [4.5, 2.2])
    p('Files came from the authenticated official Kaggle competition API after rules acceptance. Archive byte counts and SHA-256 checksums are recorded in the provenance manifest. Sampling sorts user identifiers and draws 60,000 rows with seed 42 without balancing labels. All sampled users remain in the analysis; missing history is not a silent exclusion. The label file contains unique identifiers, and identifiers are excluded from predictors.')
    p('Exact duplicate rows are removed before feature aggregation. Distinct records on the same user/date are consolidated before counting recorded active days. Duration outside the stated plausibility bound becomes missing; valid recorded durations are summed. An account using several devices or unusual logging conventions could violate that bound, so a duration-free model checks dependence on this choice. The sum of daily unique-song counts is not the number of distinct songs across a month.')
    p('No observed listening is encoded as zero recorded activity, not a verified psychological absence of engagement. If rows exist but all durations are invalid, duration stays missing. No transactions has an explicit flag and missing contract values. For multiple transactions on the latest date, means of price, plan and renewal status, any cancellation, and both expiry extremes are retained; the analysis does not invent a within-day order. The original transaction archive is used; refreshed transaction corrections are not incorporated. Event dates do not prove real-time record availability.')

    page(); heading('3. Research design and leakage controls')
    sub('Outcome and observation windows')
    p('The supplied train_v2 labels refer to the March 2017 expiry cohort. The organizers describe churn in terms of renewal after subscription expiration [1, 2]. The downloaded Scala reference code is more precise at the boundary: a renewal gap below 30 days is non-churn and a gap of 30 days or more is churn, with cancellation-dependent expiry adjustment [3]. Supplied labels are used directly, rather than a new simplified rule. Cancellation is therefore not interchangeable with the churn outcome.')
    p('The cutoff is February 28, 2017. Earlier listening covers January 4-31; recent listening covers February 1-28. Equal 28-day windows avoid comparing a 31-day month with a 28-day month. A future contract expiry stored in a pre-cutoff transaction is legitimate contract information; a transaction or listening event after cutoff is not used. Date filtering occurs before aggregation and is covered by boundary tests.')
    sub('Models and evaluation')
    p('Stratified splits allocate 60% of sampled users to training, 20% to validation and 20% to testing, with seeds 42 and 43. Four fixed XGBoost variants use 350 trees, depth 3, learning rate 0.04, subsample 0.85, feature subsample 0.9, minimum child weight 5 and L2 regularization 3. The baseline predicts training prevalence. No test-based hyperparameter search is performed. Each learned model uses its own validation-F1-maximizing decision threshold; probability metrics do not depend on that threshold.')
    p('The feature ladder adds recent listening to transaction features, then adds prior listening levels and change measures. A duration-free model removes seconds-based fields from the full variant. ROC-AUC measures ranking, average precision summarizes precision-recall performance, and log loss/Brier evaluate probabilities. AUC alone is insufficient for this imbalanced task. Paired bootstrap intervals resample held-out users 1,000 times with seed 2026, holding fitted models fixed; they do not capture training-set or future-month uncertainty.')
    p('The recent-activity bundle includes last-listening recency across the full 56-day observation span, capped at 56 days for no recorded history. The full bundle adds prior-window levels and explicit differences; it is not a comparison against a model completely blind to earlier recency.')
    sub('Why this is not a deployment test')
    p('Users are distinct across partitions, but all labels come from one cohort. This measures retrospective generalization to other users in that cohort, not to a later month. Since labels mature after the renewal grace period, a model trained on adjacent-month outcomes may use labels unavailable at the proposed next-month prediction time. A deployment-valid extension needs separated, fully matured training labels, rolling historical cutoffs, ingestion timestamps and a later untouched cohort. None of those are claimed here.')

    page(); heading('4. Predictive results on held-out users')
    names = {'prevalence': 'Prevalence baseline', 'transactions': 'Transactions only', 'recent': '+ recent activity', 'changes': '+ prior levels / changes', 'no_duration': 'Full, without duration'}
    table(['Model', 'AUC', 'Avg. precision', 'Log loss', 'Brier'], [[names[name], f'{row.roc_auc:.4f}', f'{row.average_precision:.4f}', f'{row.log_loss:.4f}', f'{row.brier:.4f}'] for name, row in metrics.iterrows()], [2.7, 1, 1, 1, 1])
    p(f'The full-model ROC-AUC interval is {interval(ci["changes_auc"])}. Relative to transactions alone, its AUC difference is {full.roc_auc-metrics.loc["transactions", "roc_auc"]:+.4f} with interval {interval(ci["changes_minus_transactions_auc"])}. Relative to the recent-activity model, its log-loss difference is {delta:+.4f} with interval {interval(ci["changes_minus_recent_log_loss"])}. Intervals spanning zero do not establish improvement. These are paired feature-bundle comparisons, not a leaderboard comparison with published competition entries.')
    figure('precision_recall.png', 'Figure 1. Precision-recall curves for fixed models on the same held-out users. The horizontal reference is test churn prevalence.')
    p(f'At the validation-selected threshold {full.threshold:.4f}, the full model has precision {full.precision:.4f}, recall {full.recall:.4f} and F1 {full.f1:.4f}. This threshold optimizes validation F1, not intervention profit, customer welfare or retention uplift. Duration-free log loss is {metrics.loc["no_duration", "log_loss"]:.4f}; sensitivity results are reported regardless of direction.')
    p('The recent-activity variant has the lowest observed test log loss. Adding earlier levels and changes slightly worsens the point estimate, and the paired interval spans zero. The evidence therefore supports a modest contribution from listening data but not a demonstrated extra predictive gain from the richer change-feature bundle.')

    page(); heading('5. Behavioral patterns and competing explanations')
    figure('decline_segments.png', 'Figure 2. Held-out churn rates with Wilson 95% intervals. Eligibility requires at least four recorded active days in the earlier window; decline means at least a 50% fall in active days.')
    table(['Renewal setting', 'Decline: churn / n', 'Other eligible: churn / n'], [[group, f'{int(segment(group, "Decline >=50%").churners)}/{int(segment(group, "Decline >=50%").n)} ({pct(segment(group, "Decline >=50%").rate)})', f'{int(segment(group, "No >=50% decline").churners)}/{int(segment(group, "No >=50% decline").n)} ({pct(segment(group, "No >=50% decline").rate)})'] for group in ['All renewal settings', 'Auto-renew enabled', 'Auto-renew disabled']], [2.5, 2.1, 2.1])
    p(f'In an exploratory logistic model across the eligible sample, the decline indicator has adjusted odds ratio {effect.odds_ratio:.2f} (robust 95% interval {effect.or_low:.2f}-{effect.or_high:.2f}). Covariates are prior active days, latest renewal status, latest-day cancellation, plan duration, and relative expiry and transaction dates. The fit includes {method["adjusted_association"]["complete_case_n"]:,} complete cases. Contract day variables use fixed caps of 730 days and 30-day units. This odds ratio is not a risk ratio, and adjustment for measured contract variables does not remove unmeasured confounding.')
    p('The subgroup results and adjusted association test whether the aggregate pattern is merely a reflection of recorded contract settings. They do not establish why a particular person leaves. Mixed latest-day renewal settings and missing contract history are included in the overall analysis but excluded from the pure on/off subgroups. Additional prior-activity strata and their denominators are recorded in segments.csv. These descriptive intervals are not multiplicity-adjusted confirmatory tests.')

    page(); heading('6. A deeper finding: contract mix masks behavioral differences')
    p(f'Among eligible held-out users, {pct(composition.loc["Decline", "auto_renew_on_fraction"])} of declining listeners have auto-renew enabled, versus {pct(composition.loc["No decline", "auto_renew_on_fraction"])} of those without a large decline. Auto-renew groups have very different observed churn rates. Consequently, the aggregate difference combines activity change with a changing contract mix. Looking only at the overall rate hides part of the within-setting association.')
    table(['Held-out comparison', 'Decline minus other risk', 'Bootstrap 95% interval'], [[r.group, f'{r.risk_difference*100:+.2f} percentage points', f'[{r.low*100:+.2f}, {r.high*100:+.2f}] points'] for r in risk_differences.itertuples()], [2.3, 2.2, 2.2])
    p('The overall interval crosses zero, while the within-setting intervals are positive in this sample. The auto-renew-off decline group contains only 80 held-out users, so its estimate is especially imprecise. These user-bootstrap comparisons were added after observing the initial subgroup results; they are descriptive follow-up, not independent confirmation or a prespecified discovery test. The pattern is attenuation from group composition, not a reversal of the direction of the association.')
    table(['Recent listening', 'Auto-renew', 'Churn / users', 'Rate'], [[r.activity, 'On' if r.auto_renew else 'Off', f'{r.churners}/{r.n}', pct(r.rate)] for r in joint.itertuples()], [2.7, 1, 1.5, 1.5])
    p(f'The crude activity comparison even changes direction inside renewal-setting groups: overall, no recent logs has {pct(inactive.rate)} churn versus {pct(frequent.rate)} for frequent listening; within auto-renew-on accounts the rates are {pct(joint_row("No recent logs", 1).rate)} versus {pct(joint_row("At least 20 recent days", 1).rate)}, and within auto-renew-off accounts {pct(joint_row("No recent logs", 0).rate)} versus {pct(joint_row("At least 20 recent days", 0).rate)}. The latter inactive group has only {int(joint_row("No recent logs", 0).n)} users. This observed aggregation reversal is a warning about composition, not proof that turning auto-renew on would cause retention. It was noticed in exploratory follow-up and requires replication.')
    p('This joint view also tests the tempting explanation that inactivity itself identifies imminent departure. It does not: subscription mechanics and recorded activity describe different dimensions of the relationship. Automatic payment may be one plausible explanation for inactive renewal, but the data cannot distinguish deliberate continued subscription from inattention, shared-account activity or missing logs. These are questions for direct follow-up.')
    p('A practical implication is to avoid treating an inactivity alert as a complete customer explanation. Contract-aware segmentation can improve the research questions asked of users, while a randomized study is still required to establish whether any response changes renewal behavior.')

    page(); heading('7. What the evidence means-and does not mean')
    p(f'The held-out set contains {int(frequent.churners):,} churners among {int(frequent.n):,} frequent recent listeners (at least 20 active days), a rate of {pct(frequent.rate)}. Conversely, {int(inactive.n-inactive.churners):,} of {int(inactive.n):,} users with no recent recorded listening did not churn. These exceptions rule out a deterministic story that low listening always means leaving or that high listening ensures renewal.')
    table(['Observed pattern', 'Plausible explanations to investigate', 'What would distinguish them'], [
        ['Listening decline before outcome', 'Reduced perceived value, disrupted routine, competing service, travel, illness, or tracking changes.', 'Prospective short survey plus cross-device logging audit; ask reasons without suggesting a diagnosis.'],
        ['No recorded listening but renewal', 'Automatic renewal, shared-account use, planned return, unlogged activity or administrative timing.', 'Verify payment settings and account-use history; measure awareness and intention directly.'],
        ['Frequent listening but churn', 'Price sensitivity, payment problems, plan switching, competitor offers or cohort/label mechanics.', 'Billing/support records and a voluntary exit survey; the present fields do not identify failed-payment reasons.'],
        ['Cancellation and subsequent outcome', 'A genuine exit decision or a change in plan/payment arrangements.', 'Trace subsequent renewals with the official label rules; cancellation alone is not churn.']
    ], [1.45, 2.65, 2.6])
    p('These are competing hypotheses generated by the data structure, not measured psychological findings. No column directly records frustration, trust, satisfaction, motivation or intention to switch. Even temporal precedence does not identify causation: an unobserved life event can affect both listening and renewal, while a decision to leave may already have occurred before listening declines.')
    p(f'The leading full-model permutation diagnostics are {", ".join(importance.feature.head(3))}. These measure changes in prediction loss after shuffling a feature, not reasons for leaving. Correlated predictors can share importance, and shuffling can create unrealistic records. The feature-bundle comparisons are more relevant to whether additional data improves this specific predictor.')
    sub('Defensible research conclusion')
    p('KKBox makes the sequence of recorded behavior and subscription events observable. The study can identify risk patterns and refine questions for follow-up research. It cannot read customers’ minds, prove a psychological mechanism, or show that increasing listening would prevent churn.')

    page(); heading('8. Practical follow-up and intervention design')
    sub('From risk prediction to a testable action')
    p('An organization could use this work to select a research cohort for voluntary feedback, rather than assume all high-risk users need a discount. First audit logging completeness and renewal-setting accuracy. Then invite a stratified sample of declining listeners, stable listeners, inactive renewers and frequent-listening churners to report perceived value, routine changes, technical issues and reasons for staying or leaving. Include open-text responses so the survey does not force the proposed explanations.')
    p('A follow-up retention experiment should randomize eligible users at the account level to usual service or a clearly specified intervention, such as optional assistance or discovery guidance. Measure renewal only after the entire grace period has matured. Register one primary outcome, the eligibility rule, intervention timing and analysis plan before assignment. Report intention-to-treat effects, confidence intervals, uptake, complaints and opt-outs; do not declare success solely because predicted churn scores decrease.')
    table(['Question', 'Design requirement'], [
        ['Does the intervention improve renewal?', 'Random assignment; a common observation horizon; outcome measurement independent of engagement with the message.'],
        ['Who benefits?', 'Predefined subgroup analysis; sufficient sample size; distinguish baseline churn risk from heterogeneous treatment effect.'],
        ['Is it worthwhile?', 'Estimate incremental retained customers × contribution margin, less intervention and incentive costs. This study supplies no causal uplift or cost inputs.'],
        ['Can it operate prospectively?', 'Matured labels, future-cohort validation, monitoring of calibration and missing history, documented record arrival times.']
    ], [2.05, 4.65])
    p('Sample size must be calculated from the chosen minimum meaningful effect, baseline renewal rate, significance level and power; no effect size is invented here. A high churn probability is not evidence that a user is persuadable. An offer may go to someone who would have renewed anyway, and a reminder may change behavior in either direction. A randomized test is needed to learn the net effect.')
    sub('Limits of immediate use')
    p('The current artifact is a research model, not a validated real-time scoring service. There is no production contract, live ingestion, longitudinal calibration monitoring or verified intervention policy. No raw customer identifiers appear in the submission report; downloaded data, row-level derivatives and trained KKBox models remain local under the competition access terms.')

    page(); heading('9. Limitations and AI reliability')
    sub('Threats to validity')
    p('This study uses one historical service and one label cohort; cultural, commercial and product changes can invalidate transfer to a contemporary setting. The 60,000-user sample is random within the released label file, not within all customers or all music listeners. Users outside the competition eligibility process are not represented. Two 28-day windows reveal recent change, not long-term trajectories or stable habit formation. Registration demographics, support interactions, competitor use and explicit cancellation reasons are not modeled.')
    p('Historical transaction snapshots may omit later corrections. Event timestamps do not verify when the system first knew the record. Exact deduplication assumes repeated identical rows are redundant; distinct same-day events remain aggregated. Recorded active days can include very small amounts of activity. The 50% decline rule and minimum four prior active days are operational definitions, not validated psychological thresholds. Missing logs can reflect measurement failure. Logistic functional form and measured adjustment cannot identify a causal effect.')
    p('Model comparisons and exploratory subgroup analyses share the same held-out cohort. Bootstrap intervals describe sampling variation for fixed fitted models, not all preprocessing, model-selection or temporal-shift uncertainty. Wilson intervals describe individual proportions. Neither these intervals nor the regression establish new scientific mechanisms. No multiplicity-adjusted confirmatory psychological hypothesis test was performed.')
    sub('AI assistance and hallucination controls')
    p('An AI coding assistant helped implement analysis, inspect outputs and draft the narrative. Numerical claims in this report are populated from generated artifacts, with archive hashes, fixed seeds, split checks and cutoff tests retained for inspection. Literature links refer to identifiable primary sources. Psychological explanations are labeled hypotheses, and missing evidence is stated rather than filled with invented interviews, survey scores or causal effects.')
    p('No Claude response was collected and no empirical comparison with Anthropic was conducted. It would be misleading to claim one model hallucinates less on this project without a predefined task set, source-grounded reference answers, blinded scoring and repeated trials. The relevant reliability assessment here is traceability of this project’s claims, not a model-brand ranking.')
    sub('Conclusion')
    p(f'The completed KKBox extension adds longitudinal features, explicit temporal boundaries and behavioral exception analysis to the existing churn project. Its full-model test log loss is {full.log_loss:.4f}, with feature-bundle comparisons and uncertainty reported openly. The strongest defensible outcome is better evidence about recorded behavioral patterns and the questions that follow from them. Psychological reasons and intervention effectiveness remain subjects for direct measurement and prospective testing.')

    page(); heading('10. Reproduction and references')
    p('From the inner project directory, use the Python environment pinned in requirements-research.lock.txt. Install the official 7-Zip console and set SEVENZIP or place 7zr.exe in .tools. Accept the competition rules with the configured Kaggle account; keep credentials private. The acquisition step requires approximately 8 GB for compressed source archives plus space for filtered derivatives. The full listening CSV is streamed, not unpacked to disk.')
    for command in ['python -m src.kkbox_download train_v2.csv.7z transactions.csv.7z user_logs.csv.7z',
                    'python -m src.kkbox_prepare', 'python -m src.kkbox_research',
                    'python -m unittest discover -s tests -v', 'python research/build_kkbox_submission.py']:
        p('<font name="Courier" size="8">' + command + '</font>')
    p('The report builder also requires ReportLab. Aggregate audit, metrics, bootstrap intervals, segment denominators, adjusted associations and permutation diagnostics are stored in reports/kkbox_research. Private filtered records, features, split indices and predictions are in data/processed/kkbox; fitted models are in models/kkbox. The source manifest copied into the aggregate report folder records hashes without credentials or signed URLs. The previous final paper and original project artifacts are preserved.')
    refs = [
        '[1] WSDM Cup 2018. Call for Participants: Music Recommendation &amp; Churn Prediction. https://www.wsdm-conference.org/2018/call-for-participants.html',
        '[2] KKBox / Kaggle. WSDM - KKBox’s Churn Prediction Challenge: official data and access rules. https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data',
        '[3] KKBox. WSDMChurnLabeller.scala. Official competition file downloaded through the Kaggle API; local reference: research/kkbox/WSDMChurnLabeller.scala. Boundary and cancellation logic inspected directly.',
        '[4] Gregory, B. (2018). Predicting Customer Churn: Extreme Gradient Boosting with Temporal Data. arXiv:1802.03396. https://arxiv.org/abs/1802.03396',
        '[5] UCI Machine Learning Repository. Iranian Churn dataset. DOI: 10.24432/C5JW3Z. https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset',
        '[6] Open University. Open University Learning Analytics Dataset (OULAD). https://analyse.kmi.open.ac.uk/open_dataset'
    ]
    for ref in refs: p(ref)
    p('References [1-4] establish the source task and temporal modeling context; they do not establish the psychological hypotheses proposed in this study. Earlier dataset findings and their full provenance are documented in the preserved companion paper and research/README.md.')

    def footer(canvas, doc):
        canvas.setFont('Study', 9); canvas.setFillColor(colors.HexColor('#52656e'))
        canvas.drawString(.8 * inch, .36 * inch, 'Customer Churn Research | KKBox longitudinal extension')
        canvas.drawRightString(7.7 * inch, .36 * inch, str(doc.page))
    doc = SimpleDocTemplate(str(OUT / 'kkbox_final_paper.pdf'), pagesize=(8.5 * inch, 11 * inch),
                            rightMargin=.8 * inch, leftMargin=.8 * inch, topMargin=.65 * inch, bottomMargin=.65 * inch,
                            title='Beyond churn scores: KKBox longitudinal research', author='Customer Churn Research Project')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    css = 'body{max-width:960px;margin:40px auto;padding:0 24px;color:#22323b;font:18px/1.6 Georgia,serif}h1,h2,h3{line-height:1.2}h1{font-size:38px}h2{margin-top:48px}table{width:100%;border-collapse:collapse;font-size:15px}td,th{padding:10px;border-bottom:1px solid #ccd6dc;text-align:left;vertical-align:top}th{background:#e8eff2}img{width:100%;height:auto}hr{border:0;border-top:1px solid #ccd6dc;margin:40px 0}p{overflow-wrap:anywhere}@media(max-width:600px){body{font-size:16px;padding:0 12px}table{font-size:12px}td,th{padding:5px}}'
    (OUT / 'kkbox_final_paper.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KKBox final research paper</title><style>' + css + '</style><body>' + ''.join(browser) + '</body></html>', encoding='utf-8')
    notes = [('<h1>Explain the project clearly</h1>'),
             '<h2>A one-minute explanation</h2>',
             f'<p>We extended our churn project from static customer attributes to dated listening and subscription events. We sampled 60,000 KKBox users and compared two equal 28-day windows before the prediction cutoff. We asked whether activity changes add useful prediction beyond contract information, and tested on 12,000 separate users. The full model’s AUC was {full.roc_auc:.4f} and log loss {full.log_loss:.4f}. We also investigated exceptions and contract settings. The result is evidence about behavioral patterns, not proof of frustration or motivation.</p>',
             '<h2>What is new?</h2><p>Longitudinal features; explicit date boundaries; a transaction/recent/change feature ladder; paired uncertainty; renewal-setting strata; an adjusted exploratory association; and a follow-up design that can actually test proposed reasons.</p>',
             '<h2>Did the changes improve prediction?</h2>',
             f'<p>Against recent activity plus transactions, the full feature bundle changed log loss by {delta:+.4f}, with 95% interval {interval(ci["changes_minus_recent_log_loss"])}. Lower is better. An interval crossing zero would mean the improvement is uncertain. Do not claim every added feature helps.</p>',
             '<h2>Why KKBox instead of OULAD?</h2><p>KKBox keeps the research about customer subscriptions and links listening to contract events. OULAD would shift the outcome and context to student disengagement. Both support timelines; neither directly measures the psychological reasons in our question.</p>',
             '<h2>Can you say why customers leave?</h2><p>We can describe recorded patterns associated with leaving and propose competing explanations. We cannot identify an individual’s motive. Surveys, support/billing records and randomized interventions would distinguish explanations.</p>',
             '<h2>Is the validation temporal?</h2><p>The features are time-bounded, but the evaluation splits users within one cohort. It is not future-month validation. Adjacent cohorts also require a label-maturity gap before they can represent realistic deployment.</p>',
             '<h2>Why not call cancellation churn?</h2><p>The outcome depends on renewal timing and the official labeling rules. A cancellation can accompany a plan change. We use the supplied churn labels and treat cancellation as a separate historical event.</p>',
             '<h2>Is a website necessary?</h2><p>No. The self-contained HTML report is a convenient interface. Scientific value comes from the design, verified outputs and defensible explanation, not from a dashboard.</p>',
             '<h2>What about AI hallucinations or Anthropic?</h2><p>AI helped with coding and writing. Results trace to executed analysis and source files. There was no Claude experiment, so we make no comparative reliability claim.</p>',
             '<h2>Before submitting</h2><p>Add the correct author names, course details and any institution-required AI disclosure. Check the assignment’s required formatting. The existing Iranian study remains a companion paper; the KKBox paper is the new final extension.</p>']
    (OUT / 'kkbox_explanation_notes.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KKBox explanation notes</title><style>' + css + '</style><body>' + ''.join(notes) + '</body></html>', encoding='utf-8')
    (RESULT / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
    (RESULT / 'claims_audit.json').write_text(json.dumps({'data': audit, 'test_metrics': metrics.to_dict(orient='index'),
        'intervals': ci, 'followup_risk_differences': risk_differences.to_dict(orient='records'),
        'followup_joint_rates': joint.to_dict(orient='records'),
        'evidence_paths': ['metrics.csv', 'segments.csv', 'adjusted_associations.csv', 'data_audit.json', 'decline_risk_differences.csv', 'activity_renewal_joint.csv', 'renewal_composition.csv'],
        'excluded_claims': ['causal psychological reasons', 'future-month validation', 'intervention effectiveness', 'empirical Claude comparison']}, indent=2))
    print('Built KKBox final PDF, HTML, explanation notes and claims audit.')


if __name__ == '__main__':
    main()
