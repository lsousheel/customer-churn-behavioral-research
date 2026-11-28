"""Build the submission paper and explanation notes from verified research outputs.

Run with a Python environment providing reportlab and pandas. The analysis itself
remains reproducible through python -m src.behavioral_research.
"""
from pathlib import Path
import base64
import hashlib
import html
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, Image, PageBreak, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'reports/behavioral_research'
OUT = ROOT / 'reports/final_submission'
OUT.mkdir(parents=True, exist_ok=True)
font_root = Path('C:/Windows/Fonts')
if (font_root/'times.ttf').exists():
    for name,filename in [('Times-Roman','times.ttf'),('Times-Bold','timesbd.ttf'),
                          ('Times-Italic','timesi.ttf'),('Times-BoldItalic','timesbi.ttf'),
                          ('Courier','cour.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(font_root/filename)))
    pdfmetrics.registerFontFamily('Times-Roman',normal='Times-Roman',bold='Times-Bold',
                                   italic='Times-Italic',boldItalic='Times-BoldItalic')
a = json.loads((RESULTS/'provenance_and_audit.json').read_text())
contrasts = json.loads((RESULTS/'contrasts.json').read_text())
reduced_audit = json.loads((RESULTS/'reduced_profile_sensitivity.json').read_text())
metrics = pd.read_csv(RESULTS/'model_metrics.csv').set_index('model')
segments = pd.read_csv(RESULTS/'segment_rates.csv')
sens = pd.read_csv(RESULTS/'association_sensitivity.csv')
cv = pd.read_csv(RESULTS/'development_cv.csv').groupby('model').auc.agg(['mean','std'])
raw_path = ROOT/'data/raw/iranian_churn/iranian_churn.csv'
raw = pd.read_csv(raw_path)
raw.columns = [' '.join(c.split()) for c in raw]
full_profile_conflicts = int(raw.groupby(list(raw.columns.drop('Churn'))).Churn.nunique().gt(1).sum())
assert len(raw) == a['rows'] and int(raw.Churn.sum()) == a['churned']
assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == a['sha256']

def seg(grouping, group, sample='All records'):
    r = segments[(segments['sample']==sample)&(segments.grouping==grouping)&(segments.group==group)]
    assert len(r)==1
    return r.iloc[0]

yes = seg('Complaint','Recorded complaint')
no = seg('Complaint','No recorded complaint')
main = metrics.loc['XGBoost operational']
diff = contrasts['complaint_difference']
ablation = contrasts['paired_model_ablation']
silent_share = a['silent_churners']/a['churned']

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='PaperTitle',fontName='Times-Bold',fontSize=22,leading=25,spaceAfter=14))
styles.add(ParagraphStyle(name='PaperH1',fontName='Times-Bold',fontSize=15,leading=18,spaceBefore=9,spaceAfter=10,keepWithNext=True))
styles.add(ParagraphStyle(name='PaperH2',fontName='Times-Bold',fontSize=12,leading=15,spaceBefore=8,spaceAfter=6,keepWithNext=True))
styles.add(ParagraphStyle(name='PaperBody',fontName='Times-Roman',fontSize=11,leading=14.7,spaceAfter=8))
styles.add(ParagraphStyle(name='PaperSmall',fontName='Times-Roman',fontSize=9,leading=11.5,spaceAfter=6))
styles.add(ParagraphStyle(name='PaperCell',fontName='Times-Roman',fontSize=9,leading=11))
styles.add(ParagraphStyle(name='PaperCellHead',fontName='Times-Bold',fontSize=9,leading=11))
story, web = [], []
WIDTH = 6.9*inch

def p(text, small=False):
    story.append(Paragraph(text,styles['PaperSmall' if small else 'PaperBody']))
    web.append(f'<p class="{"small" if small else ""}">{text}</p>')

def title(text):
    story.append(Paragraph(text,styles['PaperTitle']))
    web.append('<h1>'+text+'</h1>')

def h(text, level=1):
    story.append(Paragraph(text,styles['PaperH1' if level==1 else 'PaperH2']))
    web.append(f'<h{level+1}>{text}</h{level+1}>')

def page():
    story.append(PageBreak())
    web.append('<div class="pagebreak"></div>')

def table(headers, rows, widths):
    data = [[Paragraph(html.escape(str(x)),styles['PaperCellHead']) for x in headers]]
    data += [[Paragraph(html.escape(str(x)),styles['PaperCell']) for x in row] for row in rows]
    t = Table(data, colWidths=[w*WIDTH for w in widths], repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8edf1')),
        ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#d9d9d9')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),7),
        ('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),
        ('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([t,Spacer(1,10)])
    web.append('<div class="table"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>')

def figure(name, caption, width=WIDTH):
    im = Image(str(RESULTS/name))
    im.drawHeight = im.imageHeight*width/im.imageWidth
    im.drawWidth = width
    story.append(KeepTogether([im,Spacer(1,5),Paragraph(caption,styles['PaperSmall']),Spacer(1,8)]))
    encoded=base64.b64encode((RESULTS/name).read_bytes()).decode()
    web.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>')

title('Behavioral Evidence for Customer Churn')
p('Complaints, service failures and usage in an exploratory telecom study',small=True)
p('Customer Churn Research Project<br/>Final research narrative · November 28, 2026',small=True)
h('Abstract')
p(f'Customer churn models identify risk but do not by themselves explain customer motives. This study extends an existing three-domain prediction project with a behavioral analysis of {a["rows"]:,} records from the UCI Iranian Churn dataset. We examine complaints, call failures and usage using subgroup comparisons, adjusted logistic associations, grouped validation and model ablation. Identical operational predictor profiles are kept together during validation. Churn occurred in {yes.rate:.1%} of records with complaints and {no.rate:.1%} without complaints, yet {silent_share:.1%} of churners had no recorded complaint. Failure counts showed a descriptive aggregation reversal: their association with churn was nearly absent overall but positive within two usage strata. The direction persisted in the holdout, although subgroup confidence intervals included zero. The main XGBoost model achieved holdout ROC-AUC {main.auc:.3f} and average precision {main.average_precision:.3f}. The dataset is suitable for exploratory operational research and internal prediction benchmarking. Its limited measurement, repeated records and single-provider scope prevent causal psychological claims and deployment validation. We distinguish observed patterns from hypotheses about frustration, perceived value and switching barriers, and outline a prospective study to test those mechanisms.')
h('1 Introduction')
p('The existing project evaluates logistic regression, random forests and XGBoost, and uses SHAP to interpret predictions. The extension asks what the observed patterns can responsibly tell us about customer behavior. A feature that helps predict churn is not necessarily a reason a customer leaves, and a plausible psychological story is not a measured mechanism.')
p('Three questions guide the analysis. First, do recorded complaints add information beyond usage? Second, what can be learned about customers who leave without a recorded complaint? Third, does combining different usage groups conceal the association between service failures and churn? Contract type and activity status provide additional context, while sensitivity checks assess whether the main conclusions depend on repeated rows or undocumented values.')
p('The contribution is an auditable exploratory analysis, not a claim of a new psychological theory. Model interpretation research cautions that correlated predictors, unmeasured variables and unsupported causal interpretations can make convincing explanations unreliable [5].')

page()
h('2 Relationship to the existing project')
p('Table 1 reports the original saved XGBoost holdout metrics, which were reproduced during the earlier execution of the project. These values are the evidence used here. The previous paper contained different rounded results and an overly broad claim that Telco met an AUC target of 0.85. Its saved holdout AUC is 0.824; SaaS also falls below that target. Neither a data-imposed performance ceiling nor causal churn drivers follow from those scores.')
old=[]
for dataset,label in [('telco','Telco'),('saas','SaaS'),('bankchurners','BankChurners')]:
    r=json.loads((ROOT/f'reports/metrics_{dataset}_xgb.json').read_text())
    old.append([label,str(r['n_train']),str(r['n_test']),f'{r["holdout_auc"]:.3f}',f'{r["holdout_f1"]:.3f}'])
p('<b>Table 1</b> Original saved XGBoost results',small=True)
table(['Dataset','Train','Test','ROC-AUC','F1'],old,[.28,.18,.18,.18,.18])
p('The new study is a separate research module. It preserves the original models and introduces a different dataset and a validation protocol that groups equal predictor profiles. Higher AUC on Iranian Churn must not be described as an improvement over Telco or SaaS: the populations, predictors, outcomes and splits differ. The studies answer related but distinct questions.')
h('3 Dataset selection and provenance')
p('UCI describes Iranian Churn as records drawn from a telecom company, with predictors aggregated over the first nine months and churn recorded at month twelve. The source therefore specifies a three-month planning gap, although row-level dates are unavailable for independent verification. The dataset has a persistent DOI and a CC BY 4.0 license [1]. We retained the original CSV bytes, recorded a checksum and preserved the source metadata.')
p('The dataset was selected for its combination of complaints, service-failure counts, usage and tariff type. These measurements and its documented observation windows complement the original SaaS file. The enhanced IBM Telco sample offers satisfaction and churn-reason fields, but IBM describes it as a fictional-company sample [6]. Those fields would support a demonstration, not independent evidence of actual psychological causes.')
p('The selected data include 495 churn outcomes among 3,150 records, a rate of 15.7%. Complaint presence is binary; it is not the number or severity of complaints. Charge Amount is an ordinal category, not a bill in currency. Customer Value is a calculated business variable, not a measure of customer-perceived value. These distinctions constrain the language used throughout the paper.')

page()
h('4 Data suitability and quality audit')
p('<b>Assessment.</b> The dataset is a defensible choice for an exploratory coursework study of operational churn signals. It is insufficient for identifying psychological causes, estimating retention-intervention effects or demonstrating performance in a new company. A high AUC does not upgrade those limitations.')
table(['Dimension','Verified evidence','Research implication'],[
 ['Access and provenance','UCI record, DOI and redistribution license','Supports traceability and reproduction; does not independently certify measurement quality.'],
 ['Completeness','No missing cells in the supplied file','Simplifies modeling but does not establish that all relevant behaviors were measured.'],
 ['Repeated observations','300 repeated full rows, 9.5% of records','Use grouped validation and duplicate-removal sensitivity. Identity is unknown.'],
 ['Indistinguishable profiles',f'{full_profile_conflicts} full predictor profiles have differing labels; 22 operational profiles do','Recorded attributes cannot uniquely determine outcomes. This may reflect omitted factors, coarsening or errors.'],
 ['Measurement detail','Age takes five values; seven records exceed the documented charge range','Avoid precise age conclusions and monetary interpretations; test the anomalous charge rows.'],
 ['Temporal information','Source documents ordered windows; individual dates absent','Useful stated forecasting structure, but not an independently audited chronological split.'],
 ['External validity','One unnamed provider; sampling frame and exact collection dates not established','No claim about present-day users, other countries or other providers.'],
 ['Psychological validity','No validated trust, satisfaction, habit or perceived-value scales','Behavioral interpretations remain hypotheses.']
],[.21,.35,.44])
p('Repeated rows are not automatically erroneous duplicates. Different customers may have identical summarized measurements. We retain them in the main analysis, keep equal operational profiles together across splits, and repeat association analyses after exact-row removal. Clustering prevents identical included profiles from crossing a validation boundary, but cannot recover unobserved customer identities or eliminate every source of dependence.')
p('The age values are 15, 25, 30, 45 and 55. This coarseness limits a literal per-year interpretation. The charge documentation specifies categories 0–9, while seven rows have value 10. Original values are retained; excluding those seven rows has negligible influence on the reported complaint association. The sampling description and publication date do not establish the calendar period in which customers were observed.')

page()
h('5 Methods')
h('5 1 Exploratory design and validation',2)
p('Basic outcome summaries for complaints, tariff and status were inspected before the implementation was specified. The failure-count reversal was investigated after the first full analysis. This is not a preregistered study. The holdout evaluates fixed predictive specifications, but does not supply independent confirmation of every narrative discovered from the full sample.')
p(f'Groups are hashes of ten operational predictors, formed without churn labels. The first of five shuffled stratified group folds, with seed 42, yields {a["train_rows"]:,} development and {a["test_rows"]:,} holdout records. There is no operational-profile overlap. Five-fold stratified group cross-validation, with seed 7, occurs inside development data. Removing complaints creates eight overlapping reduced profiles; a sensitivity comparison excludes the 15 affected holdout records.')
p('The ten operational inputs are call failures, complaints, subscription length, charge band, call seconds, call frequency, SMS frequency, distinct called numbers, tariff plan and age. Status is omitted from the main model to separate direct operational measurements from a close activity proxy. It is documented as an earlier-window variable, not established leakage, and is included in a sensitivity model. Derived Customer Value and redundant Age Group are excluded.')
h('5 2 Comparisons and uncertainty',2)
p('Lower usage is defined as no more than 3,025 call seconds, the development median. High failure count means at least 12 failures, the development 75th percentile. These cutoffs are not selected to maximize outcome differences. Segment rates are reported with counts and descriptive Wilson intervals. Key contrasts resample entire operational-profile groups 1,000 times; their percentile intervals reflect profile-level sampling variation.')
p('A binomial logistic model estimates adjusted associations. It includes complaint presence, log(1+x) transforms of failures, call seconds, SMS and distinct numbers, tenure in years, charge band, contractual tariff and age in decades. Standard errors are clustered by operational profile. A separate model adds complaint-by-usage and failure-by-usage interactions. Benjamini-Hochberg correction is applied separately to the nine main coefficient tests and the two interaction tests [7]. It does not account for every exploratory design choice.')
h('5 3 Prediction and sensitivity',2)
p('Fixed logistic regression and XGBoost models are compared with XGBoost excluding complaints and XGBoost adding status. XGBoost uses 350 trees, depth 3, learning rate 0.04, subsampling 0.85, column subsampling 0.9, minimum child weight 5 and L2 regularization 3. Logistic regression uses standardized inputs and up to 3,000 iterations. No model is retuned using holdout performance. Thresholded metrics use 0.5.')
p('Sensitivity analyses remove exact duplicate rows, add activity status to the association model, and exclude undocumented charge values. AUC and its paired ablation difference use profile-bootstrap intervals conditional on fitted models; these intervals do not include model-retraining uncertainty. Logistic functional form, unmeasured variables and the chosen adjustment set remain sources of uncertainty.')

page()
h('6 Results for complaints and usage')
p(f'Complaining records had {int(yes.churned)} churn outcomes among {int(yes.n)} observations ({yes.rate:.1%}), compared with {int(no.churned)} among {int(no.n)} without a complaint ({no.rate:.1%}). The unadjusted difference was {diff["complaint_risk_difference"]*100:.1f} percentage points, with a 95% profile-bootstrap interval of {diff["lower"]*100:.1f} to {diff["upper"]*100:.1f}.')
p(f'However, {a["silent_churners"]} of the {a["churned"]} churners ({silent_share:.1%}) had no recorded complaint. A complaint queue alone would not identify those outcomes. “Silent churn” here means only the absence of a recorded complaint; it does not establish emotional silence, satisfaction or absence of contact through other channels.')
figure('complaints_usage.png','Figure 1. Full-sample complaint and usage groups. Labels show churn outcomes divided by records. Error bars are descriptive Wilson intervals and do not account for repeated profiles.',width=WIDTH)
p('Higher usage does not guarantee retention. Among higher-usage records with complaints, 34 of 57 churned (59.6%). The corresponding rate without complaints was 35 of 1,509 (2.3%). Among lower-usage records, the rates were 166 of 184 (90.2%) with complaints and 260 of 1,400 (18.6%) without. The repeated percentage 59.6% has two different denominators: 295/495 for the share of churners without complaints, and 34/57 for churn within higher-use complainers.')
p('The complaint-by-log-usage interaction coefficient was −0.796, with adjusted q = 0.0021. Under that logistic specification, the complaint association attenuates as usage increases. This is an interaction in log odds, not an estimated effect of increasing use or repairing trust. Some full-sample and holdout subgroups are small; for example, the higher-usage complaint group contains only 16 holdout records.')

page()
h('7 Service failures and an aggregation reversal')
p('Overall, the high-failure group churned at 15.3%, slightly below the 15.9% rate in the lower-failure group. Within lower usage, the comparison reversed to 43.6% versus 24.6%. Within higher usage, it was 6.0% versus 3.4%. This is a descriptive Simpson-type reversal at the specified cutoffs. High-failure records are more concentrated among higher-usage customers, whose baseline churn rate is lower.')
figure('failure_usage.png','Figure 2. Overall and usage-stratified churn rates. High failure count means at least 12 failures. Lower usage means at most 3,025 call seconds. Error bars are descriptive Wilson intervals.',width=WIDTH*.80)
p('<b>Table 2</b> High minus lower failure count risk differences in percentage points',small=True)
fc=pd.read_csv(RESULTS/'failure_exposure_contrasts.csv')
rows=[]
for _,r in fc[fc['sample'].isin(['All records','Holdout'])].iterrows():
    rows.append([r['sample'],r.usage,f'{r.risk_difference*100:.1f}',f'{r.lower*100:.1f} to {r.upper*100:.1f}'])
table(['Sample','Usage','Difference','95% profile interval'],rows,[.23,.25,.18,.34])
p('The holdout preserves the directions, but both within-usage intervals include zero. After exact duplicate removal, the higher-usage interval also includes zero. The pattern therefore motivates further study; it is not strong independent confirmation of every subgroup contrast. These pointwise intervals are not adjusted for the full exploratory search.')
p('A plausible explanation is exposure: more activity creates more opportunities for failures. Counts combine exposure and service quality. Whether failures caused complaints or reflected cancellation intent cannot be resolved without event timing and service-resolution records.')

page()
h('8 Adjusted associations and predictive performance')
p('The adjusted complaint odds ratio was 78.76 (95% cluster-robust interval 44.90–138.15). It remained large after duplicate removal and inclusion of activity status. This very large association warrants investigation of complaint definitions and timing; it does not show that complaints themselves cause churn or that removing a complaint would reduce risk. An odds ratio is not a multiplier of churn probability.')
p('<b>Table 3</b> Complaint association under alternative specifications',small=True)
rows=[]
for _,r in sens[sens.term=='complaint'].iterrows():
    rows.append([r.specification,f'{r.odds_ratio:.2f}',f'{r.lower:.2f} to {r.upper:.2f}'])
table(['Specification','Odds ratio','95% interval'],rows,[.53,.17,.30])
p('The main adjusted failure association was positive, with odds ratio 2.20 (1.85–2.62) per unit of log(1 + failures). The failure-by-log-usage interaction was negative (−0.230, adjusted q = 0.000022). These estimates depend on functional form and measured adjustment. Adding activity status can change the estimand by conditioning on part of a possible disengagement pathway, so it is a sensitivity analysis rather than a privileged causal estimate.')
p('<b>Table 4</b> Results on the same grouped holdout',small=True)
rows=[]
for name,r in metrics.iterrows():
    rows.append([name.replace('XGBoost ','XGB '),f'{r.auc:.3f}',f'{r.auc_lower:.3f}–{r.auc_upper:.3f}',f'{r.average_precision:.3f}',f'{r.f1_at_0_5:.3f}'])
table(['Model','ROC-AUC','95% interval','AP','F1'],rows,[.39,.13,.22,.13,.13])
p(f'The operational model achieved AUC {main.auc:.3f}, average precision {main.average_precision:.3f}, precision {main.precision_at_0_5:.3f} and recall {main.recall_at_0_5:.3f}. Holdout prevalence was {a["test_churn_rate"]:.1%}, the reference level for average precision. At threshold 0.5, it correctly identified 74 churn outcomes, missed 28, falsely flagged 19 non-churn outcomes and correctly classified 516 non-churn outcomes. AUC measures ranking discrimination, not “96.8% accuracy.”')
p(f'Removing complaints reduced AUC by {ablation["auc_delta"]:.3f}; the paired 95% profile-bootstrap interval was {ablation["lower"]:.3f}–{ablation["upper"]:.3f}. This supports incremental predictive information under these fixed specifications. Development CV AUC for the operational model averaged {cv.loc["XGBoost operational","mean"]:.3f}, with fold SD {cv.loc["XGBoost operational","std"]:.3f}. Neither result establishes calibration, profitability or performance at another provider.')
p(f'After excluding the {reduced_audit["excluded_test_records"]} records affected by reduced-profile overlap, the paired AUC difference was {reduced_audit["auc_delta"]:.3f} (95% interval {reduced_audit["delta_lower"]:.3f}–{reduced_audit["delta_upper"]:.3f}) on {reduced_audit["retained_test_records"]} records. The models were not refitted. This sensitivity check supports the same predictive conclusion while disclosing the original ablation overlap.')

page()
h('9 Behavioral interpretation and practical value')
p('The most defensible operational lesson is to assess recorded complaints and engagement together. Complaint-associated risk and attrition without complaints describe different routes into a churn-risk population. They motivate distinct questions for service investigation, but do not identify individual intentions.')
h('9 1 Frustration and trust',2)
p('The complaint association is consistent with service friction, dissatisfaction or unresolved problems. An alternative is that customers complained after deciding to leave, or that a complaint category includes cancellation-related contact. The data have neither complaint contents nor resolution quality. Garín-Muñoz and colleagues examine complaint decisions and satisfaction in telecom survey data [2]; Bergel and Brock distinguish complaint response and service recovery in their study of switching costs [4]. These studies motivate direct measurement rather than license a psychological diagnosis from a binary flag.')
h('9 2 Perceived value and disengagement',2)
p('Low usage among customers without complaints may reflect reduced need, poor perceived value or an attractive alternative. It may also reflect a secondary account, seasonality or measurement limitations. Nine-month aggregate usage cannot demonstrate a downward trajectory. Charge bands cannot establish affordability, and Customer Value measures a calculated business value rather than perceived usefulness. Monthly activity histories, actual bills and value ratings are needed to distinguish these explanations.')
h('9 3 Habit and switching barriers',2)
p('Higher usage and contractual plans may be associated with reliance, habit or switching effort. Yet tariff choice may also reflect customer selection. Only six contractual-plan records have churn outcomes, limiting the stability of subgroup inference. Gray and colleagues distinguish inertia and intentions from observed switching [3]. Retention in the present data is insufficient to conclude that customers are satisfied or trapped by switching costs.')
h('9 4 Viable next actions',2)
p('A provider could use these findings to audit complaint definitions and resolution workflows, examine low-engagement customers outside the complaint queue, and stratify service-failure monitoring by usage. These are investigation priorities, not proven retention interventions. No campaign was run, and no revenue improvement was measured. Automated offers or adverse decisions would require local validation, calibrated risk estimates, costs and fairness checks.')
p('A feasible follow-up would prospectively recruit customers from all four complaint/usage groups, use validated multi-item measures of trust, satisfaction, perceived value and switching effort, and observe subsequent churn. Record complaint severity, resolution, timing, contract end dates and competing offers. Prespecify hypotheses and address survey nonresponse. A separate randomized test of enhanced follow-up, with standard support maintained for everyone, could estimate an intervention effect. Sample size should follow a justified baseline rate and minimum meaningful effect, not an invented target.')

page()
h('10 AI reliability and model hallucinations')
p('A churn classifier can misclassify or produce poorly calibrated probabilities. A language model can additionally invent facts, references, calculations or reasons for a prediction. These are different failure modes. XGBoost did not generate the psychological explanations in this paper; those interpretations were written with AI assistance and must be evaluated against measurements and cited evidence.')
p('Anthropic recommends allowing uncertainty, grounding statements in source material and verifying claims with citations [8]. Its interpretability research also reports examples in which plausible verbal reasoning did not faithfully reflect the computation being studied [9]. Those sources support an evidence-first writing process. They do not establish that Claude is more or less reliable than the assistant used here. No Claude response or controlled comparison was collected, and no comparative hallucination rate is reported.')
p('<b>Table 5</b> Claim audit used in this submission',small=True)
table(['Potentially misleading claim','Evidence-based wording'],[
 ['“The model is 96.8% accurate.”','The operational model has ROC-AUC 0.968 on one grouped holdout.'],
 ['“Most customers left because they were frustrated.”','Frustration was not measured. Complaints are associated with churn.'],
 ['“No complaints means satisfied.”','295 of 495 churners had no recorded complaint. Satisfaction is unobserved.'],
 ['“Call failures cause churn.”','A usage-stratified association is observed; holdout subgroup intervals include zero.'],
 ['“The dataset is clean and representative.”','No missing cells; repeated profiles, coarse measurements and limited provenance remain.'],
 ['“The new model beats the original project.”','Scores across different datasets and protocols are not evidence of algorithmic improvement.'],
 ['“Claude confirmed the findings.”','No Claude comparison was performed. Anthropic documentation informs reliability practices only.']
],[.38,.62])
p('Numerical claims are tied to saved tables, split indices and predictions. The saved model predictions and reported metrics were reconciled programmatically; automated checks cover split separation, target-independent segmentation, count reconciliation and cluster resampling. Sources are linked by persistent identifiers or official URLs. An explicit claim ledger accompanies the paper. These controls reduce unsupported claims, but neither citations nor model self-review guarantee correctness.')
p('<b>AI assistance disclosure.</b> AI assistance was used to develop code, explore explanations and draft the narrative. Empirical findings come from executed analysis of the cited dataset. Psychological mechanisms remain unmeasured hypotheses. The study did not collect new survey responses, conduct a retention experiment or measure the performance of a competing language model.')

page()
h('11 Limitations and conclusion')
p('The study uses one provider, aggregated predictors and a limited set of measurements. There is no independent external cohort and no row-level timestamp audit. Grouped splitting mitigates identical-profile overlap but is not a chronological deployment test. Class imbalance, sparse contractual and complaint subgroups, coarsened age, repeated rows and conflicting labels constrain inference. Full-profile label disagreement may arise from omitted variables, measurement coarsening or error; it does not establish a known error rate.')
p('The adjusted associations are not causal effects. Conditioning on complaints, usage or status can change the question being estimated, and omitted variables may influence the results. Main-model coefficients assume a specified functional form, including a linear effect for ordinal charge bands. Bootstrap intervals condition on the recorded sample structure and, for predictions, on fitted models. Multiple-testing correction does not erase the consequences of exploratory discovery.')
p('The dataset is useful for a final coursework submission when framed as an exploratory study of operational patterns. It is a weaker choice for direct psychological research because no relevant constructs were measured, and insufficient by itself for current commercial deployment. The strongest contribution is the disciplined distinction between observable evidence, competing explanations and the additional data required to adjudicate them.')
p(f'In conclusion, complaints provide substantial predictive information, but {silent_share:.1%} of observed churn occurs without a recorded complaint. Usage composition can conceal the association between failures and churn, illustrating why aggregate feature rankings are inadequate as behavioral explanations. A fixed operational model achieves AUC {main.auc:.3f} under grouped validation. These results justify further investigation of service friction and engagement, while prospective measurements and randomized interventions are required to test psychological mechanisms and retention benefits.')
h('12 Reproducibility and supporting materials')
p('The original three-dataset workflow is retained. The new research module is run with <font name="Courier">python -m src.behavioral_research</font> using the pinned research dependencies. The repository provides the raw-source attribution, an audit, grouped split indices, development CV metrics, holdout predictions, model files, subgroup tables, association sensitivities and bootstrap contrasts. The original technical HTML report contains the detailed numerical appendix.')
p('The final paper is generated from the saved numerical outputs by <font name="Courier">research/build_submission.py</font>. Its data-derived figures and tables retain the same definitions. Analysis seed 42 governs the holdout, model randomness and bootstrap; development CV uses seed 7. The research environment records Python 3.12.16, scikit-learn 1.8.0 and XGBoost 3.1.2, with the full package list in the lock file.')
p('Dataset citation: Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. DOI 10.24432/C5JW3Z. Source files were retrieved November 28, 2026 and are distributed under CC BY 4.0. The source CSV is preserved without content changes; header spaces are normalized in memory.',small=True)
p('Source SHA-256: '+a['sha256'],small=True)

page()
h('References')
refs=[
 ('[1] UCI Machine Learning Repository. (2020). Iranian Churn [Dataset]. CC BY 4.0.', 'https://doi.org/10.24432/C5JW3Z'),
 ('[2] Garín-Muñoz, T., Pérez-Amaral, T., Gijón, C., &amp; López, R. (2016). Consumer complaint behaviour in telecommunications: The case of mobile phone users in Spain. Telecommunications Policy, 40(8), 804–820.', 'https://doi.org/10.1016/j.telpol.2015.05.002'),
 ('[3] Gray, D. M., D’Alessandro, S., Johnson, L. W., &amp; Carter, L. (2017). Inertia in services: causes and consequences for switching. Journal of Services Marketing, 31(6), 485–498.', 'https://doi.org/10.1108/JSM-12-2014-0408'),
 ('[4] Bergel, M., &amp; Brock, C. (2018). The impact of switching costs on customer complaint behavior and service recovery evaluation. Journal of Service Theory and Practice, 28(4), 458–483.', 'https://doi.org/10.1108/JSTP-02-2017-0035'),
 ('[5] Molnar, C., König, G., Herbinger, J., Freiesleben, T., Dandl, S., Scholbeck, C. A., Casalicchio, G., Grosse-Wentrup, M., &amp; Bischl, B. (2021 version). General Pitfalls of Model-Agnostic Interpretation Methods for Machine Learning Models. arXiv:2007.04131.', 'https://arxiv.org/abs/2007.04131'),
 ('[6] IBM Samples Team. (2019). Telco customer churn (11.1.3+). IBM Community.', 'https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113?hlmlt=VT'),
 ('[7] Benjamini, Y., &amp; Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. Journal of the Royal Statistical Society Series B, 57(1), 289–300.', 'https://doi.org/10.1111/j.2517-6161.1995.tb02031.x'),
 ('[8] Anthropic. Reduce hallucinations. Claude Platform documentation. Accessed November 28, 2026.', 'https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations'),
 ('[9] Anthropic. (2025). Tracing the thoughts of a large language model. Accessed November 28, 2026.', 'https://www.anthropic.com/news/tracing-thoughts-language-model'),
]
for label,url in refs:
    p(label+f'<br/><link href="{html.escape(url)}" color="#145568">{html.escape(url)}</link>',small=True)
p('References [2]–[4] provide theoretical context from published descriptions and abstracts; this study does not reproduce their experiments or claim a systematic review. Repository results support the empirical findings in this paper. No external publication is used as a substitute for a local calculation.',small=True)

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Times-Roman',9)
    canvas.drawCentredString(4.25*inch,.35*inch,str(doc.page))
    canvas.restoreState()

pdf=OUT/'churn_research_paper.pdf'
doc=SimpleDocTemplate(str(pdf),pagesize=(8.5*inch,11*inch),leftMargin=.8*inch,rightMargin=.8*inch,
                      topMargin=.65*inch,bottomMargin=.65*inch,
                      title='Behavioral Evidence for Customer Churn',author='Customer Churn Research Project')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
css='''body{font:18px/1.65 Georgia,serif;color:#151515;background:#f5f5f5;margin:0}main{max-width:960px;background:white;margin:auto;padding:50px}h1{font-size:38px;line-height:1.2}h2{font-size:28px;margin-top:42px}h3{font-size:22px}.small,figcaption{font-size:14px}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font:15px/1.5 system-ui}td,th{padding:10px;border:1px solid #d9d9d9;text-align:left}th{background:#e8edf1}figure{margin:25px 0}img{max-width:100%}a{color:#145568}.pagebreak{margin:35px 0}@media(max-width:700px){main{padding:24px}h1{font-size:30px}}@media print{body{background:white}main{padding:0}.pagebreak{break-after:page}figure,tr{break-inside:avoid}}'''
body=''.join(web).replace('<link href=','<a href=').replace('</link>','</a>')
(OUT/'churn_research_paper.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Behavioral Evidence for Customer Churn</title><style>'+css+'</style><main>'+body+'</main></html>',encoding='utf-8')

ledger={
 'dataset':{'rows':len(raw),'churned':int(raw.Churn.sum()),'duplicate_rows':int(raw.duplicated().sum()),
            'full_predictor_profiles_with_different_labels':full_profile_conflicts,'age_values':sorted(raw.Age.unique().tolist())},
 'verified_empirical_claims':{
  'complaint_churn_rate':{'numerator':int(yes.churned),'denominator':int(yes.n),'value':float(yes.rate)},
  'silent_share_of_churners':{'numerator':a['silent_churners'],'denominator':a['churned'],'value':silent_share},
  'operational_auc':float(main.auc),'complaint_ablation':ablation,'reduced_profile_sensitivity':reduced_audit,
  'failure_reversal':'Descriptive directions persist; held-out within-usage intervals include zero'},
 'unsupported_claims_excluded':['Causal psychological mechanisms','AUC as classification accuracy',
  'Generalizable deployment performance','Measured retention benefit','Comparative Claude hallucination rate',
  'Data-imposed SaaS performance ceiling'],
 'ai_assistance':'Code, exploratory analysis and drafting assisted by AI; no Claude evaluation performed',
 'source_sha256':a['sha256']}
(OUT/'claims_audit.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')

notes='''<h1>Explaining the churn research</h1>
<h2>A short opening explanation</h2><p>Our original project predicted which customers might leave. We extended it to examine patterns that could help explain churn, using complaints, call failures and usage. We selected a dataset with a documented gap between the observed behavior and the churn outcome. We found that complaints matter, but most churners had no recorded complaint. We also found that aggregate failure counts can hide a relationship that becomes visible when we compare similar usage groups. These are observed patterns, not proof of customer psychology.</p>
<h2>Why this dataset</h2><p>It has operational variables relevant to our question, a documented source, a reusable license and enough churn outcomes for a useful exploratory study. It has weaknesses: repeated rows, coarse age values, inconsistent charge documentation, no direct psychological measures and limited evidence about whether it represents other customers. We do not call it universally high quality simply because the model scores well.</p>
<h2>What is new</h2><p>The contribution is the combination of subgroup analysis, adjustment, feature removal, uncertainty and validation that keeps identical profiles together. The most interesting finding is the aggregation reversal for failures and usage. We are not claiming that no previous researcher has studied complaints, silent churn or Simpson-type patterns.</p>
<h2>What 0 968 AUC means</h2><p>The model generally ranks a randomly selected churn outcome above a randomly selected non-churn outcome in the held-out sample. AUC is not the percentage of customers classified correctly. At the chosen threshold, the model detected 74 of 102 churn outcomes and missed 28.</p>
<h2>Did we discover psychological reasons</h2><p>No direct psychological causes were measured. Frustration, perceived value, trust and switching barriers are possible interpretations supported by related literature. We need prospective surveys, event timing and intervention studies to test them. A customer staying does not prove satisfaction, and a customer leaving does not prove frustration.</p>
<h2>Is the failure reversal confirmed</h2><p>It is a clear descriptive pattern at the chosen cutoffs. Its direction persists in the holdout, but the smaller within-usage holdout intervals include zero. We therefore present it as a hypothesis-generating finding rather than independent confirmation of a causal effect.</p>
<h2>How we controlled AI hallucination risk</h2><p>We tied numbers to executed calculations, preserved source files and predictions, checked cited sources and separated observed facts from interpretations. We corrected earlier unsupported claims about Telco performance. We used Anthropic guidance as a reference on reliability practices; we did not run a comparison against Claude or invent such a result.</p>
<h2>What a company can use now</h2><p>The study suggests investigation priorities: review complaint handling, examine low-usage customers outside the complaint queue and interpret failures relative to usage. It does not establish how much a campaign would reduce churn or earn. A provider would need local validation and a controlled intervention test before making those claims.</p>'''
(OUT/'explanation_notes.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Explaining the churn research</title><style>'+css+'</style><main>'+notes+'</main></html>',encoding='utf-8')
print(pdf)
print('Built paper, browser version, explanation notes and claim audit.')
