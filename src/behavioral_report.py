"""Render a self-contained research report from computed results."""
import base64
from html import escape
import pandas as pd


def render_report(out, a, segments, odds, interactions, sensitivity, models, cv, delta, contrast):
    def table(frame):
        formatters = {c: (lambda x: f'{x:.2e}' if x < .001 else f'{x:.4f}')
                      for c in ['p', 'q_bh'] if c in frame}
        return '<div class="table">' + frame.to_html(index=False, border=0,
            formatters=formatters, float_format=lambda x: f'{x:.4f}') + '</div>'

    def chart(name, caption):
        data = base64.b64encode((out/name).read_bytes()).decode()
        return f'<figure><img src="data:image/png;base64,{data}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'

    def rates(grouping, sample='All records'):
        t = segments[(segments['sample'] == sample) & (segments.grouping == grouping)].copy()
        t['Churn %'] = t.rate * 100
        t['95% Wilson interval'] = [f'{lo*100:.1f}% to {hi*100:.1f}%' for lo,hi in zip(t.lower,t.upper)]
        return t[['group','n','churned','Churn %','95% Wilson interval']]

    complaint = odds.set_index('term').loc['complaint']
    dedup = sensitivity.set_index('term').loc['complaint']
    silent_share = a['silent_churners']/a['churned']
    main = models.set_index('model').loc['XGBoost operational']
    raw = segments[(segments['sample']=='All records') & (segments.grouping=='Complaint')].set_index('group')
    yes, no = raw.loc['Recorded complaint'], raw.loc['No recorded complaint']
    cv_summary = cv.groupby('model', sort=False).agg(cv_auc_mean=('auc','mean'), cv_auc_sd=('auc','std'),
                                                    cv_ap_mean=('average_precision','mean')).reset_index()
    failure_contrasts = pd.read_csv(out/'failure_exposure_contrasts.csv')
    association_sensitivity = pd.read_csv(out/'association_sensitivity.csv')
    import json
    reduced_audit = json.loads((out/'reduced_profile_sensitivity.json').read_text())
    sources = '''<ol>
    <li id="s1"><a href="https://doi.org/10.24432/C5JW3Z">UCI Machine Learning Repository. Iranian Churn (2020).</a> Dataset and documentation. CC BY 4.0. Retrieved November 28, 2026.</li>
    <li id="s2"><a href="https://doi.org/10.1016/j.telpol.2015.05.002">Garin-Munoz, Perez-Amaral, Gijon &amp; Lopez (2016). Consumer complaint behaviour in telecommunications: The case of mobile phone users in Spain.</a> Telecommunications Policy, 40(8), 804-820. Survey research on complaint decisions and satisfaction. Used for theoretical framing, not validation of this dataset.</li>
    <li id="s3"><a href="https://doi.org/10.1108/JSM-12-2014-0408">Inertia in services: causes and consequences for switching (2017).</a> Journal of Services Marketing, 31(6), 485-498. Distinguishes switching intentions from actual behavior.</li>
    <li id="s4"><a href="https://doi.org/10.1108/JSTP-02-2017-0035">The impact of switching costs on customer complaint behavior and service recovery evaluation (2018).</a> Journal of Service Theory and Practice, 28(4), 458-483. Supports examining complaint response and recovery as distinct processes.</li>
    <li id="s5"><a href="https://arxiv.org/abs/2007.04131">Molnar et al. (2021 version). General Pitfalls of Model-Agnostic Interpretation Methods for Machine Learning Models.</a> Explains why feature importance, correlated predictors, and predictive explanations need careful interpretation.</li>
    <li id="s6"><a href="https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113?hlmlt=VT">IBM Samples Team (2019). Telco customer churn (11.1.3+).</a> Describes the enhanced Telco data as a fictional-company sample. Considered during dataset selection.</li>
    </ol>'''
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Beyond prediction: complaints, engagement, and churn</title>
    <style>
    :root{{color-scheme:light}}body{{margin:0;background:#f4f6f8;color:#203149;font:17px/1.65 system-ui,sans-serif}}
    main{{max-width:1080px;margin:auto;padding:48px 32px;background:white}}
    h1{{font-size:42px;line-height:1.15;max-width:900px}}h2{{font-size:28px;margin-top:48px;border-top:1px solid #dce4e9;padding-top:24px}}
    h3{{font-size:21px;margin-top:30px}}a{{color:#086f78}}.eyebrow{{color:#087d80;font-weight:700;letter-spacing:1px}}
    .lead{{font-size:21px}}.note{{background:#edf5f5;padding:18px 22px;border-left:4px solid #167c80}}
    .cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:28px 0}}.card{{padding:18px;background:#edf3f6;border-radius:8px}}
    .card strong{{display:block;font-size:31px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;border-bottom:1px solid #dce4e9;padding:9px 12px;vertical-align:top}}
    th{{background:#edf3f6}}.table{{overflow-x:auto;margin:20px 0}}figure{{margin:30px 0}}img{{max-width:100%;height:auto}}
    figcaption,.small{{font-size:14px;color:#526478}}code{{background:#edf3f6;padding:2px 5px}}li{{margin:8px 0}}
    @media(max-width:700px){{main{{padding:24px 18px}}h1{{font-size:31px}}.cards{{grid-template-columns:1fr}}}}
    @media print{{body{{background:white}}main{{padding:0}}h2{{break-after:avoid}}figure, tr{{break-inside:avoid}}}}
    </style></head><body><main>
    <p class="eyebrow">CUSTOMER CHURN RESEARCH EXTENSION · NOVEMBER 28, 2026</p>
    <h1>Beyond prediction: complaints, engagement, and customer churn</h1>
    <p><a href="../final_submission/churn_research_paper.html">Read the final submission narrative</a> or <a href="../final_submission/churn_research_paper.pdf">open the final PDF</a>. This page provides the detailed exploratory results.</p>
    <p class="lead">An exploratory study of whether recorded service friction and usage patterns help explain who leaves, who stays, and who leaves without a recorded complaint.</p>
    <p class="note"><strong>Main result:</strong> Recorded complaints are strongly associated with later churn, yet {silent_share:.1%} of churners have no recorded complaint. A complaint-only retention strategy would therefore miss a substantial part of observed attrition. The data support these behavioral patterns; they do not directly measure frustration, trust, satisfaction, or habit.</p>
    <div class="cards"><div class="card"><strong>{a['rows']:,}</strong>source records</div><div class="card"><strong>{a['churned']:,}</strong>churn outcomes ({a['churned']/a['rows']:.1%})</div><div class="card"><strong>{a['exact_duplicate_rows']}</strong>exact duplicate rows audited</div></div>

    <h2>1. Research contribution and dataset choice</h2>
    <p>The original project predicts churn across three domains and explains model scores with SHAP. This extension asks a different question: <strong>what competing behavioral explanations are consistent with the observed patterns?</strong> It adds grouped validation, adjusted associations, interaction tests, feature-removal experiments, and a measurement plan for psychological mechanisms.</p>
    <p>UCI's Iranian Churn data were selected because the provider describes company records with complaints, call failures, usage and tariff information. The documentation places predictors in an earlier observation window than the outcome. These operational measures support a study of service friction and disengagement <a href="#s1">[1]</a>. The richer IBM sample offers satisfaction and reason fields, but IBM explicitly describes that sample as fictional <a href="#s6">[6]</a>. Adding those fields would not establish real psychological mechanisms.</p>
    <p>This is one company's observational sample, not a representative survey of all telecom customers. There are no validated psychological scales, complaint-resolution histories, competitor offers or individual event timestamps. Lower aggregate usage is not evidence of a within-person decline.</p>

    <h2>2. Questions and rival explanations</h2>
    <div class="table"><table><tr><th>Question</th><th>Candidate explanation</th><th>Rival explanation / missing evidence</th></tr>
    <tr><td>Do complaints identify risk beyond usage?</td><td>Service friction may precede departure.</td><td>Complaints may capture already formed cancellation intent or severe faults. Resolution, severity and precise dates are absent.</td></tr>
    <tr><td>Why do customers leave without complaining?</td><td>Disengagement, low expected benefit from complaining, or attractive alternatives.</td><td>A missing complaint record does not prove no dissatisfaction or no contact through another channel.</td></tr>
    <tr><td>Does high usage protect complaining customers?</td><td>Habit or reliance could coexist with dissatisfaction.</td><td>High usage may expose users to more failures; it is not a direct habit or dependence scale.</td></tr>
    <tr><td>Are raw failure counts misleading?</td><td>Customers who use the service more have more opportunities for failure.</td><td>Fault severity and network conditions may differ; aggregate totals cannot identify a causal pathway.</td></tr>
    <tr><td>Why is contractual retention different?</td><td>Switching costs or commitment may discourage departure.</td><td>Selection into plans, prices and customer needs may explain the difference.</td></tr></table></div>
    <p>Telecom complaint research motivates separating the decision to complain from satisfaction <a href="#s2">[2]</a>. Inertia research distinguishes intention from observed switching <a href="#s3">[3]</a>. Work on switching costs and service recovery motivates collecting resolution quality rather than equating every complaint with failed recovery <a href="#s4">[4]</a>. These sources motivate hypotheses; they do not prove the mechanisms in this sample.</p>

    <h2>3. Data audit and analysis design</h2>
    <ul><li>No missing cells. There are {a['exact_duplicate_rows']} repeated full rows and {a['unique_operational_profiles']:,} distinct operational predictor profiles. Repeated profiles may be distinct customers with equal recorded attributes; identity cannot be reconstructed.</li>
    <li>All equal operational profiles are kept in the same split, without using outcome labels to form groups. Development: {a['train_rows']:,} records. Holdout: {a['test_rows']:,} records. Profile overlap: {a['overlapping_profiles']}. {a['profiles_with_conflicting_outcomes']} profiles contain different outcomes.</li>
    <li>Grouped five-fold CV occurs only inside development data. Four fixed model specifications are reported; no holdout-driven hyperparameter search or winner-based retuning is performed. F1, precision and recall use threshold 0.5.</li>
    <li>Usage groups use the development median of {a['usage_cutoff_seconds']:,.0f} call seconds: lower usage includes equality. High failure count means at least {a['high_failure_cutoff']:.0f} failures, the development 75th percentile. Neither threshold is optimized against churn.</li>
    <li>Main predictors exclude Status, Customer Value and Age Group. Status is a documented earlier-window activity measure, not proven leakage, but is a close disengagement proxy; a separate model adds it. Customer Value is a derived business measure, and Age Group duplicates age information.</li>
    <li>The source describes charge as an ordinal band; {a['charge_values_outside_documented_0_9']} rows exceed its documented upper bound. Original values are preserved and the discrepancy is disclosed. These are not currency amounts or validated price-burden measures.</li>
    <li>The logistic association model uses log(1+x) for failures, call seconds, SMS and distinct numbers, tenure in years, age in decades, charge band and tariff type. Cluster-robust intervals account for repeated operational profiles. Main coefficient p-values use Benjamini-Hochberg correction as one family; the two interaction tests form another family.</li>
    <li>Model AUC and the complaint risk difference use {a['bootstrap_replicates']:,} resamples of whole profiles. AUC intervals condition on the fitted model and do not include retraining uncertainty. Segment Wilson intervals are descriptive and do not correct for duplicated profiles; deduplicated tables and cluster-based contrasts are supplied.</li>
    </ul>
    <p class="note">Exploratory status: basic complaint, tariff and status summaries were inspected before the analysis specification was written. The holdout is an internal model-validation split, not an untouched confirmatory study for every hypothesis. No causal effect or population-wide psychological conclusion is claimed.</p>

    <h2>4. Findings</h2>
    <h3>4.1 Complaints are a strong warning signal, but silence is common</h3>
    <p>Churn occurred in {int(yes.churned)}/{int(yes.n)} records with a complaint ({yes.rate:.1%}), compared with {int(no.churned)}/{int(no.n)} without one ({no.rate:.1%}). The unadjusted risk difference is {contrast['complaint_risk_difference']*100:.1f} percentage points (95% profile-bootstrap interval: {contrast['lower']*100:.1f} to {contrast['upper']*100:.1f}).</p>
    {table(rates('Complaint'))}
    <p>After adjusting for measured attributes, the complaint odds ratio is {complaint.odds_ratio:.2f} (95% cluster-robust interval {complaint.lower:.2f} to {complaint.upper:.2f}). An odds ratio is not a risk ratio and must not be read as a multiplier of churn probability. Removing exact duplicate rows gives an adjusted odds ratio of {dedup.odds_ratio:.2f} ({dedup.lower:.2f} to {dedup.upper:.2f}).</p>
    <p><strong>Important counterpoint:</strong> {a['silent_churners']}/{a['churned']} churners ({silent_share:.1%}) had no recorded complaint. Their absence from a complaint queue would not make them low risk. Calling this group “silent churn” is an operational description, not evidence that they felt a particular emotion.</p>
    <h3>4.2 Separate usage from complaint behavior</h3>
    {chart('complaints_usage.png','Full-sample segment rates. Error bars are descriptive Wilson intervals; labels show churn outcomes / records. Groups use a development-only usage cutoff.')}
    {table(rates('Complaint and usage'))}
    <p>The same fixed definitions give the following holdout results. Small subgroups and wide intervals should limit any interpretation of differences between groups.</p>
    {table(rates('Complaint and usage','Holdout'))}
    <p>These patterns can motivate questions about perceived value, reliance and service friction. They cannot establish that high usage represents satisfaction or that low usage represents boredom. Customer interviews and repeated usage measurements would distinguish these explanations.</p>
    <h3>4.3 Check whether failures reflect exposure to the service</h3>
    {chart('failure_usage.png','Full-sample churn rates reverse direction after stratifying by usage. Error bars are descriptive Wilson intervals, not causal-effect intervals.')}
    {table(rates('Failure exposure'))}
    {table(rates('Failure count and usage'))}
    <p><strong>An unexpected reversal:</strong> in the complete sample, the high-failure group has slightly lower churn overall, but higher churn within both usage strata. This is a Simpson-type aggregation reversal for these thresholds: the composition of the usage groups masks the within-group association. It is a descriptive pattern, not proof of a causal effect or a newly discovered general law.</p>
    <p>Failure totals mix service quality with how often customers have an opportunity to experience a failure. The adjusted model estimates the association with failures while including usage and other recorded attributes. Neither an aggregate correlation nor a changed regression coefficient proves that failures cause churn. The following risk differences are high minus lower failure count; multiply by 100 for percentage points. Intervals resample whole profiles, are pointwise rather than multiplicity-adjusted, and expose uncertainty in the smaller holdout strata.</p>
    {table(failure_contrasts)}
    <p>This reversal was noticed after the initial exploratory analysis. Its follow-up comparisons are not preregistered tests. The directions persist in the holdout, but both within-usage holdout intervals include zero. The higher-usage interval also includes zero after duplicate removal. Thus the descriptive reversal is a useful hypothesis-generating result, not strong independent confirmation of each subgroup difference.</p>
    <h3>4.4 Contract type and activity status need careful interpretation</h3>
    {table(rates('Plan'))}
    {table(rates('Activity status'))}
    <p>Contractual customers contribute few churn events, so plan comparisons are imprecise and vulnerable to customer selection. Do not infer that forcing a contract would retain a given customer. The activity-status contrast describes an earlier recorded state, not a verified psychological disengagement process.</p>
    <h3>4.5 Adjusted associations and interactions</h3>
    {chart('adjusted_associations.png','Odds ratios from the main logistic association model. These are observational associations and depend on the stated functional form and adjustment set.')}
    {table(odds)}
    <p>For log-transformed features, one unit means an e-fold increase in (1+x). Tenure is per year, age per decade, charge per ordinal band, and binary coefficients compare 1 versus 0. Correlated usage features can make individual coefficients unstable. There is no causal adjustment guarantee.</p>
    {table(interactions)}
    <p>The interaction coefficients test whether the log-odds association changes with centered log usage. A q-value below 0.05 is exploratory evidence under this model, not proof of a psychological mechanism. No significant result is required for the study to be informative.</p>
    <p>The complaint coefficient remains an association when activity status is included. Conditioning on status may remove part of a genuine behavioral pathway or introduce bias; this is a specification sensitivity check, not a privileged causal estimate. The following table also checks duplicate removal and exclusion of the undocumented charge values.</p>
    {table(association_sensitivity[association_sensitivity.term.isin(['complaint','log_failures'])])}

    <h2>5. Does complaint information improve prediction?</h2>
    {chart('model_comparison.png','Identical holdout records for all four models; intervals resample operational profiles. Fixed settings are retained regardless of which model performs best.')}
    {table(models)}
    <p>Holdout churn prevalence is {a['test_churn_rate']:.1%}, the reference level for average precision. The operational XGBoost has ROC-AUC {main.auc:.3f}. Removing the complaint variable changes AUC by {delta['auc_delta']:.3f} in favor of the full operational model (paired 95% interval {delta['lower']:.3f} to {delta['upper']:.3f}). This tests incremental predictive information, not the effect of eliminating complaints.</p>
    <p>A final audit found {reduced_audit['overlapping_reduced_profiles']} profiles that overlap across train and test only when the complaint feature is removed. Excluding the {reduced_audit['excluded_test_records']} affected test records leaves {reduced_audit['retained_test_records']} records. On that subset, the paired AUC difference is {reduced_audit['auc_delta']:.3f} (95% interval {reduced_audit['delta_lower']:.3f} to {reduced_audit['delta_upper']:.3f}). Models were not refitted; the main model's ten-feature profiles remain disjoint throughout.</p>
    {table(cv_summary)}
    <p>CV SD describes fold variation; it is not a confidence interval. Brier scores describe squared probability error on this split, not proof of calibration in deployment. The saved permutation analysis reports AUC drops over repeated shuffles; correlated features can substitute for each other, so those values are model diagnostics rather than causal rankings <a href="#s5">[5]</a>.</p>

    <h2>6. Psychological interpretations to investigate next</h2>
    <div class="table"><table><tr><th>Candidate mechanism</th><th>Evidence here</th><th>Needed to test the mechanism</th></tr>
    <tr><td>Frustration and loss of trust</td><td>Complaint-associated risk after measured adjustment.</td><td>Failure and complaint timestamps; resolution quality; repeated trust and satisfaction scales collected before churn.</td></tr>
    <tr><td>Low perceived value</td><td>Usage and charge information permit rough descriptive comparisons only.</td><td>Actual bills, plan allowances, perceived value ratings and competitor offers. The charge band cannot establish affordability.</td></tr>
    <tr><td>Habit or switching barriers</td><td>Some customers remain, including those with low usage or complaints; tariff types differ.</td><td>Perceived switching effort, habit measures, contract end dates and fees. Staying alone does not establish loyalty.</td></tr>
    <tr><td>Withdrawal without voice</td><td>A substantial share of churners have no recorded complaint.</td><td>Exit interviews, channel-complete contact logs and monthly usage paths. Absence of a complaint may reflect missing reporting.</td></tr>
    </table></div>
    <p>A feasible follow-up is to invite samples from all four complaint/usage groups to a short survey, collect pre-churn satisfaction, trust, perceived value and switching-effort measures using validated instruments, then observe later churn. Link only consented responses and record nonresponse rates. Exit interviews can add detail but have recall and selection bias.</p>
    <p>For an intervention study, randomize an enhanced follow-up process among eligible complaining customers while maintaining standard support for everyone. Prespecify churn and complaint-resolution outcomes, estimate sample size from a meaningful effect and baseline rate, and evaluate actual randomized outcomes. A changed model prediction is not evidence of a retention benefit.</p>

    <h2>7. Limitations and professor-facing conclusion</h2>
    <p>The data are observational, aggregated, and from a single provider. Missing variables include service-recovery quality, competitor offers, switching fees, and validated psychological measures. There are no individual dates to independently audit temporal ordering, no randomized intervention and no external validation cohort. Repeated profiles are controlled across splits but customer identities remain unknown. Subgroup definitions and analyses are exploratory; model specification and unmeasured confounding remain material limitations.</p>
    <p><strong>Defensible conclusion:</strong> This extension finds two operationally distinct patterns: elevated churn among customers with recorded complaints, and substantial attrition among customers without complaints. Usage-stratified analysis, duplicate-aware evaluation, adjusted associations and ablation tests make the evidence more informative than a feature ranking alone. Frustration, low perceived value and switching barriers are plausible explanations requiring direct measurement; they are not discoveries established by these records.</p>
    <p>The proposed contribution is a reproducible exploratory study and a stronger research design. It is not a claim to have discovered a previously unknown psychological law.</p>

    <h2>8. Reproduce and inspect</h2>
    <p>From the repository root, use the pinned research environment and run <code>python -m src.behavioral_research</code>. The program downloads the original CSV if absent and regenerates this report, charts, split indices, model, per-record holdout predictions and all numerical tables. Existing three-dataset models and reports are not overwritten.</p>
    <p class="small">Raw CSV SHA-256: <code>{a['sha256']}</code><br>Random seeds: 42 (holdout, models, bootstrap); 7 (development CV). Software versions and the source audit are saved in <code>provenance_and_audit.json</code>. Development and holdout feature-profile overlap is checked programmatically.</p>
    <h2>References</h2>{sources}
    </main></body></html>'''
    (out/'research_report.html').write_text(html, encoding='utf-8')
