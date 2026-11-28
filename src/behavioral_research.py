"""Reproducible, exploratory behavioral churn study. Run: python -m src.behavioral_research."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import urllib.request
import zipfile
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from xgboost import XGBClassifier

from .config import ROOT

SOURCE = 'https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset'
DOWNLOAD = 'https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip'
EXPECTED_SHA256 = '90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1'
RAW = ROOT / 'data/raw/iranian_churn/iranian_churn.csv'
OUT = ROOT / 'reports/behavioral_research'
# Age Group duplicates Age's information. Status and calculated Customer Value
# are excluded from the main model to keep the operational interpretation clear.
FEATURES = ['Call Failure', 'Complains', 'Subscription Length', 'Charge Amount',
            'Seconds of Use', 'Frequency of use', 'Frequency of SMS',
            'Distinct Called Numbers', 'Tariff Plan', 'Age']


def load_data(path=RAW):
    if not path.exists():
        data = urllib.request.urlopen(DOWNLOAD, timeout=60).read()
        archive = zipfile.ZipFile(io.BytesIO(data))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read('Customer Churn.csv'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Raw source checksum changed; review the dataset before updating the expected hash')
    df = pd.read_csv(path)
    df.columns = [' '.join(c.split()) for c in df.columns]
    if not set(FEATURES + ['Churn', 'Status', 'Customer Value']).issubset(df):
        raise ValueError('Unexpected UCI schema')
    if df.isna().any().any() or not set(df.Churn.unique()) <= {0, 1}:
        raise ValueError('Missing data or invalid outcome; inspect source before running')
    # No labels enter grouping. Equal operational feature profiles stay together,
    # including rows that disagree on outcome or excluded metadata.
    groups = pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()
    return df, groups


def split_data(df, groups):
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    train, test = next(splitter.split(df[FEATURES], df.Churn, groups))
    if set(groups[train]) & set(groups[test]):
        raise AssertionError('Profile leakage across holdout boundary')
    return train, test


def group_indices(groups):
    codes, unique = pd.factorize(groups)
    return [np.flatnonzero(codes == i) for i in range(len(unique))]


def bootstrap_interval(y, groups, statistic, repeats=1000):
    """Percentile interval from resampling whole feature-profile clusters."""
    rng = np.random.default_rng(42)
    members = group_indices(groups)
    values = []
    for _ in range(repeats):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        value = statistic(idx)
        if np.isfinite(value):
            values.append(value)
    if len(values) < repeats * .9:
        raise ValueError('Too many undefined bootstrap replicates')
    return np.quantile(values, [.025, .975]).tolist()


def summarize_groups(df, column, sample):
    rows = []
    for label, sub in df.groupby(column, observed=True):
        n, events = len(sub), int(sub.Churn.sum())
        lo, hi = proportion_confint(events, n, method='wilson')
        rows.append(dict(sample=sample, grouping=column, group=str(label), n=n,
                         churned=events, rate=events/n, lower=lo, upper=hi))
    return rows


def segment_data(df, usage_cutoff, failures_cutoff):
    d = df.copy()
    d['Complaint'] = d.Complains.map({0: 'No recorded complaint', 1: 'Recorded complaint'})
    d['Usage'] = np.where(d['Seconds of Use'] <= usage_cutoff, 'Lower usage', 'Higher usage')
    d['Complaint and usage'] = d.Complaint + ' / ' + d.Usage
    d['Plan'] = d['Tariff Plan'].map({1: 'Pay as you go', 2: 'Contractual'})
    d['Failure exposure'] = np.where(d['Call Failure'] >= failures_cutoff,
                                    'High failure count', 'Lower failure count')
    d['Failure count and usage'] = d['Failure exposure'] + ' / ' + d.Usage
    d['Activity status'] = d.Status.map({1: 'Active', 2: 'Non-active'})
    d['Complaint and status'] = d.Complaint + ' / ' + d['Activity status']
    return d


def infer_associations(df, groups, include_status=False):
    """Cluster-robust adjusted associations, not causal effects."""
    d = pd.DataFrame({
        'churn': df.Churn, 'complaint': df.Complains,
        'log_failures': np.log1p(df['Call Failure']),
        'log_use': np.log1p(df['Seconds of Use']),
        'log_sms': np.log1p(df['Frequency of SMS']),
        'log_contacts': np.log1p(df['Distinct Called Numbers']),
        'tenure_years': df['Subscription Length']/12,
        'charge_band': df['Charge Amount'],
        'contractual': (df['Tariff Plan'] == 2).astype(int),
        'age_decades': df.Age/10,
    })
    formula = ('churn ~ complaint + log_failures + log_use + log_sms + log_contacts '
               '+ tenure_years + charge_band + contractual + age_decades')
    if include_status:
        d['nonactive'] = (df.Status == 2).astype(int)
        formula += ' + nonactive'
    model = smf.glm(formula, d, family=sm.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': groups})
    if not model.converged:
        raise RuntimeError('Association model did not converge')
    ci = model.conf_int()
    odds = pd.DataFrame({'term': model.params.index, 'odds_ratio': np.exp(model.params),
                         'lower': np.exp(ci[0]), 'upper': np.exp(ci[1]),
                         'p': model.pvalues}).reset_index(drop=True)
    odds = odds[odds.term != 'Intercept'].copy()
    odds['q_bh'] = multipletests(odds.p, method='fdr_bh')[1]
    # Prespecified exploratory interactions. Center log usage so the complaint
    # coefficient is evaluated at typical usage instead of zero usage.
    d.log_use = d.log_use - d.log_use.mean()
    interaction = smf.glm(formula + ' + complaint:log_use + log_failures:log_use',
                          d, family=sm.families.Binomial()).fit(
                              cov_type='cluster', cov_kwds={'groups': groups})
    if not interaction.converged:
        raise RuntimeError('Interaction model did not converge')
    terms = ['complaint:log_use', 'log_failures:log_use']
    ints = pd.DataFrame({'term': terms, 'coefficient': interaction.params[terms].values,
                         'p': interaction.pvalues[terms].values})
    ints['q_bh'] = multipletests(ints.p, method='fdr_bh')[1]
    return odds, ints


def model_metrics(y, p):
    return {'auc': roc_auc_score(y, p), 'average_precision': average_precision_score(y, p),
            'f1_at_0_5': f1_score(y, p >= .5, zero_division=0),
            'precision_at_0_5': precision_score(y, p >= .5, zero_division=0),
            'recall_at_0_5': recall_score(y, p >= .5, zero_division=0),
            'brier': brier_score_loss(y, p)}


def audit_reduced_profiles(df, train, test, predictions, repeats=1000):
    """Check ablation representation overlap and evaluate an unaffected subset.

    This is a sensitivity analysis of fixed fitted models, not a new holdout or
    an estimate of the effect of removing complaints in the real world.
    """
    columns = [c for c in FEATURES if c != 'Complains']
    reduced = pd.util.hash_pandas_object(df[columns], index=False).to_numpy()
    overlap = set(reduced[train]) & set(reduced[test])
    keep = ~np.isin(reduced[test], list(overlap))
    assert not set(reduced[train]) & set(reduced[test][keep])
    y = df.Churn.iloc[test].to_numpy()[keep]
    p = np.asarray(predictions['XGBoost operational'])[keep]
    q = np.asarray(predictions['XGBoost without complaints'])[keep]
    bounds = bootstrap_interval(y, reduced[test][keep], lambda i:
        roc_auc_score(y[i], p[i])-roc_auc_score(y[i], q[i])
        if len(np.unique(y[i])) == 2 else np.nan, repeats)
    result = {'overlapping_reduced_profiles': len(overlap),
        'excluded_test_records': int((~keep).sum()), 'retained_test_records': int(keep.sum()),
        'retained_churn_outcomes': int(y.sum()),
        'operational_auc': float(roc_auc_score(y,p)),
        'without_complaints_auc': float(roc_auc_score(y,q)),
        'auc_delta': float(roc_auc_score(y,p)-roc_auc_score(y,q)),
        'delta_lower': bounds[0], 'delta_upper': bounds[1]}
    (OUT/'reduced_profile_sensitivity.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def fit_models(df, groups, train, test, repeats):
    xgb = XGBClassifier(n_estimators=350, max_depth=3, learning_rate=.04,
                        subsample=.85, colsample_bytree=.9, min_child_weight=5,
                        reg_lambda=3, tree_method='hist', eval_metric='logloss',
                        random_state=42, n_jobs=4)
    specs = {
        'Logistic baseline': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), FEATURES),
        'XGBoost operational': (xgb, FEATURES),
        'XGBoost without complaints': (xgb, [c for c in FEATURES if c != 'Complains']),
        'XGBoost with status': (xgb, FEATURES + ['Status']),
    }
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=7)
    folds = list(cv.split(df.iloc[train], df.Churn.iloc[train], groups[train]))
    rows, cv_rows, predictions = [], [], {}
    for name, (estimator, columns) in specs.items():
        print('Fitting', name, flush=True)
        for fold, (tr, va) in enumerate(folds):
            a, b = train[tr], train[va]
            assert not set(groups[a]) & set(groups[b])
            fitted = clone(estimator).fit(df.iloc[a][columns], df.Churn.iloc[a])
            p = fitted.predict_proba(df.iloc[b][columns])[:, 1]
            cv_rows.append({'model': name, 'fold': fold, **model_metrics(df.Churn.iloc[b], p)})
        fitted = clone(estimator).fit(df.iloc[train][columns], df.Churn.iloc[train])
        p = fitted.predict_proba(df.iloc[test][columns])[:, 1]
        y = df.Churn.iloc[test].to_numpy()
        lo, hi = bootstrap_interval(y, groups[test],
            lambda i: roc_auc_score(y[i], p[i]) if len(np.unique(y[i])) == 2 else np.nan, repeats)
        rows.append({'model': name, **model_metrics(y, p), 'auc_lower': lo, 'auc_upper': hi})
        predictions[name] = p
        if name == 'XGBoost operational':
            joblib.dump(fitted, OUT/'iranian_operational_xgb.joblib')
            importance = permutation_importance(fitted, df.iloc[test][columns], y,
                scoring='roc_auc', n_repeats=20, random_state=42, n_jobs=1)
            pd.DataFrame({'feature': columns, 'auc_drop': importance.importances_mean,
                          'shuffle_sd': importance.importances_std}).sort_values(
                              'auc_drop', ascending=False).to_csv(OUT/'permutation_importance.csv', index=False)
    p_main = predictions['XGBoost operational']
    p_without = predictions['XGBoost without complaints']
    y = df.Churn.iloc[test].to_numpy()
    delta = roc_auc_score(y, p_main) - roc_auc_score(y, p_without)
    ci = bootstrap_interval(y, groups[test], lambda i:
        roc_auc_score(y[i], p_main[i])-roc_auc_score(y[i], p_without[i])
        if len(np.unique(y[i])) == 2 else np.nan, repeats)
    pd.DataFrame({'source_row': test, 'churn': y, **predictions}).to_csv(OUT/'holdout_predictions.csv', index=False)
    audit_reduced_profiles(df, train, test, predictions, repeats)
    return pd.DataFrame(rows), pd.DataFrame(cv_rows), {'auc_delta': delta, 'lower': ci[0], 'upper': ci[1]}


def plot_results(segments, odds, models):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    view = segments[(segments['sample'] == 'All records') &
                    (segments.grouping == 'Complaint and usage')].copy().iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 5.2), layout='constrained')
    ax.barh(view.group, view.rate * 100, color=['#167c80' if 'No recorded' in s else '#bc5737' for s in view.group])
    ax.errorbar(view.rate*100, view.group, xerr=np.array([view.rate-view.lower, view.upper-view.rate])*100,
                fmt='none', color='#24354b', capsize=4)
    for i, r in enumerate(view.itertuples()):
        ax.text(r.upper*100+2, i, f'{r.churned}/{r.n}', va='center', fontsize=10)
    ax.set(xlabel='Observed churn (%)', xlim=(0, 113), title='Complaint signals differ from usage signals')
    fig.savefig(OUT/'complaints_usage.png', dpi=170)
    plt.close(fig)
    view = odds.sort_values('odds_ratio')
    fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
    ax.errorbar(view.odds_ratio, view.term,
                xerr=[view.odds_ratio-view.lower, view.upper-view.odds_ratio],
                fmt='o', color='#167c80', capsize=4)
    ax.axvline(1, linestyle='--', color='#9a9a9a')
    ax.set(xscale='log', xlabel='Adjusted odds ratio (log axis), 95% cluster-robust interval',
           title='Associations after adjustment for measured attributes')
    fig.savefig(OUT/'adjusted_associations.png', dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.errorbar(models.auc, models.model, xerr=[models.auc-models.auc_lower, models.auc_upper-models.auc],
                fmt='o', capsize=4, color='#167c80')
    ax.set(xlim=(.5,1), xlabel='Holdout ROC-AUC, 95% profile-bootstrap interval',
           title='Prediction under a split that keeps identical profiles together')
    fig.savefig(OUT/'model_comparison.png', dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
    full = segments[segments['sample'] == 'All records']
    for offset, label, color in [(-.19, 'Lower failure count', '#167c80'),
                                  (.19, 'High failure count', '#bc5737')]:
        rows = [full[(full.grouping == 'Failure exposure') & (full.group == label)].iloc[0]]
        for usage in ['Lower usage', 'Higher usage']:
            rows.append(full[(full.grouping == 'Failure count and usage') &
                             (full.group == label+' / '+usage)].iloc[0])
        rates = np.array([r.rate for r in rows])*100
        lower = np.array([r.lower for r in rows])*100
        upper = np.array([r.upper for r in rows])*100
        x = np.arange(3)+offset
        ax.bar(x, rates, width=.36, label=label, color=color)
        ax.errorbar(x, rates, yerr=[rates-lower, upper-rates], fmt='none', color='#203149', capsize=4)
        for j, r in enumerate(rows):
            ax.text(x[j], upper[j]+1, f'{r.rate:.1%}', ha='center', fontsize=10)
    ax.set(xticks=range(3), xticklabels=['All records', 'Lower usage', 'Higher usage'],
           ylabel='Observed churn (%)', ylim=(0, 61), title='Usage composition masks the association with call failures')
    ax.legend(loc='upper right', frameon=False)
    fig.savefig(OUT/'failure_usage.png', dpi=170)
    plt.close(fig)


def write_report(audit, segments, odds, interactions, sensitivity, models, cv, delta, contrast):
    from .behavioral_report import render_report
    render_report(OUT, audit, segments, odds, interactions, sensitivity, models, cv, delta, contrast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error('--bootstrap must be at least 100')
    OUT.mkdir(parents=True, exist_ok=True)
    df, groups = load_data()
    train, test = split_data(df, groups)
    np.savez(OUT/'split_iranian_grouped.npz', train_idx=train, test_idx=test, groups=groups)
    cutoff = float(df.iloc[train]['Seconds of Use'].median())
    failure_cutoff = float(df.iloc[train]['Call Failure'].quantile(.75))
    d = segment_data(df, cutoff, failure_cutoff)
    all_rows = []
    for sample, sub in [('All records', d), ('Development', d.iloc[train]),
                        ('Holdout', d.iloc[test]), ('Exact duplicates removed', d.loc[~df.duplicated()])]:
        for col in ['Complaint', 'Usage', 'Complaint and usage', 'Plan',
                    'Failure exposure', 'Failure count and usage', 'Activity status', 'Complaint and status']:
            all_rows += summarize_groups(sub, col, sample)
    segments = pd.DataFrame(all_rows)
    segments.to_csv(OUT/'segment_rates.csv', index=False)
    odds, interactions = infer_associations(df, groups)
    odds.to_csv(OUT/'adjusted_odds_ratios.csv', index=False)
    interactions.to_csv(OUT/'interaction_tests.csv', index=False)
    # Sensitivity of adjusted results to repeated profiles and the status proxy.
    keep = ~df.duplicated()
    sensitivity, _ = infer_associations(df.loc[keep], groups[keep])
    sensitivity.to_csv(OUT/'adjusted_odds_ratios_deduplicated.csv', index=False)
    status_odds, _ = infer_associations(df, groups, include_status=True)
    valid_charge = df['Charge Amount'] <= 9
    valid_odds, _ = infer_associations(df.loc[valid_charge], groups[valid_charge])
    pd.concat([odds.assign(specification='Main'),
               sensitivity.assign(specification='Exact duplicates removed'),
               status_odds.assign(specification='Activity status included'),
               valid_odds.assign(specification='Undocumented charge values excluded')],
              ignore_index=True).to_csv(OUT/'association_sensitivity.csv', index=False)
    # Exposure reversal is investigated after the first full-data summaries:
    # explicitly exploratory, with uncertainty and split-specific checks.
    failure_rows = []
    for sample, selected in [('All records', np.arange(len(df))), ('Holdout', test),
                             ('Exact duplicates removed', np.flatnonzero(keep))]:
        for usage in ['All usage', 'Lower usage', 'Higher usage']:
            idx = selected if usage == 'All usage' else selected[d.Usage.iloc[selected] == usage]
            sub = d.iloc[idx]
            high = (sub['Call Failure'].to_numpy() >= failure_cutoff)
            outcome = sub.Churn.to_numpy()
            def difference(i):
                return outcome[i][high[i]].mean()-outcome[i][~high[i]].mean() if high[i].any() and (~high[i]).any() else np.nan
            bounds = bootstrap_interval(outcome, groups[idx], difference, args.bootstrap)
            failure_rows.append({'sample':sample, 'usage':usage,
                'high_failure_n':int(high.sum()), 'lower_failure_n':int((~high).sum()),
                'risk_difference':float(difference(np.arange(len(sub)))),
                'lower':bounds[0], 'upper':bounds[1]})
    pd.DataFrame(failure_rows).to_csv(OUT/'failure_exposure_contrasts.csv', index=False)
    y, complain = df.Churn.to_numpy(), df.Complains.to_numpy().astype(bool)
    riskdiff = lambda i: y[i][complain[i]].mean() - y[i][~complain[i]].mean()
    ci = bootstrap_interval(y, groups, riskdiff, args.bootstrap)
    contrast = {'complaint_risk_difference': float(riskdiff(np.arange(len(df)))),
                'lower': ci[0], 'upper': ci[1]}
    audit = {
        'source_url': SOURCE, 'download_url': DOWNLOAD, 'doi': '10.24432/C5JW3Z',
        'license': 'CC BY 4.0', 'retrieved_on': '2026-11-28',
        'sha256': hashlib.sha256(RAW.read_bytes()).hexdigest(),
        'rows': len(df), 'columns': len(df.columns), 'churned': int(df.Churn.sum()),
        'missing_cells': int(df.isna().sum().sum()), 'exact_duplicate_rows': int(df.duplicated().sum()),
        'unique_operational_profiles': int(len(np.unique(groups))),
        'profiles_with_conflicting_outcomes': int(pd.DataFrame({'g':groups, 'y':y}).groupby('g').y.nunique().gt(1).sum()),
        'train_rows': len(train), 'test_rows': len(test),
        'train_churn_rate': float(df.Churn.iloc[train].mean()),
        'test_churn_rate': float(df.Churn.iloc[test].mean()),
        'overlapping_profiles': len(set(groups[train]) & set(groups[test])),
        'usage_cutoff_seconds': cutoff, 'high_failure_cutoff': failure_cutoff,
        'silent_churners': int(((df.Complains == 0) & (df.Churn == 1)).sum()),
        'charge_values_outside_documented_0_9': int((df['Charge Amount'] > 9).sum()),
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ['numpy','pandas','scipy','scikit-learn','statsmodels','xgboost','matplotlib','joblib']},
        'features': FEATURES, 'bootstrap_replicates': args.bootstrap,
    }
    (OUT/'provenance_and_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    models, cv, delta = fit_models(df, groups, train, test, args.bootstrap)
    models.to_csv(OUT/'model_metrics.csv', index=False)
    cv.to_csv(OUT/'development_cv.csv', index=False)
    (OUT/'contrasts.json').write_text(json.dumps({'complaint_difference':contrast,
        'paired_model_ablation':delta}, indent=2), encoding='utf-8')
    plot_results(segments, odds, models)
    write_report(audit, segments, odds, interactions, sensitivity, models, cv, delta, contrast)
    print(models.to_string(index=False))
    print('Report:', OUT/'research_report.html')


if __name__ == '__main__':
    main()
