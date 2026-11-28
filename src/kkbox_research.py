"""User-held-out KKBox prediction and descriptive mechanism checks."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score,
                             precision_recall_curve)
from sklearn.model_selection import train_test_split
from statsmodels.stats.proportion import proportion_confint
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/kkbox'
OUT = ROOT / 'reports/kkbox_research'


def split_users(frame):
    dev, test = train_test_split(np.arange(len(frame)), test_size=.2, random_state=42, stratify=frame.is_churn)
    train, valid = train_test_split(dev, test_size=.25, random_state=43, stratify=frame.is_churn.iloc[dev])
    assert not (set(train) & set(valid) or set(train) & set(test) or set(valid) & set(test))
    assert len(train) + len(valid) + len(test) == len(frame)
    return train, valid, test


def select_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-15)
    return float(thresholds[np.argmax(scores)])


def metrics(y, probabilities, threshold):
    predicted = probabilities >= threshold
    return {'roc_auc': roc_auc_score(y, probabilities), 'average_precision': average_precision_score(y, probabilities),
            'log_loss': log_loss(y, probabilities), 'brier': brier_score_loss(y, probabilities),
            'f1': f1_score(y, predicted), 'precision': precision_score(y, predicted, zero_division=0),
            'recall': recall_score(y, predicted), 'threshold': threshold}


def bootstrap(y, predictions, repeats=1000):
    rng = np.random.default_rng(2026)
    rows = []
    for _ in range(repeats):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        row = {}
        for name, p in predictions.items():
            row[name + '_auc'] = roc_auc_score(yy, p[idx])
        for left, right in [('changes', 'transactions'), ('changes', 'recent')]:
            row[left + '_minus_' + right + '_auc'] = row[left + '_auc'] - row[right + '_auc']
            row[left + '_minus_' + right + '_log_loss'] = log_loss(yy, predictions[left][idx]) - log_loss(yy, predictions[right][idx])
        rows.append(row)
    return {col: np.quantile([r[col] for r in rows], [.025, .975]).tolist() for col in rows[0]}


def segment_rows(frame, partition):
    rows = []
    def add(group, label, mask):
        subset = frame.loc[mask, 'is_churn']
        n, events = len(subset), int(subset.sum())
        low, high = proportion_confint(events, n, method='wilson') if n else (np.nan, np.nan)
        rows.append({'partition': partition, 'group': group, 'segment': label, 'n': n, 'churners': events,
                     'rate': events / n if n else np.nan, 'low': low, 'high': high})
    eligible = frame.prior_active.eq(1)
    for renew_label, renew in [('All renewal settings', pd.Series(True, index=frame.index)),
                                ('Auto-renew enabled', frame.last_auto_renew.eq(1)),
                                ('Auto-renew disabled', frame.last_auto_renew.eq(0))]:
        for decline in [0, 1]:
            add(renew_label, 'Decline >=50%' if decline else 'No >=50% decline', eligible & renew & frame.decline.eq(decline))
    for low, high, name in [(4, 9, 'Prior 4-9 days'), (10, 19, 'Prior 10-19 days'), (20, 28, 'Prior 20-28 days')]:
        for decline in [0, 1]:
            add(name, 'Decline >=50%' if decline else 'No >=50% decline',
                frame.previous_active_days.between(low, high) & frame.decline.eq(decline))
    for label, mask in [('No recent listening', frame.recent_active_days.eq(0)),
                        ('Frequent recent listening (>=20 days)', frame.recent_active_days.ge(20)),
                        ('Latest-day cancellation', frame.last_cancel.eq(1)),
                        ('No latest-day cancellation', frame.last_cancel.eq(0)),
                        ('No recorded transactions', frame.has_transactions.eq(0))]:
        add('Exceptions and contract events', label, mask)
    return rows


def adjusted_association(frame):
    """Exploratory association, not a causal estimate or model validation."""
    subset = frame.loc[frame.prior_active.eq(1) & frame.has_transactions.eq(1)].copy()
    columns = ['decline', 'previous_active_days', 'last_auto_renew', 'last_cancel',
               'last_plan_days', 'last_expiry_max_days_before_cutoff', 'last_transaction_days_before_cutoff']
    design = subset[columns].copy()
    # Contract outliers receive fixed bounds for numerical stability; retain users.
    design['last_plan_days'] = design.last_plan_days.clip(0, 730) / 30
    for col in ['last_expiry_max_days_before_cutoff', 'last_transaction_days_before_cutoff']:
        design[col] = design[col].clip(-730, 730) / 30
    complete = design.notna().all(axis=1)
    fit = sm.GLM(subset.loc[complete, 'is_churn'], sm.add_constant(design.loc[complete]),
                 family=sm.families.Binomial()).fit(cov_type='HC1')
    bounds = fit.conf_int()
    rows = []
    for name in fit.params.index:
        rows.append({'term': name, 'coefficient': float(fit.params[name]),
                     'odds_ratio': float(np.exp(fit.params[name])),
                     'or_low': float(np.exp(bounds.loc[name, 0])),
                     'or_high': float(np.exp(bounds.loc[name, 1]))})
    pd.DataFrame(rows).to_csv(OUT / 'adjusted_associations.csv', index=False)
    return {'eligible_n': len(subset), 'complete_case_n': int(complete.sum()),
            'covariance': 'HC1', 'interpretation': 'exploratory conditional odds ratios, not causal effects',
            'scaling': 'prior days in days; plan and relative dates in 30-day units; fixed caps 730 days'}


def mechanism_checks(frame):
    """Descriptive follow-up prompted by the first results; not preregistered confirmation."""
    rows = []
    rng = np.random.default_rng(2027)
    eligible = frame[frame.prior_active.eq(1)]
    for name, group in [('All settings', eligible), ('Auto-renew on', eligible[eligible.last_auto_renew.eq(1)]),
                         ('Auto-renew off', eligible[eligible.last_auto_renew.eq(0)])]:
        values = group[['decline', 'is_churn']].to_numpy()
        differences = []
        for _ in range(1000):
            sample = values[rng.integers(0, len(values), len(values))]
            differences.append(sample[sample[:, 0] == 1, 1].mean() - sample[sample[:, 0] == 0, 1].mean())
        low, high = np.quantile(differences, [.025, .975])
        rows.append({'group': name, 'risk_difference': group[group.decline.eq(1)].is_churn.mean() - group[group.decline.eq(0)].is_churn.mean(),
                     'low': low, 'high': high})
    pd.DataFrame(rows).to_csv(OUT / 'decline_risk_differences.csv', index=False)
    composition = []
    for label, group in [('Decline', eligible[eligible.decline.eq(1)]), ('No decline', eligible[eligible.decline.eq(0)])]:
        composition.append({'segment': label, 'n': len(group), 'auto_renew_on': int(group.last_auto_renew.eq(1).sum()),
                            'auto_renew_on_fraction': group.last_auto_renew.eq(1).mean()})
    pd.DataFrame(composition).to_csv(OUT / 'renewal_composition.csv', index=False)
    joint = []
    for activity, mask in [('No recent logs', frame.recent_active_days.eq(0)), ('At least 20 recent days', frame.recent_active_days.ge(20))]:
        for setting in [0, 1]:
            group = frame[mask & frame.last_auto_renew.eq(setting)]
            joint.append({'activity': activity, 'auto_renew': setting, 'n': len(group), 'churners': int(group.is_churn.sum()), 'rate': group.is_churn.mean()})
    pd.DataFrame(joint).to_csv(OUT / 'activity_renewal_joint.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / 'models/kkbox'
    model_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA / 'features.csv.gz').set_index('msno')
    assert frame.index.is_unique
    train, valid, test = split_users(frame)
    np.savez(DATA / 'splits.npz', train=train, valid=valid, test=test)
    transaction_cols = [c for c in frame.columns if c.startswith(('transaction_', 'cancel_', 'last_', 'latest_', 'first_', 'has_'))]
    recent_cols = transaction_cols + [c for c in frame.columns if c.startswith('recent_')] + ['days_since_listening']
    all_cols = [c for c in frame.columns if c not in ['is_churn', 'prior_active', 'decline']]
    variants = {'transactions': transaction_cols, 'recent': recent_cols, 'changes': all_cols,
                'no_duration': [c for c in all_cols if 'seconds' not in c]}
    y = frame.is_churn.to_numpy()
    predictions = {'prevalence': np.full(len(test), y[train].mean())}
    model_metrics = {'prevalence': metrics(y[test], predictions['prevalence'], .5)}
    fitted = {}
    for name, columns in variants.items():
        model = XGBClassifier(n_estimators=350, max_depth=3, learning_rate=.04, subsample=.85,
                              colsample_bytree=.9, min_child_weight=5, reg_lambda=3, n_jobs=4,
                              random_state=42, eval_metric='logloss', tree_method='hist')
        model.fit(frame.iloc[train][columns], y[train])
        threshold = select_threshold(y[valid], model.predict_proba(frame.iloc[valid][columns])[:, 1])
        predictions[name] = model.predict_proba(frame.iloc[test][columns])[:, 1]
        model_metrics[name] = metrics(y[test], predictions[name], threshold)
        fitted[name] = model
        joblib.dump({'model': model, 'columns': columns, 'threshold': threshold}, model_dir / (name + '.joblib'))
        print(name, model_metrics[name], flush=True)
    pd.DataFrame(model_metrics).T.to_csv(OUT / 'metrics.csv', index_label='model')
    pd.DataFrame({'msno': frame.index[test], 'is_churn': y[test], **predictions}).to_csv(DATA / 'holdout_predictions.csv', index=False)
    intervals = bootstrap(y[test], predictions)
    (OUT / 'bootstrap_intervals.json').write_text(json.dumps(intervals, indent=2))
    segments = pd.DataFrame(segment_rows(frame, 'all_sample') + segment_rows(frame.iloc[test], 'holdout'))
    segments.to_csv(OUT / 'segments.csv', index=False)
    adjusted = adjusted_association(frame)
    mechanism_checks(frame.iloc[test])
    # Paired change in test loss after column permutation: model diagnostic only.
    rng = np.random.default_rng(42)
    base = model_metrics['changes']['log_loss']
    test_x = frame.iloc[test][all_cols].copy()
    importance = []
    for column in all_cols:
        losses = []
        for _ in range(5):
            shuffled = test_x.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            losses.append(log_loss(y[test], fitted['changes'].predict_proba(shuffled)[:, 1]) - base)
        importance.append({'feature': column, 'loss_increase': np.mean(losses), 'shuffle_sd': np.std(losses)})
    pd.DataFrame(importance).sort_values('loss_increase', ascending=False).to_csv(OUT / 'permutation_importance.csv', index=False)
    details = {'validation_design': 'retrospective user holdout, one March 2017 label cohort; not out-of-time',
               'partitions': {name: {'n': len(indices), 'churners': int(y[indices].sum())}
                              for name, indices in [('train', train), ('validation', valid), ('test', test)]},
               'features': variants, 'parameters': fitted['changes'].get_params(),
               'bootstrap_repeats': 1000, 'bootstrap_seed': 2026,
               'threshold_selection': 'maximum validation F1, no test tuning'}
    details['adjusted_association'] = adjusted
    (OUT / 'method.json').write_text(json.dumps(details, indent=2))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, p in predictions.items():
        if name != 'prevalence':
            precision, recall, _ = precision_recall_curve(y[test], p)
            ax.plot(recall, precision, label=f'{name}: AP={model_metrics[name]["average_precision"]:.3f}')
    ax.axhline(y[test].mean(), linestyle='--', color='gray', label='Test prevalence')
    ax.set(xlabel='Recall', ylabel='Precision', title='Unseen users: precision-recall performance')
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / 'precision_recall.png', dpi=180); plt.close(fig)
    selected = segments[(segments.partition == 'holdout') & segments.group.isin(['All renewal settings', 'Auto-renew enabled', 'Auto-renew disabled'])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, group) in enumerate(selected.groupby('group', sort=False)):
        for j, row in enumerate(group.itertuples()):
            x = i + (j - .5) * .32
            ax.bar(x, row.rate, width=.3, color=['#247b9e', '#db7b39'][j], label=row.segment if i == 0 else None)
            ax.errorbar(x, row.rate, yerr=[[row.rate-row.low], [row.high-row.rate]], fmt='none', color='black', capsize=3)
    ax.set_xticks(range(3), ['All settings', 'Auto-renew on', 'Auto-renew off'])
    ax.set(ylabel='Observed churn fraction', title='Listening decline and churn: held-out users with >=4 prior active days')
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / 'decline_segments.png', dpi=180); plt.close(fig)
    print('KKBox analysis complete.', flush=True)


if __name__ == '__main__':
    main()
