"""Stream official KKBox archives and build strictly pre-cutoff user features."""
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/kkbox'
OUT = ROOT / 'data/processed/kkbox'
REPORT = ROOT / 'reports/kkbox_research'
CUTOFF = 20170228
START = 20170104
SPLIT = 20170201


def archive_chunks(name, chunksize=500_000):
    exe = os.environ.get('SEVENZIP', str(ROOT / '.tools/7zr.exe'))
    process = subprocess.Popen([exe, 'x', '-so', str(RAW / name)], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
    try:
        yield from pd.read_csv(process.stdout, chunksize=chunksize)
        if process.wait() != 0:
            raise RuntimeError(f'7-Zip extraction failed: {name}')
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            process.wait()


def allowed_records(frame, users, date_column, start=None):
    mask = frame.msno.isin(users) & frame[date_column].le(CUTOFF)
    if start is not None:
        mask &= frame[date_column].ge(start)
    return frame.loc[mask].copy()


def extract_sample(name, users, date_column, start=None):
    target = OUT / name.replace('.7z', '.gz')
    audit_file = target.with_suffix('.audit.json')
    if target.exists() and audit_file.exists():
        return pd.read_csv(target), json.loads(audit_file.read_text())
    partial = target.with_suffix('.partial')
    audit = {'source_rows': 0, 'retained_rows': 0, 'source_min_date': None, 'source_max_date': None}
    last = time.monotonic()
    with gzip.open(partial, 'wt', newline='', encoding='utf-8') as stream:
        first = True
        for frame in archive_chunks(name):
            audit['source_rows'] += len(frame)
            lo, hi = int(frame[date_column].min()), int(frame[date_column].max())
            audit['source_min_date'] = min(audit['source_min_date'] or lo, lo)
            audit['source_max_date'] = max(audit['source_max_date'] or hi, hi)
            selected = allowed_records(frame, users, date_column, start)
            selected.to_csv(stream, index=False, header=first)
            first = False
            audit['retained_rows'] += len(selected)
            if time.monotonic() - last > 20:
                print(f'{name}: scanned {audit["source_rows"]:,}; retained {audit["retained_rows"]:,}', flush=True)
                last = time.monotonic()
    partial.replace(target)
    audit_file.write_text(json.dumps(audit, indent=2))
    return pd.read_csv(target), audit


def activity_features(logs, users):
    logs = logs.drop_duplicates().copy()
    assert logs.date.between(START, CUTOFF).all()
    # Impossible duration is treated as unknown, never as negative listening.
    logs.loc[~logs.total_secs.between(0, 86400), 'total_secs'] = np.nan
    # Consolidate repeated user/date records before counting active days.
    daily = logs.groupby(['msno', 'date'], as_index=False).agg(
        seconds=('total_secs', lambda x: x.sum(min_count=1)),
        unique_song_counts=('num_unq', 'sum'))
    result = pd.DataFrame(index=pd.Index(users, name='msno'))
    for label, subset in [('previous', daily[daily.date < SPLIT]), ('recent', daily[daily.date >= SPLIT])]:
        agg = subset.groupby('msno').agg(active_days=('date', 'nunique'),
                                        seconds=('seconds', lambda x: x.sum(min_count=1)),
                                        daily_unique_sum=('unique_song_counts', 'sum'))
        observed = result.index.isin(agg.index)
        agg = agg.reindex(result.index)
        agg.loc[~observed, :] = 0
        result = result.join(agg.add_prefix(label + '_'))
    result['active_days_change'] = result.recent_active_days - result.previous_active_days
    result['seconds_log_change'] = np.log1p(result.recent_seconds) - np.log1p(result.previous_seconds)
    result['prior_active'] = (result.previous_active_days >= 4).astype(int)
    result['decline'] = ((result.previous_active_days >= 4) &
                         (result.recent_active_days <= .5 * result.previous_active_days)).astype(int)
    last_dates = pd.to_datetime(daily.groupby('msno').date.max().astype(str), format='%Y%m%d')
    result['days_since_listening'] = (pd.Timestamp('2017-02-28') - last_dates).dt.days.reindex(result.index).fillna(56)
    return result


def transaction_features(transactions, users):
    tx = transactions.drop_duplicates().copy()
    assert tx.transaction_date.le(CUTOFF).all()
    # Aggregate latest-date events, avoiding an invented intra-day event ordering.
    last_date = tx.groupby('msno').transaction_date.transform('max')
    last = tx[tx.transaction_date.eq(last_date)]
    result = pd.DataFrame(index=pd.Index(users, name='msno'))
    summary = tx.groupby('msno').agg(transaction_count=('transaction_date', 'size'),
                                      cancel_count=('is_cancel', 'sum'),
                                      first_transaction=('transaction_date', 'min'),
                                      last_transaction=('transaction_date', 'max'))
    latest = last.groupby('msno').agg(last_auto_renew=('is_auto_renew', 'mean'),
                                    last_cancel=('is_cancel', 'max'),
                                    last_plan_days=('payment_plan_days', 'mean'),
                                    last_price=('plan_list_price', 'mean'),
                                    last_paid=('actual_amount_paid', 'mean'),
                                    latest_event_count=('transaction_date', 'size'),
                                    last_expiry_min=('membership_expire_date', 'min'),
                                    last_expiry_max=('membership_expire_date', 'max'))
    result = result.join(summary).join(latest)
    result['has_transactions'] = result.transaction_count.notna().astype(int)
    result[['transaction_count', 'cancel_count']] = result[['transaction_count', 'cancel_count']].fillna(0)
    for col in ['first_transaction', 'last_transaction', 'last_expiry_min', 'last_expiry_max']:
        parsed = pd.to_datetime(result[col].astype('Int64').astype(str), format='%Y%m%d', errors='coerce')
        result[col + '_days_before_cutoff'] = (pd.Timestamp('2017-02-28') - parsed).dt.days
        result = result.drop(columns=col)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    labels = pd.concat(archive_chunks('train_v2.csv.7z'), ignore_index=True)
    assert labels.msno.is_unique and set(labels.is_churn.unique()) == {0, 1}
    sample = labels.sort_values('msno').sample(n=60_000, random_state=42).sort_values('msno')
    sample.to_csv(OUT / 'sample_labels.csv', index=False)
    users = set(sample.msno)
    print('Sample fixed: 60,000 users', flush=True)
    tx, tx_audit = extract_sample('transactions.csv.7z', users, 'transaction_date')
    logs, log_audit = extract_sample('user_logs.csv.7z', users, 'date', START)
    features = sample.set_index('msno').join(transaction_features(tx, sample.msno)).join(activity_features(logs, sample.msno))
    assert features.index.is_unique and len(features) == 60_000
    features.to_csv(OUT / 'features.csv.gz', compression='gzip')
    audit = {'label_rows': len(labels), 'label_churn_count': int(labels.is_churn.sum()),
             'sample_rows': len(sample), 'sample_churn_count': int(sample.is_churn.sum()),
             'seed': 42, 'cutoff': CUTOFF, 'window_start': START, 'window_split': SPLIT,
             'sample_ids_sha256': hashlib.sha256('\n'.join(sample.msno).encode()).hexdigest(),
             'transactions': tx_audit, 'listening': log_audit,
             'transaction_exact_duplicates': int(tx.duplicated().sum()),
             'log_exact_duplicates': int(logs.duplicated().sum()),
             'log_duplicate_user_dates': int(logs.duplicated(['msno', 'date']).sum()),
             'invalid_daily_seconds_rows': int((~logs.total_secs.between(0, 86400)).sum()),
             'users_without_transactions': int(features.has_transactions.eq(0).sum()),
             'users_without_window_logs': int((features.previous_active_days + features.recent_active_days).eq(0).sum()),
             'feature_missing_counts': features.isna().sum().to_dict(),
             'features_sha256': hashlib.sha256((OUT / 'features.csv.gz').read_bytes()).hexdigest()}
    (REPORT / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
