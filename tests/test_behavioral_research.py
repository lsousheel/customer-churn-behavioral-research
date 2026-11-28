import unittest
import numpy as np
import pandas as pd
from src.behavioral_research import (load_data, split_data, segment_data,
                                      bootstrap_interval, summarize_groups)


class ResearchChecks(unittest.TestCase):
    def test_actual_data_profiles_never_cross_split(self):
        df, groups = load_data()
        train, test = split_data(df, groups)
        self.assertFalse(set(groups[train]) & set(groups[test]))
        self.assertEqual(set(train) | set(test), set(range(len(df))))
        self.assertFalse(set(train) & set(test))

    def test_usage_boundary_and_no_target_based_segments(self):
        df, _ = load_data()
        first = segment_data(df, 3000, 12)
        changed = df.copy()
        changed.Churn = 1 - changed.Churn
        second = segment_data(changed, 3000, 12)
        self.assertTrue(first['Complaint and usage'].equals(second['Complaint and usage']))
        equal = df.iloc[[0]].copy()
        equal['Seconds of Use'] = 3000
        self.assertEqual(segment_data(equal, 3000, 12).Usage.iloc[0], 'Lower usage')

    def test_segment_counts_reconcile(self):
        df, _ = load_data()
        rows = summarize_groups(segment_data(df, 3000, 12), 'Complaint and usage', 'test')
        self.assertEqual(sum(r['n'] for r in rows), len(df))
        self.assertEqual(sum(r['churned'] for r in rows), int(df.Churn.sum()))
        for r in rows:
            self.assertLessEqual(r['lower'], r['rate'])
            self.assertGreaterEqual(r['upper'], r['rate'])

    def test_bootstrap_resamples_clusters_not_individual_rows(self):
        groups = np.array([1, 1, 2, 2, 2])
        def statistic(indices):
            counts = np.bincount(indices, minlength=5)
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[2], counts[3])
            self.assertEqual(counts[3], counts[4])
            return float(len(indices))
        bootstrap_interval(np.zeros(5), groups, statistic, repeats=100)


if __name__ == '__main__':
    unittest.main()
