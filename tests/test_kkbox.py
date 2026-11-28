import unittest
import urllib.request

import pandas as pd

from src.kkbox_download import SafeRedirect
from src.kkbox_prepare import allowed_records, activity_features, transaction_features


class KKBoxChecks(unittest.TestCase):
    def test_cutoff_and_cohort_boundaries(self):
        data = pd.DataFrame({'msno': ['a'] * 4 + ['other'],
                             'date': [20170103, 20170104, 20170228, 20170301, 20170201]})
        selected = allowed_records(data, {'a'}, 'date', 20170104)
        self.assertEqual(selected.date.tolist(), [20170104, 20170228])

    def test_activity_unique_days_missing_and_decline(self):
        logs = pd.DataFrame({'msno': ['a'] * 7, 'date': [20170104, 20170105, 20170106, 20170107,
                             20170201, 20170201, 20170202], 'total_secs': [60] * 6 + [-10], 'num_unq': [1] * 7})
        features = activity_features(logs, ['a', 'b'])
        self.assertEqual(features.loc['a', 'previous_active_days'], 4)
        self.assertEqual(features.loc['a', 'recent_active_days'], 2)
        self.assertEqual(features.loc['a', 'decline'], 1)
        self.assertEqual(features.loc['a', 'recent_seconds'], 60)
        self.assertEqual(features.loc['b', 'recent_seconds'], 0)
        self.assertEqual(features.loc['b', 'days_since_listening'], 56)

    def test_future_contract_expiry_is_allowed_future_event_is_not(self):
        tx = pd.DataFrame({'msno': ['a'], 'transaction_date': [20170228], 'is_cancel': [0],
                           'is_auto_renew': [1], 'payment_plan_days': [30], 'plan_list_price': [99],
                           'actual_amount_paid': [99], 'membership_expire_date': [20170330]})
        features = transaction_features(tx, ['a', 'b'])
        self.assertEqual(features.loc['a', 'last_expiry_max_days_before_cutoff'], -30)
        self.assertEqual(features.loc['b', 'has_transactions'], 0)
        self.assertTrue(pd.isna(features.loc['b', 'last_auto_renew']))
        tx.transaction_date = 20170301
        with self.assertRaises(AssertionError):
            transaction_features(tx, ['a'])

    def test_redirect_never_forwards_credentials_cross_host(self):
        req = urllib.request.Request('https://www.kaggle.com/test', headers={'Authorization': 'Basic test'})
        redirected = SafeRedirect().redirect_request(req, None, 302, '', {}, 'https://storage.googleapis.com/test')
        self.assertIsNone(redirected.get_header('Authorization'))


if __name__ == '__main__':
    unittest.main()
