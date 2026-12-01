"""Check audit boundaries and arithmetic without fitting forecast models."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.recheck_independent_review import (
    align, block_interval, diagnostic_glm, flips, load_inventory, validate_predictions,
)


class IndependentReviewChecks(unittest.TestCase):
    def test_known_paired_flips_and_ties(self):
        result = flips([1,0,1,0], [.5,.8,.2,.2], [.2,.1,.9,.2])
        self.assertEqual((result['fixed'],result['broken'],result['net_correct']), (2,1,1))
        self.assertEqual(result['flipped'],3)
        self.assertEqual(result['mcnemar_exact_p'],1.)

    def test_alignment_reorders_but_rejects_missing_or_changed_labels(self):
        a = pd.DataFrame(dict(match_id=['a','b'],season=[2022,2022],a_won=[1,0]))
        pd.testing.assert_frame_equal(align(a,a.iloc[::-1]),a)
        with self.assertRaises(ValueError):
            align(a,a.iloc[:1])
        changed = a.copy(); changed.loc[0,'a_won'] = 0
        with self.assertRaises(ValueError):
            align(a,changed)
        with self.assertRaises(ValueError):
            align(a,pd.concat([a,a.iloc[:1]]))

    def test_reject_heldout_prediction_rows(self):
        frame = pd.DataFrame(dict(match_id=['a'],season=[2024],a_won=[1],p=[.7]))
        with self.assertRaisesRegex(ValueError,'development'):
            validate_predictions(frame,['p'])

    def test_inventory_filters_before_parsing_heldout_payload(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'inventory.csv'
            with path.open('w',newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['source','season','match_id','a_won','rank_a','rank_b'])
                writer.writerow(['tour',2023,'tour:2023-1:1',1,2,3])
                writer.writerow(['tour',2024,'not-parsed','not-parsed','not-parsed','not-parsed'])
            frame = load_inventory(path)
            self.assertEqual(frame.season.tolist(),[2023])

    def test_event_bootstrap_uses_whole_blocks(self):
        result = block_interval([1.,1.,-1.],['a','a','b'],draws=2000,seed=7)
        self.assertEqual(result['blocks'],2)
        self.assertAlmostEqual(result['mean'],1/3)
        self.assertEqual((result['low'],result['high']),(-1.,1.))
        constant = block_interval([.3]*5,['a','a','b','c','c'],draws=100,seed=7)
        self.assertAlmostEqual(constant['low'],.3)
        self.assertAlmostEqual(constant['high'],.3)

    def test_diagnostic_recovers_known_score_equation_and_exchange(self):
        x = np.array([-2.,-.5,.4,1.,2.,3.])
        offset = np.array([.4,-.1,.3,-.2,.1,-.5])
        # Fractional outcomes provide an exact population-score identity.
        y = expit(offset+.23*x)
        blocks = np.array(['a','a','b','b','c','c'])
        original = diagnostic_glm(y,x,offset,blocks)
        exchanged = diagnostic_glm(1-y,-x,-offset,blocks)
        self.assertAlmostEqual(original['coefficient'],.23,places=11)
        self.assertAlmostEqual(exchanged['coefficient'],original['coefficient'],places=11)
        self.assertAlmostEqual(exchanged['iid_se'],original['iid_se'],places=11)
        self.assertLess(original['score_residual'],1e-10)


if __name__ == '__main__':
    unittest.main()
