"""Synthetic checks for the source-only reconstruction; no tennis outcomes/model fitting."""
import unittest
from scripts.audit_mcp_semantics_round14 import court_side, direction_index, selected_serve


def point(**overrides):
    row = {"Pts": "0-0", "TB?": "0", "1st": "6n", "2nd": "4d",
           "Sv1": "6n", "Sv2": "4d", "1stIn": "0"}
    return dict(row, **overrides)


class ServeDirectionSemanticsTests(unittest.TestCase):
    def test_second_fault_still_has_final_direction(self):
        self.assertEqual(direction_index(point()), 0)
        self.assertEqual(direction_index(point(), "stored_first_in"), 0)

    def test_first_fault_not_counted_twice(self):
        self.assertEqual(selected_serve(point()), "4d")
        self.assertNotEqual(direction_index(point()), 2)

    def test_let_and_unknown(self):
        self.assertEqual(direction_index(point(**{"1st": "cc5*", "2nd": ""})), 1)
        self.assertIsNone(direction_index(point(**{"1st": "S", "2nd": ""})))
        self.assertIsNone(direction_index(point(**{"1st": "0f2*", "2nd": ""})))

    def test_score_court_and_super_tiebreak(self):
        self.assertEqual(court_side(point(Pts="40-AD")), 1)
        self.assertEqual(court_side(point(Pts="15-15")), 0)
        self.assertEqual(court_side(point(**{"Pts": "8-7", "TB?": "S"})), 1)
        self.assertEqual(court_side(point(**{"Pts": "5-5", "TB?": "1"})), 0)

    def test_diagnostics_remain_distinct(self):
        row = point(**{"1st": "4f3*", "2nd": "  ", "Sv1": "4", "Sv2": "  ", "1stIn": "1"})
        self.assertIsNone(direction_index(row, "raw_nonempty"))
        self.assertEqual(direction_index(row, "raw_trim"), 0)
        self.assertEqual(direction_index(row, "stored_first_in"), 0)
        malformed = point(**{"1st": "6n3n#", "2nd": "", "Sv1": "6n3n#", "Sv2": ""})
        self.assertIsNone(direction_index(malformed, "stored_first_in"))
        self.assertEqual(direction_index(malformed, "stored_first_in_missing_second_fallback"), 2)

    def test_invalid_court_flag_rejected(self):
        with self.assertRaises(ValueError):
            court_side(point(**{"TB?": "unexpected"}))


if __name__ == "__main__":
    unittest.main()
