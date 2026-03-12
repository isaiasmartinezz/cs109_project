"""Tests for the core game modules."""
import unittest
import random
from src.scenarios import generate_round, sample_followups, SCENARIO_POOL
from src.signals import SIGNALS, SIGNAL_MAP, likelihood_ratio
from src.inference import update_belief, compute_update, strength_label
from src.scoring import compute_round_score
from src.calibration import compute_calibration_data, calibration_summary
from src.tutorial import TUTORIAL_SCENARIO, TUTORIAL_STEPS, TUTORIAL_FOLLOWUPS


class TestScenarios(unittest.TestCase):
    def test_pool_has_both_types(self):
        self.assertTrue(any(s.is_outbreak for s in SCENARIO_POOL))
        self.assertTrue(any(not s.is_outbreak for s in SCENARIO_POOL))

    def test_pool_size(self):
        self.assertGreaterEqual(len(SCENARIO_POOL), 10)

    def test_all_followups_have_valid_signals(self):
        for s in SCENARIO_POOL:
            for fu in s.follow_up_pool:
                self.assertIn(fu.signal_key, SIGNAL_MAP, f"{s.id}: unknown signal {fu.signal_key}")

    def test_followup_pools_large_enough(self):
        for s in SCENARIO_POOL:
            self.assertGreaterEqual(len(s.follow_up_pool), 5, f"{s.id} has too few follow-ups")

    def test_sample_followups_subset(self):
        rng = random.Random(42)
        s = generate_round(rng)
        fus = sample_followups(s, rng)
        self.assertLessEqual(len(fus), s.n_questions_shown)
        self.assertGreater(len(fus), 0)

    def test_followups_have_responses(self):
        for s in SCENARIO_POOL:
            for fu in s.follow_up_pool:
                self.assertTrue(len(fu.response) > 10, f"{s.id}/{fu.signal_key}: empty response")


class TestSignals(unittest.TestCase):
    def test_lr_positive_for_outbreak_signal(self):
        sig = SIGNAL_MAP["hospital"]
        lr = likelihood_ratio(sig, True)
        self.assertGreater(lr, 1.0)

    def test_lr_negative_for_negative_evidence(self):
        sig = SIGNAL_MAP["hospital"]
        lr = likelihood_ratio(sig, False)
        self.assertLess(lr, 1.0)

    def test_noisy_signal_weak_lr(self):
        sig = SIGNAL_MAP["social"]
        lr = likelihood_ratio(sig, True)
        self.assertLess(lr, 3.0)


class TestInference(unittest.TestCase):
    def test_positive_evidence_increases_belief(self):
        sig = SIGNAL_MAP["hospital"]
        post, _ = update_belief(0.2, sig, True)
        self.assertGreater(post, 0.2)

    def test_negative_evidence_decreases_belief(self):
        sig = SIGNAL_MAP["hospital"]
        post, _ = update_belief(0.5, sig, False)
        self.assertLess(post, 0.5)

    def test_posterior_bounded(self):
        sig = SIGNAL_MAP["severity"]
        post, _ = update_belief(0.99, sig, True)
        self.assertLessEqual(post, 1.0)
        post2, _ = update_belief(0.01, sig, False)
        self.assertGreaterEqual(post2, 0.0)


class TestScoring(unittest.TestCase):
    def test_correct_call_survives(self):
        r = compute_round_score(True, True, 90, 0)
        self.assertTrue(r.streak_alive)
        self.assertTrue(r.correct)

    def test_wrong_binary_kills_streak(self):
        r = compute_round_score(True, False, 10, 0)
        self.assertFalse(r.streak_alive)
        self.assertFalse(r.correct)

    def test_wrong_binary_kills_even_with_perfect_brier(self):
        r = compute_round_score(False, True, 0, 0)
        self.assertFalse(r.streak_alive)

    def test_question_cost_reduces_score(self):
        r1 = compute_round_score(True, True, 90, 0)
        r2 = compute_round_score(True, True, 90, 30)
        self.assertGreater(r1.round_points, r2.round_points)

    def test_high_confidence_correct_scores_well(self):
        r = compute_round_score(True, True, 95, 0)
        self.assertGreater(r.round_points, 90)

    def test_low_confidence_correct_scores_less(self):
        r = compute_round_score(True, True, 55, 0)
        self.assertLess(r.round_points, 90)


class TestTutorial(unittest.TestCase):
    def test_tutorial_scenario_exists(self):
        self.assertTrue(TUTORIAL_SCENARIO.is_outbreak)

    def test_tutorial_steps_defined(self):
        self.assertGreaterEqual(len(TUTORIAL_STEPS), 5)

    def test_tutorial_followups_match_signals(self):
        for fu in TUTORIAL_FOLLOWUPS:
            self.assertIn(fu.signal_key, SIGNAL_MAP)


class TestCalibration(unittest.TestCase):
    def test_empty_history(self):
        c, f, n = compute_calibration_data([])
        self.assertEqual(c, [])

    def test_some_history(self):
        history = [
            {"confidence": 0.8, "is_outbreak": True},
            {"confidence": 0.3, "is_outbreak": False},
            {"confidence": 0.6, "is_outbreak": True},
        ]
        c, f, n = compute_calibration_data(history, n_bins=5)
        self.assertEqual(len(c), 5)


if __name__ == "__main__":
    unittest.main()
