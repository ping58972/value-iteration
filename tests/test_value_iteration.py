import json
from pathlib import Path
import tempfile
import unittest

from value_iteration import MDP, Outcome, load_mdp, solve


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "delivery.json"


class ValueIterationTests(unittest.TestCase):
    def test_delivery_matches_closed_form_values(self):
        mdp = load_mdp(EXAMPLE)
        result = solve(mdp)

        # The express action has a 40% chance of another attempt at ready.
        ready_value = (0.6 * 10 + 0.4 * (-2)) / (1 - 0.4 * mdp.discount)
        self.assertAlmostEqual(result.values["ready"], ready_value, places=9)
        self.assertAlmostEqual(result.values["depot"], -1 + mdp.discount * ready_value, places=9)
        self.assertEqual(result.values["delivered"], 0)
        self.assertEqual(result.greedy_actions, {
            "depot": ["load"], "ready": ["express"], "delivered": ["stay"]
        })
        self.assertLessEqual(result.sweep_changes[-1], 1e-10)
        self.assertLessEqual(result.bellman_residual, 1e-10)

    def test_sweeps_propagate_one_transition_at_a_time(self):
        # From zero, the end reward reaches tail in sweep 1 and head in sweep 2.
        mdp = MDP(0.5, {
            "tail": {"cash": (Outcome(1, "end", 4),)},
            "head": {"move": (Outcome(1, "tail", 0),)},
            "end": {"stay": (Outcome(1, "end", 0),)},
        })
        result = solve(mdp)
        self.assertEqual(result.sweep_changes, [4, 2, 0])
        self.assertEqual(result.values["head"], 2)

    def test_ties_and_near_ties_use_requested_tolerance(self):
        mdp = MDP(0, {"s": {
            "z": (Outcome(1, "s", 1),),
            "a": (Outcome(1, "s", 1),),
            "near": (Outcome(1, "s", 0.999999999),),
            "lower": (Outcome(1, "s", 0.99),),
        }})
        self.assertEqual(solve(mdp).greedy_actions["s"], ["a", "near", "z"])
        self.assertEqual(solve(mdp, tie_tolerance=0).greedy_actions["s"], ["a", "z"])

    def test_invalid_probability_mass_is_rejected(self):
        data = {"discount": 0.9, "states": {"s": {"stay": [
            {"probability": 0.5, "next_state": "s", "reward": 0}
        ]}}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must sum to 1"):
                load_mdp(path)

    def test_reports_nonconvergence_at_sweep_limit(self):
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            solve(load_mdp(EXAMPLE), max_sweeps=1)


if __name__ == "__main__":
    unittest.main()
