"""Solve finite discounted Markov decision processes with value iteration."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Outcome:
    probability: float
    next_state: str
    reward: float


@dataclass(frozen=True)
class MDP:
    discount: float
    actions: dict[str, dict[str, tuple[Outcome, ...]]]


@dataclass(frozen=True)
class Solution:
    values: dict[str, float]
    greedy_actions: dict[str, list[str]]
    action_values: dict[str, dict[str, float]]
    sweep_changes: list[float]
    bellman_residual: float


def load_mdp(path: Path) -> MDP:
    """Read a named-state MDP and validate its numerical assumptions."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_states = data["states"]
    discount = data["discount"]
    if not 0 <= discount < 1:
        raise ValueError("Discount must be in [0, 1).")
    if not raw_states:
        raise ValueError("At least one state is required.")

    actions = {}
    for state, choices in raw_states.items():
        if not choices:
            raise ValueError(f"{state!r} needs at least one action.")
        actions[state] = {}
        for action, raw_outcomes in choices.items():
            outcomes = tuple(Outcome(**item) for item in raw_outcomes)
            for outcome in outcomes:
                if outcome.next_state not in raw_states:
                    raise ValueError(f"Unknown successor {outcome.next_state!r}.")
                if not 0 <= outcome.probability <= 1:
                    raise ValueError(f"Invalid probability for {state}/{action}.")
                if not math.isfinite(outcome.reward):
                    raise ValueError(f"Nonfinite reward for {state}/{action}.")
            total = math.fsum(outcome.probability for outcome in outcomes)
            if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Probabilities for {state}/{action} must sum to 1.")
            actions[state][action] = outcomes
    return MDP(discount, actions)


def action_values(mdp: MDP, values: dict[str, float]) -> dict[str, dict[str, float]]:
    """Evaluate all available actions using one shared value vector."""
    return {
        state: {
            action: math.fsum(
                outcome.probability
                * (outcome.reward + mdp.discount * values[outcome.next_state])
                for outcome in outcomes
            )
            for action, outcomes in choices.items()
        }
        for state, choices in mdp.actions.items()
    }


def solve(
    mdp: MDP,
    tolerance: float = 1e-10,
    tie_tolerance: float = 1e-8,
    max_sweeps: int = 10_000,
) -> Solution:
    """Return the converged estimates, greedy actions and numerical diagnostics."""
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be finite and positive.")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("Tie tolerance must be finite and nonnegative.")
    if max_sweeps < 1:
        raise ValueError("Maximum sweeps must be positive.")

    values = dict.fromkeys(mdp.actions, 0.0)
    changes = []
    for _ in range(max_sweeps):
        # Evaluate the entire sweep before replacing the old value vector.
        current_q = action_values(mdp, values)
        updated = {state: max(scores.values()) for state, scores in current_q.items()}
        change = max(abs(updated[state] - values[state]) for state in values)
        changes.append(change)
        values = updated
        if change <= tolerance:
            break
    else:
        raise RuntimeError(f"Value iteration did not converge in {max_sweeps} sweeps.")

    # Score actions again so the policy uses the returned values.
    final_q = action_values(mdp, values)
    best_scores = {state: max(scores.values()) for state, scores in final_q.items()}
    greedy_actions = {
        state: sorted(
            action for action, score in scores.items()
            if best_scores[state] - score <= tie_tolerance
        )
        for state, scores in final_q.items()
    }
    residual = max(abs(values[state] - best_scores[state]) for state in values)
    return Solution(values, greedy_actions, final_q, changes, residual)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to an MDP JSON file")
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--tie-tolerance", type=float, default=1e-8)
    parser.add_argument("--max-sweeps", type=int, default=10_000)
    args = parser.parse_args()
    try:
        mdp = load_mdp(args.model)
        result = solve(mdp, args.tolerance, args.tie_tolerance, args.max_sweeps)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, ArithmeticError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Sweeps: {len(result.sweep_changes)}")
    print(f"Final sweep change: {result.sweep_changes[-1]:.3e}")
    print(f"Bellman residual: {result.bellman_residual:.3e}\n")
    width = max(len("State"), *(len(state) for state in result.values))
    print(f"{'State':<{width}}  {'Value':>12}  Greedy actions")
    for state, value in result.values.items():
        actions = ", ".join(result.greedy_actions[state])
        print(f"{state:<{width}}  {value:>12.6f}  {actions}")


if __name__ == "__main__":
    main()
