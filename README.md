# Value Iteration

A Python solver for finite, discounted Markov decision processes (MDPs). Given a model of the available actions, their possible outcomes, and their rewards, the solver estimates the best expected discounted return from each state and reports every action within a configurable tolerance of the best.

The demo models a delivery decision. A standard shipment guarantees a reward of 7. Express delivery has a 60% chance of earning 10 immediately and a 40% chance of incurring a cost of 2 and requiring another attempt. Value iteration accounts for that future decision and selects express.

## Run the project

Requires Python 3.10 or newer. The solver and tests use the Python standard library.

```sh
git clone https://github.com/ping58972/value-iteration.git
cd value-iteration
python3 value_iteration.py examples/delivery.json
python3 -m unittest discover -s tests -v
```

The demo uses a discount factor of 0.9. It converges in 26 synchronous sweeps with a final Bellman residual of about $1.46 \times 10^{-11}$.

| State | Estimated optimal value | Greedy action |
| --- | ---: | --- |
| Depot | 6.312500 | Load |
| Ready | 8.125000 | Express |
| Delivered | 0.000000 | Stay |

Use `--tolerance` to control the stopping threshold, `--tie-tolerance` to control which actions are reported, and `--max-sweeps` to set a limit on computation. Set `--tie-tolerance 0` to retain exact ties in the computed action scores.

## How it works

1. **Represent the MDP.** Each state has named actions. Each action has a list of outcomes, and each outcome stores its probability, successor state, and immediate reward. This representation supports deterministic transitions, random transitions, and rewards that vary by outcome.
2. **Evaluate actions.** For action $a$ in state $s$, sum the immediate reward plus discounted successor value across its possible outcomes. With an outcome indexed by $o$, its probability $p(o\mid s,a)$, its reward $r_o$, and successor $s'_o$, the Bellman optimality update is:

   $$
   Q_V(s,a) = \sum_o p(o\mid s,a)\left(r_o+\gamma V(s'_o)\right),
   \qquad V_{\mathrm{next}}(s)=\max_a Q_V(s,a).
   $$

3. **Sweep synchronously.** Start with zero values and calculate the next value for every state from the same previous vector. Replace the vector after the full sweep. Stop when the largest absolute change is at most the requested tolerance.
4. **Extract actions and measure convergence.** Recompute final action scores and report every action whose score is within the tie tolerance of the maximum. Also compute the Bellman residual, $\lVert TV-V\rVert_\infty$, which measures how close the returned estimates are to satisfying another Bellman update.

### Verify the delivery result by hand

If the best choice at `ready` is express, its value $V$ satisfies $V=0.6(10)+0.4(-2+0.9V)$. This simplifies to $0.64V=5.2$, so $V=8.125$. The standard action has value 7, confirming that express is better. Loading at the depot is worth $-1+0.9(8.125)=6.3125$, while waiting one more step is worth $0.9(6.3125)=5.68125$. The test suite checks these values and the corresponding action choices.

### Supply your own model

Use the structure in [`examples/delivery.json`](examples/delivery.json). The top-level keys are `discount` in $[0,1)$ and `states`. List the available actions under each state and specify `probability`, `next_state`, and `reward` for each outcome. Each action's probabilities must sum to 1. Model a terminal state as an absorbing state with a zero-reward self-loop.

```sh
python3 value_iteration.py path/to/model.json --tolerance 1e-9 --tie-tolerance 1e-7
```

## Skills demonstrated

| Area | Skills, technologies, and techniques | Evidence |
| --- | --- | --- |
| Reinforcement learning | Model-based planning, finite Markov decision processes, value iteration, Bellman optimality, state values, action values, greedy policy extraction | [Solver and policy extraction](value_iteration.py) |
| Probability and decision-making | Discrete transition distributions, probability-weighted expectations, outcome-specific rewards, discounted returns, absorbing states, action selection under uncertainty | [Stochastic delivery model](examples/delivery.json) and [closed-form calculation](#verify-the-delivery-result-by-hand) |
| Dynamic programming | Synchronous updates, separate old and new value vectors, repeated Bellman backups, value propagation | [Iteration loop](value_iteration.py) and [sweep-order test](tests/test_value_iteration.py) |
| Numerical computation | Python binary floating point, accurate summation with `math.fsum`, max-norm stopping criterion, Bellman residual, tolerance-aware tie handling, iteration limits | [Numerical logic](value_iteration.py) and [tolerance tests](tests/test_value_iteration.py) |
| Python software engineering | Functions, type annotations, data classes, dictionaries and tuples, deterministic sorting, reusable solver API, separation of model loading, computation, and CLI | [Python implementation](value_iteration.py) |
| Data modeling and validation | JSON input, sparse lists of possible outcomes, state reference checks, probability normalization checks, finite reward checks, error handling | [Model loader](value_iteration.py) and [input fixture](examples/delivery.json) |
| Command-line tooling | `argparse` for parameters, `pathlib` for input paths, formatted output and diagnostics, actionable errors | [CLI entry point](value_iteration.py) |
| Testing and verification | Python `unittest`, analytical reference calculation, tests for synchronous propagation, exact and near ties, invalid probability mass, and nonconvergence | [Automated tests](tests/test_value_iteration.py) |
| Reproducibility and communication | Git and GitHub, self-contained example data, executable commands, mathematical derivation, traceable results, Markdown documentation | [Quick start](#run-the-project) and [example data](examples/delivery.json) |

The implementation uses Python, JSON, Markdown, and Git/GitHub. Python libraries used are `argparse`, `dataclasses`, `json`, `math`, and `pathlib` in the solver, plus `unittest` and `tempfile` in the tests.

The method applies to finite discounted problems with known transitions and rewards. For a model with $E$ listed outcomes, each sweep takes $O(E)$ time. Very large models or discount factors close to 1 can make full sweeps expensive.
