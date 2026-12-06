"""First-visit Monte Carlo control for the common MH6832 portfolio MDP.

Run this file from the repository directory. All episodes continue until the
wealth process actually crosses L or H; no stop-loss or time limit is added.
"""

from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from task1_value_iteration import (
    Model, D, G, IDX_X0, L, H, GAMMA, d,
    R_PLUS, R_MINUS, P_UP, utility, project,
)
from task2_policy_iteration import policy_iteration


BASE_DIR = Path(__file__).resolve().parent
N_TRAIN = 20_000
CHECKPOINTS = (1_000, 3_000, 6_000, 8_000, 20_000)
N_TEST = 200
N_PILOT = 200
RUNS = (
    ("exploring_starts", "es", 0.0, 42),
    ("epsilon_0.05", "epsilon", 0.05, 43),
    ("epsilon_0.20", "epsilon", 0.20, 44),
)
TEST_SEEDS = {"exploring_starts": 1234, "epsilon_0.05": 1235}
PILOT_SEED = 2026
TIE_RULE = "smallest feasible action index among exact maximisers"


def simulate_episode(model, start_idx, choose_action, rng):
    """Sample independent stock returns until a genuine boundary exit.

    The reward uses pre-projection wealth, including on the terminal trade.
    The next budget is the projected wealth, with no residual cash retained.
    """
    trajectory = []
    state = int(start_idx)
    while True:
        action = int(choose_action(state))
        if action not in model.feasible[state]:
            raise ValueError(f"Infeasible action {action} at state {state}")
        up = rng.random(d) < P_UP
        returns = np.where(up, R_PLUS, R_MINUS)
        wealth = float(G[state] + D[action] @ returns)
        trajectory.append((state, action, float(utility(wealth))))
        if wealth < L:
            return trajectory, "Low", len(trajectory), wealth
        if wealth >= H:
            return trajectory, "High", len(trajectory), wealth
        state = int(project(wealth))


def first_visit_update(trajectory, q, counts):
    """Use the discounted return from each pair's earliest time in the episode.

    First compute every return backwards, then select first visits forwards.
    Reverse traversal combined with a seen set would select *last* visits.
    """
    returns = np.empty(len(trajectory), dtype=float)
    value = 0.0
    for t in range(len(trajectory) - 1, -1, -1):
        value = trajectory[t][2] + GAMMA * value
        returns[t] = value
    seen = set()
    visited_states = set()
    for t, (state, action, _) in enumerate(trajectory):
        visited_states.add(state)
        pair = (state, action)
        if pair not in seen:
            seen.add(pair)
            counts[pair] += 1
            q[pair] += (returns[t] - q[pair]) / counts[pair]
    return visited_states


def greedy_action(model, q, state):
    actions = model.feasible[state]
    return int(actions[int(np.argmax(q[state, actions]))])


def policy_distribution(model, greedy, epsilon):
    """Retain exploration when constructing a frozen epsilon-greedy policy."""
    distribution = []
    for state in range(model.n_states):
        actions = model.feasible[state]
        probabilities = {action: epsilon / len(actions) for action in actions}
        probabilities[int(greedy[state])] += 1.0 - epsilon
        distribution.append(probabilities)
    return distribution


def length_summary(lengths, lower_exits, upper_exits):
    values = np.asarray(lengths, dtype=float)
    if int(lower_exits) + int(upper_exits) != len(values):
        raise AssertionError("Every episode must finish at Low or High")
    return {
        "episodes": len(values),
        "lower_exit_count": int(lower_exits),
        "upper_exit_count": int(upper_exits),
        "lower_exit_fraction": float(lower_exits / len(values)),
        "upper_exit_fraction": float(upper_exits / len(values)),
        "mean_weeks": float(values.mean()),
        "median_weeks": float(np.median(values)),
        "p95_weeks": float(np.quantile(values, 0.95)),
        "max_weeks": int(values.max()),
        "mean_weeks_standard_error": float(values.std(ddof=1) / np.sqrt(len(values)))
        if len(values) > 1 else 0.0,
    }


@dataclass
class ControlResult:
    q: np.ndarray
    counts: np.ndarray
    greedy: np.ndarray
    checkpoints: list
    training_summary: dict


def mc_control(model, kind, epsilon=0.0, n_episodes=N_TRAIN, seed=42,
               checkpoints=CHECKPOINTS):
    """Train one independent run; the policy stays fixed within each episode."""
    if kind not in ("es", "epsilon"):
        raise ValueError("kind must be 'es' or 'epsilon'")
    if kind == "epsilon" and not 0.0 < epsilon < 1.0:
        raise ValueError("The on-policy runs require epsilon in (0,1)")
    rng = np.random.default_rng(seed)
    q = np.zeros((model.n_states, model.n_actions), dtype=float)
    counts = np.zeros_like(q, dtype=np.int64)
    greedy = np.array([actions[0] for actions in model.feasible], dtype=int)
    all_pairs = [(state, action) for state in range(model.n_states)
                 for action in model.feasible[state]]
    records = []
    lengths = []
    low = high = 0
    requested_checkpoints = set(checkpoints)

    for episode in range(1, n_episodes + 1):
        if kind == "es":
            start, first_action = all_pairs[int(rng.integers(len(all_pairs)))]
            first = True

            def choose(state):
                nonlocal first
                if first:
                    first = False
                    return first_action
                return int(greedy[state])
        else:
            start = IDX_X0

            def choose(state):
                actions = model.feasible[state]
                if rng.random() < epsilon:
                    return actions[int(rng.integers(len(actions)))]
                return int(greedy[state])

        trajectory, exit_kind, weeks, _ = simulate_episode(model, start, choose, rng)
        lengths.append(weeks)
        low += exit_kind == "Low"
        high += exit_kind == "High"
        visited = first_visit_update(trajectory, q, counts)
        # Unvisited states retain the policy used for this episode.
        for state in visited:
            greedy[state] = greedy_action(model, q, state)

        if episode in requested_checkpoints:
            exploration = epsilon if kind == "epsilon" else 0.0
            dist = policy_distribution(model, greedy, exploration)
            values = model.policy_values(dist, tol=1e-10)
            action_x0 = int(greedy[IDX_X0])
            records.append({
                "episode": episode,
                "value_x0": float(values[IDX_X0]),
                "greedy_action_x0": action_x0,
                "greedy_portfolio_x0": D[action_x0].astype(int).tolist(),
                "greedy_policy": greedy.tolist(),
            })
            print(f"{kind}, epsilon={epsilon}: checkpoint {episode}, "
                  f"v(40)={values[IDX_X0]:.6f}, action={action_x0}, "
                  f"mean training weeks={np.mean(lengths):.2f}, "
                  f"max={max(lengths)}", flush=True)

    summary = length_summary(lengths, low, high)
    summary["feasible_pairs"] = len(all_pairs)
    summary["pairs_observed"] = sum(counts[state, action] > 0 for state, action in all_pairs)
    summary["minimum_pair_count"] = min(int(counts[state, action]) for state, action in all_pairs)
    return ControlResult(q, counts, greedy.copy(), records, summary)


def test_policy(model, greedy, epsilon, n_episodes=N_TEST, seed=1234):
    """Test a frozen policy on fresh, complete episodes from x0."""
    rng = np.random.default_rng(seed)

    def choose(state):
        actions = model.feasible[state]
        if epsilon > 0.0 and rng.random() < epsilon:
            return actions[int(rng.integers(len(actions)))]
        return int(greedy[state])

    lengths = []
    low = high = 0
    for _ in range(n_episodes):
        _, exit_kind, weeks, final_wealth = simulate_episode(model, IDX_X0, choose, rng)
        if exit_kind == "Low" and not final_wealth < L:
            raise AssertionError("Low must be an actual lower-boundary exit")
        if exit_kind == "High" and not final_wealth >= H:
            raise AssertionError("High must be an actual upper-boundary exit")
        low += exit_kind == "Low"
        high += exit_kind == "High"
        lengths.append(weeks)
    result = length_summary(lengths, low, high)
    result["seed"] = seed
    result["epsilon"] = epsilon
    result["greedy_action_x0"] = int(greedy[IDX_X0])
    return result


def exact_exit_diagnostics(model, greedy, epsilon):
    """Known-law checks for the frozen policy, separate from Table 2 samples."""
    distribution = policy_distribution(model, greedy, epsilon)
    transition = np.zeros((model.n_states, model.n_states))
    exits = np.zeros((model.n_states, 2))
    for state, action_probabilities in enumerate(distribution):
        for action, probability in action_probabilities.items():
            transition[state] += probability * model.transitions[state, action]
            exits[state] += probability * model.exit_probabilities[state, action]
    system = np.eye(model.n_states) - transition
    absorption = np.linalg.solve(system, exits)
    mean_weeks = np.linalg.solve(system, np.ones(model.n_states))
    return {
        "lower_exit_probability": float(absorption[IDX_X0, 0]),
        "upper_exit_probability": float(absorption[IDX_X0, 1]),
        "mean_weeks": float(mean_weeks[IDX_X0]),
    }


def verify_first_visit_and_exploration():
    """Small checks that distinguish first visits and preserve exploration."""
    q = np.zeros((2, 2))
    counts = np.zeros((2, 2), dtype=np.int64)
    trajectory = [(0, 0, 1.0), (1, 1, 2.0), (0, 0, 3.0)]
    visited = first_visit_update(trajectory, q, counts)
    assert visited == {0, 1}
    assert counts[0, 0] == counts[1, 1] == 1
    assert np.isclose(q[0, 0], 1.0 + GAMMA * 2.0 + GAMMA ** 2 * 3.0)
    assert np.isclose(q[1, 1], 2.0 + GAMMA * 3.0)
    assert counts.sum() == 2
    model = Model()
    greedy = np.array([actions[0] for actions in model.feasible])
    for epsilon in (0.0, 0.05, 0.20):
        distribution = policy_distribution(model, greedy, epsilon)
        for state, probabilities in enumerate(distribution):
            assert np.isclose(sum(probabilities.values()), 1.0)
            assert np.isclose(probabilities[int(greedy[state])],
                              1.0 - epsilon + epsilon / len(model.feasible[state]))
            assert set(probabilities) == set(model.feasible[state])

    class AlwaysDown:
        def random(self, size):
            return np.ones(size)

    trajectory, exit_kind, weeks, wealth = simulate_episode(
        model, IDX_X0, lambda state: 0, AlwaysDown())
    # The four-dollar portfolio loses $0.20, hence one whole grid step, each week.
    # Four consecutive losses do not constitute a boundary exit from x0=40.
    assert weeks == IDX_X0 + 1 and exit_kind == "Low" and wealth < L
    assert trajectory[4][0] == IDX_X0 - 4
    print("Task 3 verification passed: first visits, exploration, and genuine boundary exits.")


def main():
    verify_first_visit_and_exploration()
    model = Model()
    benchmark, _, _, _, _ = policy_iteration(model)
    benchmark_x0 = float(benchmark[IDX_X0])
    initial = np.array([actions[0] for actions in model.feasible], dtype=int)
    pilot = test_policy(model, initial, 0.0, N_PILOT, PILOT_SEED)
    payload = {
        "benchmark_value_x0": benchmark_x0,
        "episodes_per_run": N_TRAIN,
        "checkpoints": list(CHECKPOINTS),
        "tie_rule": TIE_RULE,
        "initial_q": 0.0,
        "initial_policy": "first feasible action (smallest menu index) at every state",
        "es_start_distribution": "uniform over all feasible (state, action) pairs",
        "epsilon_start_state": float(G[IDX_X0]),
        "episode_termination": "only actual pre-projection wealth < L or >= H; no cap or stop-loss",
        "pilot_initial_policy": pilot,
        "runs": {},
        "table2": {},
    }
    results_dir = BASE_DIR / "results"
    report_dir = BASE_DIR / "report"
    results_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    labels = {
        "exploring_starts": "Exploring starts",
        "epsilon_0.05": r"$\varepsilon=0.05$",
        "epsilon_0.20": r"$\varepsilon=0.20$",
    }
    figure, axis = plt.subplots(figsize=(6.3, 3.0))
    for (name, kind, epsilon, seed), marker in zip(RUNS, ("o", "s", "^")):
        result = mc_control(model, kind, epsilon, seed=seed)
        for checkpoint in result.checkpoints:
            checkpoint["gap"] = benchmark_x0 - checkpoint["value_x0"]
        run = {
            "kind": kind, "epsilon": epsilon, "training_seed": seed,
            "checkpoints": result.checkpoints,
            "training_summary": result.training_summary,
            "final_greedy_policy": result.greedy.tolist(),
            "final_greedy_action_x0": int(result.greedy[IDX_X0]),
            "final_greedy_portfolio_x0": D[int(result.greedy[IDX_X0])].astype(int).tolist(),
            "first_visit_counts": result.counts.tolist(),
            "q_values": result.q.tolist(),
            "final_exact_exit_diagnostics": exact_exit_diagnostics(model, result.greedy, epsilon),
        }
        payload["runs"][name] = run
        episodes = [point["episode"] for point in result.checkpoints]
        gaps = [point["gap"] for point in result.checkpoints]
        axis.plot(episodes, gaps, marker=marker, linewidth=1.5, label=labels[name])
        print(f"{name}: seed={seed}, gaps={gaps}", flush=True)
        if name in TEST_SEEDS:
            payload["table2"][name] = test_policy(
                model, result.greedy, epsilon, N_TEST, TEST_SEEDS[name])
        # Save after each completed run so long computations remain inspectable.
        (results_dir / "task3.json").write_text(
            json.dumps(payload, indent=2, default=lambda value: int(value)), encoding="utf-8")

    axis.set_xscale("log")
    axis.set_xlabel("Training episodes n")
    axis.set_ylabel(r"$v^*(x_0)-v^{\pi_n}(x_0)$")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(report_dir / "exploration_sensitivity.pdf", bbox_inches="tight")
    figure.savefig(report_dir / "exploration_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    print("Table 2 (fresh complete episodes):", flush=True)
    print(json.dumps(payload["table2"], indent=2), flush=True)
    print(f"Saved {results_dir / 'task3.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="check first-visit updates and policy probabilities without training")
    arguments = parser.parse_args()
    if arguments.verify_only:
        verify_first_visit_and_exploration()
    else:
        main()
