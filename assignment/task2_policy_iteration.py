"""Task 2: exact policy evaluation and stable policy improvement.

Run: python task2_policy_iteration.py
Outputs: report/policy_iteration.pdf and results/task2.json.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from task1_value_iteration import Model, D, G, IDX_X0, GAMMA, BASE_DIR, value_iteration

EVAL_TOL = 1e-10  # Maximum accepted residual of the direct policy evaluation.
TIE_TOL = 1e-12  # Absolute tolerance only; no relative tie tolerance.


def initial_policy(model):
    return {i: model.feasible[i][0] for i in range(model.n_states)}


def evaluate(model, policy, tol=EVAL_TOL, max_iter=None):
    return model.policy_values([{policy[i]: 1.0} for i in range(model.n_states)], tol=tol)


def improve(model, values, current=None, tie_tol=TIE_TOL):
    """Keep the current action if it is tied with the best feasible action."""
    result = {}
    for i in range(model.n_states):
        actions, q = model.q_values(i, values)
        best = int(np.argmax(q))
        if current is not None and q[best] - q[actions.index(current[i])] <= tie_tol:
            result[i] = current[i]
        else:
            result[i] = actions[best]
    return result


def policy_iteration(model, max_rounds=100, keep_ties=True):
    """History contains pi_0 through the final evaluated policy exactly once."""
    policy = initial_policy(model)
    history, snapshots = [], []
    for round_number in range(max_rounds):
        values = evaluate(model, policy)
        history.append(float(values[IDX_X0]))
        snapshots.append(policy.copy())
        updated = improve(model, values, current=policy if keep_ties else None)
        if updated == policy:
            return values, policy, np.asarray(history), snapshots, round_number + 1
        policy = updated
    raise RuntimeError("Policy iteration did not stabilize")


def main():
    model = Model()
    values, policy, history, snapshots, rounds = policy_iteration(model)
    vi_values, _, vi_sweeps = value_iteration(model)
    discrepancy = float(np.max(abs(values - vi_values)))
    residual = float(np.max(abs(model.action_values(values).max(axis=1) - values)))
    table1 = []
    for wealth in (22, 34, 48):
        i = int(np.searchsorted(G, wealth))
        table1.append({"wealth": wealth, "initial": snapshots[0][i],
                       "after_first_improvement": snapshots[1][i], "final": policy[i]})
    result = {
        "evaluation_rounds": rounds, "policy_improvements": rounds - 1,
        "evaluation_residual_tolerance": EVAL_TOL, "absolute_tie_tolerance": TIE_TOL,
        "value_x0": float(values[IDX_X0]), "benchmark_bellman_residual": residual,
        "history_x0": history.tolist(), "policy_rounds": list(range(len(history))),
        "policies": [[p[i] for i in range(len(G))] for p in snapshots],
        "values": values.tolist(), "final_policy": [policy[i] for i in range(len(G))],
        "action_x0": policy[IDX_X0], "table1": table1,
        "vi_sweeps": vi_sweeps, "vi_value_x0": float(vi_values[IDX_X0]),
        "vi_pi_difference_x0": float(values[IDX_X0] - vi_values[IDX_X0]),
        "vi_pi_sup_difference": discrepancy,
        "vi_pi_differing_greedy_states": [float(G[i]) for i, a in model.greedy_policy(vi_values).items()
                                         if a != policy[i]],
    }
    (BASE_DIR / "results").mkdir(exist_ok=True)
    (BASE_DIR / "report").mkdir(exist_ok=True)
    (BASE_DIR / "results/task2.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(4.0, 2.25))
    ax.plot(range(len(history)), history, marker="o", linewidth=1.6)
    ax.set(xlabel="Policy round j", ylabel=r"$v^{\pi_j}(x_0)$", xticks=range(len(history)))
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "report/policy_iteration.pdf")
    plt.close(fig)
    print(f"PI: {rounds} evaluations, {rounds-1} improvements; v*(40)={values[IDX_X0]:.10f}")
    print(f"Bellman residual={residual:.3e}; VI/PI sup difference={discrepancy:.3e}")
    for row in table1:
        print(row)
    return model, values, policy


if __name__ == "__main__":
    main()
