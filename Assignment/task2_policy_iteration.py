"""
MH6832 Assignment 1 -- Task 2: Policy iteration.

Uses exactly the same market, grid and portfolio menu as Task 1
(they are built in task1_value_iteration.py).

Run:  python task2_policy_iteration.py
Output: policy_iteration.pdf  (Figure 2: v_{pi_j}(x0) versus policy round j)
        printed Table 1 data (portfolio choices at selected wealth levels)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from task1_value_iteration import (
    Model, D, G, IDX_X0, X0, ETA, GAMMA, d, L, H, ALPHA,
    utility, Z_OUT, PR_OUT,
)

EVAL_TOL = 1e-6          # tolerance of iterative policy evaluation


def initial_policy(model):
    """Feasible deterministic policy: first menu entry feasible at each state."""
    return {i: model.feasible[i][0] for i in range(model.n_states)}


def evaluate(model, policy, tol=EVAL_TOL, max_iter=20000):
    """Iterative policy evaluation under the known market law."""
    dist = [{policy[i]: 1.0} for i in range(model.n_states)]
    return model.policy_values(dist, tol=tol, max_iter=max_iter)


def improve(model, V):
    """Greedy improvement; ties keep the current portfolio (stable argmax)."""
    pol = {}
    for i in range(model.n_states):
        acts, q = model.q_values(i, V)
        pol[i] = acts[int(np.argmax(q))]
    return pol


def policy_iteration(model, max_rounds=100, keep_ties=True):
    pol = initial_policy(model)
    hist = []
    snapshots = [{i: pol[i] for i in range(model.n_states)}]
    rounds = 0
    for j in range(max_rounds):
        V = evaluate(model, pol)
        hist.append(V[IDX_X0])
        new = improve(model, V)
        if keep_ties:
            # only switch when the new action is strictly better
            for i in range(model.n_states):
                acts, q = model.q_values(i, V)
                cur = pol[i]
                best = acts[int(np.argmax(q))]
                if np.isclose(q[acts.index(cur)] if cur in acts else -np.inf,
                              q.max(), atol=1e-12):
                    new[i] = cur                     # keep current portfolio in a tie
        snapshots.append({i: new[i] for i in range(model.n_states)})
        rounds = j + 1
        if all(new[i] == pol[i] for i in range(model.n_states)):
            break
        pol = new
    V = evaluate(model, pol)
    hist.append(V[IDX_X0])
    return V, pol, np.array(hist), snapshots, rounds


def main():
    from task1_value_iteration import value_iteration

    model = Model()
    V_pi, pol_pi, hist, snaps, rounds = policy_iteration(model)

    # benchmark from value iteration (Task 1)
    V_vi, _, sweeps = value_iteration(model)

    print("=== Task 2: policy iteration ===")
    print(f"rounds to converge = {rounds}")
    print(f"v_pi(x0) = {V_pi[IDX_X0]:.6f}   vs  value iteration v(x0) = {V_vi[IDX_X0]:.6f}"
          f"   |diff| = {abs(V_pi[IDX_X0]-V_vi[IDX_X0]):.2e}")
    print(f"final portfolio at x0 = {D[pol_pi[IDX_X0]].astype(int).tolist()}")

    print("\n=== Table 1 data: portfolio choices at selected wealth levels ===")
    for x in (22.0, 34.0, 46.0):
        i = int(np.searchsorted(G, x))
        print(f"wealth={x:5.1f} | initial={D[snaps[0][i]].astype(int).tolist()}"
              f" | after 1st improvement={D[snaps[1][i]].astype(int).tolist()}"
              f" | final={D[pol_pi[i]].astype(int).tolist()}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(0, len(hist)), hist, lw=2, marker="o")
    ax.set_xlabel("policy round j")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.set_title("Task 2: policy iteration convergence")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs("report", exist_ok=True)
    fig.savefig(os.path.join("report", "policy_iteration.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved figure -> policy_iteration.pdf")

    return model, V_pi, pol_pi


if __name__ == "__main__":
    main()
