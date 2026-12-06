"""Task 1: value iteration and the shared binomial-market MDP.

Run from this directory: python task1_value_iteration.py
Outputs: report/value_iteration.pdf and results/task1.json.
"""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
SEED = 42  # The market parameters below are fixed, not randomly generated.
d = 10
P_INITIAL = np.full(d, 100.0)  # Positive prices; subsequent prices compound the returns.
R_PLUS = np.array([.18, .12, .15, .09, .135, .165, .105, .195, .075, .21])
R_MINUS = np.array([-.05, -.03, -.06, -.04, -.02, -.07, -.035, -.08, -.025, -.09])
P_UP = np.array([.40, .50, .45, .55, .35, .38, .48, .30, .65, .28])
L, X0, H = 20.0, 40.0, 50.0
GRID_STEP = 2.0
G = np.arange(L, H, GRID_STEP)
IDX_X0 = int(np.searchsorted(G, X0))
ALPHA, GAMMA, ETA = .015, .95, 1e-4

# Fixed dollar allocations; action IDs are zero based in code and output.
D = [
    np.array(a, dtype=float) for a in [
        [4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [3, 3, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 10, 0, 0, 0, 0, 0, 0, 10, 0],
        [0, 0, 0, 0, 0, 0, 20, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 25, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 30, 0, 0, 0],
        [10, 10, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
]
B = np.array([a.sum() for a in D])
MIN_B = float(B.min())


def utility(y):
    """Reward uses wealth before projection, including the final trade."""
    return -np.expm1(-ALPHA * np.asarray(y, dtype=float))


def all_outcomes():
    """Enumerate independent returns under the stated, known market law."""
    bits = (np.arange(2**d)[:, None] >> np.arange(d)) & 1
    returns = np.where(bits, R_PLUS, R_MINUS)
    probabilities = np.prod(np.where(bits, P_UP, 1 - P_UP), axis=1)
    return returns, probabilities


Z_OUT, PR_OUT = all_outcomes()


def project(y):
    """Return the next grid index; -1 represents either absorbing exit."""
    y = np.asarray(y)
    index = np.searchsorted(G, y, side="right") - 1
    return np.where((y < L) | (y >= H), -1, index)


class Model:
    """Exact finite MDP; absorbing continuation values are always zero."""

    def __init__(self):
        assert d >= 10 and np.all(P_INITIAL > 0) and np.all(R_PLUS > 0)
        assert np.all((R_MINUS > -1) & (R_MINUS < 0))
        assert np.all((P_UP > 0) & (P_UP < 1)) and len(set(P_UP)) == d
        assert 0 < L < X0 < H and X0 in G and MIN_B <= L
        assert all(np.all(a >= 0) and np.any(a > 0) for a in D)
        assert np.isclose(PR_OUT.sum(), 1, atol=1e-14, rtol=0)
        self.G, self.d, self.D = G, d, D
        self.n_states, self.n_actions = len(G), len(D)
        self.feasible = [[j for j in range(len(D)) if B[j] <= x] for x in G]
        self.feasible_mask = B[None, :] <= G[:, None]
        shape = (self.n_states, self.n_actions)
        self.expected_rewards = np.zeros(shape)
        self.transitions = np.zeros(shape + (self.n_states,))
        self.exit_probabilities = np.zeros(shape + (2,))  # Low, High
        # Outcome-level arrays retained to allow independent checks.
        self.R, self.NX, self.MU = {}, {}, {}
        for i, x in enumerate(G):
            for a in self.feasible[i]:
                y = x + Z_OUT @ D[a]
                rewards, nxt = utility(y), project(y)
                self.R[i, a], self.NX[i, a] = rewards, nxt
                self.expected_rewards[i, a] = PR_OUT @ rewards
                inside = nxt >= 0
                self.transitions[i, a] = np.bincount(
                    nxt[inside], weights=PR_OUT[inside], minlength=self.n_states
                )
                self.exit_probabilities[i, a] = [
                    PR_OUT[y < L].sum(), PR_OUT[y >= H].sum()
                ]
        mean = P_UP * R_PLUS + (1 - P_UP) * R_MINUS
        variance = P_UP * (1 - P_UP) * (R_PLUS - R_MINUS)**2
        for a, allocation in enumerate(D):
            self.MU[a] = float(allocation @ mean)
            self.MU[a, "var"] = float(allocation**2 @ variance)
        total_mass = self.transitions.sum(axis=2) + self.exit_probabilities.sum(axis=2)
        assert np.max(abs(total_mass[self.feasible_mask] - 1)) < 1e-13

    def action_values(self, values):
        q = self.expected_rewards + GAMMA * (self.transitions @ values)
        return np.where(self.feasible_mask, q, -np.inf)

    def q_values(self, i, values):
        actions = self.feasible[i]
        q = self.expected_rewards[i, actions] + GAMMA * (
            self.transitions[i, actions] @ values
        )
        return actions, q

    def greedy_policy(self, values):
        return dict(enumerate(np.argmax(self.action_values(values), axis=1).tolist()))

    def policy_kernel(self, dist):
        """Aggregate the kernel of a deterministic or stochastic policy."""
        weights = np.zeros((self.n_states, self.n_actions))
        for i in range(self.n_states):
            for a, probability in dist[i].items():
                if a not in self.feasible[i] or probability < 0:
                    raise ValueError("Policy uses an infeasible action or negative probability")
                weights[i, a] = probability
        if not np.allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise ValueError("Policy probabilities must sum to one at every state")
        rewards = np.sum(weights * self.expected_rewards, axis=1)
        transitions = np.einsum("ia,iaj->ij", weights, self.transitions)
        exits = np.einsum("ia,iak->ik", weights, self.exit_probabilities)
        return rewards, transitions, exits

    def policy_values(self, dist, tol=1e-10, max_iter=None):
        """Evaluate the known-law policy by solving (I-gamma P)v = r.

        tol controls the checked Bellman residual; max_iter is accepted for
        compatibility and is unnecessary for this direct linear solve.
        """
        rewards, transitions, _ = self.policy_kernel(dist)
        values = np.linalg.solve(np.eye(self.n_states) - GAMMA * transitions, rewards)
        self.last_evaluation_residual = float(np.max(abs(
            values - rewards - GAMMA * (transitions @ values)
        )))
        if self.last_evaluation_residual > tol:
            raise ArithmeticError("Policy-evaluation residual exceeds tolerance")
        return values


def value_iteration(model, tol=ETA):
    """Synchronous sweeps from v_0 = 0; return values, history, sweep count."""
    values = np.zeros(model.n_states)
    history = [0.0]
    for sweep in range(1, 10000):
        updated = model.action_values(values).max(axis=1)
        delta = float(np.max(abs(updated - values)))
        values = updated
        history.append(float(values[IDX_X0]))
        if delta <= tol:
            return values, np.asarray(history), sweep
    raise RuntimeError("Value iteration did not meet the stopping tolerance")


def main():
    model = Model()
    values, history, sweeps = value_iteration(model)
    policy = model.greedy_policy(values)
    residual = float(np.max(abs(model.action_values(values).max(axis=1) - values)))
    # A direct comparison against v_(k-1) reconstructs the stated stopping test.
    previous = np.zeros(model.n_states)
    for _ in range(sweeps - 1):
        previous = model.action_values(previous).max(axis=1)
    delta = float(np.max(abs(values - previous)))
    result = {
        "sweeps": sweeps, "tolerance": ETA, "last_sweep_delta": delta,
        "bellman_residual": residual,
        "sup_error_bound_from_stopping_test": GAMMA * delta / (1 - GAMMA),
        "value_x0": float(values[IDX_X0]), "greedy_action_x0": policy[IDX_X0],
        "greedy_portfolio_x0": D[policy[IDX_X0]].tolist(),
        "sweep_numbers": list(range(sweeps + 1)), "history_x0": history.tolist(),
        "values": values.tolist(), "greedy_policy": [policy[i] for i in range(len(G))],
        "grid": G.tolist(), "market": {
            "initial_prices": P_INITIAL.tolist(), "r_plus": R_PLUS.tolist(),
            "r_minus": R_MINUS.tolist(), "p_up": P_UP.tolist()
        }, "menu": [a.tolist() for a in D],
        "portfolio_mean_variance": [[model.MU[a], model.MU[a, "var"]] for a in range(len(D))],
    }
    (BASE_DIR / "results").mkdir(exist_ok=True)
    (BASE_DIR / "report").mkdir(exist_ok=True)
    (BASE_DIR / "results/task1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(4.0, 2.25))
    ax.plot(np.arange(sweeps + 1), history, linewidth=1.6)
    ax.set(xlabel="Sweep k", ylabel=r"$v_k(x_0)$")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "report/value_iteration.pdf")
    plt.close(fig)
    print(f"VI: {sweeps} sweeps; v(40)={values[IDX_X0]:.10f}; action={policy[IDX_X0]}")
    print(f"Last delta={delta:.3e}; Bellman residual={residual:.3e}")
    return model, values, policy


if __name__ == "__main__":
    main()
