"""
MH6832 Assignment 1 -- Task 1: Value iteration.

This file also hosts the market / MDP model shared by Task 2 and Task 3,
so that every task uses exactly the same market, wealth grid and portfolio menu.

Run:  python task1_value_iteration.py
Output: value_iteration.pdf  (Figure 1: v_k(x0) versus sweep k)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1. Market: d = 10 independent binomial stocks (r_i^+ > 0, r_i^- in (-1,0),
#    pairwise distinct p_i in (0,1))
# ----------------------------------------------------------------------------
SEED = 42
rng = np.random.default_rng(SEED)

d = 10
R_PLUS = np.array([0.18, 0.12, 0.15, 0.09, 0.135, 0.165, 0.105, 0.195, 0.075, 0.21])
R_MINUS = np.array([-0.05, -0.03, -0.06, -0.04, -0.02, -0.07, -0.035, -0.08, -0.025, -0.09])
P_UP = np.array([0.40, 0.50, 0.45, 0.55, 0.35, 0.38, 0.60, 0.30, 0.65, 0.28])

assert d >= 10
assert np.all(R_PLUS > 0) and np.all((R_MINUS > -1) & (R_MINUS < 0))
assert len(set(np.round(P_UP, 10))) == d, "p_i must be pairwise distinct"

# ----------------------------------------------------------------------------
# 2. Wealth grid and state space
# ----------------------------------------------------------------------------
L = 20.0          # lower absorbing boundary: wealth < L  -> state Low
X0 = 40.0         # initial whole-dollar wealth
H = 50.0          # upper absorbing boundary: wealth >= H -> state High
GRID_STEP = 1.0
G = np.round(np.arange(L, H, GRID_STEP), 10)    # [L, H), whole-dollar grid
assert X0 in G
IDX_X0 = int(np.searchsorted(G, X0))

# CARA utility and discount factor (common to all tasks)
ALPHA = 0.015
GAMMA = 0.95
ETA = 1e-4        # stopping tolerance of Task 1 (Report: eta = 1e-4)

# ----------------------------------------------------------------------------
# 3. Finite portfolio menu D (dollar amounts a_i invested in stock i)
#    Each entry is feasible as soon as wealth >= L (min_a b(a) <= L).
# ----------------------------------------------------------------------------
D = [
    np.array([4, 0, 0, 0, 0, 0, 0, 0, 0, 0], float),        # 4   small
    np.array([3, 3, 0, 0, 0, 0, 0, 0, 0, 0], float),        # 6   small
    np.array([0, 10, 0, 0, 0, 0, 0, 0, 10, 0], float),      # 20  mixed   (risk-return pair A)
    np.array([0, 0, 0, 0, 0, 0, 20, 0, 0, 0], float),       # 20  concentrated (pair B)
    np.array([0, 0, 0, 0, 0, 0, 25, 0, 0, 0], float),       # 25  concentrated
    np.array([0, 0, 0, 0, 0, 0, 30, 0, 0, 0], float),       # 30  aggressive
    np.array([10, 10, 0, 0, 0, 0, 0, 0, 0, 0], float),      # 20  two stocks
]

B = np.array([a.sum() for a in D])
MIN_B = B.min()
assert MIN_B <= L, "min b(a) <= L is required"


def utility(y):
    """CARA utility U_alpha(y) = 1 - exp(-alpha*y)."""
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


# ----------------------------------------------------------------------------
# 4. Pre-computation of the MDP (exact, using the known law)
# ----------------------------------------------------------------------------
def all_outcomes():
    """Enumerate the 2^d return vectors and their probabilities."""
    codes = ((np.arange(2 ** d)[:, None] >> np.arange(d)[None, :]) & 1)
    Z = np.where(codes == 1, R_PLUS[None, :], R_MINUS[None, :])
    prob = np.prod(np.where(codes == 1, P_UP[None, :], 1 - P_UP[None, :]), axis=1)
    return Z, prob / prob.sum()


Z_OUT, PR_OUT = all_outcomes()          # (2^d, d), (2^d,)


def project(y):
    """Phi_G: index of largest grid point <= y, or -1 for a terminal state."""
    return np.searchsorted(G, y, side="right") - 1


class Model:
    """Finite, time-homogeneous MDP built from the market, grid and menu."""

    def __init__(self):
        self.G = G
        self.d = d
        self.D = D
        self.n_states = len(G)
        self.n_actions = len(D)
        # actions feasible at each state
        self.feasible = [[j for j in range(self.n_actions) if B[j] <= G[i] + 1e-9]
                         for i in range(self.n_states)]
        # reward R[i][j] and next-state index NX[i][j] for every (state, action)
        self.R = {}
        self.NX = {}
        self.MU = {}
        for i in range(self.n_states):
            for j in self.feasible[i]:
                y = G[i] + Z_OUT @ D[j]
                self.R[(i, j)] = utility(y)
                nx = project(y)
                nx[y >= H] = -1                        # High
                nx[y < L] = -1                         # Low
                self.NX[(i, j)] = nx
        # mean / variance of the dollar P&L of every portfolio
        mu_i = P_UP * R_PLUS + (1 - P_UP) * R_MINUS
        var_i = P_UP * (R_PLUS - mu_i) ** 2 + (1 - P_UP) * (R_MINUS - mu_i) ** 2
        for j, a in enumerate(D):
            self.MU[j] = float(a @ mu_i)
            self.MU[(j, "var")] = float((a ** 2) @ var_i)

    # -- Bellman helpers -----------------------------------------------------
    def q_values(self, i, V):
        """Return array of action values at state i (only feasible actions)."""
        acts = self.feasible[i]
        out = np.empty(len(acts))
        for k, j in enumerate(acts):
            nxt = self.NX[(i, j)]
            v_next = np.where(nxt >= 0, V[np.maximum(nxt, 0)], 0.0)
            out[k] = np.dot(PR_OUT, self.R[(i, j)] + GAMMA * v_next)
        return acts, out

    def greedy_policy(self, V):
        """Deterministic greedy policy {state: action index}."""
        pol = {}
        for i in range(self.n_states):
            acts, q = self.q_values(i, V)
            pol[i] = acts[int(np.argmax(q))]
        return pol

    def policy_values(self, dist, tol=1e-10, max_iter=5000):
        """Exact evaluation of a (possibly stochastic) policy by iteration.

        dist[i] = dict {action index: probability}
        """
        V = np.zeros(self.n_states)
        for _ in range(max_iter):
            V_new = np.zeros(self.n_states)
            for i in range(self.n_states):
                val = 0.0
                for j, pr in dist[i].items():
                    nxt = self.NX[(i, j)]
                    v_next = np.where(nxt >= 0, V[np.maximum(nxt, 0)], 0.0)
                    val += pr * np.dot(PR_OUT, self.R[(i, j)] + GAMMA * v_next)
                V_new[i] = val
            if np.max(np.abs(V_new - V)) < tol:
                return V_new
            V = V_new
        return V_new


# ----------------------------------------------------------------------------
# 5. Task 1: value iteration
# ----------------------------------------------------------------------------
def value_iteration(model, tol=ETA):
    V = np.zeros(model.n_states)                  # v_0 = 0, terminal values stay 0
    history = []
    for k in range(1, 10000):
        V_new = np.zeros(model.n_states)
        for i in range(model.n_states):
            acts, q = model.q_values(i, V)
            V_new[i] = q.max()
        delta = np.max(np.abs(V_new - V))
        V = V_new
        history.append(V[IDX_X0])
        if delta <= tol:
            break
    return V, np.array(history), k


def main():
    model = Model()
    V, hist, sweeps = value_iteration(model)
    pol = model.greedy_policy(V)

    v_x0 = V[IDX_X0]
    a_x0 = D[pol[IDX_X0]]

    print("=== Task 1: value iteration ===")
    print(f"d={d}, L={L}, x0={X0}, H={H}, alpha={ALPHA}, gamma={GAMMA}, eta={ETA}")
    print(f"grid size m={model.n_states}, |D|={model.n_actions}")
    print(f"converged in {sweeps} sweeps")
    print(f"final value v*(x0)   = {v_x0:.6f}")
    print(f"greedy portfolio a(x0) = {a_x0.astype(int).tolist()}")
    print("\nmean / variance trade-off of two portfolios feasible at x0:")
    for j in (2, 3):
        print(f"  a_{j} = {D[j].astype(int).tolist()}  mean={model.MU[j]:.4f}"
              f"  var={model.MU[(j,'var')]:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(hist) + 1), hist, lw=2)
    ax.set_xlabel("sweep k")
    ax.set_ylabel(r"$v_k(x_0)$")
    ax.set_title("Task 1: value iteration convergence")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs("report", exist_ok=True)
    fig.savefig(os.path.join("report", "value_iteration.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved figure -> value_iteration.pdf")

    return model, V, pol


if __name__ == "__main__":
    main()
