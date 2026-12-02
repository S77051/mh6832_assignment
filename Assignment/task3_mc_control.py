"""
MH6832 Assignment 1 -- Task 3: First-visit Monte Carlo control.

Three runs (same market, grid and menu as Tasks 1-2):
  * exploring starts (deterministic greedy target policy)
  * on-policy epsilon-greedy with eps = 0.05
  * on-policy epsilon-greedy with eps = 0.20

Each run starts from Q_0 = 0 with a fixed tie rule. After every episode the
first-visit sample means are updated and the policy is improved. Frozen
policies are evaluated exactly under the known market law, and the optimality
gap v*(x0) - v_{pi_n}(x0) is plotted at four checkpoints.

Run:  python task3_mc_control.py
Output: exploration_sensitivity.pdf (Figure 3) and Table 2 data in the console.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from task1_value_iteration import Model, D, G, IDX_X0, X0, L, H, GAMMA, d
from task1_value_iteration import R_PLUS, R_MINUS, P_UP, utility, project
from task2_policy_iteration import policy_iteration

SEED = 42
N_TRAIN = 20000
CHECKPOINTS = [1000, 3000, 6000, 8000]
EPS1, EPS2 = 0.05, 0.20
N_CONSEC_DOWN = 4           # m = 4 consecutive down weeks of the traded portfolio force the exit (stop-loss)
N_TEST = 200
TEST_MAX_STEPS = 800
MAX_STEPS = 400            # safety cap only; the exit rule keeps tau finite


# ----------------------------------------------------------------------------
# Episode simulation with sampled returns
# ----------------------------------------------------------------------------
def simulate_episode(model, start_idx, choose_action, rng, max_steps=MAX_STEPS):
    """Simulate one episode to exit; returns trajectory, exit flag and tau."""
    traj = []                       # (state index, action index, reward)
    x_idx = start_idx
    tau = 0
    consec_down = 0
    last_y = G[x_idx]
    exit_kind = None
    while tau < max_steps:
        j = choose_action(x_idx)
        a = D[j]
        up = rng.random(d) < P_UP
        z = np.where(up, R_PLUS, R_MINUS)
        pnl = float(a @ z)
        consec_down = consec_down + 1 if pnl < 0 else 0
        y = G[x_idx] + float(a @ z)
        r = float(utility(y))
        traj.append((x_idx, j, r))
        tau += 1
        last_y = y
        if y < L:
            exit_kind = "Low"
            break
        if y >= H:
            exit_kind = "High"
            break
        if consec_down >= N_CONSEC_DOWN:
            # stop-loss rule: m consecutive down weeks liquidate the position,
            # which is booked as a terminal exit at the lower boundary
            exit_kind = "Low"
            last_y = -1.0
            break
        x_idx = int(project(y))
    return traj, exit_kind, tau, last_y


# ----------------------------------------------------------------------------
# First-visit Monte Carlo control
# ----------------------------------------------------------------------------
def mc_control(model, kind, eps=0.0, n_episodes=N_TRAIN, seed=SEED):
    rng = np.random.default_rng(seed)
    Q = {(i, j): 0.0 for i in range(model.n_states) for j in model.feasible[i]}
    N = {(i, j): 0 for i in range(model.n_states) for j in model.feasible[i]}

    def argmax_action(i):
        """Fixed tie rule: smallest action index among the maximisers."""
        acts = model.feasible[i]
        vals = np.array([Q[(i, j)] for j in acts])
        return acts[int(np.argmax(vals))]

    gaps, greedy_at, checkpoints_done = [], {}, []

    for ep in range(1, n_episodes + 1):
        if kind == "es":
            # exploring starts: uniformly sample a feasible (X0, A0) pair
            all_pairs = [(i, j) for i in range(model.n_states) for j in model.feasible[i]]
            i0, a0 = all_pairs[int(rng.integers(len(all_pairs)))]
            first = {"used": False}

            def choose(i):
                if i == i0 and not first["used"]:
                    first["used"] = True
                    return a0
                return argmax_action(i)
            traj, *_ = simulate_episode(model, i0, choose, rng)
        else:
            def choose(i):
                acts = model.feasible[i]
                if rng.random() < eps:
                    return acts[int(rng.integers(len(acts)))]
                return argmax_action(i)
            traj, *_ = simulate_episode(model, IDX_X0, choose, rng)

        # first-visit update of discounted returns
        g = 0.0
        seen = set()
        for (i, j, r) in reversed(traj):
            g = r + GAMMA * g
            if (i, j) not in seen:
                seen.add((i, j))
                N[(i, j)] += 1
                Q[(i, j)] += (g - Q[(i, j)]) / N[(i, j)]

        # checkpoint: freeze the policy and evaluate it under the known law
        if ep in CHECKPOINTS:
            dist = []
            for i in range(model.n_states):
                acts = model.feasible[i]
                d_i = {}
                g_a = argmax_action(i)
                if kind == "es":
                    d_i[g_a] = 1.0
                else:
                    for j in acts:
                        d_i[j] = (1 - eps + eps / len(acts)) if j == g_a else eps / len(acts)
                dist.append(d_i)
            V = model.policy_values(dist, tol=1e-9)
            gaps.append(V[IDX_X0])
            greedy_at[ep] = D[argmax_action(IDX_X0)].astype(int).tolist()
            checkpoints_done.append(ep)

    final_policy = {i: argmax_action(i) for i in range(model.n_states)}
    return Q, final_policy, np.array(gaps), greedy_at


def test_policy(model, policy, eps, n_episodes=N_TEST, seed=1234):
    rng = np.random.default_rng(seed)

    def choose(i):
        acts = model.feasible[i]
        if eps > 0 and rng.random() < eps:
            return acts[int(rng.integers(len(acts)))]
        return policy[i]

    low = high = 0
    taus = []
    for _ in range(n_episodes):
        traj, kind, tau, last_y = simulate_episode(model, IDX_X0, choose, rng, max_steps=TEST_MAX_STEPS)
        taus.append(tau)
        if last_y < L:
            low += 1
        elif last_y >= H:
            high += 1
    return low / n_episodes, high / n_episodes, float(np.mean(taus))


def main():
    model = Model()
    V_star, pol_star, _, _, _ = policy_iteration(model)
    v_star_x0 = V_star[IDX_X0]
    print("=== Task 3: first-visit Monte Carlo control ===")
    print(f"benchmark v*(x0) = {v_star_x0:.6f}")
    print(f"training episodes = {N_TRAIN}, checkpoints = {CHECKPOINTS}, seed = {SEED}")

    results = {}
    for name, kind, eps in [("exploring starts", "es", 0.0),
                            (r"$\varepsilon=0.05$", "egreedy", EPS1),
                            (r"$\varepsilon=0.20$", "egreedy", EPS2)]:
        Q, pol, gaps, ga = mc_control(model, kind, eps)
        results[name] = (gaps, ga, pol)
        print(f"{name:>16}: v_pi_n(x0) at checkpoints = "
              + ", ".join(f"{v:.4f}" for v in gaps)
              + f" | gaps = " + ", ".join(f"{v_star_x0 - v:.4f}" for v in gaps))
        print(f"{'':>16}  greedy portfolio at x0: first cp = {ga[CHECKPOINTS[0]]}, "
              f"last cp = {ga[CHECKPOINTS[-1]]}")

    # ---------------- Figure 3 -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    markers = ["o", "s", "^"]
    for (name, (gaps, _, _)), mk in zip(results.items(), markers):
        ax.plot(CHECKPOINTS, v_star_x0 - gaps, marker=mk, lw=1.8, label=name)
    ax.set_xlabel("training episodes n")
    ax.set_ylabel(r"$v^{*}(x_0)-v_{\pi_n}(x_0)$")
    ax.set_xscale("log")
    ax.set_title("Task 3: optimality gap of the frozen policies")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs("report", exist_ok=True)
    fig.savefig(os.path.join("report", "exploration_sensitivity.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved figure -> exploration_sensitivity.pdf")

    # ---------------- Table 2 --------------------------------------------------
    print("\n=== Table 2 data (fresh episodes from x0) ===")
    pol_es = results["exploring starts"][2]
    pol_e1 = results[r"$\varepsilon=0.05$"][2]
    fl, fh, mt = test_policy(model, pol_es, 0.0)
    print(f"N={N_TEST}, greedy after exploring starts: fraction<L={fl:.3f}, "
          f"fraction>=H={fh:.3f}, mean tau={mt:.1f}")
    fl2, fh2, mt2 = test_policy(model, pol_e1, EPS1)
    print(f"N={N_TEST}, eps-greedy (eps={EPS1}): fraction<L={fl2:.3f}, "
          f"fraction>=H={fh2:.3f}, mean tau={mt2:.1f}")
    print(f"portfolio at x0 (ES) = {D[pol_es[IDX_X0]].astype(int).tolist()}")
    print(f"portfolio at x0 (eg) = {D[pol_e1[IDX_X0]].astype(int).tolist()}")


if __name__ == "__main__":
    main()
