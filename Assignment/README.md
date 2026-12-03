# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Individual assignment for **[MH6832] Reinforcement Learning for Finance**
(Nanyang Technological University, Trimester 1 2026, Kyunghyun PARK).

The repository contains the code for Tasks 1–3, the generated figures and the
LaTeX source of the 2-page report.

Note: Python scripts **cannot run directly on GitHub web browser page**.
You need to clone this repository to your local machine.

---

## 1. Environment

* Python 3.10+ (tested on 3.14)
* numpy >= 1.24
* matplotlib >= 3.7

```bash
pip install numpy matplotlib
```

No other dependency is needed; everything (market, grid, portfolio menu,
value iteration, policy iteration, Monte-Carlo control) is implemented from
scratch.

---

## 2. Repository structure

```
./Assignment/
├── README.md
├── task1_value_iteration.py     # Task 1  -> value_iteration.pdf
├── task2_policy_iteration.py    # Task 2  -> policy_iteration.pdf + Table 1 data
├── task3_mc_control.py          # Task 3  -> exploration_sensitivity.pdf + Table 2 data
└── report/
    ├── MH6832_Report.tex
    ├── value_iteration.pdf
    ├── policy_iteration.pdf
    └── exploration_sensitivity.pdf
```

`task1_value_iteration.py` also defines the **shared MDP model** (`Model`),
which Tasks 2 and 3 import, so all three tasks provably use the same market,
wealth grid and portfolio menu.

---

## 3. How to run (exactly the commands used for the report)

Your computer needs to have Git for Windows installed.
The following commands must be executed in the Bash window. Press Win + R to open the Run dialog, type git-bash or bash, and press Enter to enter the Bash window.
If python is not available, use python3 instead.

```bash
git clone https://github.com/S77051/mh6832_assignment.git
cd mh6832_assignment/Assignment

# create virtual environment
python -m venv .venv

source .venv/Scripts/activate

pip install numpy matplotlib

python task1_value_iteration.py     # writes report/value_iteration.pdf
python task2_policy_iteration.py    # writes report/policy_iteration.pdf, prints Table 1
python task3_mc_control.py          # writes report/exploration_sensitivity.pdf, prints Table 2
```

Each script prints the numbers needed for the report (final value, greedy
portfolio, Table 1 / Table 2 rows). 

To rebuild the report, open `report/MH6832_Report.tex`, keep the three
PDF figures in the same folder and compile with pdfLaTeX (or upload the whole
`report/` folder to Overleaf).

---

## 4. Model and experimental setup (common to all tasks)

| Item | Value |
|---|---|
| Stocks | `d = 10`, independent weekly binomial returns |
| Up / down returns | `r_i^+` in 0.075–0.21, `r_i^-` in −0.09–−0.02 |
| Up probabilities | `p_i` pairwise distinct in 0.28–0.65 |
| Wealth grid | `G = {20, 21, ..., 49}`, step 1, `m = 30` states |
| Boundaries | `L = 20` (state `Low`), `H = 50` (state `High`) |
| Initial wealth | `x_0 = 40` |
| Portfolio menu | 7 dollar-allocation vectors, `min_a b(a) = 4 <= L` |
| Utility | CARA `U_alpha(y) = 1 - exp(-alpha y)`, `alpha = 0.015` |
| Discount | `gamma = 0.95` (weekly) |
| Stopping time | `tau = inf{t>=1 : X_t in {Low, High}}` |
| Force exit | stop-loss: `m = 4` consecutive down weeks of the traded portfolio |
| Random seed | `SEED = 42` |
| VI tolerance | `eta = 1e-4` |
| Policy-evaluation tolerance | `1e-6` (Task 2), `1e-9` (Task 3 frozen policies) |
| MC training budget | 20 000 episodes, checkpoints 1 000 / 3 000 / 6 000 / 8 000 |
| MC exploration | exploring starts; `epsilon = 0.05`; `epsilon = 0.20` |
| MC test | `N = 200` fresh episodes per policy |

The projection `Phi_G` maps the pre-projection wealth `Y_{t+1}` to the largest
grid point not exceeding it, so the fractional part is not carried forward;
`Y_{t+1} < L` and `Y_{t+1} >= H` are the absorbing exits `Low` and `High`.

---

## 5. What each file does

### `task1_value_iteration.py` — Task 1, value iteration
* builds the market, the grid, the portfolio menu and the exact transition
  kernels (all 2^10 = 1024 return vectors are enumerated once);
* sweeps `v_{k+1} = B* v_k` over all 30 grid states until
  `max |v_{k+1} - v_k| <= eta = 1e-4`;
* writes `value_iteration.pdf` (Figure 1: `v_k(x_0)` versus sweep `k`);
* prints the final value at `x_0` and the greedy portfolio.

### `task2_policy_iteration.py` — Task 2, policy iteration
* starts from the feasible deterministic policy “first feasible menu entry”;
* alternates **iterative policy evaluation** under the known law with **greedy
  improvement**, keeping the current portfolio in a tie, until the policy is
  unchanged;
* writes `policy_iteration.pdf` (Figure 2: `v_{pi_j}(x_0)` versus round `j`);
* prints the Table 1 rows (initial / after first improvement / final portfolio at
  selected wealth levels) and the comparison with Task 1.

### `task3_mc_control.py` — Task 3, first-visit Monte-Carlo control
* implements first-visit MC control with `q_0 = 0` and a fixed tie rule
  (smallest action index among the maximisers);
* run 1: **exploring starts** (uniform over all feasible `(X_0, A_0)` pairs,
  then follow the current deterministic greedy policy);
* runs 2 and 3: **on-policy epsilon-greedy** with `epsilon = 0.05` and `0.20`,
  started from `x_0`;
* after every episode the first-visit discounted return updates
  `q_n(x,a)` and the greedy targets;
* frozen policies are evaluated **exactly under the known law** at the four
  checkpoints, and the optimality gap `v*(x_0) - v_{pi_n}(x_0)` is plotted in
  `exploration_sensitivity.pdf` (Figure 3, log x-axis);
* finally tests the final exploring-starts policy and the final
  `epsilon = 0.05` policy on `N = 200` fresh episodes and prints the Table 2 rows
  (fractions of `Low` / `High` exits and mean `tau`).

---

## 6. Deliverables produced

| Deliverable | Produced by |
|---|---|
| Figure 1 `report/value_iteration.pdf` | `task1_value_iteration.py` |
| Figure 2 `report/policy_iteration.pdf` | `task2_policy_iteration.py` |
| Table 1 data | `task2_policy_iteration.py` (console) |
| Figure 3 `report/exploration_sensitivity.pdf` | `task3_mc_control.py` |
| Table 2 data | `task3_mc_control.py` (console) |
| 2-page PDF report | `report/MH6832_Report.tex` |

---

## 7. Remark (academic integrity)

All code and text in this repository were written independently: **None**.
