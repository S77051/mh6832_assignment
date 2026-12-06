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
* numpy >= 2.5.5
* matplotlib >= 3.11.2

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
└── results/
    ├── task1.json
    ├── task2.json
    └── task3.json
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

## 4. Model and experiment settings

| Item | Setting |
|---|---|
| Market | 10 independent binomial stocks; fixed returns and distinct up probabilities in Task 1 source |
| Wealth | `G = {20, 22, ..., 48}`, step 2, `L = 20`, `x0 = 40`, `H = 50` |
| Portfolios | 7 fixed dollar-allocation vectors; only affordable actions are feasible |
| Utility and discount | `U(y) = 1 - exp(-0.015*y)`, `gamma = 0.95` |
| Projection and exit | Reward uses pre-projection wealth; continue from the lower grid point; exit only at `y < L` or `y >= H` |
| Episode simulation | Every episode runs to an actual boundary exit; no stop-loss or step cap |
| Value iteration | Starts at zero; maximum sweep change at most `1e-4` |
| Policy iteration | Starts at the first feasible action; direct policy evaluation; residual at most `1e-10`; retain current action within absolute tie tolerance `1e-12` |
| MC initialization | Each run has its own zero action values; smallest feasible action ID resolves exact ties |
| MC update | Discounted return from the first visit to each state-action pair; sample-mean update and improvement after each episode; retain unvisited-state policies |
| Exploring starts | Uniform over all feasible state-action pairs, then deterministic policy; seed `42` |
| On-policy runs | Start at `x0`; fixed epsilon `0.05` and `0.20`; seeds `43` and `44` |
| Training budget | 20,000 episodes per run; checkpoints `1000, 3000, 6000, 8000, 20000` |
| Frozen-policy evaluation | Known-law evaluation with residual at most `1e-10`; epsilon exploration retained for both on-policy curves |
| Pilot | 200 complete episodes under the initial policy from `x0`; seed `2026` |
| Final fresh tests | 200 episodes each for ES and epsilon `0.05`; independent seeds `1234` and `1235` |

## 5. Remark (academic integrity)

All code and text in this repository were written independently: **None**.
