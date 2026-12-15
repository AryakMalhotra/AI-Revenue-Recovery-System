<div align="center">

# 💳 AI Revenue Recovery System

**An AI agent that decides, day by day, how to win back failed subscription payments, and explains every decision it makes.**

Built for the Indian market (₹, UPI AutoPay, cards, e-NACH) and evaluated in a validated synthetic simulator.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-hand%20written%20numerics-013243?logo=numpy&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-demo%20dashboard-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-read%20only%20audit%20store-003B57?logo=sqlite&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Data](https://img.shields.io/badge/data-synthetic%20only-orange)

*Final year B.Tech (CSE, AIML) major project*

</div>

---

## 📌 The problem

When a subscription renewal fails, the merchant has a few days before the customer loses access. Each day it must choose what to do: retry the charge now, retry later, send a reminder, ask for a new payment method, offer a grace period or a small discount, hand over to a human, or do nothing. Retry too often and banks start declining you; email too often and customers churn.

Most merchants use fixed retry schedules. This project asks:

> **Can a learning agent, kept inside hard safety rules, recover more revenue than fixed rules, and explain each of its decisions in a way a merchant can audit?**

## 🏆 Headline results

Mean reward per failed payment (in bills recovered, net of costs) on **30,000 held out test scenarios, averaged over 20 run seeds**. Measured in the simulator.

| Policy | World A | World B | Payments recovered (World B) |
| :--- | :---: | :---: | :---: |
| 🎯 Myopic oracle (ceiling) | 2.759 | 2.929 | 75.5% |
| **🤖 LinUCB agent (ours)** | **2.744** | **2.890** | **73.1%** |
| 📐 ML assisted rules | 2.214 | 2.311 | 63.2% |
| 🔁 Fixed retry | 1.396 | 1.396 | 42.5% |
| 💤 No action | 0.706 | 0.706 | 17.6% |

- ✅ **Beats every baseline** with Holm corrected significance tests and a minimum effect size of 0.05 bills.
- ✅ **Closes 97.3% (World A) and 93.8% (World B)** of the gap between ML assisted rules and the oracle ceiling.
- ✅ **Zero masked actions executed**: the safety layer is never bypassed.
- ✅ **Layer 5 explanation checks T1 to T8 all pass** on 2,000 audit records.
- 📉 Training regret falls 21% (0.0248 to 0.0195 bills per decision).

> **World A** uses simulated failure cause probabilities. **World B** replaces them with a real classifier reading Razorpay style decline reason codes (accuracy 0.826, calibration error 0.023).

## 🧠 How it works: a five layer pipeline

Information only flows down. The explanation layer can read a decision but can never change it.

```mermaid
flowchart TD
    E([❌ Failed renewal payment<br/>from the simulated gateway]) --> L1
    L1["<b>Layer 1 · Data and features</b><br/>29 features: bill, method, attempts,<br/>days to payday, days to cutoff, history"] --> L2
    L2["<b>Layer 2 · Failure cause classifier</b><br/>6 causes: insufficient funds, expired card,<br/>do not honor, processing error, fraud, other"] --> L3
    L3["<b>Layer 3 · Ridge reward model</b><br/>predicts each action's payoff,<br/>warm starts the bandit"] --> L4
    L4["<b>Layer 4 · LinUCB bandit + safety masks</b><br/>picks 1 of 8 actions, never a masked one,<br/>writes a frozen audit record"] --> L5
    L5["<b>Layer 5 · Templates + local retrieval</b><br/>customer email, agent note,<br/>merchant explanation (no external LLM)"] --> X
    X([⚙️ Action executed on the gateway<br/>outcome observed, next day])
    X -. until recovered or access cut off .-> E
```

**The 8 actions:** retry now · retry on schedule · reminder email · payment method update prompt · grace period · small discount · escalate to a human · no action.

## 🖥️ Live demo dashboard

A local merchant dashboard runs the full pipeline on a cohort of simulated failed renewals, one simulated day at a time:

- 📊 Revenue at risk and recovered, over simulated days
- 🗂️ Live queue of failed payments with today's chosen action
- 🔍 Drill down into any decision: features, cause probabilities, predicted reward per action, masked actions with reasons, the runner up, and the exact message Layer 5 wrote
- 🔒 Read only audit trail (enforced by SQLite triggers)
- 💬 **Respond** tab: enter one failed payment and get the AI's decision and messages instantly
- ⚖️ Honest limits panel

## 🚀 Quick start

Requires **Python 3.13**. Run from the repository root.

```bash
python -m venv major_project
major_project\Scripts\activate.bat        # Windows (Command Prompt)
# source major_project/bin/activate       # macOS / Linux

pip install -r requirements.txt
pip install -r demo/requirements.txt
```

**Launch the dashboard** (opens http://127.0.0.1:8000, API docs at `/docs`):

```bash
python -m demo                  # World B (default)
python -m demo --world A        # World A
python -m demo --respond-only   # only the Respond tab
python -m demo --port 8001      # if port 8000 is busy
```

**Run the checks:**

```bash
python -m pytest demo/tests -q
cd simulator
python -m pytest tests -q
```

The demo ships with everything it needs in `demo/assets/`. Rerunning the full research pipeline regenerates `simulator/data/generated/` (not committed, see [`simulator/README.md`](simulator/README.md) for every command and its run time).

## 📁 Repository layout

```
AI-Revenue-Recovery-System/
├── simulator/              Research code: the validated simulator and all five layers
│   ├── config/             Every number the simulator uses, with its source and status
│   ├── sim/                Generator, day engine, learners, Layer 2, Layer 3, Layer 5, stats, OPE
│   ├── tests/              Research checks
│   └── phase0_scraping/    Evidence gathering scripts behind calibration
├── demo/                   FastAPI app + plain JavaScript dashboard
│   ├── assets/             Frozen learner states, Layer 2 weights, saved results (hash checked)
│   ├── static/             Dashboard HTML, JS and hand drawn SVG charts
│   └── tests/              Demo checks C4 to C7 and R1 to R5
└── requirements.txt
```

## 🔬 Research rigour

- 📏 **Every number is labelled** as sourced, transferred, assumption or calibrated.
- 🧾 **Pass thresholds are pre registered** before code runs and never loosened afterwards; failures are reported with their measured cause.
- 🔐 **The validated world is frozen**: the simulator config is fingerprinted (`b083c5c5c62d5256`) and the demo imports it as a library without editing it.
- 🧪 Validated against public subscription and churn datasets (KKBox, Telco) plus independent checks V1 to V9 and sensitivity sweeps.

## ⚠️ Honest limitations

- **Simulated data only.** No real payments, customers or merchants are involved, and nothing is ever sent.
- **L11:** whole episode off policy evaluation is unreliable here (curse of horizon), so results come from the simulator, not from logged data alone.
- **L12:** the simulator's retry rules are looser than real NPCI UPI AutoPay and e-NACH practice.

---

<div align="center">

**Built with care, numbers you can check, and a policy you can audit.**

</div>
