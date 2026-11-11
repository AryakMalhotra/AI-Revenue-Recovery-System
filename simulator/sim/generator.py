"""Step 2: customer and failure generator.

Each call to Generator.scenario(seed) builds one failed payment at the moment it fails:
the customer, their plan and payment method, a 12 month past event log, the calendar,
Layer 2's six cause probabilities, the true cause, and the hidden customer type.
Nothing here moves through days or takes actions; that is the day engine (step 4).

Draw order follows cause and effect:
  plan and bill -> payment method -> customer traits -> past event log -> calendar
  -> Layer 2 probabilities -> true cause (drawn from those probabilities) -> hidden type.
"""
import math
import numpy as np
import pandas as pd

from .features import CAUSES, METHODS, SOFT_CAUSES, add_helpers, ALL

MONTH_DAYS = 30          # simple 30 day calendar (assumption)
L2_CONCENTRATION = 10.0  # spread of Layer 2's probabilities around its belief (assumption)


def history_features(log, as_of=0):
    """History features from events strictly before `as_of` (decision 16).

    Days are counted relative to the failure: day 0 is the failure, past events are negative.
    The day engine calls this again on later days with a larger as_of.
    """
    past = [e for e in log if e["day"] < as_of]
    fails = [e for e in past if e["type"] == "failure"]
    fails_90 = [e for e in fails if e["day"] >= as_of - 90]
    recovered = sum(e["recovered"] for e in fails)
    sent = [e for e in past if e["type"] == "message"]
    opened = sum(e["opened"] for e in sent)
    usage = [e["score"] for e in past if e["type"] == "usage" and e["day"] >= as_of - 30]
    return {
        "prior_failures_90d": len(fails_90),
        # smoothed so a customer with no past failures sits at 0.5, not undefined
        "historical_recovery_rate": (recovered + 1) / (len(fails) + 2),
        "engagement_score": float(np.mean(usage)) if usage else 0.0,
        # smoothed toward the Indian average open rate (GetResponse via CampaignHQ, 25.84%)
        "past_email_open_rate": (opened + 0.2584 * 2) / (len(sent) + 2),
        "prior_cancellation_count": sum(1 for e in past if e["type"] == "cancellation"),
        "emails_sent_7d": sum(1 for e in sent if e["day"] >= as_of - 7 and e["dunning"]),
    }


class Generator:
    def __init__(self, cfg):
        self.cfg = cfg
        pop = cfg["population"]
        self.pop = pop
        share = np.array([pop["payment_method_share"][m]["value"] for m in METHODS])
        rate = np.array([pop["failure_rate"][m]["value"] for m in METHODS])
        # method of a FAILED payment is weighted by how often each method fails
        self.method_p = share * rate / (share * rate).sum()
        self.cause_mix = {m: self._scaled_mix(np.array(pop["cause_mix"][m]["value"], float))
                          for m in METHODS}
        self.tilt = pop["month_end_tilt"]["value"]
        self.menu = pop["plan_menu"]["value"]
        self.churn = pop["churn"]["value"]
        self.hidden = cfg["hidden_types"]
        self.cutoff = cfg["episode"]["access_cutoff_days"]["value"]
        self.lam = self._calibrate_layer2(pop["layer2_top_guess_accuracy"]["value"])

    # ------------------------------------------------------------ setup helpers
    def _scaled_mix(self, mix):
        k = self.pop["hard_other_scale"]["value"]
        i_h, i_p = CAUSES.index("hard_other"), CAUSES.index("processing_error")
        new_h = mix[i_h] * k
        mix[i_p] = max(mix[i_p] - (new_h - mix[i_h]), 0.0)
        mix[i_h] = new_h
        return mix / mix.sum()

    def _prior(self, method, day):
        """Cause prior for this method and calendar day (month end tilt on insufficient funds)."""
        w = self.cause_mix[method].copy()
        t = self.tilt["days_1_7"] if day <= 7 else self.tilt["days_8_15"] if day <= 15 else self.tilt["days_16_end"]
        w[0] *= t
        return w / w.sum()

    def _layer2(self, rng, prior, lam):
        """Layer 2 belief: mostly on one cause, the rest spread like the prior.

        Its expected value equals the prior, so the overall cause mix is preserved,
        and the true cause is then drawn from it (Phase 1 rule), so Layer 2 is calibrated.
        """
        d = rng.choice(6, p=prior)
        base = (1 - lam) * prior
        base[d] += lam
        alpha = np.where(base > 0, base * L2_CONCENTRATION, 0.0)
        p = np.zeros(6)
        nz = alpha > 0
        p[nz] = rng.dirichlet(alpha[nz])
        return p

    def _calibrate_layer2(self, target, n=4000):
        """Find lam so Layer 2's top guess matches the true cause `target` share of the time."""
        rng = np.random.default_rng(12345)
        methods = rng.choice(3, size=n, p=self.method_p)
        days = rng.integers(1, MONTH_DAYS + 1, size=n)
        u = rng.random(n)

        def acc(lam):
            r = np.random.default_rng(54321)
            hits = 0
            for m, d, ui in zip(methods, days, u):
                p = self._layer2(r, self._prior(METHODS[m], d), lam)
                hits += int(np.argmax(p) == np.searchsorted(np.cumsum(p), ui * p.sum()))
            return hits / n

        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if acc(mid) < target else (lo, mid)
        return (lo + hi) / 2

    # ------------------------------------------------------------ one scenario
    def scenario(self, seed):
        rng = np.random.default_rng(seed)

        # 1. plan and bill
        cats = list(self.menu)
        cat = self.menu[cats[rng.choice(len(cats), p=[self.menu[c]["weight"] for c in cats])]]
        annual = bool(cat["annual"]) and rng.random() < self.pop["annual_share"]["value"]
        plans = cat["annual" if annual else "monthly"]
        plan = plans[rng.choice(len(plans), p=[x["weight"] for x in plans])]
        bill, entry = float(plan["price"]), bool(plan["entry"])

        # 2. payment method of this failed payment
        method = METHODS[rng.choice(3, p=self.method_p)]

        # 3. customer traits (assumptions; directions from Telco, KKBox, StartupTalky)
        tenure_months = float(np.clip(rng.lognormal(math.log(8), 0.9), 1, 60))
        engagement_trait = rng.beta(2, 2)
        open_trait = rng.beta(2.584, 7.416)           # mean 25.84%
        self_fix_trait = rng.beta(2, 2)
        c = self.churn["median_monthly"]
        c *= self.churn["annual_multiplier"] if annual else 1.0
        c *= self.churn["entry_multiplier"] if entry else 1.0
        c *= (tenure_months / 8) ** -0.2                # longer tenure, lower churn
        c *= math.exp(-0.6 * (engagement_trait - 0.5))  # more engaged, lower churn
        c *= rng.lognormal(0, 0.25)
        c = float(np.clip(c, self.churn["min"], self.churn["max"]))
        remaining_months = 1.0 / c
        remaining_periods = remaining_months / (12 if annual else 1)

        # 4. past event log (negative days, before the failure on day 0)
        log = self._history(rng, method, annual, tenure_months, engagement_trait,
                            open_trait, self_fix_trait)

        # 5. calendar
        day = int(rng.integers(1, MONTH_DAYS + 1))
        days_to_payday = 0 if (day == MONTH_DAYS or day <= 7) else MONTH_DAYS - day

        # 6 and 7. Layer 2 probabilities, then the true cause drawn from them
        probs = self._layer2(rng, self._prior(method, day), self.lam)
        true_cause = CAUSES[rng.choice(6, p=probs / probs.sum())]

        # 8. hidden type, independent of everything above (decision 13)
        u, hidden = rng.random(), "none"
        acc = 0.0
        for t in ("salary_delayed", "never_responds", "instant_fixer"):
            acc += self.hidden[t]["value"]
            if u < acc:
                hidden = t
                break
        true_days_to_payday = days_to_payday
        if hidden == "salary_delayed":
            true_days_to_payday += self.hidden["salary_delayed"]["delay_days"]

        h = history_features(log, as_of=0)
        f = {f"p_{c_}": float(p) for c_, p in zip(CAUSES, probs)}
        f.update({
            "attempt_number": 0, "emails_sent_7d": h["emails_sent_7d"],
            "days_since_last_attempt": 0, "days_since_first_failure": 0,
            "days_to_next_payday": days_to_payday, "days_to_access_cutoff": self.cutoff,
            "amount_log": math.log(bill), "pm_upi_autopay": float(method == "upi_autopay"),
            "pm_enach": float(method == "enach"), "tenure_log": math.log(tenure_months),
            "expected_remaining_months": remaining_periods, "billing_annual": float(annual),
            "is_entry_plan": float(entry), "engagement_score": h["engagement_score"],
            "past_email_open_rate": h["past_email_open_rate"],
            "prior_failures_90d": h["prior_failures_90d"],
            "historical_recovery_rate": h["historical_recovery_rate"],
            "prior_cancellation_count": h["prior_cancellation_count"],
        })
        add_helpers(f, bill)
        return {
            "seed": seed, "features": f, "bill": bill, "plan": plan["name"], "method": method,
            "true_cause": true_cause, "hidden_type": hidden, "day_of_month": day,
            "true_days_to_payday": true_days_to_payday, "monthly_churn": c,
            "remaining_months": remaining_months, "self_fix_trait": self_fix_trait,
            "open_trait": open_trait, "log": log,
        }

    def _history(self, rng, method, annual, tenure_months, eng, open_p, self_fix):
        """Past 12 months (or less if tenure is shorter) of renewals, messages, usage, cancellations."""
        months = int(min(tenure_months, self.pop["history_months"]["value"]))
        fail_rate = self.pop["failure_rate"][method]["value"]
        log = []
        for k in range(1, months + 1):
            d = -30 * k
            log.append({"type": "usage", "day": d + 15,
                        "score": float(np.clip(eng + rng.normal(0, 0.1), 0, 1))})
            log.append({"type": "message", "day": d + 2, "dunning": False,
                        "opened": bool(rng.random() < open_p)})
            renewal_due = (not annual) or (k % 12 == 0)
            if renewal_due and rng.random() < fail_rate:
                rec = bool(rng.random() < 0.3 + 0.6 * self_fix)
                log.append({"type": "failure", "day": d, "recovered": rec})
                for j in range(int(rng.integers(0, 3))):
                    log.append({"type": "message", "day": d + 1 + 3 * j, "dunning": True,
                                "opened": bool(rng.random() < open_p)})
        # past cancel and return events over the whole tenure (KKBox: cancellation counts matter)
        for _ in range(rng.poisson(0.15 * tenure_months / 12)):
            log.append({"type": "cancellation", "day": -int(rng.integers(1, int(30 * tenure_months) + 1))})
        return log

    # ------------------------------------------------------------ batches
    def batch(self, seed_start, count):
        rows = []
        for s in range(seed_start, seed_start + count):
            sc = self.scenario(s)
            row = {k: sc["features"][k] for k in ALL}
            row.update({k: sc[k] for k in ("seed", "bill", "plan", "method", "true_cause",
                                           "hidden_type", "day_of_month", "true_days_to_payday",
                                           "monthly_churn", "remaining_months")})
            row["soft"] = sc["true_cause"] in SOFT_CAUSES
            row["top_guess_right"] = CAUSES[int(np.argmax([sc["features"][f"p_{c}"] for c in CAUSES]))] == sc["true_cause"]
            rows.append(row)
        return pd.DataFrame(rows)
