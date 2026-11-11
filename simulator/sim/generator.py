"""Step 2: customer and failure generator.

Each call to Generator.scenario(seed) builds one failed payment at the moment it fails:
the customer, their plan and payment method, a 12 month past event log, the calendar,
Layer 2's six cause probabilities, the true cause, and the hidden customer type.
Nothing here moves through days or takes actions; that is the day engine (step 4).

Draw order follows cause and effect:
  plan and bill -> payment method -> customer traits -> past event log -> calendar
  -> calibrated belief q -> true cause (drawn from q) -> Layer 2's reported probabilities p
  (q sharpened by temperature scaling, decision 44) -> hidden type.

The true cause and hidden type decide outcomes (decision 36). The bandit sees only p.
"""
import math
import numpy as np
import pandas as pd

from .features import CAUSES, METHODS, SOFT_CAUSES, add_helpers, ALL

MONTH_DAYS = 30          # simple 30 day calendar (assumption)
L2_CONCENTRATION = 10.0  # spread of Layer 2's probabilities around its belief (assumption)


def history_features(log, as_of=0, open_prior=0.2584):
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
        # smoothed toward the population mean open rate (Indian average 25.84%, GetResponse via CampaignHQ)
        "past_email_open_rate": (opened + open_prior * 2) / (len(sent) + 2),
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
        self.temperature = self._calibrate_temperature(pop["layer2_target_ece"]["value"])
        self.open_mean = pop["email_open_rate_mean"]["value"]
        self.tenure_median = pop["tenure_median_months"]["value"]
        self.tenure_sigma = pop["tenure_sigma"]["value"]
        self.tenure_max = pop["tenure_max_months"]["value"]
        self.tenure_slope = pop["churn_tenure_slope"]["value"]
        self.annual_mult = pop["churn_annual_multiplier"]["value"]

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

    @staticmethod
    def temper(q, temperature):
        """Layer 2's reported probabilities: the calibrated belief sharpened (temperature < 1 makes
        Layer 2 overconfident). The ranking, and so the top guess accuracy, is unchanged."""
        if temperature == 1.0:
            return q.copy()
        w = np.where(q > 0, np.power(np.maximum(q, 1e-300), 1.0 / temperature), 0.0)
        return w / w.sum(axis=-1, keepdims=True)

    @staticmethod
    def ece(conf, correct, bins=10):
        """Top label expected calibration error over equal width confidence bins.
        `correct` may be 0/1 outcomes or, for a noise free value, the calibrated chance of being right."""
        conf, correct = np.asarray(conf, float), np.asarray(correct, float)
        idx = np.minimum((conf * bins).astype(int), bins - 1)
        total = 0.0
        for b in range(bins):
            m = idx == b
            if m.any():
                total += m.mean() * abs(correct[m].mean() - conf[m].mean())
        return total

    def _belief_sample(self, n, seed):
        """n draws of Layer 2's calibrated belief q (method and day as in real failures)."""
        rng = np.random.default_rng(seed)
        methods = rng.choice(3, size=n, p=self.method_p)
        days = rng.integers(1, MONTH_DAYS + 1, size=n)
        return np.array([self._layer2(rng, self._prior(METHODS[m], d), self.lam)
                         for m, d in zip(methods, days)]), rng

    def _calibrate_temperature(self, target, n=4000):
        """Find the temperature whose reported probabilities have expected calibration error `target`,
        measured without sampling noise (the calibrated chance of the top guess, not 0/1 hits)."""
        if target <= 0:
            return 1.0
        q, _ = self._belief_sample(n, 777)
        q_top = q.max(axis=1)

        def ece_at(t):
            return self.ece(self.temper(q, t).max(axis=1), q_top)

        lo, hi = 0.05, 1.0              # ECE falls as the temperature rises towards 1
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if ece_at(mid) < target else (mid, hi)
        return (lo + hi) / 2

    def layer2_sample(self, n, seed):
        """Fast draw of Layer 2 alone, for the calibration test (T5): reported confidence and hit."""
        q, rng = self._belief_sample(n, seed)
        cause = np.array([rng.choice(6, p=qi / qi.sum()) for qi in q])
        p = self.temper(q, self.temperature)
        return p.max(axis=1), (p.argmax(axis=1) == cause).astype(float), q.max(axis=1)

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
        tenure_months = float(np.clip(rng.lognormal(math.log(self.tenure_median), self.tenure_sigma),
                                      1, self.tenure_max))
        engagement_trait = rng.beta(2, 2)
        open_trait = rng.beta(10 * self.open_mean, 10 * (1 - self.open_mean))   # mean 25.84% by default
        self_fix_trait = rng.beta(2, 2)
        c = self.churn["median_monthly"]
        c *= self.annual_mult if annual else 1.0
        c *= self.churn["entry_multiplier"] if entry else 1.0
        c *= (tenure_months / self.tenure_median) ** self.tenure_slope   # longer tenure, lower churn (K3)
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

        # 6 and 7. calibrated belief q, the true cause drawn from it, then Layer 2's reported
        # probabilities (q sharpened, decision 44). The answer key uses q; the bandit sees probs.
        q = self._layer2(rng, self._prior(method, day), self.lam)
        q = q / q.sum()
        cause_idx = int(rng.choice(6, p=q))
        true_cause = CAUSES[cause_idx]
        probs = self.temper(q, self.temperature)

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

        h = history_features(log, as_of=0, open_prior=self.open_mean)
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
            "true_cause": true_cause, "cause_idx": cause_idx, "q": q, "hidden_type": hidden,
            "open_prior": self.open_mean, "day_of_month": day,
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
            row.update({f"q_{c}": float(v) for c, v in zip(CAUSES, sc["q"])})
            row["soft"] = sc["true_cause"] in SOFT_CAUSES
            row["top_guess_right"] = CAUSES[int(np.argmax([sc["features"][f"p_{c}"] for c in CAUSES]))] == sc["true_cause"]
            rows.append(row)
        return pd.DataFrame(rows)
