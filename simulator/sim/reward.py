"""Step 3: the reward core (the answer key).

For one situation (the 29 visible features) and one arm, returns the true expected reward,
measured per rupee owed. The bandit never sees this; it is used to judge methods and run checks.

  recovery chance = sum over causes of p_cause x level(arm, cause)  + additive adjustments,
                    capped at 1% and 99% (decision 3)
  reward          = chance x (1 + retained periods)        value of recovering (decision 20)
                  - cost x one_over_bill  (discount: share of bill)     (decision 6)
                  - friction x expected_remaining_months               (decisions 8, 9)
                  - on the last day: (1 - chance) x 22% x months; none for grace;
                    full 22% x months for a scheduled retry, which debits after the cutoff (decisions 15, 27)
"""
import numpy as np

from .features import CAUSES

ARMS = {1: "retry_immediately", 2: "retry_on_schedule", 3: "email",
        4: "payment_method_update_prompt", 5: "grace_period", 6: "small_discount",
        7: "escalate_to_human", 8: "no_action"}
RETRY_ARMS = (1, 2)
CONTACT_ARMS = (3, 4)          # what a "never responds" customer ignores


class RewardModel:
    def __init__(self, cfg):
        rl = cfg["recovery_levels"]
        lv = rl["level_values"]["value"]
        k_retry, k_self = rl["scale_retry"]["value"], rl["scale_self"]["value"]
        k_arm = {1: k_retry, 2: k_retry, 5: k_self, 8: k_self}
        self.levels = {a: k_arm.get(a, 1.0) * np.array([lv[x] for x in rl["table"][ARMS[a]]]) for a in ARMS}
        retry_adj = {"payday_arm2_at_payday", "payday_arm2_per_day", "upi_arm2_extra",
                     "wait_retry_per_day", "retry_per_attempt", "retry_per_prior_failure"}
        self.adj = {n: (k_retry * v if n in retry_adj else v)
                    for n, v in rl["adjustments"]["value"].items()}
        self.retained = cfg["reward"]["retained_months_on_recovery"]["value"]
        self.annual_div = rl["retained_periods_annual_divisor"]["value"]
        self.cap_lo = cfg["reward"]["recovery_cap_low"]["value"]
        self.cap_hi = cfg["reward"]["recovery_cap_high"]["value"]
        self.cutoff_pen = cfg["reward"]["access_cutoff_friction"]["value"]
        fs = cfg["reward"]["friction_scale"]["value"]
        fr = {k: v["value"] * fs for k, v in cfg["friction"].items()}
        self.fr = fr
        c = cfg["cost"]
        self.cost = {1: c["retry_immediately"]["value"], 2: c["retry_on_schedule"]["value"],
                     3: c["email"]["value"], 4: c["payment_method_update_prompt"]["value"],
                     5: c["grace_period"]["value"], 7: c["escalate_to_human"]["value"],
                     8: c["no_action"]["value"]}
        self.discount_share = c["small_discount"]["value"]
        ht = cfg["hidden_types"]
        self.types = {t: ht[t]["value"] for t in ("salary_delayed", "never_responds", "instant_fixer")}
        self.types["none"] = 1 - sum(self.types.values())
        self.salary_delay = ht["salary_delayed"]["delay_days"]

    # ------------------------------------------------------------ recovery chance
    def raw_chance(self, f, arm, payday_shift=0, ignores_contact=False):
        """Uncapped recovery chance. Linear in the visible features."""
        if ignores_contact and arm in CONTACT_ARMS:
            return 0.0
        a = self.adj
        p = np.array([f[f"p_{c}"] for c in CAUSES])
        x = float(p @ self.levels[arm])
        x += a.get("natural_baseline", 0.0)
        x += a["age_per_day"] * f["days_since_first_failure"]
        if arm in RETRY_ARMS:
            x += a["wait_retry_per_day"] * f["days_since_last_attempt"]
            x += a["retry_per_attempt"] * f["attempt_number"]
            x += a["retry_per_prior_failure"] * f["prior_failures_90d"]
        if arm == 2:
            x += a["payday_arm2_at_payday"] + a["payday_arm2_per_day"] * (f["days_to_next_payday"] + payday_shift)
            x += a["upi_arm2_extra"] * f["pm_upi_autopay"]
        if arm == 3:
            x += a["email_per_open_rate"] * (f["past_email_open_rate"] - 0.2584)
            x += a["email_per_recent_email"] * f["emails_sent_7d"]
        if arm == 4:
            x += a["prompt_per_engagement"] * (f["engagement_score"] - 0.5)
            x += a.get("prompt_per_open_rate", 0.0) * (f["past_email_open_rate"] - 0.2584)
        if arm in (3, 5, 8):
            x += a["self_fix_per_history"] * (f["historical_recovery_rate"] - 0.5)
        if arm in (3, 5):
            x += a["enach_gentle"] * f["pm_enach"]
        if arm == 6:
            x += a["discount_entry"] * f["is_entry_plan"]
            x += a["discount_per_cancellation"] * f["prior_cancellation_count"]
        return x

    def cap(self, x):
        return min(max(x, self.cap_lo), self.cap_hi)

    def chance(self, f, arm, hidden="none"):
        """Capped chance for a customer whose hidden type is known (used by the day engine)."""
        if hidden == "instant_fixer":
            return self.cap_hi
        return self.cap(self.raw_chance(
            f, arm,
            payday_shift=self.salary_delay if hidden == "salary_delayed" else 0,
            ignores_contact=hidden == "never_responds"))

    def expected_chance(self, f, arm):
        """Chance averaged over the hidden types the bandit cannot see (decision 13)."""
        return sum(w * self.chance(f, arm, t) for t, w in self.types.items())

    # ------------------------------------------------------------ reward
    def reward_from_chance(self, f, arm, chance):
        months = f["expected_remaining_months"]
        retained = self.retained / (self.annual_div if f["billing_annual"] else 1)
        value = chance * (1 + retained)
        cost = self.discount_share if arm == 6 else self.cost[arm] * f["one_over_bill"]
        fr = self.fr
        if arm == 1:
            friction = fr["retry_first"] + fr["retry_per_extra"] * f["attempt_number"]
        elif arm == 2:
            friction = fr["retry_first"] + fr["retry_per_extra"] * f["attempt_number"] + fr["schedule_notice"]
        elif arm == 3:
            friction = fr["email_first"] + fr["email_per_extra"] * f["emails_sent_7d"]
        elif arm == 4:
            p_soft = f["p_insufficient_funds"] + f["p_do_not_honor"] + f["p_processing_error"]
            friction = fr["update_prompt_soft"] * p_soft + fr["update_prompt_hard"] * (1 - p_soft)
        else:
            friction = {5: fr["grace_period"], 6: fr["small_discount"],
                        7: fr["escalate_to_human"], 8: fr["no_action"]}[arm]
        friction *= months
        last_day = f["days_to_access_cutoff"] == 1
        if not last_day or arm == 5:          # grace moves the cutoff, so no penalty today
            cutoff = 0.0
        elif arm == 2:                         # debit runs tomorrow, after access is cut (decision 27)
            cutoff = self.cutoff_pen * months
        else:
            cutoff = (1 - chance) * self.cutoff_pen * months
        return {"value": value, "cost": cost, "friction": friction, "cutoff": cutoff,
                "reward": value - cost - friction - cutoff}

    def expected_reward(self, f, arm):
        """True expected reward given what the bandit can see. Exact, because the
        reward is linear in the chance once the situation is fixed."""
        return self.reward_from_chance(f, arm, self.expected_chance(f, arm))["reward"]
