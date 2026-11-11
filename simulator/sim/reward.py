"""Step 3: the reward core (the answer key), reworked in Phase 3 (decisions 36, 43, 45).

Outcomes are driven by the hidden truth: the true cause and the hidden customer type.

  chance(cause, type) = cap( level(arm, cause) + adjustments(visible features) )     (decision 3)
      adjustments apply only where the level table lets the arm work at all; a "none" or
      "blocked" cell means the arm cannot recover that cause, so its chance sits on the 1% floor
      (decision 43). instant fixers recover at the 99% cap; never responds customers ignore
      email and the update prompt; salary delayed customers are paid 7 days late.
  reward = chance x (1 + retained periods)                      value of recovering (decision 20)
         - cost x one_over_bill (discount: share of bill)       (decision 6)
         - friction x expected_remaining_months                 (decisions 8, 9; the update prompt's
           friction depends on whether the true cause is a soft decline)
         - on the last day: (1 - chance) x cutoff penalty x months; none for grace; the full penalty
           for a scheduled retry, which debits after the cutoff (decisions 15, 27). The cutoff
           penalty takes friction_scale like every other friction (decision 40).

The answer key is the expected reward given what can be known: a belief over (cause, type) pairs,
starting from Layer 2's calibrated belief q times the hidden type shares, and updated after every
day the payment was not recovered (decision 45). Reward is linear in the chance once the belief is
fixed, so the answer key is exact.
"""
import numpy as np

from .features import CAUSES, SOFT_CAUSES

ARMS = {1: "retry_immediately", 2: "retry_on_schedule", 3: "email",
        4: "payment_method_update_prompt", 5: "grace_period", 6: "small_discount",
        7: "escalate_to_human", 8: "no_action"}
RETRY_ARMS = (1, 2)
CONTACT_ARMS = (3, 4)          # what a "never responds" customer ignores
TYPES = ["none", "salary_delayed", "never_responds", "instant_fixer"]
SOFT = np.array([c in SOFT_CAUSES for c in CAUSES], float)


class RewardModel:
    def __init__(self, cfg):
        rl = cfg["recovery_levels"]
        lv = rl["level_values"]["value"]
        k_retry, k_self = rl["scale_retry"]["value"], rl["scale_self"]["value"]
        k_arm = {1: k_retry, 2: k_retry, 5: k_self, 8: k_self}
        self.levels = {a: k_arm.get(a, 1.0) * np.array([lv[x] for x in rl["table"][ARMS[a]]]) for a in ARMS}
        # where the arm can work at all: adjustments apply only there (decision 43)
        self.works = {a: np.array([x not in ("none", "blocked") for x in rl["table"][ARMS[a]]]) for a in ARMS}
        retry_adj = {"payday_arm2_at_payday", "payday_arm2_per_day", "upi_arm2_extra",
                     "wait_retry_per_day", "retry_per_attempt", "retry_per_prior_failure"}
        self.adj = {n: (k_retry * v if n in retry_adj else v)
                    for n, v in rl["adjustments"]["value"].items()}
        self.retained = cfg["reward"]["retained_months_on_recovery"]["value"]
        self.annual_div = rl["retained_periods_annual_divisor"]["value"]
        self.cap_lo = cfg["reward"]["recovery_cap_low"]["value"]
        self.cap_hi = cfg["reward"]["recovery_cap_high"]["value"]
        fs = cfg["reward"]["friction_scale"]["value"]
        scaled = cfg["reward"].get("cutoff_takes_friction_scale", {"value": False})["value"]
        self.cutoff_pen = cfg["reward"]["access_cutoff_friction"]["value"] * (fs if scaled else 1.0)
        self.open_centre = cfg["population"]["email_open_rate_mean"]["value"]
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
        self.type_w = np.array([self.types[t] for t in TYPES])
        self.salary_delay = ht["salary_delayed"]["delay_days"]

    # ------------------------------------------------------------ recovery chance
    def adjustment(self, f, arm, payday_shift=0):
        """Additive adjustments, linear in the visible features (cause independent)."""
        a = self.adj
        x = a.get("natural_baseline", 0.0)
        x += a["age_per_day"] * f["days_since_first_failure"]
        if arm in RETRY_ARMS:
            x += a["wait_retry_per_day"] * f["days_since_last_attempt"]
            x += a["retry_per_attempt"] * f["attempt_number"]
            x += a["retry_per_prior_failure"] * f["prior_failures_90d"]
        if arm == 2:
            x += a["payday_arm2_at_payday"] + a["payday_arm2_per_day"] * (f["days_to_next_payday"] + payday_shift)
            x += a["upi_arm2_extra"] * f["pm_upi_autopay"]
        if arm == 3:
            x += a["email_per_open_rate"] * (f["past_email_open_rate"] - self.open_centre)
            x += a["email_per_recent_email"] * f["emails_sent_7d"]
        if arm == 4:
            x += a["prompt_per_engagement"] * (f["engagement_score"] - 0.5)
            x += a.get("prompt_per_open_rate", 0.0) * (f["past_email_open_rate"] - self.open_centre)
        if arm in (3, 5, 8):
            x += a["self_fix_per_history"] * (f["historical_recovery_rate"] - 0.5)
        if arm in (3, 5):
            x += a["enach_gentle"] * f["pm_enach"]
        if arm == 6:
            x += a["discount_entry"] * f["is_entry_plan"]
            x += a["discount_per_cancellation"] * f["prior_cancellation_count"]
        return x

    def raw_by_cause(self, f, arm, payday_shift=0):
        """Uncapped chance for each true cause, ordinary customer type."""
        return self.levels[arm] + np.where(self.works[arm], self.adjustment(f, arm, payday_shift), 0.0)

    def cap(self, x):
        return np.clip(x, self.cap_lo, self.cap_hi)

    def chance_table(self, f, arm):
        """Capped chance for every (cause, hidden type) pair: a 6 x 4 array, columns in TYPES order."""
        t = np.empty((6, 4))
        t[:, 0] = self.cap(self.raw_by_cause(f, arm))
        t[:, 1] = self.cap(self.raw_by_cause(f, arm, self.salary_delay)) if arm == 2 else t[:, 0]
        t[:, 2] = self.cap(np.zeros(6)) if arm in CONTACT_ARMS else t[:, 0]
        t[:, 3] = self.cap_hi
        return t

    def prior(self, q):
        """Belief over (cause, type) before any attempt: calibrated cause belief x type shares."""
        q = np.asarray(q, float)
        return np.outer(q / q.sum(), self.type_w)

    def prior_from_features(self, f):
        """Belief when only the reported probabilities are known (sampled or constructed situations).
        Exact when Layer 2 is calibrated; otherwise an approximation, labelled where used."""
        return self.prior([f[f"p_{c}"] for c in CAUSES])

    @staticmethod
    def update(belief, table):
        """Belief after a day on which the payment was not recovered."""
        b = belief * (1.0 - table)
        return b / b.sum()

    # ------------------------------------------------------------ reward
    def reward_from_chance(self, f, arm, chance, soft=None):
        """Reward pieces for a given recovery chance. `soft` is the chance the true cause is a soft
        decline (1 or 0 when the cause is known); it only matters for the update prompt's friction."""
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
            if soft is None:
                soft = f["p_insufficient_funds"] + f["p_do_not_honor"] + f["p_processing_error"]
            friction = fr["update_prompt_soft"] * soft + fr["update_prompt_hard"] * (1 - soft)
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

    def expected_reward(self, f, arm, belief=None, table=None):
        """The answer key: expected reward of `arm` today given the belief over (cause, type).
        With no belief given, the reported probabilities stand in for the calibrated belief."""
        if belief is None:
            belief = self.prior_from_features(f)
        if table is None:
            table = self.chance_table(f, arm)
        chance = float((belief * table).sum())
        soft = float(belief.sum(axis=1) @ SOFT)
        return self.reward_from_chance(f, arm, chance, soft)["reward"]
