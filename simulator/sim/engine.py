"""Step 4: the day engine. Plays one failed payment out day by day.

    ep = Episode(cfg, generator, reward_model, seed)
    obs = ep.observe()                 # 29 features + allowed arms (what a method may see)
    out = ep.step(arm)                 # reward for today, recovered?, done?
    ...until out["done"]

Rules (Phase 1 and Phase 2 decisions):
- One decision per day (Phase 1). The episode ends on recovery or when access is cut.
- Recovery is a weighted coin flip (decision 12). Each scenario carries its own pre drawn coin
  per day, so every method meets the same luck on the same customer and day.
- The engine knows the true cause and hidden type and uses them for the coin (decision 36);
  methods never see them (decision 13). Each recorded decision also carries the answer key: the
  expected reward given the belief over (cause, type), updated after every unrecovered day
  (decision 45). obs["belief"] exists for the oracle and for evaluation only; it is not a feature.
- Friction is charged at its expected value (decision 12); the cutoff penalty is charged on the
  last day if the payment is not recovered (decision 15), always for a scheduled retry (decision 27),
  never for grace, which moves the cutoff (decision 24).
- A scheduled retry debits the next day. Success ends the episode and is credited to the day it was
  chosen (decision 19). Failure leaves the next day with the debit pending, so retries are masked.
- History features are recomputed each day from events strictly before that day (decision 16).
"""
import numpy as np

from .features import ALL, add_helpers, vector
from .generator import MONTH_DAYS, history_features
from .masks import allowed_arms
from .reward import TYPES, SOFT

MAX_DAYS = 40   # safety bound; cutoff 14 + one grace of 7 is the real limit


def realized_reward(rm, f, arm, chance, recovered, soft=None):
    """Reward actually paid for one decision. Its average over the coin equals
    rm.reward_from_chance(f, arm, chance, soft)["reward"]. `soft` is 1 or 0 from the true cause."""
    parts = rm.reward_from_chance(f, arm, chance, soft)
    retained = rm.retained / (rm.annual_div if f["billing_annual"] else 1)
    value = float(recovered) * (1 + retained)
    months = f["expected_remaining_months"]
    if f["days_to_access_cutoff"] != 1 or arm == 5:
        cutoff = 0.0
    elif arm == 2:
        cutoff = rm.cutoff_pen * months
    else:
        cutoff = (1 - float(recovered)) * rm.cutoff_pen * months
    return {"reward": value - parts["cost"] - parts["friction"] - cutoff,
            "value": value, "cost": parts["cost"], "friction": parts["friction"], "cutoff": cutoff}


class Episode:
    def __init__(self, cfg, gen, rm, seed):
        self.cfg, self.rm = cfg, rm
        self.sc = gen.scenario(seed)
        self.cause_i = self.sc["cause_idx"]
        self.type_i = TYPES.index(self.sc["hidden_type"])
        self.soft_true = float(SOFT[self.cause_i])
        self.belief = rm.prior(self.sc["q"])          # answer key belief over (cause, type)
        self.coins = np.random.default_rng([seed, 1]).random(MAX_DAYS)
        side = np.random.default_rng([seed, 2])
        self.t = 0
        self.cutoff_day = cfg["episode"]["access_cutoff_days"]["value"]
        self.grace_days = cfg["episode"]["grace_extension_days"]["value"]
        self.attempts = 0
        self.last_attempt_day = 0          # the original failed debit counts as day 0
        self.email_days = []
        self.state = {"grace_used": 0, "prompts_sent": 0, "escalations": 0,
                      "discount_used_12m": int(side.random() < cfg["masks"]["discount_used_12m_share"]["value"]),
                      "debit_pending": False, "method": self.sc["method"], "retries_today": 0}
        self.done = False
        self.recovered = False
        self.history = []

    # ------------------------------------------------------------ what a method sees
    def features(self):
        sc, t = self.sc, self.t
        f = dict(sc["features"])
        h = history_features(sc["log"], as_of=t, open_prior=sc["open_prior"])
        for k in ("engagement_score", "past_email_open_rate", "prior_failures_90d",
                  "historical_recovery_rate", "prior_cancellation_count"):
            f[k] = h[k]
        f["emails_sent_7d"] = h["emails_sent_7d"] + sum(1 for d in self.email_days if t - 7 <= d < t)
        f["attempt_number"] = self.attempts
        f["days_since_last_attempt"] = t - self.last_attempt_day
        f["days_since_first_failure"] = t
        f["days_to_access_cutoff"] = self.cutoff_day - t
        day = (sc["day_of_month"] + t - 1) % MONTH_DAYS + 1
        f["days_to_next_payday"] = 0 if (day == MONTH_DAYS or day <= 7) else MONTH_DAYS - day
        add_helpers(f, sc["bill"])
        return f

    def observe(self):
        f = self.features()
        allowed, blocked = allowed_arms(f, self.state, self.cfg)
        return {"day": self.t, "features": f, "x": vector(f), "allowed": allowed, "blocked": blocked,
                "belief": self.belief.copy()}     # answer key only, never a bandit input

    # ------------------------------------------------------------ one day
    def step(self, arm, propensity=None):
        if self.done:
            raise RuntimeError("episode is over")
        obs = self.observe()
        if arm not in obs["allowed"]:
            raise ValueError(f"arm {arm} is masked today: {obs['blocked'].get(arm)}")
        f = obs["features"]
        table = self.rm.chance_table(f, arm)
        chance = float(table[self.cause_i, self.type_i])          # the truth decides (decision 36)
        coin = self.coins[self.t]
        recovered = bool(coin < chance)
        paid = realized_reward(self.rm, f, arm, chance, recovered, self.soft_true)
        last_day = f["days_to_access_cutoff"] == 1

        record = {"seed": self.sc["seed"], "day": self.t, "arm": arm, "propensity": propensity,
                  "x": obs["x"], "allowed": obs["allowed"], "chance": chance,
                  "expected_reward": self.rm.expected_reward(f, arm, self.belief, table),
                  "belief": self.belief.copy(),
                  "raw_true": float(self.rm.raw_by_cause(f, arm)[self.cause_i]),
                  "recovered": recovered, **paid}
        self.history.append(record)
        if not recovered:
            self.belief = self.rm.update(self.belief, table)     # tomorrow's answer key

        # bookkeeping for tomorrow
        self.state["debit_pending"] = False
        if arm in (1, 2):
            self.attempts += 1
            self.last_attempt_day = self.t
        if arm == 2 and not recovered:
            self.state["debit_pending"] = True     # tomorrow's debit is in flight (decision 19)
        if arm == 3:
            self.email_days.append(self.t)
        if arm == 4:
            self.state["prompts_sent"] += 1
        if arm == 5:
            self.state["grace_used"] += 1
            self.cutoff_day += self.grace_days
        if arm == 6:
            self.state["discount_used_12m"] += 1
        if arm == 7:
            self.state["escalations"] += 1

        if recovered:
            self.done, self.recovered = True, True
        elif last_day and arm != 5:
            self.done = True                       # access cut, involuntary churn
        self.t += 1
        if self.t >= MAX_DAYS:
            self.done = True
        return {"reward": paid["reward"], "recovered": recovered, "done": self.done, "record": record}


def run_episode(cfg, gen, rm, seed, policy):
    """Play one episode with `policy(obs, rng) -> (arm, propensity)`. Returns the episode."""
    ep = Episode(cfg, gen, rm, seed)
    rng = np.random.default_rng([seed, 3])
    while not ep.done:
        obs = ep.observe()
        arm, prop = policy(obs, rng)
        ep.step(arm, prop)
    return ep


# ------------------------------------------------------------ two simple policies
def no_action(obs, rng):
    return 8, 1.0


def uniform_random(obs, rng):
    a = obs["allowed"]
    return int(rng.choice(a)), 1.0 / len(a)
