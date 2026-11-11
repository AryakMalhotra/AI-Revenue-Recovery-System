"""Reference policies for calibration (decision 17) and later comparison.

Each policy is a function (obs, rng) -> (arm, propensity). obs comes from Episode.observe().
"""
import numpy as np

from .features import CAUSES


def no_action(obs, rng):
    return 8, 1.0


def uniform_random(obs, rng):
    a = obs["allowed"]
    return int(rng.choice(a)), 1.0 / len(a)


def retries_only(obs, rng):
    """Scheduled retries roughly every 2 days, nothing else (Stripe: about 8 attempts over
    about 2 weeks, Phase 0). Tuning target: about 40% (Recurly via dunningcompare.com)."""
    f = obs["features"]
    if 2 in obs["allowed"] and (f["days_since_first_failure"] == 0 or f["days_since_last_attempt"] >= 2):
        return 2, 1.0
    return 8, 1.0


def always_retry_immediately(obs, rng):
    """Naive baseline (Phase 3, V4): retry immediately every day it is allowed, otherwise wait."""
    return (1, 1.0) if 1 in obs["allowed"] else (8, 1.0)


EMAIL_DAYS = {0, 3, 7, 10, 13}


def emails_only(obs, rng):
    """The Phase 0 email cadence and nothing else. Used to calibrate friction (decision 31)."""
    if obs["day"] in EMAIL_DAYS and 3 in obs["allowed"]:
        return 3, 1.0
    return 8, 1.0   # Phase 0 cadence: day 0, 3, 7, 10, 13 (7 touch template, first 2 weeks)


def full_stack_rules(obs, rng):
    """A sensible rule based recovery stack, routed by Layer 2's top guess:
    retries for soft declines, update prompt for expired and hard declines, emails on the
    Phase 0 cadence, escalation for fraud and late hard declines, grace on the last day.
    Independent test (not tuned to): about 70% (Recurly combined stack; Churnkey)."""
    f, allowed, day = obs["features"], obs["allowed"], obs["day"]
    top = CAUSES[int(np.argmax([f[f"p_{c}"] for c in CAUSES]))]

    def pick(*arms):
        for a in arms:
            if a in allowed:
                return a, 1.0
        return 8, 1.0

    if f["days_to_access_cutoff"] == 1:
        return pick(5, 7, 1)
    if top == "suspected_fraud":
        return pick(7, 8)
    if top in ("expired_card", "hard_other"):
        if day in (0, 3):
            return pick(4, 3)
        if day >= 9:
            return pick(7, 3 if day in EMAIL_DAYS else 8)
        return pick(3) if day in EMAIL_DAYS else (8, 1.0)
    if top == "processing_error" and day == 0:
        return pick(1)
    # insufficient funds, do not honor, processing error after day 0
    if f["days_since_first_failure"] == 0 or f["days_since_last_attempt"] >= 2:
        if 2 in allowed:
            return 2, 1.0
    if day in EMAIL_DAYS:
        return pick(3)
    return 8, 1.0


def make_oracle(rm):
    """Always the arm with the highest expected reward today, from the answer key belief over
    (cause, type) updated after every failed day (decision 45). Myopic: it looks one day ahead."""
    def oracle(obs, rng):
        f, b = obs["features"], obs["belief"]
        r = {a: rm.expected_reward(f, a, b) for a in obs["allowed"]}
        top = max(r.values())
        tied = [a for a, v in r.items() if v >= top - 1e-9]
        return (8 if 8 in tied else min(tied)), 1.0
    return oracle


def logging_mix(obs, rng, rule_weight=0.5):
    """Warm start logging policy (decision 33): with probability rule_weight follow the full stack
    rules, otherwise pick uniformly among allowed arms. Every allowed arm keeps a known,
    non zero probability (needed for IPS and doubly robust evaluation), while one shot arms
    such as grace are mostly kept for the situations where they matter."""
    allowed = obs["allowed"]
    rule_arm, _ = full_stack_rules(obs, rng)
    arm = rule_arm if rng.random() < rule_weight else int(rng.choice(allowed))
    prop = (rule_weight if arm == rule_arm else 0.0) + (1 - rule_weight) / len(allowed)
    return arm, prop
