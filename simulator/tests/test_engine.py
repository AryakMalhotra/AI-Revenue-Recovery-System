"""Step 4 checks. Run with:  python -m pytest tests -q
Episode report:            python -m tests.test_engine
"""
import numpy as np
import pytest

from sim.config import load
from sim.engine import Episode, run_episode, no_action, uniform_random, realized_reward, MAX_DAYS
from sim.generator import Generator
from sim.reward import RewardModel, ARMS
from sim.checks import sample_situation

CFG = load("config/simulator.yaml")
GEN, RM = Generator(CFG), RewardModel(CFG)
START = CFG["seeds"]["small_batch"]["start"]


def test_every_episode_ends_and_uses_only_allowed_arms():
    for s in range(START, START + 300):
        ep = run_episode(CFG, GEN, RM, s, uniform_random)   # step() raises on a masked arm
        assert ep.done and ep.t <= 14 + 7


def test_masked_arm_is_refused():
    ep = Episode(CFG, GEN, RM, START)
    ep.state["escalations"] = 1
    with pytest.raises(ValueError):
        ep.step(7)


def test_same_seed_same_episode():
    a = run_episode(CFG, GEN, RM, START + 5, uniform_random)
    b = run_episode(CFG, GEN, RM, START + 5, uniform_random)
    assert [(r["arm"], r["recovered"], r["reward"]) for r in a.history] == \
           [(r["arm"], r["recovered"], r["reward"]) for r in b.history]


def test_same_luck_for_every_method():
    a, b = Episode(CFG, GEN, RM, START + 9), Episode(CFG, GEN, RM, START + 9)
    assert (a.coins == b.coins).all()


def test_todays_email_only_counts_from_tomorrow():
    ep = Episode(CFG, GEN, RM, START + 1)
    before = ep.observe()["features"]["emails_sent_7d"]
    ep.step(3) if 3 in ep.observe()["allowed"] else pytest.skip("email masked")
    if not ep.done:
        assert ep.observe()["features"]["emails_sent_7d"] == before + 1


def test_grace_moves_cutoff_once():
    for s in range(START, START + 50):
        ep = Episode(CFG, GEN, RM, s)
        if 5 not in ep.observe()["allowed"]:
            continue
        cut = ep.observe()["features"]["days_to_access_cutoff"]
        ep.step(5)
        if ep.done:
            continue
        assert ep.observe()["features"]["days_to_access_cutoff"] == cut - 1 + 7
        assert 5 not in ep.observe()["allowed"]
        return
    pytest.skip("no scenario allowed grace")


def test_failed_scheduled_retry_blocks_retries_next_day():
    for s in range(START, START + 200):
        ep = Episode(CFG, GEN, RM, s)
        if 2 not in ep.observe()["allowed"]:
            continue
        out = ep.step(2)
        if out["done"]:
            continue
        allowed = ep.observe()["allowed"]
        assert 1 not in allowed and 2 not in allowed
        ep.step(8)
        if not ep.done:
            assert 1 in ep.observe()["allowed"] or ep.observe()["features"]["attempt_number"] >= 8
        return
    pytest.fail("no failed scheduled retry found")


def test_paid_reward_matches_expected_reward():
    """The key check: averaged over hidden types and coins, what the engine pays equals the
    step 3 answer key, for every arm, within 4 standard errors."""
    rng = np.random.default_rng(11)
    types = list(RM.types)
    w = np.array([RM.types[t] for t in types])
    for i in range(25):
        sc = GEN.scenario(START + i)
        f, _ = sample_situation(sc, rng, 14)
        for arm in ARMS:
            hid = rng.choice(len(types), size=20000, p=w)
            u = rng.random(20000)
            ch = {t: RM.chance(f, arm, t) for t in types}
            paid = np.array([realized_reward(RM, f, arm, ch[types[h]], u_ < ch[types[h]])["reward"]
                             for h, u_ in zip(hid, u)])
            exp = RM.expected_reward(f, arm)
            se = paid.std() / np.sqrt(len(paid)) + 1e-9
            assert abs(paid.mean() - exp) < 4 * se + 1e-6, (i, arm, paid.mean(), exp)


def report(n=3000):
    for name, pol in (("always no action", no_action), ("uniform random", uniform_random)):
        eps = [run_episode(CFG, GEN, RM, s, pol) for s in range(START, START + n)]
        rec = np.mean([e.recovered for e in eps])
        days = np.mean([e.t for e in eps])
        rew = np.mean([sum(r["reward"] for r in e.history) for e in eps])
        rupees = sum(e.sc["bill"] for e in eps if e.recovered) / sum(e.sc["bill"] for e in eps)
        print(f"{name:18s} recovered {rec:.3f} of payments ({rupees:.3f} of rupees owed), "
              f"mean days {days:.1f}, mean total reward {rew:.3f}")
        if pol is uniform_random:
            arms = np.bincount([r["arm"] for e in eps for r in e.history], minlength=9)[1:]
            print("  arm use:", {ARMS[a]: round(float(c / arms.sum()), 3) for a, c in zip(ARMS, arms)})
            ends = {"recovered": rec, "access cut": np.mean([not e.recovered for e in eps])}
            print("  endings:", {k: round(float(v), 3) for k, v in ends.items()})
    print("\nTargets for step 5 (decision 17): no action about 15%, retries only about 40%.")


if __name__ == "__main__":
    report()
