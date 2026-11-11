"""Step 4 checks. Run with:  python -m pytest tests -q
Episode report:            python -m tests.test_engine
"""
import copy
import numpy as np
import pytest

from sim.config import load
from sim.engine import Episode, run_episode, no_action, uniform_random, realized_reward, MAX_DAYS
from sim.generator import Generator
from sim.reward import RewardModel, ARMS, SOFT
from sim.features import CAUSES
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


def _paid_values(rm, f, arm):
    """Reward paid for each (recovered, soft) outcome; the coin only decides which one."""
    return {(rec, soft): realized_reward(rm, f, arm, 0.5, rec, float(soft))["reward"]
            for rec in (False, True) for soft in (0, 1)}


def _check_paid_vs_key(cfg, n_sit=25, draws=20000, seed=11):
    gen, rm = Generator(cfg), RewardModel(cfg)
    rng = np.random.default_rng(seed)
    for i in range(n_sit):
        sc = gen.scenario(START + i)
        f, _ = sample_situation(sc, rng, 14)
        belief = rm.prior(sc["q"])
        for arm in ARMS:
            table = rm.chance_table(f, arm)
            combo = rng.choice(24, size=draws, p=belief.ravel())
            cause = combo // 4
            rec = rng.random(draws) < table.ravel()[combo]
            soft = SOFT[cause].astype(int)
            pv = _paid_values(rm, f, arm)
            paid = np.array([pv[(bool(r), int(s_))] for r, s_ in zip(rec, soft)])
            exp = rm.expected_reward(f, arm, belief)
            se = paid.std() / np.sqrt(draws) + 1e-9
            assert abs(paid.mean() - exp) < 4 * se + 1e-6, (i, arm, paid.mean(), exp)


def test_paid_reward_matches_expected_reward_day0_calibrated():
    """T2: with Layer 2 calibrated (knob at 0), drawing the true cause and type from the belief
    and flipping the coin pays, on average, exactly the answer key, for every arm."""
    cfg = copy.deepcopy(CFG)
    cfg["population"]["layer2_target_ece"]["value"] = 0.0
    _check_paid_vs_key(cfg)


def test_paid_reward_matches_expected_reward_day0_default():
    """T2 at the default miscalibration: the answer key uses the calibrated belief q, not Layer 2's
    reported probabilities, so it still matches what is paid."""
    _check_paid_vs_key(CFG, n_sit=10, seed=12)


@pytest.mark.parametrize("seed_offset,actions", [
    (3, [2, 8, 3]),                          # check on day 3
    (21, [1, 3, 2, 8, 4, 8, 3]),             # check on day 7
    (40, [3, 2, 8, 7, 3, 8, 2]),
])
def test_belief_answer_key_after_failed_days(seed_offset, actions):
    """T3: after several unrecovered days, the engine's answer key equals what is paid among
    customers who really did fail those days (Monte Carlo over the true cause, type and coins)."""
    ep = Episode(CFG, GEN, RM, START + seed_offset)
    ep.coins[:] = 1.0                                   # force failures to reach day k
    tables = []
    for a in actions:
        obs = ep.observe()
        a = a if a in obs["allowed"] else 8
        tables.append(RM.chance_table(obs["features"], a))
        ep.step(a)
    obs = ep.observe()
    f, key_belief = obs["features"], obs["belief"]
    rng = np.random.default_rng(seed_offset)
    n = 400_000
    combo = rng.choice(24, size=n, p=RM.prior(ep.sc["q"]).ravel())
    alive = np.ones(n, bool)
    for t in tables:
        alive &= rng.random(n) >= t.ravel()[combo]
    combo = combo[alive]
    assert len(combo) > 20_000
    for arm in obs["allowed"]:
        table = RM.chance_table(f, arm)
        rec = rng.random(len(combo)) < table.ravel()[combo]
        pv = _paid_values(RM, f, arm)
        soft = SOFT[combo // 4].astype(int)
        paid = np.where(rec, np.where(soft == 1, pv[(True, 1)], pv[(True, 0)]),
                        np.where(soft == 1, pv[(False, 1)], pv[(False, 0)]))
        exp = RM.expected_reward(f, arm, key_belief)
        se = paid.std() / np.sqrt(len(paid)) + 1e-9
        assert abs(paid.mean() - exp) < 4 * se + 1e-6, (arm, paid.mean(), exp)


def test_arm_that_cannot_work_stays_on_the_floor():
    """Decision 43: where the level table says an arm cannot recover a cause, timing adjustments
    do not lift it: a scheduled retry on a revoked mandate stays at 1% even on payday."""
    sc = GEN.scenario(START)
    f = dict(sc["features"], days_to_next_payday=0, days_since_last_attempt=5)
    t = RM.chance_table(f, 2)
    hard = [CAUSES.index(c) for c in ("expired_card", "suspected_fraud", "hard_other")]
    assert np.allclose(t[hard, 0], RM.cap_lo)
    assert t[CAUSES.index("insufficient_funds"), 0] > RM.cap_lo


def test_engine_coin_uses_the_true_cause():
    """Decision 36: two customers with identical visible features but different true causes
    get different chances from the engine."""
    ep = Episode(CFG, GEN, RM, START + 2)
    f = ep.observe()["features"]
    table = RM.chance_table(f, 2)
    ep.cause_i, ep.type_i = CAUSES.index("hard_other"), 0
    assert ep.step(2)["record"]["chance"] == pytest.approx(table[CAUSES.index("hard_other"), 0])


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
