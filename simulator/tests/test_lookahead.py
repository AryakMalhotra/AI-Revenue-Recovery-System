"""Stage E checks: the planner's exact expected values match what the engine pays."""
import numpy as np

from sim.config import load
from sim.engine import Episode
from sim.generator import Generator
from sim.reward import RewardModel, SOFT, TYPES
from sim.lookahead import Planner, start

CFG = load("config/simulator.yaml")
GEN, RM = Generator(CFG), RewardModel(CFG)
PL = Planner(CFG, RM)
TS = CFG["seeds"]["test_set"]["start"]


def test_myopic_value_matches_engine_monte_carlo():
    """The planner's exact expected total for the myopic oracle equals the average reward the real
    engine pays when the true cause, type and coins are drawn afresh (4,000 replays, 4 SE)."""
    for seed in (TS + 3, TS + 17):
        ep0, c, vis, _ = start(CFG, GEN, RM, seed)
        exact = PL.value(ep0.sc, c, vis, ep0.hist, PL._myopic_chooser)
        rng = np.random.default_rng(seed)
        totals = []
        for _ in range(4000):
            ep = Episode(CFG, GEN, RM, seed)
            k = rng.choice(24, p=vis.ravel())
            ep.cause_i, ep.type_i = k // 4, k % 4
            ep.soft_true = float(SOFT[ep.cause_i])
            ep.coins = rng.random(len(ep.coins))
            while not ep.done:
                ep.step(PL.myopic_arm(ep.sc, dict(ep.state), ep.belief, ep.hist))
            totals.append(sum(r["reward"] for r in ep.history))
        totals = np.array(totals)
        se = totals.std() / np.sqrt(len(totals))
        assert abs(totals.mean() - exact) < 4 * se, (seed, totals.mean(), exact, se)


def test_rollout_never_below_myopic_in_expectation():
    """The rollout guarantee, checked on the exact values of 15 test scenarios, visible and informed."""
    for seed in range(TS, TS + 15):
        ep, c, vis, oh = start(CFG, GEN, RM, seed)
        for b in (vis, oh):
            m = PL.value(ep.sc, c, b, ep.hist, PL._myopic_chooser)
            r = PL.value(ep.sc, c, b, ep.hist, PL._rollout_chooser)
            assert r >= m - 1e-9, (seed, m, r)
