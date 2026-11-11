"""Step 7 checks on the dataset builder (uses tiny sizes, writes to a temporary folder)."""
import numpy as np

from sim.config import load
from sim.datasets import build_logged, build_scenarios, training_order
from sim.engine import Episode
from sim.generator import Generator
from sim.reward import RewardModel
from sim import policies as P

CFG = load("config/simulator.yaml")
GEN, RM = Generator(CFG), RewardModel(CFG)


def test_seed_blocks_never_overlap():
    blocks = sorted((v["start"], v["start"] + v["count"]) for v in CFG["seeds"].values())
    assert all(e1 <= s2 for (_, e1), (s2, _) in zip(blocks, blocks[1:]))


def test_logging_mix_probabilities_sum_to_one_and_cover_every_allowed_arm():
    rng = np.random.default_rng(0)
    for s in range(CFG["seeds"]["logged_history"]["start"], CFG["seeds"]["logged_history"]["start"] + 30):
        obs = Episode(CFG, GEN, RM, s).observe()
        rule, _ = P.full_stack_rules(obs, rng)
        n = len(obs["allowed"])
        probs = {a: 0.5 / n + (0.5 if a == rule else 0.0) for a in obs["allowed"]}
        assert abs(sum(probs.values()) - 1) < 1e-12 and min(probs.values()) > 0
        arm, p = P.logging_mix(obs, np.random.default_rng(s))
        assert abs(p - probs[arm]) < 1e-12


def test_logged_store_shapes_and_propensities(tmp_path):
    info = build_logged(CFG, GEN, RM, CFG["seeds"]["logged_history"]["start"], 40, tmp_path / "l.npz")
    d = np.load(tmp_path / "l.npz")
    n = info["decisions"]
    assert d["x"].shape == (n, 29) and d["allowed"].shape == (n, 8)
    assert ((d["propensity"] > 0) & (d["propensity"] <= 1)).all()
    assert d["allowed"][np.arange(n), d["arm"] - 1].all()      # every logged arm was allowed


def test_scenario_table(tmp_path):
    info = build_scenarios(GEN, CFG["seeds"]["test_set"]["start"], 50, tmp_path / "t.csv.gz")
    assert info["rows"] == 50 and info["seed_start"] == CFG["seeds"]["test_set"]["start"]


def test_training_order_is_a_reproducible_permutation():
    a, b = training_order(100, 1000), training_order(100, 1000)
    assert (a == b).all() and sorted(a) == list(range(1000))
    assert not (training_order(101, 1000) == a).all()
