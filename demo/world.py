"""Load one world for the demo (decision 71): the simulator, the Layer 2 view and the frozen learner.

    World B (default): gateway reason codes read by the trained Layer 2 classifier (decision 60,
                       penalty 1e-3 as evaluated, decision 78); LinUCB trained once in World B
                       (demo/train_world_b.py), state saved with its exact running inverse.
    World A (fallback): Layer 2 probabilities simulated (decision 37); the frozen Phase 4 LinUCB
                       (run seed 100, alpha 0.1), rebuilt from linucb_seed100.npz as sim.audit does.

Everything is sim code; this module only wires it together.
"""
from dataclasses import dataclass
import numpy as np

from .paths import enter_simulator, asset

ALPHA, RUN_SEED = 0.1, 100
STATE = {"A": "linucb_world_a_seed100.npz", "B": "linucb_world_b_seed100.npz"}
LAYER2 = "layer2_world_b.npz"


@dataclass
class World:
    name: str
    cfg: dict
    gen: object
    rm: object
    learner: object
    policy_version: str


def _learner(path, exact):
    from sim.learners import Learner
    d = np.load(path)
    d_ = d["A"].shape[1]
    ws = {"idx": d["idx"], "mu": d["mu"], "sd": d["sd"], "A": d["A"] - np.eye(d_)[None], "b": d["b"]}
    learner = Learner("linucb", ALPHA, ws, RUN_SEED)
    c = learner.core
    c.A, c.b = d["A"].copy(), d["b"].copy()
    if exact:                               # World B: the inverse and theta exactly as training left them
        c.Ainv, c.theta = d["Ainv"].copy(), d["theta"].copy()
    else:                                   # World A: as sim.audit.load_state does
        c.Ainv = np.linalg.inv(c.A)
        c.theta = np.einsum("aij,aj->ai", c.Ainv, c.b)
    learner.freeze()                        # greedy, no learning, no exploration (decision 56)
    return learner


def load_world(name="B"):
    name = name.upper()
    if name not in STATE:
        raise ValueError("world must be A or B")
    enter_simulator()
    from sim.config import load
    from sim.datasets import config_fingerprint
    from sim.generator import Generator
    from sim.reward import RewardModel
    cfg = load("config/simulator.yaml")
    fp = config_fingerprint()
    if name == "A":
        gen = Generator(cfg)
        version = f"linucb|alpha={ALPHA}|run_seed={RUN_SEED}|frozen|config={fp}"     # same string as sim.audit
    else:
        from sim.layer2 import CodedGenerator, SoftmaxClassifier
        gen = CodedGenerator(cfg, SoftmaxClassifier.load(asset(LAYER2)))
        version = f"linucb|alpha={ALPHA}|run_seed={RUN_SEED}|frozen|world=B|config={fp}"
    return World(name, cfg, gen, RewardModel(cfg), _learner(asset(STATE[name]), exact=(name == "B")), version)
