"""Step 1 of the demo phase (decision 71): train the World B LinUCB once and save its full state.

    python -m demo.train_world_b      (from the AI-Revenue-Manager folder; about 10 to 20 minutes)

Exactly the Phase 4 World B run for one seed: the World B generator (decision 60, classifier penalty
1e-3 as evaluated, decision 78), the full trust warm start from world_b/logged_history.npz
(decision 56), LinUCB alpha 0.1, run seed 100, the same 200,000 training scenarios in the same order
(sim.methods.train). Uses sim code only; nothing in sim is changed.

The saved state holds A, b and also the running inverse and theta exactly as training left them, so
the demo plays the very learner that was evaluated, bit for bit (check C2).
"""
import os
import time
import numpy as np

from .paths import enter_simulator, asset

OUT = "linucb_world_b_seed100.npz"


def main():
    enter_simulator()
    from sim.config import load
    from sim.layer2 import CodedGenerator, SoftmaxClassifier
    from sim.layer3 import load_logged
    from sim.learners import warm_start
    from sim.reward import RewardModel
    from sim import methods as M
    t0 = time.time()
    cfg = load("config/simulator.yaml")
    clf = SoftmaxClassifier.load(os.path.join("data", "generated", "world_b", "layer2.npz"))
    log = load_logged(os.path.join("data", "generated", "world_b", "logged_history.npz"))
    M._W.update(cfg=cfg, gen=CodedGenerator(cfg, clf), rm=RewardModel(cfg), ws={"full": warm_start("full", log)})
    print("Training World B LinUCB (run seed 100, alpha 0.1) on the 200,000 training scenarios ...", flush=True)
    learner, curve = M.train("linucb", 0.1, 100)
    c = learner.core
    np.savez(asset(OUT), A=c.A, b=c.b, Ainv=c.Ainv, theta=c.theta, idx=c.idx, mu=c.scaler.mu, sd=c.scaler.sd,
             updates=c.updates, kind=learner.kind, param=learner.param, run_seed=100)
    print(f"  trained in {time.time() - t0:.0f} s; training regret first to last twentieth {curve[0]:.4f} to {curve[-1]:.4f}")
    print(f"  saved {asset(OUT)}")


if __name__ == "__main__":
    main()
