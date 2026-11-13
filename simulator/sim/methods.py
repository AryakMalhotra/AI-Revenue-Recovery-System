"""Phase 4: training, tuning and the 20 run comparison (decisions 54 and 56).

    python -m sim.methods tune                 fair tuning: every learner x 3 settings, run seed 100,
                                               scored on the first 10,000 validation scenarios
    python -m sim.methods compare              20 runs x 5 learners on all 30,000 test scenarios, plus
                                               the fixed baselines and references; saves per scenario
                                               totals to data/generated/compare_results.npz
    python -m sim.methods tune --train=2000    quick preview on a smaller training stream (not a verdict)

Uses every CPU core. Learners see only what a real system would: features, allowed actions and the
reward actually paid. The answer key is read only to measure training regret.
"""
import json
import os
import sys
import time
import numpy as np

from .config import load
from .datasets import training_order
from .engine import Episode, run_episode
from .generator import Generator
from .learners import Learner, warm_start, KINDS
from .reward import RewardModel
from . import policies as P

GRID = {"linucb": [0.1, 0.5, 1.0], "collapsed": [0.1, 0.5, 1.0], "egreedy": [0.01, 0.05, 0.10],
        "thompson": [0.1, 0.5, 1.0], "greedy": [None]}
LEARNERS = ["linucb", "collapsed", "egreedy", "thompson", "greedy"]
RUN_SEEDS = list(range(100, 120))
TUNE_SEED = 100
N_VAL = 10_000
OUT_DIR = os.path.join("data", "generated")

_W = {}


def _init():
    cfg = load("config/simulator.yaml")
    from .layer3 import load_logged
    log = load_logged()
    _W.update(cfg=cfg, gen=Generator(cfg), rm=RewardModel(cfg),
              ws={"full": warm_start("full", log), "collapsed": warm_start("collapsed", log)})


# ------------------------------------------------------------ one episode with a learner
def play_learning(ep, learner, rm, regret_acc=None):
    """Play an episode, updating the learner after each decision with the reward actually paid.
    regret_acc (if given) collects answer key regret against the myopic oracle, for evaluation."""
    total = 0.0
    while not ep.done:
        obs = ep.observe()
        arm, z = learner.choose(obs["x"], obs["allowed"])
        if arm not in obs["allowed"]:
            raise RuntimeError("learner proposed a masked action")      # S2: must never happen
        out = ep.step(arm)
        learner.update(arm, z, out["reward"])
        total += out["reward"]
        if regret_acc is not None:
            f, b = obs["features"], obs["belief"]
            best = max(rm.expected_reward(f, a, b) for a in obs["allowed"])
            regret_acc.append(best - out["record"]["expected_reward"])
    return total


def train(kind, param, run_seed, n_train=None):
    w = _W
    cfg, gen, rm = w["cfg"], w["gen"], w["rm"]
    learner = Learner(kind, param, w["ws"][KINDS[kind]], run_seed)
    tr = cfg["seeds"]["training_pool"]
    n = n_train or tr["count"]
    order = training_order(run_seed, tr["count"])[:n]
    regret, chunk_regret = [], []
    for i, k in enumerate(order, 1):
        ep = Episode(cfg, gen, rm, tr["start"] + int(k))
        play_learning(ep, learner, rm, regret)
        if i % max(n // 20, 1) == 0:                     # learning curve: 20 points
            chunk_regret.append(float(np.mean(regret)))
            regret = []
    return learner, chunk_regret


def evaluate(learner, seeds):
    """Frozen policy on the given scenarios: per scenario total reward, recovered, bill."""
    w = _W
    cfg, gen, rm = w["cfg"], w["gen"], w["rm"]
    learner.freeze()
    tot, rec, bill = [], [], []
    for s in seeds:
        ep = Episode(cfg, gen, rm, s)
        tot.append(play_learning(ep, learner, rm))
        rec.append(ep.recovered)
        bill.append(ep.sc["bill"])
    return np.array(tot), np.array(rec), np.array(bill)


def evaluate_policy(policy, seeds):
    w = _W
    tot, rec, bill = [], [], []
    for s in seeds:
        ep = run_episode(w["cfg"], w["gen"], w["rm"], s, policy)
        tot.append(sum(r["reward"] for r in ep.history))
        rec.append(ep.recovered)
        bill.append(ep.sc["bill"])
    return np.array(tot), np.array(rec), np.array(bill)


# ------------------------------------------------------------ jobs
def _tune_job(args):
    kind, param, n_train = args
    t0 = time.time()
    learner, curve = train(kind, param, TUNE_SEED, n_train)
    val = _W["cfg"]["seeds"]["validation"]
    tot, rec, bill = evaluate(learner, range(val["start"], val["start"] + N_VAL))
    return {"kind": kind, "param": param, "reward": tot.tolist(), "recovered": float(rec.mean()),
            "rupee_share": float((bill * rec).sum() / bill.sum()), "curve": curve, "seconds": time.time() - t0}


def _compare_job(args):
    kind, param, run_seed, n_train = args
    t0 = time.time()
    learner, curve = train(kind, param, run_seed, n_train)
    ts = _W["cfg"]["seeds"]["test_set"]
    tot, rec, bill = evaluate(learner, range(ts["start"], ts["start"] + ts["count"]))
    return {"kind": kind, "param": param, "run_seed": run_seed, "reward": tot.astype(np.float32),
            "recovered": rec, "curve": curve, "seconds": time.time() - t0}


def _fixed_job(name):
    ts = _W["cfg"]["seeds"]["test_set"]
    seeds = range(ts["start"], ts["start"] + ts["count"])
    pol = {"no_action": P.no_action, "fixed_retry": P.retries_only, "ml_rules": P.full_stack_rules,
           "uniform_random": P.uniform_random, "myopic_oracle": P.make_oracle(_W["rm"])}.get(name)
    if name == "layer3_frozen":
        from .layer3 import Layer3
        pol = Layer3.load().greedy()
    tot, rec, bill = evaluate_policy(pol, seeds)
    return {"kind": name, "reward": tot.astype(np.float32), "recovered": rec, "bill": bill}


def _label(job):
    if isinstance(job, str):
        return job
    return " ".join(str(v) for v in job[:3] if v is not None)


def pool(fn, jobs):
    """Run jobs on every core; print a line as each finishes; return results in job order."""
    workers = min(os.cpu_count() or 1, len(jobs))
    t0 = time.time()
    if workers <= 1:
        _init()
        out = []
        for i, j in enumerate(jobs, 1):
            out.append(fn(j))
            print(f"    [{i}/{len(jobs)}] {_label(j)} done, {time.time() - t0:.0f} s elapsed", flush=True)
        return out
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        futs = {ex.submit(fn, j): i for i, j in enumerate(jobs)}
        for k, f in enumerate(as_completed(futs), 1):
            i = futs[f]
            out[i] = f.result()
            print(f"    [{k}/{len(jobs)}] {_label(jobs[i])} done, {time.time() - t0:.0f} s elapsed", flush=True)
    return out


# ------------------------------------------------------------ commands
def tune(n_train=None):
    jobs = [(k, p, n_train) for k in LEARNERS for p in GRID[k]]
    print(f"Fair tuning (decision 54): {len(jobs)} jobs, run seed {TUNE_SEED}, "
          f"training stream {n_train or 'full 200,000'}, scored on {N_VAL:,} validation scenarios", flush=True)
    if n_train:
        print("PREVIEW: not the decision 54 tuning\n")
    t0 = time.time()
    res = pool(_tune_job, jobs)
    print(f"done in {time.time() - t0:.0f} s\n")
    chosen = {}
    for k in LEARNERS:
        rows = [r for r in res if r["kind"] == k]
        best = max(rows, key=lambda r: (np.mean(r["reward"]), -(r["param"] or 0)))
        chosen[k] = best["param"]
        for r in rows:
            mark = "  <- chosen" if r is best else ""
            print(f"  {k:10s} {str(r['param']):5s} mean reward {np.mean(r['reward']):.3f} "
                  f"(se {np.std(r['reward']) / np.sqrt(len(r['reward'])):.3f}), recovered {r['recovered']:.3f}, "
                  f"rupee share {r['rupee_share']:.3f}; training regret first to last twentieth "
                  f"{r['curve'][0]:.4f} to {r['curve'][-1]:.4f}; {r['seconds']:.0f} s{mark}")
    if not n_train:
        with open(os.path.join(OUT_DIR, "tuning.json"), "w") as f:
            json.dump({"chosen": chosen, "run_seed": TUNE_SEED, "n_val": N_VAL}, f, indent=1)
        print(f"\nSaved {os.path.join(OUT_DIR, 'tuning.json')}: {chosen}")
    return chosen


def compare(n_train=None):
    path = os.path.join(OUT_DIR, "tuning.json")
    chosen = json.load(open(path))["chosen"] if os.path.exists(path) else {k: GRID[k][0] for k in LEARNERS}
    jobs = [(k, chosen[k], s, n_train) for s in RUN_SEEDS for k in LEARNERS]
    fixed = ["no_action", "fixed_retry", "ml_rules", "layer3_frozen", "uniform_random", "myopic_oracle"]
    print(f"Comparison (decision 54): {len(jobs)} learner runs + {len(fixed)} fixed policies on the test set; "
          f"settings {chosen}", flush=True)
    print("  fixed policies first (a few minutes), then the learner runs (each about 8 minutes, run side by side)", flush=True)
    t0 = time.time()
    fixed_res = pool(_fixed_job, fixed)
    runs = pool(_compare_job, jobs)
    print(f"done in {time.time() - t0:.0f} s\n")
    save = {"bill": fixed_res[0]["bill"]}
    for r in fixed_res:
        save[f"{r['kind']}__reward"], save[f"{r['kind']}__recovered"] = r["reward"], r["recovered"]
        print(f"  {r['kind']:15s} mean reward {r['reward'].mean():.3f}, recovered {r['recovered'].mean():.3f}")
    for k in LEARNERS:
        rs = [r for r in runs if r["kind"] == k]
        means = np.array([r["reward"].mean() for r in rs])
        print(f"  {k:15s} mean reward over {len(rs)} runs {means.mean():.3f} (run to run sd {means.std(ddof=1):.4f}), "
              f"recovered {np.mean([r['recovered'].mean() for r in rs]):.3f}")
        for r in rs:
            save[f"{k}__{r['run_seed']}__reward"] = r["reward"]
            save[f"{k}__{r['run_seed']}__recovered"] = r["recovered"]
            save[f"{k}__{r['run_seed']}__curve"] = np.array(r["curve"])
    np.savez_compressed(os.path.join(OUT_DIR, "compare_results.npz"), **save)
    print(f"\nSaved {os.path.join(OUT_DIR, 'compare_results.npz')}")


if __name__ == "__main__":
    nt = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--train=")]
    nt = nt[0] if nt else None
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "tune":
        tune(nt)
    elif cmd == "compare":
        compare(nt)
    else:
        print(__doc__)
