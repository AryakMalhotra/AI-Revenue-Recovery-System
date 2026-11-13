"""Phase 4, decision 60: the end to end rerun in World B (trained Layer 2, reason codes).

    python -m sim.world_b             all steps: logged history, warm start, 20 LinUCB runs, baselines,
                                      W1 to W3 (needs python -m sim.layer2 first; about 40 min on 24 cores)
    python -m sim.world_b --train=2000   quick preview on a short training stream (not a verdict)

World B uses the same training pool, test set, run seeds, training order and alpha (0.1, from the
Phase 4 tuning) as World A. Only Layer 2 changes: scenarios come from layer2.CodedGenerator, so the
p_ features are the trained classifier's output and the answer key starts from the exact posterior.
Everything is written to data/generated/world_b/; World A files are not touched.
"""
import json
import os
import sys
import time
import numpy as np

from .config import load
from .datasets import build_logged, config_fingerprint
from .generator import Generator
from .layer2 import CodedGenerator, SoftmaxClassifier, load_l2, OUT
from .layer3 import Layer3, Scaler, sufficient_stats, ridge, load_logged
from .learners import warm_start
from .reward import RewardModel
from . import methods as M
from . import stats as S

LOG_B = os.path.join(OUT, "logged_history.npz")
ALPHA = 0.1
FIXED = ["no_action", "fixed_retry", "ml_rules", "myopic_oracle"]


def _init_b():
    """Pool initializer: fill methods._W with the World B generator and warm start."""
    cfg = load("config/simulator.yaml")
    clf = SoftmaxClassifier.load(os.path.join(OUT, "layer2.npz"))
    log = load_logged(LOG_B)
    M._W.update(cfg=cfg, gen=CodedGenerator(cfg, clf), rm=RewardModel(cfg),
                ws={"full": warm_start("full", log), "collapsed": warm_start("collapsed", log)})


def _layer3_job(name):
    """Report only: Layer 3 frozen greedy, variant A (unweighted ridge) refitted on the World B log."""
    log = load_logged(LOG_B)
    x = log["x"].astype(float)
    scaler = Scaler.fit(x)
    A, b, _ = sufficient_stats(scaler(x), log["arm"], log["reward"])
    pol = Layer3(scaler, ridge(A, b)).greedy()
    ts = M._W["cfg"]["seeds"]["test_set"]
    tot, rec, bill = M.evaluate_policy(pol, range(ts["start"], ts["start"] + ts["count"]))
    return {"kind": name, "reward": tot.astype(np.float32), "recovered": rec, "bill": bill}


def _job(j):
    if j == "layer3_frozen":
        return _layer3_job(j)
    if isinstance(j, str):
        return M._fixed_job(j)
    return M._compare_job(j)


def pool(jobs):
    workers = min(os.cpu_count() or 1, len(jobs))
    t0 = time.time()
    out = [None] * len(jobs)
    if workers <= 1:
        _init_b()
        for i, j in enumerate(jobs):
            out[i] = _job(j)
            print(f"    [{i + 1}/{len(jobs)}] {M._label(j)} done, {time.time() - t0:.0f} s elapsed", flush=True)
        return out
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_b) as ex:
        futs = {ex.submit(_job, j): i for i, j in enumerate(jobs)}
        for k, f in enumerate(as_completed(futs), 1):
            i = futs[f]
            out[i] = f.result()
            print(f"    [{k}/{len(jobs)}] {M._label(jobs[i])} done, {time.time() - t0:.0f} s elapsed", flush=True)
    return out


def build_log_b(cfg):
    clf = SoftmaxClassifier.load(os.path.join(OUT, "layer2.npz"))
    gen, rm = CodedGenerator(cfg, clf), RewardModel(cfg)
    lh = cfg["seeds"]["logged_history"]
    info = build_logged(cfg, gen, rm, lh["start"], lh["count"], LOG_B)
    return info


def judge(d, n_train):
    """W1 to W3 from the saved World B results (same rules as P1 to P3, decision 54)."""
    seeds = M.RUN_SEEDS
    L = np.stack([d[f"linucb__{s}__reward"].astype(float) for s in seeds])
    LC = np.stack([d[f"linucb__{s}__recovered"] for s in seeds])
    bill = d["bill"]
    fixed = {k: (d[f"{k}__reward"].astype(float), d[f"{k}__recovered"]) for k in FIXED + ["layer3_frozen"]}
    L_seed, L_scen = L.mean(axis=1), L.mean(axis=0)

    print("\nWorld B, 30,000 test scenarios: mean total reward per episode (bills), recovery, rupee share")
    rows = [("linucb", L.mean(), LC.mean(), (bill * LC).sum(axis=1).mean() / bill.sum())]
    rows += [(k, r.mean(), c.mean(), (bill * c).sum() / bill.sum()) for k, (r, c) in fixed.items()]
    for k, m, rec, rs in sorted(rows, key=lambda x: -x[1]):
        print(f"  {k:15s} reward {m:.3f}   recovered {rec:.3f}   rupee share {rs:.3f}")

    res = []
    for hid, text, k in (("W1a", "LinUCB > no action", "no_action"), ("W1b", "LinUCB > fixed retry", "fixed_retry"),
                         ("W1c", "LinUCB > ML assisted rules", "ml_rules")):
        B = fixed[k][0]
        res.append((hid, text, S.compare(L_seed, np.full(len(seeds), B.mean()), L_scen, B)))
    rej = S.holm([r["p"] for _, _, r in res])
    out = {}
    print("\nW1 (Holm over 3, both noise checks, minimum effect 0.05 bills)")
    for (hid, text, r), ok in zip(res, rej):
        v = ok and r["diff"] >= S.MIN_EFFECT
        out[hid] = {"text": text, "pass": bool(v), **r}
        print(f"  {hid} {text}: difference {r['diff']:+.4f} (se seeds {r['se_seed']:.4f}, scenarios {r['se_scen']:.4f}); "
              f"p seeds {r['p_seed']:.2g}, scenarios {r['p_scen']:.2g}; Holm {'significant' if ok else 'not significant'}"
              f"  ->  {'PASS' if v else 'FAIL'}")
    w1 = all(out[h]["pass"] for h in ("W1a", "W1b", "W1c"))
    rules, orac = fixed["ml_rules"][0].mean(), fixed["myopic_oracle"][0].mean()
    gap = (L.mean() - rules) / (orac - rules)
    se_share = L_seed.std(ddof=1) / np.sqrt(len(seeds)) / (orac - rules)
    need = load_l2()["checks"]["W2_min_gap_closed"]["value"]
    w2 = gap >= need
    near = abs(gap - need) < 0.005
    print(f"  W1 overall  ->  {'PASS' if w1 else 'FAIL'}")
    print(f"\nW2 gap from ML assisted rules ({rules:.3f}) to the myopic oracle ({orac:.3f}) closed by LinUCB: "
          f"{gap:.1%} (seed se {se_share:.2%} of the gap){' INSIDE NOISE' if near else ''} vs {need:.0%}  ->  "
          f"{'PASS' if w2 else 'FAIL'}")
    l3 = fixed["layer3_frozen"][0].mean()
    print(f"   report only: Layer 3 frozen greedy {l3:.3f} closes {(l3 - rules) / (orac - rules):.1%}")
    print("W3 masked actions: the runner stops on any masked action; all 20 LinUCB runs completed, "
          "so 0 executed masked actions  ->  PASS")
    return {"hypotheses": out, "W1": bool(w1), "W2": bool(w2), "W2_gap_closed": float(gap),
            "W2_se_share": float(se_share), "W3": True, "layer3_gap_closed": float((l3 - rules) / (orac - rules)),
            "means": {k: float(m) for k, m, _, _ in rows}, "recovered": {k: float(r) for k, _, r, _ in rows},
            "preview_train": n_train}


def main(n_train=None):
    t0 = time.time()
    cfg = load("config/simulator.yaml")
    print(f"World B end to end (decision 60); config fingerprint {config_fingerprint()}", flush=True)
    if n_train:
        print(f"PREVIEW: training stream {n_train:,}, not the decision 60 verdict", flush=True)
    print("Step 1: World B logged history, 50,000 episodes (logging mix, decision 33) ...", flush=True)
    info = build_log_b(cfg)
    print(f"  {info['decisions']:,} decisions, recovery {info['recovery_rate']:.4f}, "
          f"mean reward per decision {info['mean_reward_per_decision']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    jobs = FIXED + ["layer3_frozen"] + [("linucb", ALPHA, s, n_train) for s in M.RUN_SEEDS]
    print(f"Step 2: {len(jobs) - 5} LinUCB runs (alpha {ALPHA}) + 5 fixed policies on the test set", flush=True)
    res = pool(jobs)
    save = {"bill": res[0]["bill"]}
    for r in res:
        if "run_seed" in r:
            for k in ("reward", "recovered", "curve"):
                save[f"linucb__{r['run_seed']}__{k}"] = np.asarray(r[k])
        else:
            save[f"{r['kind']}__reward"], save[f"{r['kind']}__recovered"] = r["reward"], r["recovered"]
    tag = "_preview" if n_train else ""
    np.savez_compressed(os.path.join(OUT, f"compare_results{tag}.npz"), **save)
    out = judge(save, n_train)
    out["logged_history"] = info
    with open(os.path.join(OUT, f"world_b_results{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved {os.path.join(OUT, f'compare_results{tag}.npz')} and world_b_results{tag}.json "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    nt = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--train=")]
    main(nt[0] if nt else None)
