"""Phase 4: off policy evaluation error (decision 58).

    python -m sim.ope            replay the 50,000 logged episodes, grade DM, IPS, SNIPS and DR
                                 against the answer key for 7 policies, and judge O1 to O4
    python -m sim.ope --n=2000   a quick run on the first 2,000 logged episodes (thresholds still printed)

Needs data/generated/linucb_seed100.npz from `python -m sim.audit`.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from . import policies as P
from .engine import Episode, run_episode

OUT = os.path.join("data", "generated")
TARGETS = ("linucb", "layer3", "ml_rules", "fixed_retry", "no_action", "uniform_random", "myopic_oracle")
DEPLOYABLE = TARGETS[:6]
STOCHASTIC = {"uniform_random"}
Z_FAMILY = 2.69          # Bonferroni, 7 intervals, 5% family error
MAX_HALF = 0.02          # bills per decision
GAP = 0.02

_W = {}


# ------------------------------------------------------------ workers
def _init():
    from . import methods as M
    from .audit import load_state
    from .learners import Learner
    from .layer3 import Layer3
    M._init()
    w = M._W
    lr = Learner("linucb", 0.1, w["ws"]["full"], 100)
    load_state(lr)
    lr.freeze()
    l3 = Layer3.load(os.path.join(OUT, "layer3.npz"))
    pol = {
        "linucb": lambda obs, rng: (lr.choose(obs["x"], obs["allowed"])[0], 1.0),
        "layer3": l3.greedy(),
        "ml_rules": P.full_stack_rules,
        "fixed_retry": P.retries_only,
        "no_action": P.no_action,
        "uniform_random": P.uniform_random,
        "myopic_oracle": P.make_oracle(w["rm"]),
    }
    _W.update(cfg=w["cfg"], gen=w["gen"], rm=w["rm"], pol=pol)


def _replay(seeds):
    """Replay logged episodes. Per decision: logged arm and propensity, the target action of each
    deterministic policy (0 for the stochastic one), and the answer key value of every policy."""
    cfg, gen, rm, pol = _W["cfg"], _W["gen"], _W["rm"], _W["pol"]
    dummy = np.random.default_rng(0)
    arm_l, prop_l, tarm, truth = [], [], [], []
    for s in seeds:
        ep = Episode(cfg, gen, rm, s)
        rng = np.random.default_rng([s, 3])
        while not ep.done:
            obs = ep.observe()
            f, b, allowed = obs["features"], obs["belief"], obs["allowed"]
            er = {a: rm.expected_reward(f, a, b) for a in allowed}
            row_t, row_v = [], []
            for k in TARGETS:
                if k in STOCHASTIC:
                    row_t.append(0)
                    row_v.append(float(np.mean(list(er.values()))))
                else:
                    a = int(pol[k](obs, dummy)[0])
                    row_t.append(a)
                    row_v.append(er[a])
            arm, prop = P.logging_mix(obs, rng)
            arm_l.append(arm); prop_l.append(prop); tarm.append(row_t); truth.append(row_v)
            ep.step(arm, prop)
    return np.array(arm_l, np.int8), np.array(prop_l), np.array(tarm, np.int8), np.array(truth)


def _episode_truth(args):
    """Each policy actually played on the logged seeds: total reward per episode."""
    k, seeds = args
    cfg, gen, rm, pol = _W["cfg"], _W["gen"], _W["rm"], _W["pol"]
    return k, np.array([sum(r["reward"] for r in run_episode(cfg, gen, rm, s, pol[k]).history) for s in seeds])


# ------------------------------------------------------------ estimators
def cluster_mean(terms, ep_index, n_ep):
    """Mean of per decision terms and its standard error clustered by episode."""
    n = len(terms)
    m = terms.mean()
    s = np.bincount(ep_index, weights=terms - m, minlength=n_ep)
    se = np.sqrt(n_ep / (n_ep - 1) * np.sum(s ** 2)) / n
    return float(m), float(se)


def estimates(pi_log, pi_dm, qhat_log, r, b, ep_index, n_ep):
    """pi_log: target probability of the logged action; pi_dm: model value of the target's choice."""
    w = pi_log / b
    out = {}
    out["DM"] = cluster_mean(pi_dm, ep_index, n_ep)
    out["IPS"] = cluster_mean(w * r, ep_index, n_ep)
    sn = float(np.sum(w * r) / np.sum(w))
    _, se = cluster_mean(w * (r - sn) / w.mean(), ep_index, n_ep)
    out["SNIPS"] = (sn, se)
    out["DR"] = cluster_mean(pi_dm + w * (r - qhat_log), ep_index, n_ep)
    return out


def cross_fit(log, ep_index):
    """Layer 3's ridge model fitted on even episodes predicts odd ones, and the reverse."""
    from .layer3 import fit_variant
    q = np.zeros((len(log["arm"]), 8))
    fold = ep_index % 2
    for k in (0, 1):
        model, _ = fit_variant(log, weighted=False, rows=np.where(fold != k)[0])
        rows = np.where(fold == k)[0]
        q[rows] = model.predict(log["x"][rows].astype(float))
    return q


def pdis(log_arm, log_prop, r, tarm_k, allowed, stochastic, ep_index, n_ep):
    """Per decision importance sampling of total reward per episode, and the effective sample
    size of the whole episode weights."""
    if stochastic:
        p = 1.0 / allowed.sum(axis=1)
    else:
        p = (tarm_k == log_arm).astype(float)
    ratio = p / log_prop
    est = np.zeros(n_ep)
    full_w = np.ones(n_ep)
    cum = np.ones(n_ep)
    for i in range(len(r)):            # decisions are stored in episode order, days in order
        e = ep_index[i]
        if i == 0 or ep_index[i - 1] != e:
            cum[e] = 1.0
        cum[e] *= ratio[i]
        est[e] += cum[e] * r[i]
        full_w[e] = cum[e]
    ess = full_w.sum() ** 2 / max(np.sum(full_w ** 2), 1e-300)
    return est, ess


# ------------------------------------------------------------ main
def chunks(seq, k):
    return [seq[i::k] for i in range(k)]


def main(n=None):
    t0 = time.time()
    from .config import load
    from .layer3 import load_logged
    cfg = load("config/simulator.yaml")
    lh = cfg["seeds"]["logged_history"]
    n = n or lh["count"]
    seeds = list(range(lh["start"], lh["start"] + n))
    log = load_logged()
    keep = log["seed"] < lh["start"] + n
    log = {k: v[keep] for k, v in log.items()}
    ep_index = (log["seed"] - lh["start"]).astype(np.int64)
    r, b, la = log["reward"], log["propensity"], log["arm"].astype(int)

    workers = os.cpu_count() or 1
    blocks = [seeds[i:i + 500] for i in range(0, n, 500)]       # contiguous, so order is kept
    print(f"Replaying {n:,} logged episodes ({len(la):,} decisions) on {workers} processes ...", flush=True)
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        parts = list(ex.map(_replay, blocks))
        arm_r = np.concatenate([p[0] for p in parts])
        prop_r = np.concatenate([p[1] for p in parts])
        tarm = np.concatenate([p[2] for p in parts])
        truth = np.concatenate([p[3] for p in parts])
        if not (np.array_equal(arm_r, la) and np.allclose(prop_r, b)):
            raise RuntimeError("replay does not reproduce the logged actions")
        print(f"  replay reproduces all {len(la):,} logged actions and propensities ({time.time() - t0:.0f} s)", flush=True)
        jobs = [(k, blk) for k in TARGETS for blk in chunks(seeds, workers)]
        ep_true = {k: [] for k in TARGETS}
        for k, v in ex.map(_episode_truth, jobs):
            ep_true[k].append(v)
    ep_true = {k: float(np.mean(np.concatenate(v))) for k, v in ep_true.items()}
    print(f"  played every policy on the same seeds ({time.time() - t0:.0f} s)\n", flush=True)

    qhat = cross_fit(log, ep_index)
    qhat_log = qhat[np.arange(len(la)), la - 1]
    allowed = log["allowed"]
    res = {}
    print(f"{'policy':16s}{'truth':>8s}{'DR':>8s}{'+-2.69SE':>10s}{'DM':>8s}{'IPS':>8s}{'SNIPS':>8s}"
          f"{'SE DR':>8s}{'SE IPS':>8s}   episode: true  PDIS   ESS")
    for j, k in enumerate(TARGETS):
        if k in STOCHASTIC:
            pi_log = 1.0 / allowed.sum(axis=1)
            pi_dm = np.where(allowed, qhat, 0).sum(axis=1) / allowed.sum(axis=1)
        else:
            pi_log = (tarm[:, j] == la).astype(float)
            pi_dm = qhat[np.arange(len(la)), tarm[:, j] - 1]
        e = estimates(pi_log, pi_dm, qhat_log, r, b, ep_index, n)
        tv = float(truth[:, j].mean())
        pd, ess = pdis(la, b, r, tarm[:, j], allowed, k in STOCHASTIC, ep_index, n)
        res[k] = {"truth": tv, **{m: {"est": v[0], "se": v[1], "error": v[0] - tv} for m, v in e.items()},
                  "episode_truth": ep_true[k], "episode_pdis": float(pd.mean()),
                  "episode_pdis_se": float(pd.std(ddof=1) / np.sqrt(n)), "episode_ess": float(ess)}
        d = e["DR"]
        print(f"{k:16s}{tv:8.4f}{d[0]:8.4f}{Z_FAMILY * d[1]:10.4f}{e['DM'][0]:8.4f}{e['IPS'][0]:8.4f}"
              f"{e['SNIPS'][0]:8.4f}{d[1]:8.4f}{e['IPS'][1]:8.4f}   {ep_true[k]:13.3f}{pd.mean():7.3f}{ess:8.1f}")

    # judgements
    o1 = {k: abs(res[k]["DR"]["error"]) <= Z_FAMILY * res[k]["DR"]["se"] for k in TARGETS}
    o2 = {k: Z_FAMILY * res[k]["DR"]["se"] <= MAX_HALF for k in TARGETS}
    true_best = max(DEPLOYABLE, key=lambda k: res[k]["truth"])
    dr_best = max(DEPLOYABLE, key=lambda k: res[k]["DR"]["est"])
    wrong = [(a, c) for i, a in enumerate(DEPLOYABLE) for c in DEPLOYABLE[i + 1:]
             if abs(res[a]["truth"] - res[c]["truth"]) > GAP
             and np.sign(res[a]["truth"] - res[c]["truth"]) != np.sign(res[a]["DR"]["est"] - res[c]["DR"]["est"])]
    o3 = true_best == dr_best and not wrong
    o4 = {k: res[k]["DR"]["se"] <= res[k]["IPS"]["se"] for k in TARGETS if k not in STOCHASTIC}
    v = lambda ok: "PASS" if ok else "FAIL"
    print(f"\nO1 accuracy, truth inside DR +-2.69 SE for all 7: {v(all(o1.values()))}"
          + ("" if all(o1.values()) else f"  (missed: {[k for k, x in o1.items() if not x]})"))
    print(f"O2 precision, every half width <= {MAX_HALF}: {v(all(o2.values()))}  "
          f"(largest {max(Z_FAMILY * res[k]['DR']['se'] for k in TARGETS):.4f})")
    print(f"O3 ranking, best {true_best} (DR picks {dr_best}), pairs misordered beyond {GAP}: {len(wrong)}  ->  {v(o3)}")
    print(f"O4 DR standard error <= IPS for all deterministic policies: {v(all(o4.values()))}"
          + ("" if all(o4.values()) else f"  (not: {[k for k, x in o4.items() if not x]})"))
    mae = {m: float(np.mean([abs(res[k][m]["error"]) for k in TARGETS])) for m in ("DM", "IPS", "SNIPS", "DR")}
    print("Mean absolute error over the 7 policies: " + ", ".join(f"{m} {x:.4f}" for m, x in mae.items()))

    out = {"n_episodes": n, "n_decisions": int(len(la)), "results": res, "mean_abs_error": mae,
           "O1": all(o1.values()), "O2": all(o2.values()), "O3": o3, "O4": all(o4.values())}
    with open(os.path.join(OUT, "ope_results.json" if n == lh["count"] else "ope_results_partial.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    nn = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--n=")]
    main(nn[0] if nn else None)
