"""Step 7: build the datasets at full size.

    python -m sim.datasets            full size (about 5 minutes)
    python -m sim.datasets --small    one twentieth size, for a quick check

Writes to data/generated/ (kept out of Git):
  training_scenarios.csv.gz   200,000 starting scenarios (customer, failure, Layer 2 view, hidden truth)
  test_scenarios.csv.gz       30,000 scenarios on a separate seed range, for the final comparison only
  logged_history.npz          every decision of 50,000 episodes played by the warm start logging mix
                              (decision 33), with the probability of each chosen arm
  manifest.json               seed ranges, sizes, config fingerprint and summary numbers

Rewards for training and test are NOT stored: they are produced live as each method plays, so
every method meets the same customers with the same luck (each scenario carries its own coins).
The order in which a run sees the training pool comes from training_order(run_seed).
"""
import datetime
import hashlib
import json
import os
import sys
import numpy as np

from .config import load
from .engine import run_episode
from .generator import Generator
from .reward import RewardModel, ARMS
from . import policies as P

OUT = os.path.join("data", "generated")


def training_order(run_seed, n):
    """Order of the training pool for one seeded run (20 or more runs, Phase 2 goal)."""
    return np.random.default_rng([run_seed, 7]).permutation(n)


def config_fingerprint(path="config/simulator.yaml"):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def build_scenarios(gen, start, count, path):
    df = gen.batch(start, count)
    df.to_csv(path, index=False, compression="gzip", float_format="%.6g")
    return {"rows": len(df), "seed_start": start, "seed_end": start + count - 1,
            "true_cause_mix": {k: round(float(v), 4) for k, v in df.true_cause.value_counts(normalize=True).items()},
            "method_mix": {k: round(float(v), 4) for k, v in df.method.value_counts(normalize=True).items()},
            "median_bill": float(df.bill.median()), "hidden_share": round(float((df.hidden_type != "none").mean()), 4)}


def build_logged(cfg, gen, rm, start, count, path):
    cols = {k: [] for k in ("seed", "day", "arm", "propensity", "reward", "expected_reward",
                            "chance", "recovered", "x", "allowed")}
    recovered = []
    for s in range(start, start + count):
        ep = run_episode(cfg, gen, rm, s, P.logging_mix)
        recovered.append(ep.recovered)
        for r in ep.history:
            cols["seed"].append(r["seed"]); cols["day"].append(r["day"]); cols["arm"].append(r["arm"])
            cols["propensity"].append(r["propensity"]); cols["reward"].append(r["reward"])
            cols["expected_reward"].append(r["expected_reward"]); cols["chance"].append(r["chance"])
            cols["recovered"].append(r["recovered"]); cols["x"].append(r["x"])
            mask = np.zeros(8, bool)
            mask[[a - 1 for a in r["allowed"]]] = True
            cols["allowed"].append(mask)
    arrays = {
        "seed": np.array(cols["seed"], np.int64), "day": np.array(cols["day"], np.int16),
        "arm": np.array(cols["arm"], np.int8), "propensity": np.array(cols["propensity"], np.float64),
        "reward": np.array(cols["reward"], np.float64), "expected_reward": np.array(cols["expected_reward"], np.float64),
        "chance": np.array(cols["chance"], np.float64), "recovered": np.array(cols["recovered"], bool),
        "x": np.array(cols["x"], np.float32), "allowed": np.array(cols["allowed"], bool),
    }
    np.savez_compressed(path, **arrays)
    arm_share = np.bincount(arrays["arm"], minlength=9)[1:] / len(arrays["arm"])
    return {"decisions": len(arrays["arm"]), "episodes": count, "seed_start": start,
            "seed_end": start + count - 1, "recovery_rate": round(float(np.mean(recovered)), 4),
            "mean_reward_per_decision": round(float(arrays["reward"].mean()), 4),
            "min_propensity": round(float(arrays["propensity"].min()), 4),
            "arm_share": {ARMS[a]: round(float(s), 4) for a, s in zip(ARMS, arm_share)}}


def main(small=False):
    cfg = load("config/simulator.yaml")
    gen, rm = Generator(cfg), RewardModel(cfg)
    sd = cfg["seeds"]
    k = 20 if small else 1
    os.makedirs(OUT, exist_ok=True)
    tag = "_small" if small else ""
    manifest = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
                "config_fingerprint": config_fingerprint(), "numpy": np.__version__, "small": small,
                "run_seeds": list(range(sd["run_seeds"]["start"], sd["run_seeds"]["start"] + sd["run_seeds"]["count"])),
                "training_order": "sim.datasets.training_order(run_seed, n)"}
    print("Training scenarios ...", flush=True)
    manifest["training"] = build_scenarios(gen, sd["training_pool"]["start"], sd["training_pool"]["count"] // k,
                                           os.path.join(OUT, f"training_scenarios{tag}.csv.gz"))
    print("Test scenarios ...", flush=True)
    manifest["test"] = build_scenarios(gen, sd["test_set"]["start"], sd["test_set"]["count"] // k,
                                       os.path.join(OUT, f"test_scenarios{tag}.csv.gz"))
    print("Logged history (warm start logging mix) ...", flush=True)
    manifest["logged_history"] = build_logged(cfg, gen, rm, sd["logged_history"]["start"],
                                              sd["logged_history"]["count"] // k,
                                              os.path.join(OUT, f"logged_history{tag}.npz"))
    with open(os.path.join(OUT, f"manifest{tag}.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k_: manifest[k_] for k_ in ("config_fingerprint", "training", "test", "logged_history")}, indent=2))


if __name__ == "__main__":
    main(small="--small" in sys.argv)
