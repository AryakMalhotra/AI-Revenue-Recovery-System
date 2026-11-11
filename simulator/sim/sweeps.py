"""Phase 3, Stage F: one at a time sensitivity sweeps (decision 52).

    python -m sim.sweeps                          every sweep point (about 60), all CPU cores
    python -m sim.sweeps base reward.friction_scale:low     only the named points
    python -m sim.sweeps --list                   list the sweep points and exit
    python -m sim.sweeps --episodes=200 ...       a quick preview with fewer episodes (not the verdict)

For every point: change one parameter to the low or high end of its range, re-run the calibration
search for the three knobs (except a knob that is itself the swept parameter), then on the sweep seeds
(7,000,000 to 7,001,999, 2,000 episodes per policy) measure:
  C1 policy order by mean total reward: no action < retries only < full stack rules
     < myopic oracle <= rollout oracle; a pair flips if the later is below the earlier by more than
     2 SE of the paired difference
  C2 no arm best in more than 50% of situations reached by uniform random play (flip: top share
     above 0.50 + 2 SE)
  C3 the arms best in at least 2% at the base point (flip out: below 0.02 - 2 SE; flip in: above
     0.02 + 2 SE)
  C4 email's best arm share (reported; flagged within 2 SE of 0.50)
Results are also written to data/generated/sweep_results.json.
"""
import copy
import json
import os
import sys
import time
import numpy as np

from .binding import best_arm
from .calibrate import search, with_knobs
from .config import load, parameters, validate
from .engine import run_episode
from .generator import Generator
from .lookahead import Planner, play, run_pool
from .reward import RewardModel, ARMS
from . import policies as P

EXTRA = [("recovery_levels.adjustments.value.email_per_recent_email", -0.03, -0.005,
          "decision 49: the lever behind the V6 failure")]
UNWIRED = {"population.entry_plan_effect"}
KNOBS = {"reward.friction_scale": "friction_scale"}
ORDER = ["no_action", "retries_only", "full_stack_rules", "myopic_oracle", "rollout_oracle"]


# ------------------------------------------------------------ sweep points
def sweep_points(cfg):
    """(name, end, value) for every point; a range end equal to the current value is skipped
    (it would repeat the base point) and listed by skipped_points()."""
    pts = [("base", "base", None)]
    for name, p in parameters(cfg):
        if "range" not in p or name in UNWIRED:
            continue
        lo, hi = p["range"]
        if isinstance(p["value"], bool):
            pts.append((name, "alt", (not p["value"])))
            continue
        for end, v in (("low", lo), ("high", hi)):
            if v != p["value"]:
                pts.append((name, end, v))
    for name, lo, hi, _ in EXTRA:
        cur = -0.01
        for end, v in (("low", lo), ("high", hi)):
            if v != cur:
                pts.append((name, end, v))
    return pts


def skipped_points(cfg):
    out = []
    for name, p in parameters(cfg):
        if "range" in p and name not in UNWIRED and not isinstance(p["value"], bool):
            for end, v in zip(("low", "high"), p["range"]):
                if v == p["value"]:
                    out.append(f"{name}:{end}")
    return out


def apply(cfg, name, value):
    """A copy of cfg with one parameter changed; shares that must sum to 1 are rebalanced."""
    c = copy.deepcopy(cfg)
    if name == "base":
        return c
    path = name.split(".")
    node = c
    for k in path[:-1]:
        node = node[k]
    last = path[-1]
    if isinstance(node[last], dict) and "value" in node[last]:
        node[last]["value"] = value
    else:
        node[last] = value                      # a plain number inside a value dict (EXTRA)
    pop = c["population"]
    if name.startswith("population.payment_method_share."):
        s = pop["payment_method_share"]
        s["enach"]["value"] = round(1 - s["upi_autopay"]["value"] - s["card"]["value"], 10)
    if name == "hidden_types.total_share":
        ht = cfg["hidden_types"]
        k = value / ht["total_share"]["value"]
        for t in ("salary_delayed", "never_responds", "instant_fixer"):
            c["hidden_types"][t]["value"] = ht[t]["value"] * k
    validate(c)
    return c


# ------------------------------------------------------------ one point
def evaluate_point(point):
    name, end, value, episodes = point
    t0 = time.time()
    base = load("config/simulator.yaml")
    cfg = apply(base, name, value)
    fixed = {KNOBS[name]} if name in KNOBS else set()
    kr, ks, fr = search(cfg, verbose=False, fixed=fixed)
    cfg = with_knobs(cfg, kr, ks, fr)
    gen, rm = Generator(cfg), RewardModel(cfg)
    pl = Planner(cfg, rm)
    sw = cfg["seeds"]["sweep"]
    seeds = range(sw["start"], sw["start"] + (episodes or sw["count"]))

    rewards, recovered = {}, {}
    for pname, pol in (("no_action", P.no_action), ("retries_only", P.retries_only),
                       ("full_stack_rules", P.full_stack_rules)):
        eps = [run_episode(cfg, gen, rm, s, pol) for s in seeds]
        rewards[pname] = [sum(r["reward"] for r in e.history) for e in eps]
        recovered[pname] = float(np.mean([e.recovered for e in eps]))
    for pname, kind in (("myopic_oracle", "myopic"), ("rollout_oracle", "rollout")):
        out = [play(cfg, gen, rm, pl, s, kind) for s in seeds]
        rewards[pname] = [x[0] for x in out]
        recovered[pname] = float(np.mean([x[1] for x in out]))

    best = np.zeros(9, int)
    n_sit = 0
    for s in seeds:
        ep = run_episode(cfg, gen, rm, s, P.uniform_random)
        for r in ep.history:
            f = dict(zip(rm_features(), r["x"]))
            rew = {a: rm.expected_reward(f, a, r["belief"]) for a in r["allowed"]}
            best[best_arm(rew)] += 1
            n_sit += 1
    return {"name": name, "end": end, "value": value, "knobs": [kr, ks, fr],
            "rewards": rewards, "recovered": recovered,
            "shares": (best[1:] / n_sit).tolist(), "situations": n_sit, "seconds": time.time() - t0}


def rm_features():
    from .features import ALL
    return ALL


# ------------------------------------------------------------ flips
def judge(res, base):
    """Which conclusions flip at this point, by the decision 52 rules."""
    flips = []
    for a, b in zip(ORDER, ORDER[1:]):
        d = np.array(res["rewards"][b]) - np.array(res["rewards"][a])
        se = d.std() / np.sqrt(len(d))
        if d.mean() < -2 * se:
            flips.append(f"C1 {b} below {a} ({d.mean():+.3f}, se {se:.3f})")
    sh, n = np.array(res["shares"]), res["situations"]
    se = np.sqrt(sh * (1 - sh) / n)
    top = int(np.argmax(sh))
    if sh[top] > 0.50 + 2 * se[top]:
        flips.append(f"C2 {ARMS[top + 1]} dominant {sh[top]:.3f}")
    live = set(i for i, s in enumerate(base["shares"]) if s >= 0.02)
    for i in range(8):
        if i in live and sh[i] < 0.02 - 2 * se[i]:
            flips.append(f"C3 {ARMS[i + 1]} out {sh[i]:.3f}")
        if i not in live and sh[i] > 0.02 + 2 * se[i]:
            flips.append(f"C3 {ARMS[i + 1]} in {sh[i]:.3f}")
    email_flag = sh[2] >= 0.50 - 2 * se[2]
    return flips, email_flag


def main(selected=None, episodes=None):
    cfg = load("config/simulator.yaml")
    pts = sweep_points(cfg)
    if selected:
        want = set(selected)
        pts = [p for p in pts if (p[0] if p[0] == "base" else f"{p[0]}:{p[1]}") in want]
        if not any(p[0] == "base" for p in pts):
            pts.insert(0, ("base", "base", None))       # flips are judged against the base point
    pts = [p + (episodes,) for p in pts]
    workers = min(os.cpu_count() or 1, len(pts))
    print(f"Phase 3 Stage F: {len(pts)} sweep points, {workers} worker processes "
          f"(unwired, not swept: {', '.join(sorted(UNWIRED))})", flush=True)
    print("Range ends equal to the current value, so the same as base: " + ", ".join(skipped_points(cfg)) + "\n")
    if episodes:
        print(f"PREVIEW with {episodes} episodes per policy, not the decision 52 run\n")
    t0 = time.time()
    results = run_pool(evaluate_point, pts, workers) if workers > 1 else [evaluate_point(p) for p in pts]
    print(f"done in {time.time() - t0:.0f} s\n")
    base = results[0]

    print("Point | value | knobs (retry, self, friction) | mean reward: none, retries, full stack, myopic, rollout "
          "| best arm shares 1 to 8 | flips")
    flipped = {}
    email = []
    for r in results:
        flips, email_flag = judge(r, base) if r["name"] != "base" else ([], False)
        label = "base" if r["name"] == "base" else f"{r['name']}:{r['end']}"
        rw = ", ".join(f"{np.mean(r['rewards'][k]):.3f}" for k in ORDER)
        sh = " ".join(f"{s:.3f}" for s in r["shares"])
        k = r["knobs"]
        print(f"{label} | {r['value']} | {k[0]:.4f}, {k[1]:.4f}, {k[2]:.4f} | {rw} | {sh} | "
              + ("; ".join(flips) if flips else "none") + (" | EMAIL NEAR 50%" if email_flag else ""))
        for f in flips:
            flipped.setdefault(f.split()[0], []).append(label)
        email.append(r["shares"][2])

    print("\nConclusions (robust = holds at both ends of every parameter):")
    for c, text in (("C1", "policy order none < retries < full stack < myopic <= rollout"),
                    ("C2", "no arm best in more than 50%"),
                    ("C3", "same live arms as the base point")):
        pts_ = flipped.get(c, [])
        print(f"  {c} {text}: " + ("ROBUST" if not pts_ else f"flips at {len(pts_)} point(s): {', '.join(pts_)}"))
    print(f"  C4 email best arm share: base {base['shares'][2]:.3f}, range {min(email):.3f} to {max(email):.3f}")

    out = os.path.join("data", "generated")
    os.makedirs(out, exist_ok=True)
    tag = "" if not selected else "_subset"
    with open(os.path.join(out, f"sweep_results{tag}.json"), "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "rewards"} |
                   {"mean_reward": {k: float(np.mean(v)) for k, v in r["rewards"].items()}} for r in results],
                  f, indent=1, default=str)


if __name__ == "__main__":
    if "--list" in sys.argv:
        for p in sweep_points(load("config/simulator.yaml")):
            print(p[0] if p[0] == "base" else f"{p[0]}:{p[1]}", p[2])
    else:
        ep = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--episodes=")]
        main([a for a in sys.argv[1:] if not a.startswith("--")] or None, ep[0] if ep else None)
