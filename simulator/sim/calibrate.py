"""Step 5: calibrate two knobs against two sourced targets (decision 17), then test the rest.

    python -m sim.calibrate            search, then report on fresh seeds
    python -m sim.calibrate --report   report only, with the values in the config

Knobs: recovery_levels.scale_self (no action and grace rows), recovery_levels.scale_retry
       (retry rows and retry adjustments), reward.friction_scale (all friction).
Tuned: no action -> about 15%; retries only -> about 40%; email cadence -> about 8.5% cancellation.
Held back (never tuned to): full stack rules -> about 70%; industry median 47.6% should fall
between retries only and full stack; the oracle must beat every rule policy.
"""
import copy
import sys
import numpy as np

from .config import load
from .engine import run_episode
from .generator import Generator
from .reward import RewardModel, ARMS
from . import policies as P


def with_knobs(cfg, k_retry=None, k_self=None, friction=None):
    c = copy.deepcopy(cfg)
    rl = c["recovery_levels"]
    if k_retry is not None:
        rl["scale_retry"]["value"] = float(k_retry)
    if k_self is not None:
        rl["scale_self"]["value"] = float(k_self)
    if friction is not None:
        c["reward"]["friction_scale"]["value"] = float(friction)
    return c


POLICIES = {"no_action": P.no_action, "retries_only": P.retries_only, "emails_only": P.emails_only,
            "full_stack_rules": P.full_stack_rules, "uniform_random": P.uniform_random}


def evaluate(cfg, policy_names, start, n, gen=None):
    gen = gen or Generator(cfg)
    rm = RewardModel(cfg)
    pols = dict(POLICIES, oracle=P.make_oracle(rm))
    out = {}
    for name in policy_names:
        eps = [run_episode(cfg, gen, rm, s, pols[name]) for s in range(start, start + n)]
        rec = np.array([e.recovered for e in eps], float)
        out[name] = {"recovered": rec.mean(), "se": rec.std() / np.sqrt(n),
                     "reward": float(np.mean([sum(r["reward"] for r in e.history) for e in eps])),
                     # cumulative extra cancellation chance over the episode (friction rate, not x months)
                     "friction_rate": float(np.mean([sum(r["friction"] / max(r["x"][16], 1e-9) for r in e.history)
                                                     for e in eps])),
                     "arms": np.bincount([r["arm"] for e in eps for r in e.history], minlength=9)[1:]}
    return out


def bisect(fn, target, lo, hi, steps=10):
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
    return (lo + hi) / 2


def search(cfg, n=1500, verbose=True, fixed=()):
    """Each knob moves exactly one target, so three one dimensional searches suffice:
    scale_self -> no action, scale_retry -> retries only, friction_scale -> email sequence cancellation.
    Knobs named in `fixed` keep their config value (used by the Stage F sweeps, decision 52)."""
    t = cfg["calibration"]["targets"]
    rl = cfg["recovery_levels"]
    start = cfg["seeds"]["small_batch"]["start"]
    gen = Generator(cfg)
    say = print if verbose else (lambda *a, **k: None)
    if "scale_self" in fixed:
        k_self = rl["scale_self"]["value"]
    else:
        k_self = bisect(lambda k: evaluate(with_knobs(cfg, k_self=k), ["no_action"], start, n, gen)["no_action"]["recovered"],
                        t["no_action"]["value"], 0.0, 4.0)
    say(f"  scale_self {k_self:.4f}")
    if "scale_retry" in fixed:
        k_retry = rl["scale_retry"]["value"]
    else:
        k_retry = bisect(lambda k: evaluate(with_knobs(cfg, k_retry=k, k_self=k_self), ["retries_only"], start, n, gen)["retries_only"]["recovered"],
                         t["retries_only"]["value"], 0.0, 2.0)
    say(f"  scale_retry {k_retry:.4f}")
    if "friction_scale" in fixed:
        fr = cfg["reward"]["friction_scale"]["value"]
    else:
        c = with_knobs(cfg, k_retry, k_self, 1.0)
        r1 = evaluate(c, ["emails_only"], start, n, gen)["emails_only"]["friction_rate"]
        fr = t["email_sequence_cancellation"]["value"] / r1      # friction is linear in its scale
        say(f"  email cadence adds {r1:.3f} cancellation at friction_scale 1, so friction_scale {fr:.4f}")
    return k_retry, k_self, fr


def report(cfg, n=5000):
    """Fresh seeds (test block), never used in the search."""
    t = cfg["calibration"]["targets"]
    band = cfg["calibration"]["band_pp"] / 100
    start = cfg["seeds"]["test_set"]["start"]
    names = ["no_action", "retries_only", "emails_only", "full_stack_rules", "uniform_random", "oracle"]
    res = evaluate(cfg, names, start, n)
    target = {"no_action": t["no_action"]["value"], "retries_only": t["retries_only"]["value"],
              "full_stack_rules": t["full_stack_rules"]["value"]}
    print(f"\nRecovery on {n} fresh episodes (target band plus or minus {band:.0%}):")
    for name in names:
        r = res[name]
        tg = target.get(name)
        verdict = "" if tg is None else ("PASS" if abs(r["recovered"] - tg) <= band else "FAIL")
        role = {"no_action": "tuned", "retries_only": "tuned", "full_stack_rules": "TEST, not tuned"}.get(name, "")
        print(f"  {name:17s} {r['recovered']:.3f} (se {r['se']:.3f})  reward {r['reward']:7.3f}  "
              f"{'' if tg is None else f'target {tg:.2f} {verdict}'} {role}")
    ec = res["emails_only"]["friction_rate"]
    print(f"  email cadence total cancellation {ec:.3f}  target {t['email_sequence_cancellation']['value']:.3f}, "
          f"sourced range 0.05 to 0.12: {'PASS' if 0.05 <= ec <= 0.12 else 'FAIL'} tuned")
    med = t["industry_median"]["value"]
    between = res["retries_only"]["recovered"] <= med <= res["full_stack_rules"]["recovered"]
    print(f"  industry median {med:.3f} between retries only and full stack: {'PASS' if between else 'FAIL'}")
    best_rule = max(res[k]["reward"] for k in ("no_action", "retries_only", "full_stack_rules"))
    print(f"  oracle reward {res['oracle']['reward']:.3f} above every rule policy ({best_rule:.3f}): "
          f"{'PASS' if res['oracle']['reward'] >= best_rule else 'FAIL'}")
    arms = res["oracle"]["arms"]
    print("  oracle arm use:", {ARMS[a]: round(float(c / arms.sum()), 3) for a, c in zip(ARMS, arms)})
    return res


if __name__ == "__main__":
    cfg = load("config/simulator.yaml")
    if "--report" not in sys.argv:
        print("Searching (small batch seeds):")
        kr, ks, fr = search(cfg)
        cfg = with_knobs(cfg, kr, ks, fr)
        print(f"Result: scale_retry {kr:.4f}, scale_self {ks:.4f}, friction_scale {fr:.4f}")
    report(cfg)
