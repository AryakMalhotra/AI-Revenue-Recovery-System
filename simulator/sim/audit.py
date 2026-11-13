"""Phase 4, step 5: the audit record and success criterion S3 (decision 57).

    python -m sim.audit           train LinUCB (run seed 100, alpha 0.1), save its state, play all
                                  30,000 test scenarios writing an audit record for every decision,
                                  and judge S3 (about 10 minutes on one core)
    python -m sim.audit --load    reuse the saved LinUCB state (skips the training)

The record follows the September architecture schema (section 6). Its decision part is frozen once
written; Layer 5 reads records and can never change a decision field.
"""
import hashlib
import json
import os
import sys
import time
import uuid
from types import MappingProxyType
import numpy as np

from .datasets import config_fingerprint
from .engine import Episode
from .features import ALL, CAUSES
from .reward import ARMS

OUT = os.path.join("data", "generated")
STATE = os.path.join(OUT, "linucb_seed100.npz")
TOP_K = 5
DECISION_FIELDS = ("decision_id", "simulated_day", "scenario_seed", "policy_version", "context_vector",
                   "predicted_cause", "cause_confidence", "cause_probabilities", "masked_arms",
                   "arm_scores", "chosen_arm", "chosen_arm_name", "predicted_reward",
                   "top_feature_contributions", "intercept", "why_not_runner_up")
OUTCOME_FIELDS = ("reward_observed", "recovered", "reward_resolved_at")


# ------------------------------------------------------------ freezing
def frozen(obj):
    """Read only copy: dicts become mapping proxies, lists become tuples, recursively."""
    if isinstance(obj, dict):
        return MappingProxyType({k: frozen(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(frozen(v) for v in obj)
    return obj


def thawed(obj):
    if isinstance(obj, MappingProxyType) or isinstance(obj, dict):
        return {k: thawed(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [thawed(v) for v in obj]
    return obj


class AuditRecord:
    """One decision. `decision` is frozen when the record is created; only the outcome fields
    can be filled in later, once the day's result is known."""
    __slots__ = ("_decision", "_outcome")

    def __init__(self, decision):
        object.__setattr__(self, "_decision", frozen(decision))
        object.__setattr__(self, "_outcome", {k: None for k in OUTCOME_FIELDS})

    @property
    def decision(self):
        return self._decision

    @property
    def outcome(self):
        return MappingProxyType(self._outcome)

    def resolve(self, reward, recovered, day):
        if self._outcome["reward_resolved_at"] is not None:
            raise RuntimeError("outcome already resolved")
        self._outcome.update(reward_observed=float(reward), recovered=bool(recovered), reward_resolved_at=int(day))

    def __setattr__(self, name, value):
        raise AttributeError("audit records are read only; Layer 5 cannot change a decision")

    def to_json(self):
        return {**thawed(self._decision), **dict(self._outcome)}


# ------------------------------------------------------------ building a record
def decision_id(policy_version, seed, day):
    return str(uuid.UUID(hashlib.sha256(f"{policy_version}|{seed}|{day}".encode()).hexdigest()[:32]))


def build_record(learner, obs, seed, policy_version, bonus_applied):
    """Choose with the learner's own rule, then describe that choice. Returns (arm, z, record)."""
    arm, z = learner.choose(obs["x"], obs["allowed"])
    core = learner.core
    mean, width = core.mean_width(z)
    names = [ALL[i] for i in core.idx]
    allowed = list(obs["allowed"])
    score = {a: float(mean[a - 1] + bonus_applied * width[a - 1]) for a in allowed}
    others = sorted((a for a in allowed if a != arm), key=lambda a: (-score[a], a))
    runner = others[0] if others else None

    theta = core.theta[arm - 1]
    contrib = theta[:-1] * z[:-1]
    top = np.argsort(-np.abs(contrib))[:TOP_K]
    f = obs["features"]
    probs = {c: float(f[f"p_{c}"]) for c in CAUSES}
    top_cause = max(probs, key=probs.get)
    rec = {
        "decision_id": decision_id(policy_version, seed, obs["day"]),
        "simulated_day": int(obs["day"]),
        "scenario_seed": int(seed),
        "policy_version": policy_version,
        "context_vector": {n: float(v) for n, v in zip(ALL, obs["x"])},
        "predicted_cause": top_cause,
        "cause_confidence": probs[top_cause],
        "cause_probabilities": probs,
        "masked_arms": [{"arm": int(a), "name": ARMS[a], "reason": str(r)} for a, r in sorted(obs["blocked"].items())],
        "arm_scores": {str(a): {"name": ARMS[a], "predicted_reward": float(mean[a - 1]),
                                "uncertainty": float(width[a - 1]), "bonus_applied": float(bonus_applied * width[a - 1]),
                                "score": score[a]} for a in allowed},
        "chosen_arm": int(arm),
        "chosen_arm_name": ARMS[arm],
        "predicted_reward": float(mean[arm - 1]),
        "top_feature_contributions": [{"feature": names[i], "value": float(obs["x"][core.idx[i]]),
                                       "contribution": float(contrib[i])} for i in top],
        "intercept": float(theta[-1]),
        "why_not_runner_up": None,
    }
    if runner is not None:
        diff = (theta[:-1] - core.theta[runner - 1][:-1]) * z[:-1]
        top_d = np.argsort(-np.abs(diff))[:TOP_K]
        rec["why_not_runner_up"] = {"runner_up": int(runner), "name": ARMS[runner],
                                    "score_gap": float(score[arm] - score[runner]),
                                    "features": [{"feature": names[i], "favours_chosen_by": float(diff[i])} for i in top_d]}
    return arm, z, AuditRecord(rec)


def validate(rec, learner):
    """Complete and internally consistent: every decision field present (runner up may be None only
    when a single action was allowed), masked and allowed actions partition 1 to 8, and the
    contributions add up to the predicted reward."""
    d = rec.decision
    if any(k not in d for k in DECISION_FIELDS):
        return False
    if any(d[k] is None for k in DECISION_FIELDS if k != "why_not_runner_up"):
        return False
    allowed = {int(a) for a in d["arm_scores"]}
    masked = {m["arm"] for m in d["masked_arms"]}
    if allowed & masked or allowed | masked != set(range(1, 9)) or d["chosen_arm"] not in allowed:
        return False
    if d["why_not_runner_up"] is None and len(allowed) > 1:
        return False
    core = learner.core
    z = core.z([d["context_vector"][n] for n in ALL])
    full = float(core.theta[d["chosen_arm"] - 1] @ z)
    return abs(full - d["predicted_reward"]) < 1e-9 and len(d["context_vector"]) == len(ALL)


def frozen_fields_refuse(rec):
    """Every attempt to change a decision field must fail."""
    attempts = 0
    refused = 0
    for change in (lambda r: r.decision.__setitem__("chosen_arm", 1),
                   lambda r: r.decision["arm_scores"].__setitem__("1", 0),
                   lambda r: setattr(r, "_decision", {}),
                   lambda r: r.decision["context_vector"].__setitem__("attempt_number", 9)):
        attempts += 1
        try:
            change(rec)
        except (TypeError, AttributeError):
            refused += 1
    return refused == attempts


# ------------------------------------------------------------ S3 run
def save_state(learner, path=STATE):
    c = learner.core
    np.savez(path, A=c.A, b=c.b, idx=c.idx, mu=c.scaler.mu, sd=c.scaler.sd, kind=learner.kind, param=learner.param)


def load_state(learner, path=STATE):
    d = np.load(path)
    c = learner.core
    c.A, c.b = d["A"].copy(), d["b"].copy()
    c.Ainv = np.linalg.inv(c.A)
    c.theta = np.einsum("aij,aj->ai", c.Ainv, c.b)


def main(load=False, n=None):
    from . import methods as M
    t0 = time.time()
    M._init()
    w = M._W
    cfg, gen, rm = w["cfg"], w["gen"], w["rm"]
    seed, alpha = 100, 0.1
    if load and os.path.exists(STATE):
        from .learners import Learner
        learner = Learner("linucb", alpha, w["ws"]["full"], seed)
        load_state(learner)
        print(f"Loaded {STATE}")
    else:
        print("Training LinUCB (run seed 100, alpha 0.1) on the full training stream ...", flush=True)
        learner, _ = M.train("linucb", alpha, seed)
        save_state(learner)
        print(f"  trained in {time.time() - t0:.0f} s; saved {STATE}", flush=True)
    learner.freeze()
    version = f"linucb|alpha={alpha}|run_seed={seed}|frozen|config={config_fingerprint()}"

    ts = cfg["seeds"]["test_set"]
    n = n or ts["count"]
    totals, n_dec, n_valid, n_frozen_ok = [], 0, 0, 0
    sample = []
    for s in range(ts["start"], ts["start"] + n):
        ep = Episode(cfg, gen, rm, s)
        total = 0.0
        while not ep.done:
            obs = ep.observe()
            arm, z, rec = build_record(learner, obs, s, version, bonus_applied=0.0)
            out = ep.step(arm)
            rec.resolve(out["reward"], out["recovered"], obs["day"])
            total += out["reward"]
            n_dec += 1
            n_valid += validate(rec, learner)
            n_frozen_ok += frozen_fields_refuse(rec)
            if len(sample) < 2000:
                sample.append(rec.to_json())
        totals.append(total)
    totals = np.array(totals, dtype=np.float32)

    ref_path = os.path.join(OUT, "compare_results.npz")
    same = None
    if os.path.exists(ref_path):
        ref = np.load(ref_path)["linucb__100__reward"][:n]
        same = bool(np.array_equal(totals, ref))
    print(f"\nAudited LinUCB on {n:,} test scenarios: {n_dec:,} decisions, mean reward {totals.mean():.3f}")
    print(f"  (1) complete and valid records: {n_valid:,} of {n_dec:,} ({n_valid / n_dec:.2%})")
    print(f"  (2) rewards identical to the seed 100 comparison run: {same}")
    print(f"  (3) records whose frozen fields refused every change: {n_frozen_ok:,} of {n_dec:,}")
    s3 = n_valid == n_dec and same is True and n_frozen_ok == n_dec
    print(f"  S3 explainability  ->  {'PASS' if s3 else 'FAIL'}")

    with open(os.path.join(OUT, "audit_sample.jsonl"), "w") as f:
        for r in sample:
            f.write(json.dumps(r) + "\n")
    ex = sample[0]
    print(f"\nSaved {len(sample):,} records to {os.path.join(OUT, 'audit_sample.jsonl')}. First record, in short:")
    print(f"  day {ex['simulated_day']}: chose {ex['chosen_arm_name']} (predicted {ex['predicted_reward']:+.3f} bills); "
          f"Layer 2 says {ex['predicted_cause']} at {ex['cause_confidence']:.0%}")
    if ex["why_not_runner_up"]:
        r = ex["why_not_runner_up"]
        print(f"  over {r['name']} by {r['score_gap']:.3f}, mostly because of " +
              ", ".join(f"{x['feature']} ({x['favours_chosen_by']:+.3f})" for x in r["features"][:3]))
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    nn = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--n=")]
    main(load="--load" in sys.argv, n=nn[0] if nn else None)
