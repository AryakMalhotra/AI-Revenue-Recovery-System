"""Demo phase checks C1, C2 and C3 (decision 80): the demo pipeline is the evaluated system.

    python -m demo.parity a      C1 (World A parity) and C3a (Layer 5 byte parity)   about 3 min
    python -m demo.parity b      C2 (World B parity) and C3b (T1 to T8 on World B)   about 3 min
    python -m demo.parity        both

Run from the AI-Revenue-Manager folder. Needs simulator/data/generated (compare_results.npz,
audit_sample.jsonl, layer5_messages.jsonl, world_b/compare_results.npz). Writes nothing.
"""
import json
import sys
import time
import numpy as np

from .paths import enter_simulator
from .pipeline import Layer5, decide
from .world import load_world

N_RECORDS = 2000
TOL = 1e-6                     # C1a: score fields only (A inverse recomputed on reload)
EXACT = ("decision_id", "simulated_day", "scenario_seed", "policy_version", "chosen_arm", "chosen_arm_name",
         "predicted_cause", "masked_arms", "context_vector", "cause_probabilities", "cause_confidence")
SCORE = ("predicted_reward", "intercept", "arm_scores", "top_feature_contributions", "why_not_runner_up")


def play(world, seeds, l5=None, keep=0):
    """Play scenarios through the demo pipeline. Returns per scenario totals (float32, summed in the
    same order as sim.methods), the first `keep` records and their Layer 5 outputs."""
    from sim.engine import Episode
    totals, recs, words = [], [], []
    for s in seeds:
        ep = Episode(world.cfg, world.gen, world.rm, s)
        total = 0.0
        while not ep.done:
            rec, w, out, _ = decide(world, ep, l5 if len(recs) < keep else None)
            total += out["reward"]
            if len(recs) < keep:
                recs.append(rec.to_json())
                words.append(w)
        totals.append(total)
    return np.array(totals, dtype=np.float32), recs, words


def close(a, b, path=""):
    """Equal structure and labels; numbers within TOL. Returns the first mismatch path or None."""
    if isinstance(a, dict):
        if set(a) != set(b):
            return path or "keys"
        for k in a:
            m = close(a[k], b[k], f"{path}.{k}")
            if m:
                return m
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return path
        for i, (x, y) in enumerate(zip(a, b)):
            m = close(x, y, f"{path}[{i}]")
            if m:
                return m
        return None
    if isinstance(a, float) or isinstance(b, float):
        return None if abs(float(a) - float(b)) <= TOL else path
    return None if a == b else path


def t_checks(records, l5):
    """T1 to T8 from sim.layer5_checks on any records, without writing any file (its main() writes
    the Phase 5 outputs, which must stay as they are)."""
    from sim import layer5_checks as C
    from sim.audit import AuditRecord, DECISION_FIELDS, frozen, frozen_fields_refuse
    from sim.layer5 import PhraseBank, load_phrases, render
    from sim.layer5_facts import facts
    cfg, cl5 = l5.cfg, l5.l5
    pb = PhraseBank(load_phrases())
    before = [C.decision_hash(r) for r in records]
    outs = [render(frozen(r), cfg, cl5, pb) for r in records]
    after = [C.decision_hash(r) for r in records]
    fails = {k: set() for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8")}
    for r, o in zip(records, outs):
        f = facts(r, cfg, cl5)
        for k, res in (("T1", C.t1(o, pb)), ("T2", C.t2(o, f)), ("T3", C.t3(o, f, cl5)), ("T6", C.t6(o, f)), ("T7", C.t7(o, r, f, pb))):
            if res:
                fails[k].add(r["decision_id"])
    fails["T4"] |= {r["decision_id"] for r, b, a in zip(records, before, after) if b != a}
    if not all(frozen_fields_refuse(AuditRecord({k: r[k] for k in DECISION_FIELDS})) for r in records):
        fails["T4"].add("a write was accepted")
    fails["T8"] = {d for d, _ in pb.fallbacks}
    pb2 = PhraseBank(load_phrases())
    again = [render(frozen(r), cfg, cl5, pb2) for r in records]
    if json.dumps(outs, ensure_ascii=False) != json.dumps(again, ensure_ascii=False):
        fails["T5"].add("two renders differ")
    n_cust = sum(o["customer"] is not None for o in outs)
    scope = {k: len(outs) for k in fails} | {"T5": 1, "T6": n_cust}
    return fails, scope, outs


def verdict(ok):
    return "PASS" if ok else "FAIL"


def check_a():
    enter_simulator()
    t0 = time.time()
    w, l5 = load_world("A"), Layer5()
    ts = w.cfg["seeds"]["test_set"]
    seeds = range(ts["start"], ts["start"] + ts["count"])
    totals, recs, words = play(w, seeds, l5, keep=N_RECORDS)
    with open("data/generated/audit_sample.jsonl") as f:
        ref = [json.loads(x) for x in f][:N_RECORDS]
    exact_bad = [r["decision_id"] for r, q in zip(recs, ref) if any(r[k] != q[k] for k in EXACT)
                 or (r["why_not_runner_up"] or {}).get("runner_up") != (q["why_not_runner_up"] or {}).get("runner_up")]
    score_bad = [(r["decision_id"], close({k: r[k] for k in SCORE}, {k: q[k] for k in SCORE})) for r, q in zip(recs, ref)]
    score_bad = [x for x in score_bad if x[1]]
    gap = max(abs(r["predicted_reward"] - q["predicted_reward"]) for r, q in zip(recs, ref))
    target = np.load("data/generated/compare_results.npz")["linucb__100__reward"]
    differ = np.flatnonzero(totals != target)
    print(f"C1 World A parity ({time.time() - t0:.0f} s)")
    print(f"  (a) {N_RECORDS - len(exact_bad):,} of {N_RECORDS:,} records: decision fields identical")
    print(f"      {N_RECORDS - len(score_bad):,} of {N_RECORDS:,} records: score fields within {TOL:g} (largest predicted reward gap {gap:.1e})")
    for d in (exact_bad + [x[0] for x in score_bad])[:3]:
        print(f"      first failing record: {d}")
    print(f"  (b) {len(totals) - len(differ):,} of {len(totals):,} test scenarios: total identical to linucb__100__reward "
          f"(mean {totals.mean():.3f})")
    for i in differ[:3]:
        print(f"      differs: scenario {seeds[i]}, demo {totals[i]:.6f}, saved {target[i]:.6f}")
    c1 = not exact_bad and not score_bad and len(differ) == 0
    print(f"  C1  ->  {verdict(c1)}")
    mine = [json.dumps(x, ensure_ascii=False) for x in words]
    with open("data/generated/layer5_messages.jsonl", encoding="utf-8") as f:
        theirs = [x.rstrip("\n") for x in f][:N_RECORDS]
    same = sum(a == b for a, b in zip(mine, theirs))
    print(f"C3a Layer 5 parity: {same:,} of {len(theirs):,} outputs byte identical to layer5_messages.jsonl  ->  {verdict(same == len(theirs) == N_RECORDS)}")
    return c1 and same == N_RECORDS


def check_b():
    enter_simulator()
    t0 = time.time()
    w, l5 = load_world("B"), Layer5()
    ts = w.cfg["seeds"]["test_set"]
    seeds = range(ts["start"], ts["start"] + ts["count"])
    totals, recs, _ = play(w, seeds, l5, keep=N_RECORDS)
    target = np.load("data/generated/world_b/compare_results.npz")["linucb__100__reward"]
    differ = np.flatnonzero(totals != target)
    print(f"C2 World B parity ({time.time() - t0:.0f} s)")
    print(f"  {len(totals) - len(differ):,} of {len(totals):,} test scenarios: total identical to world_b linucb__100__reward "
          f"(demo mean {totals.mean():.3f}, saved mean {target.mean():.3f})")
    for i in differ[:3]:
        print(f"    differs: scenario {seeds[i]}, demo {totals[i]:.6f}, saved {target[i]:.6f}")
    c2 = len(differ) == 0
    print(f"  C2  ->  {verdict(c2)}")
    fails, scope, outs = t_checks(recs, l5)
    print(f"C3b T1 to T8 on the first {len(recs):,} World B records ({scope['T6']:,} customer emails)")
    for k in sorted(fails):
        print(f"  {k}: {scope[k] - len(fails[k]):,} of {scope[k]:,} pass  ->  {verdict(not fails[k])}"
              + (f"  (first: {sorted(fails[k])[0]})" if fails[k] else ""))
    c3b = not any(fails.values())
    print(f"  C3b  ->  {verdict(c3b)}")
    return c2 and c3b


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    ok = True
    if "a" in which:
        ok &= check_a()
    if "b" in which:
        ok &= check_b()
    sys.exit(0 if ok else 1)
