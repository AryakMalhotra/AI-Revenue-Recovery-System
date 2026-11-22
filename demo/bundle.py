"""Build the demo asset bundle (decision 75) from the research files in simulator/data/generated.

    python -m demo.bundle         (from the AI-Revenue-Manager folder, once, after demo.train_world_b)

Writes into demo/assets/ (committed to Git, about 200 KB, so a clean clone can run the demo):
  linucb_world_a_seed100.npz   copy of data/generated/linucb_seed100.npz (frozen Phase 4 LinUCB)
  layer2_world_b.npz           copy of data/generated/world_b/layer2.npz (decision 60 classifier)
  results.json                 every research number the dashboard shows, computed here from the
                               saved result files (check C5); nothing is typed by hand
  manifest.json                SHA-256 of every source and asset file
The World B learner state (linucb_world_b_seed100.npz) is written by demo.train_world_b.
"""
import hashlib
import json
import os
import shutil
import numpy as np

from .paths import enter_simulator, asset

G = os.path.join("data", "generated")
GB = os.path.join(G, "world_b")
COPIES = {os.path.join(G, "linucb_seed100.npz"): "linucb_world_a_seed100.npz",
          os.path.join(GB, "layer2.npz"): "layer2_world_b.npz"}
SOURCES = [os.path.join(G, f) for f in ("compare_results.npz", "stats_results.json", "curves_summary.json",
                                        "layer5_results.json", "ope_results.json", "audit_sample.jsonl")] + \
          [os.path.join(GB, f) for f in ("compare_results.npz", "world_b_results.json", "layer2_results.json")]
POLICIES = [("myopic_oracle", "Myopic oracle (ceiling)"), ("linucb", "LinUCB (alpha 0.1)"),
            ("ml_rules", "ML assisted rules"), ("fixed_retry", "Fixed retry"), ("no_action", "No action")]
RUN_SEEDS = range(100, 120)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def comparison(npz_path):
    """Mean total reward (bills), recovery rate and rupee share per policy on the 30,000 test scenarios.
    LinUCB is the mean over the 20 run seeds, as in Phase 4."""
    d = np.load(npz_path)
    bill = d["bill"].astype(float)
    out = {}
    for key, label in POLICIES:
        if key == "linucb":
            seeds = [s for s in RUN_SEEDS if f"linucb__{s}__reward" in d]
            rew = [float(d[f"linucb__{s}__reward"].astype(float).mean()) for s in seeds]
            rec = [d[f"linucb__{s}__recovered"].astype(float) for s in seeds]
            row = {"reward": float(np.mean(rew)), "run_sd": float(np.std(rew, ddof=1)), "runs": len(seeds),
                   "recovered": float(np.mean([r.mean() for r in rec])),
                   "rupee_share": float(np.mean([(bill * r).sum() / bill.sum() for r in rec]))}
        else:
            r = d[f"{key}__recovered"].astype(float)
            row = {"reward": float(d[f"{key}__reward"].astype(float).mean()), "recovered": float(r.mean()),
                   "rupee_share": float((bill * r).sum() / bill.sum())}
        row["label"] = label
        out[key] = row
    o, l, r = out["myopic_oracle"]["reward"], out["linucb"]["reward"], out["ml_rules"]["reward"]
    return out, (l - r) / (o - r)


def hypotheses(path, keys):
    h = _jload(path)["hypotheses"]
    return {k: {"text": h[k]["text"], "pass": bool(h[k]["pass"]), "diff": float(h[k]["diff"])} for k in keys if k in h}


def l12_from_audit(path):
    """Limitation L12, recomputed from the 2,000 record audit sample: same day retries on e-NACH and UPI
    retries after 4 or more attempts (the counts quoted in the Phase 3 limitations table)."""
    n = enach_same_day = upi_late = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            n += 1
            cv, arm = r["context_vector"], r["chosen_arm"]
            if arm == 1 and cv["pm_enach"] > 0.5:
                enach_same_day += 1
            if arm in (1, 2) and cv["pm_upi_autopay"] > 0.5 and cv["attempt_number"] >= 4:
                upi_late += 1
    return {"records": n, "enach_same_day_retries": enach_same_day, "upi_retries_after_4": upi_late}


def write_ranges():
    """Decision 84: the minimum and maximum of each of the 29 features in the World B logged history."""
    from sim.features import ALL
    x = np.load(os.path.join(GB, "logged_history.npz"))["x"]
    rng = {"source": "data/generated/world_b/logged_history.npz", "decisions": int(x.shape[0]),
           "features": {n: {"min": float(lo), "max": float(hi)} for n, lo, hi in zip(ALL, x.min(0), x.max(0))}}
    with open(asset("feature_ranges.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rng, f, indent=1)


def _ev(title, story, amount, method, code, dom, customer, plan=None, dunning=None):
    return {"title": title, "story": story, "request": {
        "payment": {"amount_inr": amount, "method": method, "error_reason": code, "failure_day_of_month": dom},
        "plan": plan or {"annual": False, "entry_plan": False}, "dunning": dunning or {}, "customer": customer}}


# Decision 85: example inputs for the Respond tab (inputs, not results; assumptions written for the demo)
PRESETS = [
    _ev("UPI, vague code", "A monthly UPI AutoPay renewal failed today with the generic payment_failed code, near month end.",
        499, "upi_autopay", "payment_failed", 27,
        {"tenure_months": 14, "expected_remaining_periods": 8, "engagement_score": 0.6, "past_email_open_rate": 0.3,
         "prior_failures_90d": 0, "historical_recovery_rate": 0.5, "prior_cancellation_count": 0}),
    _ev("Expired card", "A loyal card customer's renewal failed today because the card has expired.",
        649, "card", "card_expired", 12,
        {"tenure_months": 30, "expected_remaining_periods": 12, "engagement_score": 0.7, "past_email_open_rate": 0.4,
         "prior_failures_90d": 0, "historical_recovery_rate": 0.5, "prior_cancellation_count": 0}),
    _ev("Bank risk check", "An annual card renewal was blocked by the bank's risk checks.",
        1499, "card", "payment_risk_check_failed", 5,
        {"tenure_months": 24, "expected_remaining_periods": 2, "engagement_score": 0.5, "past_email_open_rate": 0.25,
         "prior_failures_90d": 1, "historical_recovery_rate": 0.5, "prior_cancellation_count": 0},
        plan={"annual": True, "entry_plan": False}),
    _ev("Two days left", "Twelve days into dunning: four retries and two emails already, one update prompt sent, access ends in two days.",
        199, "upi_autopay", "insufficient_funds", 3,
        {"tenure_months": 6, "expected_remaining_periods": 4, "engagement_score": 0.3, "past_email_open_rate": 0.15,
         "prior_failures_90d": 2, "historical_recovery_rate": 0.33, "prior_cancellation_count": 1},
        dunning={"days_since_first_failure": 12, "attempts_so_far": 4, "days_since_last_attempt": 2, "emails_sent_7d": 2,
                 "days_to_access_cutoff": 2, "update_prompts_sent": 1}),
    _ev("e-NACH technical error", "A bank mandate debit failed with a gateway technical error mid month.",
        958, "enach", "gateway_technical_error", 15,
        {"tenure_months": 9, "expected_remaining_periods": 6, "engagement_score": 0.55, "past_email_open_rate": 0.28,
         "prior_failures_90d": 0, "historical_recovery_rate": 0.5, "prior_cancellation_count": 0}),
]


def build():
    enter_simulator()
    os.makedirs(asset(""), exist_ok=True)
    for src, dst in COPIES.items():
        shutil.copyfile(src, asset(dst))
    comp_a, gap_a = comparison(SOURCES[0])
    comp_b, gap_b = comparison(os.path.join(GB, "compare_results.npz"))
    stats = _jload(os.path.join(G, "stats_results.json"))
    wb = _jload(os.path.join(GB, "world_b_results.json"))
    curves = _jload(os.path.join(G, "curves_summary.json"))["linucb"]
    l5 = _jload(os.path.join(G, "layer5_results.json"))
    l2 = _jload(os.path.join(GB, "layer2_results.json"))
    l2g = l2["sweep"][str(l2["g"])]
    ope = _jload(os.path.join(G, "ope_results.json"))
    ess = [v["episode_ess"] for v in ope["results"].values()]
    lin = ope["results"]["linucb"]
    results = {
        "comparison": {"A": comp_a, "B": comp_b},
        "gap_closed": {"A": gap_a, "B": gap_b},
        "stats_gap_closed_A": float(stats["S4_gap_closed"]),
        "hypotheses": {"A": hypotheses(os.path.join(G, "stats_results.json"), ["P1", "P2", "P3", "D1", "D2", "D3", "D4"]),
                       "B": hypotheses(os.path.join(GB, "world_b_results.json"), ["W1a", "W1b", "W1c"])},
        "world_b_extra": {k: wb[k] for k in wb if k not in ("hypotheses", "preview_train", "logged_history")},
        "regret": {"mean": curves["mean"], "first": curves["first"], "last_fifth": curves["last_fifth"], "drop": curves["drop"]},
        "layer5": {k: {"pass": bool(v["pass"]), "failures": int(v["failures"]), "scope": int(v["scope"])}
                   for k, v in l5.items() if k.startswith("T")} | {"outputs_sha256": l5["outputs_sha256"]},
        "layer2": {"generic_rate": l2["g"], "accuracy": l2g["accuracy"], "posterior_accuracy": l2g["posterior_accuracy"],
                   "ece": l2g["ece"], "ece_before_scaling": l2g["ece_before_scaling"],
                   "L2_1": l2["L2_1"], "L2_2": l2["L2_2"], "L2_3": l2["L2_3"]},
        "limits": {"L11": {"ess_min": min(ess), "ess_max": max(ess), "episodes": ope["n_episodes"],
                           "linucb_episode_truth": lin["episode_truth"], "linucb_episode_pdis": lin["episode_pdis"]},
                   "L12": l12_from_audit(os.path.join(G, "audit_sample.jsonl"))},
    }
    write_ranges()
    with open(asset("presets.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(PRESETS, f, indent=1)
    with open(asset("results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=1, sort_keys=True)
    files = {os.path.basename(asset(n)): sha(asset(n)) for n in sorted(os.listdir(asset(""))) if n != "manifest.json"}
    manifest = {"sources": {s.replace(os.sep, "/"): sha(s) for s in list(COPIES) + SOURCES}, "assets": files}
    with open(asset("manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return results


def main():
    r = build()
    print("Bundle written to demo/assets")
    for w in ("A", "B"):
        print(f"  World {w}: " + ", ".join(f"{v['label']} {v['reward']:.3f}" for v in r["comparison"][w].values())
              + f"; gap closed {r['gap_closed'][w]:.1%}")
    print(f"  L12 from the audit sample: {r['limits']['L12']}")
    print(f"  L11: episode ESS {r['limits']['L11']['ess_min']:.0f} to {r['limits']['L11']['ess_max']:.0f} of {r['limits']['L11']['episodes']:,}")


if __name__ == "__main__":
    main()
