"""Phase 5, step 7: the pre-registered checks T1 to T8 on all 2,000 records, plus report only numbers.

    python -m sim.layer5_checks     renders every record from a read only view, runs T1 to T8, writes
                                    data/generated/layer5_results.json and the 50 record review sheet
                                    data/generated/layer5_review_sample.md

Every check is deterministic, so the noise allowance is zero: one failing record fails the check, and
the first failures are printed with their cause.
"""
import hashlib
import json
import os
import re
import tempfile
from collections import Counter

from .audit import AuditRecord, DECISION_FIELDS, frozen, frozen_fields_refuse
from .config import load
from .layer5 import (AGENT_ACTIONS, CUSTOMER_ACTIONS, OUT, PhraseBank, load_phrases, render, render_all, file_sha)
from .layer5_facts import facts, load_l5, load_records, untraced

RESULTS = os.path.join("data", "generated", "layer5_results.json")
REVIEW = os.path.join("data", "generated", "layer5_review_sample.md")
SUBJECT_MAX = 60
REVIEW_N = 50


def texts(o, which=("customer", "agent_note", "merchant")):
    out = []
    for part in which:
        x = o[part]
        if x:
            out.append(x.get("subject", "") + "\n" + x.get("body", x.get("text", "")))
    return "\n".join(out)


def decision_hash(rec):
    d = {k: rec[k] for k in DECISION_FIELDS}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------ the eight checks, one record at a time
def t1(o, pb):
    a = o["chosen_arm_name"]
    if (o["customer"] is not None) != (a in CUSTOMER_ACTIONS):
        return "customer text present/absent wrongly"
    if (o["agent_note"] is not None) != (a in AGENT_ACTIONS):
        return "agent note present/absent wrongly"
    for part in ("customer", "agent_note"):
        if o[part]:
            bad = [i for i in o[part]["template_ids"] if pb.ids[i]["action"] not in (a, "any")]
            if bad:
                return f"phrases from another action: {bad}"
    return None


def t2(o, f):
    u = untraced(texts(o), f)
    return f"untraced numbers {u}" if u else None


def t3(o, f, l5):
    b = l5["banned"]
    every = [re.compile(p, re.I) for p in b["everywhere"]["value"]]
    cust = [re.compile(p, re.I) for p in b["customer_only"]["value"]]
    allt, ct = texts(o), texts(o, ("customer",))
    hits = [p.pattern for p in every if p.search(allt)] + [p.pattern for p in cust if p.search(ct)]
    if re.search(b["last_chance"]["value"], allt, re.I) and f["days_left"] != "1":
        hits.append("last chance")
    return f"banned wording {hits}" if hits else None


def t6(o, f):
    c = o["customer"]
    if not c:
        return None
    s, body = c["subject"], c["body"]
    whole = s + "\n" + body
    need = [f["merchant"], f["amount"], f["support_email"], f["grievance"]]
    a = o["chosen_arm_name"]
    if a == "retry_on_schedule":
        need += ["tomorrow", "Your bank will also send you its own notice", "not that notice", "change your payment method"]
        if re.search(r"this (email|message) is (your|the) (bank's )?(pre-debit )?notice", whole, re.I):
            return "retry email claims to be the bank notice"
    elif a == "email":
        need += ["account"] + ([f"{f['days_left']} days"] if c["tone"] == "urgent" else [])
    elif a == "payment_method_update_prompt":
        need += [f["update_link"]]
    elif a == "grace_period":
        need += [f"{f['grace_days']} days"]
    elif a == "small_discount":
        need += [f["discounted_amount"], f"{f['discount_pct']}%", f["saving"]]
    missing = [n for n in need if n not in whole]
    return f"missing {missing}" if missing else None


def t7(o, rec, f, pb):
    acts, gl = pb.bank["actions"], pb.bank["glossary"]
    t = o["merchant"]["text"]
    lines = t.split("\n")
    head = next((ln for ln in lines if ln.startswith("Chosen action:")), "")
    if acts[f["chosen_name"]] not in head or acts[f["chosen_name"]] not in lines[0]:
        return "chosen action not named in the summary and the head line"
    if f["runner_up"]:
        runner = next((ln for ln in lines if ln.startswith("It beat")), "")
        if acts[f["runner_up"]["name"]] not in runner or f["runner_up"]["score_gap"] not in runner:
            return "runner up or score gap missing"
    start = next((i for i, ln in enumerate(lines) if ln.startswith("Main reasons")), None)
    if start is None:
        return "main reasons missing"
    reasons = lines[start + 1:start + 1 + 3]
    for i, tf in enumerate(f["top_features"][:3]):
        ln = reasons[i] if i < len(reasons) else ""
        verb = "lowers" if tf["contribution"].startswith("-") else "raises"
        if not ln.startswith(f"- {gl[tf['feature']]}") or f"{verb} it by {tf['contribution'].lstrip('-')}" not in ln:
            return f"reason {i + 1} out of order or wrong sign"
    for m in f["masked"]:
        if f"{acts[m['name']]} ({m['reason']})" not in t:
            return f"masked action {m['name']} not listed with its reason"
    if not f["masked"] and "No action was blocked" not in t:
        return "missing the no blocked actions line"
    return None


# ------------------------------------------------------------ report only
def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def flesch(text):
    """Flesch reading ease (Flesch 1948): 206.835 - 1.015 x words per sentence - 84.6 x syllables per word."""
    sents = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", text)
    if not words:
        return float("nan")
    return 206.835 - 1.015 * len(words) / max(len(sents), 1) - 84.6 * sum(syllables(w) for w in words) / len(words)


def review_sheet(records, outs, path=REVIEW):
    """50 records for the team's 1 to 5 review: spread over actions in proportion, the first by record order."""
    by = {}
    for r, o in zip(records, outs):
        by.setdefault(o["chosen_arm_name"], []).append((r, o))
    quota = {a: max(1, round(REVIEW_N * len(v) / len(outs))) for a, v in by.items()}
    while sum(quota.values()) > REVIEW_N:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < REVIEW_N:
        quota[max(quota, key=lambda a: len(by[a]) - quota[a])] += 1
    lines = ["# Layer 5 review sheet (50 records)", "",
             "Rate each record 1 (poor) to 5 (excellent) on: clear, polite, correct, actionable. "
             "Add a note for anything you would change.", ""]
    k = 0
    for a in sorted(by):
        for r, o in by[a][:quota[a]]:
            k += 1
            lines += [f"## {k}. {a} (decision {o['decision_id']})", ""]
            if o["customer"]:
                lines += ["**Customer email**", "", "Subject: " + o["customer"]["subject"], "", o["customer"]["body"], ""]
            if o["agent_note"]:
                lines += ["**Agent note**", "", o["agent_note"]["text"], ""]
            lines += ["**Merchant explanation**", "", o["merchant"]["text"].replace("\n", "  \n"), "",
                      "| clear | polite | correct | actionable | note |", "| --- | --- | --- | --- | --- |", "| | | | | |", ""]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    return k


# ------------------------------------------------------------ run
def main():
    cfg, l5 = load("config/simulator.yaml"), load_l5()
    pb = PhraseBank(load_phrases())
    raw = load_records()
    before = [decision_hash(r) for r in raw]
    views = [frozen(r) for r in raw]                       # read only: any write raises
    outs = [render(v, cfg, l5, pb) for v in views]
    after = [decision_hash(r) for r in raw]
    fails = {k: [] for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8")}

    for r, o in zip(raw, outs):
        f = facts(r, cfg, l5)
        for k, res in (("T1", t1(o, pb)), ("T2", t2(o, f)), ("T3", t3(o, f, l5)),
                       ("T6", t6(o, f)), ("T7", t7(o, r, f, pb))):
            if res:
                fails[k].append((r["decision_id"], res))
    for r, b, a in zip(raw, before, after):
        if b != a:
            fails["T4"].append((r["decision_id"], "decision fields changed"))
    refuse = all(frozen_fields_refuse(AuditRecord({k: r[k] for k in DECISION_FIELDS})) for r in raw)
    if not refuse:
        fails["T4"].append(("any", "a decision field accepted a write"))
    fails["T8"] = [(d, f"generic phrase used for {p}") for d, p in pb.fallbacks]

    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = os.path.join(tmp, "a.jsonl"), os.path.join(tmp, "b.jsonl")
        render_all(raw, p1)
        render_all(raw, p2)
        same = open(p1, "rb").read() == open(p2, "rb").read()
        sha = file_sha(p1)
    render_all(raw, OUT)
    if not same:
        fails["T5"].append(("all", "two renders differ"))

    n_cust = sum(o["customer"] is not None for o in outs)
    scope = {"T1": len(outs), "T2": len(outs), "T3": len(outs), "T4": len(outs), "T5": 1,
             "T6": n_cust, "T7": len(outs), "T8": len(outs)}
    names = {"T1": "action match", "T2": "no invented facts", "T3": "forbidden wording", "T4": "decision unchanged",
             "T5": "reproducible", "T6": "required content", "T7": "faithful explanation", "T8": "coverage, no fallback"}
    print(f"Phase 5 checks on {len(outs):,} audit records ({n_cust:,} customer emails); outputs sha256 {sha}")
    for k in names:
        n_bad = len({d for d, _ in fails[k]})
        if k == "T5":
            line = "two full renders byte identical" if same else "two renders DIFFER"
        elif k == "T4":
            line = f"{scope[k] - n_bad:,} of {scope[k]:,} unchanged; writes refused: {'yes' if refuse else 'NO'}"
        else:
            line = f"{scope[k] - n_bad:,} of {scope[k]:,} pass"
        print(f"  {k} {names[k]:22s} {line}  ->  {'PASS' if not fails[k] else 'FAIL'}")
        for d, why in fails[k][:3]:
            print(f"      e.g. {d}: {why}")

    # report only
    em = [o["customer"] for o in outs if o["customer"]]
    cfg_merchant = l5["merchant"]["name"]["value"]
    long_subj = sum(len(c["subject"]) > SUBJECT_MAX for c in em)
    words = [len(c["body"].split()) for c in em]
    by_tpl = {}
    for c in em:
        by_tpl.setdefault(c["template_ids"][3], []).append(flesch(c["body"]))
    mentions = [(c["subject"] + "\n" + c["body"]).count(cfg_merchant) for c in em]
    low = sum(o["merchant"]["template_ids"][0] == "merch_summary_low_1" for o in outs)
    print("\nReport only")
    print(f"  merchant name mentions per email: max {max(mentions)}, mean {sum(mentions) / len(mentions):.2f}; "
          f"merchant explanations that lead with the runner up difference (predicted reward under "
          f"{l5['wording']['low_reward_bills']['value']} bills): {low}")
    print(f"  subjects over {SUBJECT_MAX} characters: {long_subj} of {len(em)}; "
          f"email body words: median {sorted(words)[len(words) // 2]}, range {min(words)} to {max(words)}")
    print("  Flesch reading ease by body phrase (mean over its emails): " + ", ".join(
        f"{t} {sum(v) / len(v):.0f}" for t, v in sorted(by_tpl.items())))
    n = review_sheet(raw, outs)
    print(f"  review sheet for the team: {REVIEW} ({n} records, spread over actions in proportion)")

    res = {k: {"pass": not fails[k], "failures": len({d for d, _ in fails[k]}), "scope": scope[k],
               "examples": fails[k][:5]} for k in names}
    res["outputs_sha256"] = sha
    with open(RESULTS, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"Saved {RESULTS}")


if __name__ == "__main__":
    main()
