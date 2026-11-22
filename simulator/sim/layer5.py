"""Phase 5, steps 3 to 6: the Layer 5 writer (decisions 62 to 69).

    python -m sim.layer5        writes a customer message, an agent note or nothing, and a merchant
                                explanation for each of the 2,000 audit records, saves
                                data/generated/layer5_messages.jsonl and prints examples

Layer 5 reads a frozen audit record and writes words. It never changes a decision field, never calls
an external model, and uses only sentences from config/layer5_phrases.yaml filled with facts from
sim/layer5_facts.py.

Which output each action gets (decision 62):
  retry_immediately, no_action        merchant explanation only
  escalate_to_human                    agent handoff note + merchant explanation
  the other five actions               customer email + merchant explanation

Retrieval (decision 66): for each slot of a message, the phrase bank is filtered by action, part, tone
and cause band; the survivors are ranked by BM25 between their keywords and the words of the record
(top feature names, predicted cause, payment method); ties are broken by a SHA-256 hash of the
decision id and slot, so the same record always gets the same sentences.
"""
import hashlib
import json
import math
import os
import re
from collections import Counter
import yaml

from .config import load
from .layer5_facts import facts, load_l5, load_records

PHRASES = os.path.join("config", "layer5_phrases.yaml")
OUT = os.path.join("data", "generated", "layer5_messages.jsonl")
CUSTOMER_ACTIONS = {"retry_on_schedule", "email", "payment_method_update_prompt", "grace_period", "small_discount"}
AGENT_ACTIONS = {"escalate_to_human"}
K1, B = 1.2, 0.75              # standard BM25 constants (Robertson and Zaragoza 2009), assumption
TOP_REASONS = 3
ACTION_PARTS = ("subject", "body")   # parts every customer action must have its own phrase for (T8)


def load_phrases(path=PHRASES):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------ retrieval
class PhraseBank:
    def __init__(self, bank):
        self.bank = bank
        self.entries = bank["customer"] + bank["agent_note"] + bank["merchant"]
        self.ids = {e["id"]: e for e in self.entries}
        if len(self.ids) != len(self.entries):
            raise ValueError("phrase ids must be unique")
        docs = [e["keywords"] for e in self.entries]
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / self.n
        self.df = Counter(w for d in docs for w in set(d))
        self.fallbacks = []          # slots that had to use a generic phrase (check T8)

    def bm25(self, keywords, query):
        tf = Counter(keywords)
        dl = len(keywords) or 1
        s = 0.0
        for w in set(query):
            if w in tf:
                idf = math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * tf[w] * (K1 + 1) / (tf[w] + K1 * (1 - B + B * dl / self.avgdl))
        return s

    def pick(self, group, action, part, tone, cause, query, decision_id):
        cands = [e for e in self.bank[group]
                 if e["part"] == part and e["action"] in (action, "any")
                 and e["tone"] in (tone, "any") and e["cause"] in (cause, "any")]
        if not cands:
            raise LookupError(f"no phrase for {group}/{action}/{part}/{tone}/{cause}")
        specific = [e for e in cands if e["action"] == action]                 # an action's own phrase first
        if not specific:
            if group == "customer" and part in ACTION_PARTS:
                self.fallbacks.append((decision_id, part))
            specific = cands
        toned = [e for e in specific if e["tone"] == tone] or specific
        scored = [(self.bm25(e["keywords"], query), e["id"]) for e in toned]
        best = max(s for s, _ in scored)
        tied = sorted(i for s, i in scored if s == best)
        h = int(hashlib.sha256(f"{decision_id}|{group}|{part}".encode()).hexdigest(), 16)
        return self.ids[tied[h % len(tied)]]


def query_words(rec, f):
    words = []
    for t in rec["top_feature_contributions"]:
        words += t["feature"].split("_")
    words += rec["predicted_cause"].split("_") + f["method"].split("_")
    return words


# ------------------------------------------------------------ what to say
def tone_of(f, l5):
    if int(f["days_left"]) <= l5["wording"]["urgent_cutoff_days"]["value"]:
        return "urgent"
    return "firm" if int(f["emails_7d"]) >= 1 else "gentle"


def cause_band(f, l5):
    """Decision 65: name the cause only if the customer can act on it and the classifier is sure."""
    w = l5["wording"]
    c = f["predicted_cause"]
    if c not in w["nameable_causes"]["value"] or float(f["cause_confidence"]) < w["name_cause_min_probability"]["value"]:
        return "neutral"
    if c == "expired_card" and f["method"] != "card":
        return "neutral"
    return c


def fill(text, values):
    out = text.format_map(values)
    if "{" in out or "}" in out:
        raise ValueError(f"unfilled placeholder in: {out}")
    return out


def derived(f, bank):
    acts, causes = bank["actions"], bank["causes"]
    probs = sorted(((p, c) for c, p in f["cause_probabilities"].items() if float(p) > 0), key=lambda x: (-float(x[0]), x[1]))
    v = dict(f)
    v.update(
        cause_plain=causes[f["predicted_cause"]],
        cause_list="; ".join(f"{causes[c]} {p}" for p, c in probs),
        masked_list="; ".join(f"{acts[m['name']]} ({m['reason']})" for m in f["masked"]) or "none",
        chosen_plain=acts[f["chosen_name"]],
        runner_plain=acts[f["runner_up"]["name"]] if f["runner_up"] else "none",
        score_gap=f["runner_up"]["score_gap"] if f["runner_up"] else "",
    )
    return v


def customer_message(rec, f, v, pb, l5):
    a, did, q = f["chosen_name"], rec["decision_id"], query_words(rec, f)
    tone, cause = tone_of(f, l5), cause_band(f, l5)
    used, parts = [], {}
    for part in ("subject", "opening", "cause", "body", "close", "footer"):
        e = pb.pick("customer", a, part, tone, cause, q, did)
        used.append(e["id"])
        parts[part] = fill(e["text"], v)
    body = "\n\n".join(["Hi,", " ".join([parts["opening"], parts["cause"]]), parts["body"], parts["close"], parts["footer"]])
    return {"channel": "email", "tone": tone, "cause_band": cause, "template_ids": used,
            "subject": parts["subject"], "body": body}


def agent_note(rec, f, v, pb):
    e = pb.pick("agent_note", f["chosen_name"], "note", "any", "any", query_words(rec, f), rec["decision_id"])
    return {"template_ids": [e["id"]], "text": fill(e["text"], v)}


def merchant_explanation(rec, f, v, pb, l5):
    did, q, gl = rec["decision_id"], query_words(rec, f), pb.bank["glossary"]

    def line(part):
        e = pb.pick("merchant", "any", part, "any", "any", q, did)
        used.append(e["id"])
        return fill(e["text"], v)

    used, lines = [], []
    low = float(f["predicted_reward"]) < l5["wording"]["low_reward_bills"]["value"] and f["runner_up"] is not None
    summary = "summary_low" if low else "summary" if f["runner_up"] else None
    favour = [d for d in f["runner_up"]["features"] if not d["favours_chosen_by"].startswith("-")] if f["runner_up"] else []
    v = dict(v, top_difference=gl[favour[0]["feature"]] if favour else "")   # strongest reason FOR the choice

    def reasons():
        lines.append(line("reasons"))
        for t in f["top_features"][:TOP_REASONS]:
            size = t["contribution"].lstrip("-")
            verb = "lowers" if t["contribution"].startswith("-") else "raises"
            shown = f" ({t['value']})" if t["value"] else ""
            lines.append(f"- {gl[t['feature']]}{shown}: {verb} it by {size}")

    def difference():
        if not f["runner_up"]:
            return
        lines.append(line("difference"))
        for d in f["runner_up"]["features"][:TOP_REASONS]:
            size = d["favours_chosen_by"].lstrip("-")
            side = v["runner_plain"] if d["favours_chosen_by"].startswith("-") else "the chosen action"
            lines.append(f"- {gl[d['feature']]}: favours {side} by {size}")

    if summary:
        lines.append(line(summary))                              # decision 70: one plain sentence first
    lines.append(line("head"))
    if f["runner_up"]:
        lines.append(line("runner"))
    if low:                                                      # tiny effects: lead with the real difference
        difference()
        reasons()
    else:
        reasons()
        difference()
    lines.append(line("masked" if f["masked"] else "masked_none"))
    lines.append(line("cause"))
    lines.append(line("scale_note"))
    return {"template_ids": used, "text": "\n".join(lines)}


def render(rec, cfg, l5, pb):
    """All Layer 5 output for one record. Reads the record; never writes to it."""
    f = facts(rec, cfg, l5)
    v = derived(f, pb.bank)
    a = f["chosen_name"]
    return {
        "decision_id": rec["decision_id"],
        "chosen_arm": rec["chosen_arm"],
        "chosen_arm_name": a,
        "customer": customer_message(rec, f, v, pb, l5) if a in CUSTOMER_ACTIONS else None,
        "agent_note": agent_note(rec, f, v, pb) if a in AGENT_ACTIONS else None,
        "merchant": merchant_explanation(rec, f, v, pb, l5),
    }


def render_all(records, out_path=OUT):
    cfg, l5, pb = load("config/simulator.yaml"), load_l5(), PhraseBank(load_phrases())
    outs = [render(r, cfg, l5, pb) for r in records]
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for o in outs:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    return outs


def file_sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def main():
    recs = load_records()
    outs = render_all(recs)
    print(f"Layer 5 rendered {len(outs):,} records -> {OUT} (sha256 {file_sha(OUT)})")
    by = Counter(o["chosen_arm_name"] for o in outs)
    print("  outputs per action: " + ", ".join(
        f"{a} {n} ({'email' if a in CUSTOMER_ACTIONS else 'agent note' if a in AGENT_ACTIONS else 'no customer text'})"
        for a, n in sorted(by.items(), key=lambda x: -x[1])))
    em = [o for o in outs if o["customer"]]
    print(f"  customer emails {len(em)}; tones " + ", ".join(f"{k} {n}" for k, n in sorted(Counter(o['customer']['tone'] for o in em).items()))
          + "; cause named in " + str(sum(o["customer"]["cause_band"] != "neutral" for o in em)))
    used = Counter(i for o in outs for part in ("customer", "agent_note", "merchant") if o[part] for i in o[part]["template_ids"])
    print(f"  distinct phrases used {len(used)}")
    for name, pick in (("customer email", next(o for o in outs if o["customer"] and o["chosen_arm_name"] == "email")),
                       ("agent note", next(o for o in outs if o["agent_note"]))):
        print(f"\n--- example {name} (decision {pick['decision_id']}, action {pick['chosen_arm_name']})")
        if pick["customer"]:
            print("Subject: " + pick["customer"]["subject"] + "\n\n" + pick["customer"]["body"])
        else:
            print(pick["agent_note"]["text"])
        print("\n--- its merchant explanation\n" + pick["merchant"]["text"])


if __name__ == "__main__":
    main()
