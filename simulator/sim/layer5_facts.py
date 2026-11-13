"""Phase 5, step 2: the fact table (decision 64).

Layer 5 may only state facts that come from the audit record or from a named setting. This module
builds, for one record, every fact a message or explanation is allowed to use, already rounded the
way text will show it. Check T2 then compares every number found in the text with this table.

    python -m sim.layer5_facts      builds the fact table for all 2,000 records and prints a summary

Sources of facts, nothing else:
  record   amount (1 / one_over_bill), days left (days_to_access_cutoff), payment method
           (pm_upi_autopay, pm_enach), attempts so far, emails in the last 7 days, cause
           probabilities, chosen action, runner up, score gap, feature contributions, masked actions
  settings grace length and discount share (config/simulator.yaml), merchant name, support contact
           and wording thresholds (config/layer5.yaml), and the RBI 24 hour pre-debit notice rule
"""
import json
import math
import os
import re
from decimal import Decimal, ROUND_HALF_UP
import yaml

from .config import load
from .features import CAUSES

L5_CFG = os.path.join("config", "layer5.yaml")
RECORDS = os.path.join("data", "generated", "audit_sample.jsonl")
PRE_DEBIT_NOTICE_HOURS = 24          # RBI e-mandate framework: issuer notice at least 24 hours before a debit (sourced)
EMAIL_WINDOW_DAYS = 7               # the window of the emails_sent_7d feature (Phase 1 feature list)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def load_l5(path=L5_CFG):
    with open(path) as f:
        return yaml.safe_load(f)


def load_records(path=RECORDS):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def round_half_up(x, places=0):
    q = Decimal(1).scaleb(-places)
    return Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)


def rupees(x):
    """Whole rupees, halves up, with thousands separators: 1499 -> '₹1,499'."""
    return f"₹{int(round_half_up(x)):,}"


def fixed(x, places):
    """A number shown with a fixed count of decimals (halves up), minus sign kept: '-0.123'."""
    return str(round_half_up(x, places))


BINARY = {"pm_upi_autopay", "pm_enach", "billing_annual", "is_entry_plan"}
NO_VALUE = {"amount_log", "one_over_bill"}       # transforms of the bill; the bill itself is stated instead


def value_text(feature, x, places):
    """How a feature value is shown to a merchant: yes or no for flags, whole numbers as integers,
    nothing for transforms of the bill, otherwise a fixed number of decimals."""
    if feature in NO_VALUE:
        return ""
    if feature in BINARY:
        return "yes" if x > 0.5 else "no"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return fixed(x, places)


def method_of(cv):
    if cv["pm_upi_autopay"] > 0.5:
        return "upi_autopay"
    if cv["pm_enach"] > 0.5:
        return "enach"
    return "card"


def facts(rec, cfg, l5):
    """Every fact Layer 5 may state for one record. Values are display strings, already rounded."""
    cv = rec["context_vector"]
    rd = l5["rounding"]
    pp, cp = rd["probability"]["value"], rd["contribution"]["value"]
    bill = 1.0 / cv["one_over_bill"]
    share = cfg["cost"]["small_discount"]["value"]
    discounted = int(round_half_up(bill * (1 - share)))
    m = method_of(cv)
    f = {
        # from the record
        "amount": rupees(bill),
        "amount_value": int(round_half_up(bill)),
        "days_left": str(int(cv["days_to_access_cutoff"])),
        "method": m,
        "method_name": l5["methods"]["value"][m],
        "attempts": str(int(cv["attempt_number"])),
        "emails_7d": str(int(cv["emails_sent_7d"])),
        "day": str(int(rec["simulated_day"])),
        "chosen_arm": rec["chosen_arm"],
        "chosen_name": rec["chosen_arm_name"],
        "predicted_cause": rec["predicted_cause"],
        "cause_confidence": fixed(rec["cause_confidence"], pp),
        "cause_probabilities": {c: fixed(rec["cause_probabilities"][c], pp) for c in CAUSES},
        "predicted_reward": fixed(rec["predicted_reward"], cp),
        "top_features": [{"feature": t["feature"], "value": value_text(t["feature"], t["value"], pp),
                          "contribution": fixed(t["contribution"], cp)} for t in rec["top_feature_contributions"]],
        "masked": [{"name": m_["name"], "reason": m_["reason"]} for m_ in rec["masked_arms"]],
        "runner_up": None,
        # from named settings
        "merchant": l5["merchant"]["name"]["value"],
        "support_email": l5["merchant"]["support_email"]["value"],
        "grievance": l5["merchant"]["grievance_officer"]["value"],
        "grace_days": str(int(cfg["episode"]["grace_extension_days"]["value"])),
        "discount_pct": str(int(round_half_up(share * 100))),
        "discounted_amount": rupees(discounted),
        "saving": rupees(int(round_half_up(bill)) - discounted),
        "notice_hours": str(PRE_DEBIT_NOTICE_HOURS),
        "window_days": str(EMAIL_WINDOW_DAYS),
        "update_link": l5["merchant"]["update_link"]["value"],
    }
    w = rec["why_not_runner_up"]
    if w is not None:
        f["runner_up"] = {"name": w["name"], "score_gap": fixed(w["score_gap"], cp),
                          "features": [{"feature": x["feature"], "favours_chosen_by": fixed(x["favours_chosen_by"], cp)}
                                       for x in w["features"]]}
    return f


def allowed_numbers(f):
    """Every number string the text may contain for this record (commas removed, minus signs dropped:
    text states the direction in words)."""
    out = set()

    def add(s):
        for n in NUMBER.findall(str(s)):
            out.add(n.replace(",", ""))

    for k, v in f.items():
        if k in ("top_features", "masked"):
            for d in v:
                for x in d.values():
                    add(x)
        elif k == "runner_up" and v:
            add(v["score_gap"])
            for d in v["features"]:
                add(d["favours_chosen_by"])
        elif k == "cause_probabilities":
            for x in v.values():
                add(x)
        elif isinstance(v, (str, int, float)):
            add(v)
    return out


def numbers_in(text):
    return [n.replace(",", "") for n in NUMBER.findall(text)]


def untraced(text, f):
    """Numbers in text that are not in the fact table (T2 fails on any)."""
    ok = allowed_numbers(f)
    return [n for n in numbers_in(text) if n not in ok]


def main():
    cfg, l5 = load("config/simulator.yaml"), load_l5()
    recs = load_records()
    tables = [facts(r, cfg, l5) for r in recs]
    amounts = sorted({t["amount_value"] for t in tables})
    print(f"Fact tables built for {len(recs):,} records")
    print(f"  distinct bill amounts {len(amounts)}: {', '.join(rupees(a) for a in amounts)}")
    by = {}
    for t in tables:
        by[t["method_name"]] = by.get(t["method_name"], 0) + 1
    print("  payment methods: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    print(f"  records with a runner up {sum(t['runner_up'] is not None for t in tables)}, "
          f"with masked actions {sum(bool(t['masked']) for t in tables)}")
    ex = tables[0]
    print(f"  example (record 1): amount {ex['amount']}, days left {ex['days_left']}, method {ex['method_name']}, "
          f"cause {ex['predicted_cause']} {ex['cause_confidence']}, discounted {ex['discounted_amount']} "
          f"(saving {ex['saving']}), allowed numbers {len(allowed_numbers(ex))}")


if __name__ == "__main__":
    main()
