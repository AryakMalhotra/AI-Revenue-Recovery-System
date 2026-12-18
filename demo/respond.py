"""Respond mode (decisions 81 to 85): one failed payment in, the trained system's response out.

    r = Responder()                      # World B: classifier on reason codes, frozen World B LinUCB
    out = r.respond(request_dict)        # decision, reasons, blocked actions, Layer 5 words

No simulated days and no outcome: only layers 1, 2, 4 and 5, built from the simulator's own functions.
The classifier and LinUCB were trained and validated on simulated data; this mode shows how the
trained system answers a given input. It is not new evidence that the answers are good.
"""
import hashlib
import json
import math
import os
import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

from .paths import DATA, asset, enter_simulator
from .pipeline import Layer5
from .store import DECISION_FIELDS, decision_hash, dumps
from .world import load_world

CODES = ("insufficient_funds", "card_expired", "gateway_technical_error", "payment_risk_check_failed",
         "hard_decline", "do_not_honor", "payment_failed")          # sim.layer2.CODES (decision 60)
NOTE = ("Decided by the Layer 2 classifier and LinUCB trained and validated on simulated data "
        "(Phases 3 to 5). This shows how the trained system answers this input; it is not evidence from real payments.")


# ---------------------------------------------------------------- request schema (decision 81)
class Payment(BaseModel):
    amount_inr: float = Field(gt=0, description="Renewal amount in rupees")
    method: Literal["upi_autopay", "card", "enach"]
    error_reason: Literal[CODES] = Field(description="Razorpay style reason code from the gateway")
    failure_day_of_month: int = Field(ge=1, le=30, description="Day of the month the renewal first failed (30 day calendar)")


class Plan(BaseModel):
    annual: bool = False
    entry_plan: bool = False


class Dunning(BaseModel):
    days_since_first_failure: int = Field(0, ge=0)
    attempts_so_far: int = Field(0, ge=0, description="Retries already made (the original failure is not counted)")
    days_since_last_attempt: int = Field(0, ge=0)
    emails_sent_7d: int = Field(0, ge=0)
    days_to_access_cutoff: int = Field(14, ge=1)
    grace_used: int = Field(0, ge=0)
    update_prompts_sent: int = Field(0, ge=0)
    escalations: int = Field(0, ge=0)
    discount_used_12m: int = Field(0, ge=0)
    debit_pending: bool = False
    upi_retries_today: int = Field(0, ge=0)


class Customer(BaseModel):
    tenure_months: float = Field(ge=1)
    expected_remaining_periods: float = Field(gt=0, description="Months still expected (years if annual)")
    engagement_score: float = Field(ge=0, le=1)
    past_email_open_rate: float = Field(ge=0, le=1)
    prior_failures_90d: int = Field(ge=0)
    historical_recovery_rate: float = Field(ge=0, le=1)
    prior_cancellation_count: int = Field(ge=0)


class FailureEvent(BaseModel):
    payment: Payment
    plan: Plan = Plan()
    dunning: Dunning = Dunning()
    customer: Customer


def practice_notes(rec, ev):
    """Limitation L12 shown where it applies: retry rules looser than NPCI and e-NACH practice."""
    out = []
    if rec["chosen_arm"] == 1 and ev.payment.method == "enach":
        out.append("L12: e-NACH guidance is to wait at least 2 days before retrying a failed debit; the simulator allows a same day retry.")
    if rec["chosen_arm"] in (1, 2) and ev.payment.method == "upi_autopay" and ev.dunning.attempts_so_far >= 3:
        out.append("L12: NPCI allows one UPI AutoPay attempt plus 3 retries per pre-debit notification; a further retry needs a new notification.")
    return out


# ---------------------------------------------------------------- the responder
class Responder:
    def __init__(self, db_path=None):
        enter_simulator()
        from sim.layer2 import CODES as SIM_CODES, load_l2
        assert tuple(SIM_CODES) == CODES
        self.world = load_world("B")
        self.l5 = Layer5()
        self.l2 = load_l2()
        self.dist = self.l2["classifier"]["distractors"]["value"]
        with open(asset("feature_ranges.json")) as f:
            self.ranges = json.load(f)["features"]
        self.db_path = db_path or os.path.join(DATA, "respond.sqlite")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.executescript("""
CREATE TABLE IF NOT EXISTS responses (decision_id TEXT PRIMARY KEY, request TEXT NOT NULL, record TEXT NOT NULL,
  layer5 TEXT NOT NULL, decision_hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS responses_no_update BEFORE UPDATE ON responses BEGIN SELECT RAISE(ABORT, 'responses is read only'); END;
CREATE TRIGGER IF NOT EXISTS responses_no_delete BEFORE DELETE ON responses BEGIN SELECT RAISE(ABORT, 'responses is read only'); END;
""")

    def close(self):
        self.db.close()

    # ------------------------------------------------------------ layers 1 and 2
    def features(self, ev):
        """The 29 features from a request, by the simulator's own rules (decision 82)."""
        from sim.features import CAUSES, METHODS, add_helpers
        from sim.generator import MONTH_DAYS
        p, pl, d, c = ev.payment, ev.plan, ev.dunning, ev.customer
        bill = float(p.amount_inr)
        t = d.days_since_first_failure
        day = (p.failure_day_of_month + t - 1) % MONTH_DAYS + 1                   # sim.engine.day_features
        f = {"attempt_number": d.attempts_so_far, "emails_sent_7d": d.emails_sent_7d,
             "days_since_last_attempt": d.days_since_last_attempt, "days_since_first_failure": t,
             "days_to_next_payday": 0 if (day == MONTH_DAYS or day <= 7) else MONTH_DAYS - day,
             "days_to_access_cutoff": d.days_to_access_cutoff, "amount_log": math.log(bill),
             "pm_upi_autopay": float(p.method == "upi_autopay"), "pm_enach": float(p.method == "enach"),
             "tenure_log": math.log(c.tenure_months), "expected_remaining_months": float(c.expected_remaining_periods),
             "billing_annual": float(pl.annual), "is_entry_plan": float(pl.entry_plan),
             "engagement_score": float(c.engagement_score), "past_email_open_rate": float(c.past_email_open_rate),
             "prior_failures_90d": c.prior_failures_90d, "historical_recovery_rate": float(c.historical_recovery_rate),
             "prior_cancellation_count": c.prior_cancellation_count}
        probs = self.world.gen.clf.predict_one(CODES.index(p.error_reason), METHODS.index(p.method),
                                               p.failure_day_of_month, [f[k] for k in self.dist], self.l2)
        for cause, v in zip(CAUSES, probs):
            f[f"p_{cause}"] = float(v)
        add_helpers(f, bill)
        state = {"t": t, "grace_used": d.grace_used, "discount_used_12m": d.discount_used_12m,
                 "prompts_sent": d.update_prompts_sent, "escalations": d.escalations,
                 "debit_pending": d.debit_pending, "method": p.method, "retries_today": d.upi_retries_today}
        return f, state

    # ------------------------------------------------------------ layers 4 and 5 (also used by check R1b)
    def decide(self, f, state, key):
        from sim.audit import build_record
        from sim.features import vector
        from sim.masks import allowed_arms
        allowed, blocked = allowed_arms(f, state, self.world.cfg)
        obs = {"day": state["t"], "features": f, "x": vector(f), "allowed": allowed, "blocked": blocked}
        _, _, rec = build_record(self.world.learner, obs, key, self.world.policy_version, bonus_applied=0.0)
        rj = rec.to_json()
        words = self.l5.render(rj)
        return {k: rj[k] for k in DECISION_FIELDS}, words

    def flags(self, f):
        return [{"feature": k, "value": f[k], "min": r["min"], "max": r["max"]}
                for k, r in self.ranges.items() if not (r["min"] - 1e-12 <= f[k] <= r["max"] + 1e-12)]

    def prepare_decision(self, ev):
        """Fast local step (Layers 1, 2, 4). Safe to run inside a short lock."""
        if isinstance(ev, dict):
            ev = FailureEvent.model_validate(ev)
        canon = json.dumps(ev.model_dump(), sort_keys=True)
        key = int(hashlib.sha256(canon.encode()).hexdigest()[:15], 16)
        f, state = self.features(ev)
        from sim.audit import build_record
        from sim.features import vector
        from sim.masks import allowed_arms
        allowed, blocked = allowed_arms(f, state, self.world.cfg)
        obs = {"day": state["t"], "features": f, "x": vector(f), "allowed": allowed, "blocked": blocked}
        _, _, rec = build_record(self.world.learner, obs, key, self.world.policy_version, bonus_applied=0.0)
        rj = rec.to_json()
        return ev, canon, f, {k: rj[k] for k in DECISION_FIELDS}, rj

    def persist_response(self, ev, canon, f, rec, words, gen_meta):
        """Fast SQLite write + hash verification. Caller holds the lock if shared."""
        h = decision_hash(rec)
        self.db.execute("INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?, ?)",
                        (rec["decision_id"], canon, dumps(rec), dumps(words), h))
        self.db.commit()
        stored = self.db.execute("SELECT record, decision_hash FROM responses WHERE decision_id = ?",
                                 (rec["decision_id"],)).fetchone()
        return {
            "decision_id": rec["decision_id"],
            "record": rec,
            "layer5": words,
            "decision_hash": h,
            "hash_verified": decision_hash(json.loads(stored[0])) == stored[1] == h,
            "range_flags": self.flags(f),
            "practice_notes": practice_notes(rec, ev),
            "request": json.loads(canon),
            "note": NOTE,
            "layer5_generation": gen_meta,
        }

    def respond(self, ev):
        ev, canon, f, rec, rj = self.prepare_decision(ev)
        words, gen_meta = self.l5.render_with_meta(rj)
        return self.persist_response(ev, canon, f, rec, words, gen_meta)

    def history(self, limit=20):
        rows = self.db.execute("SELECT decision_id, record FROM responses ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        return [{"decision_id": d, "action": json.loads(r)["chosen_arm_name"]} for d, r in rows]
