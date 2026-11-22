"""SQLite store for the demo (decision 74). Audit records, Layer 5 outputs, outcomes and gateway
events are append only: triggers in the database refuse every UPDATE and DELETE on them, and an
outcome can be written once per decision (primary key). Only the payments table (open, recovered,
lost) and the daily summary change, because they are operational state, not the audit trail.

A Reset never edits rows: it starts a new database file.
"""
import hashlib
import json
import os
import sqlite3

DECISION_FIELDS = ("decision_id", "simulated_day", "scenario_seed", "policy_version", "context_vector",
                   "predicted_cause", "cause_confidence", "cause_probabilities", "masked_arms",
                   "arm_scores", "chosen_arm", "chosen_arm_name", "predicted_reward",
                   "top_feature_contributions", "intercept", "why_not_runner_up")   # sim.audit.DECISION_FIELDS
FROZEN_TABLES = ("audit_records", "outcomes", "messages", "gateway_events")

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE payments (
  payment_id TEXT PRIMARY KEY, seed INTEGER NOT NULL UNIQUE, arrival_day INTEGER NOT NULL,
  method TEXT NOT NULL, bill REAL NOT NULL, plan TEXT NOT NULL, reason_code TEXT,
  status TEXT NOT NULL CHECK (status IN ('open', 'recovered', 'lost')), closed_day INTEGER,
  total_reward REAL NOT NULL DEFAULT 0);
CREATE TABLE audit_records (
  decision_id TEXT PRIMARY KEY, payment_id TEXT NOT NULL REFERENCES payments(payment_id),
  calendar_day INTEGER NOT NULL, chosen_arm INTEGER NOT NULL, record TEXT NOT NULL, decision_hash TEXT NOT NULL);
CREATE TABLE messages (
  decision_id TEXT PRIMARY KEY REFERENCES audit_records(decision_id), output TEXT NOT NULL);
CREATE TABLE outcomes (
  decision_id TEXT PRIMARY KEY REFERENCES audit_records(decision_id),
  reward REAL NOT NULL, recovered INTEGER NOT NULL, resolved_day INTEGER NOT NULL);
CREATE TABLE gateway_events (
  event_id INTEGER PRIMARY KEY, calendar_day INTEGER NOT NULL, payment_id TEXT NOT NULL,
  kind TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE daily (
  day INTEGER PRIMARY KEY, arrivals INTEGER, decisions INTEGER, open INTEGER, recovered INTEGER, lost INTEGER,
  at_risk_rupees REAL, recovered_rupees REAL, lost_rupees REAL, reward_bills REAL, actions TEXT);
CREATE INDEX audit_by_day ON audit_records(calendar_day);
CREATE INDEX audit_by_payment ON audit_records(payment_id);
CREATE INDEX events_by_payment ON gateway_events(payment_id);
"""
TRIGGERS = "".join(f"""
CREATE TRIGGER {t}_no_update BEFORE UPDATE ON {t} BEGIN SELECT RAISE(ABORT, '{t} is read only'); END;
CREATE TRIGGER {t}_no_delete BEFORE DELETE ON {t} BEGIN SELECT RAISE(ABORT, '{t} is read only'); END;
""" for t in FROZEN_TABLES)


def decision_hash(rec):
    """SHA-256 of the 16 decision fields, the same rule as sim.layer5_checks.decision_hash (T4)."""
    d = {k: rec[k] for k in DECISION_FIELDS}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def dumps(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


class Store:
    def __init__(self, path):
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(path), exist_ok=True)
            for p in (path, path + "-journal", path + "-wal"):
                if os.path.exists(p):
                    os.remove(p)                       # Reset = a new file, never edited rows
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA + TRIGGERS)

    # ---------------------------------------------------------------- writes (runner only)
    def put_meta(self, **kv):
        self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, dumps(v)) for k, v in kv.items()])

    def add_payment(self, pid, seed, day, method, bill, plan, code):
        self.db.execute("INSERT INTO payments (payment_id, seed, arrival_day, method, bill, plan, reason_code, status) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, 'open')", (pid, seed, day, method, bill, plan, code))

    def add_decision(self, pid, day, rec_json, words):
        h = decision_hash(rec_json)
        decision = {k: rec_json[k] for k in DECISION_FIELDS}
        self.db.execute("INSERT INTO audit_records VALUES (?, ?, ?, ?, ?, ?)",
                        (rec_json["decision_id"], pid, day, rec_json["chosen_arm"], dumps(decision), h))
        self.db.execute("INSERT INTO messages VALUES (?, ?)", (rec_json["decision_id"], dumps(words)))
        return h

    def add_outcome(self, decision_id, reward, recovered, day):
        self.db.execute("INSERT INTO outcomes VALUES (?, ?, ?, ?)", (decision_id, float(reward), int(recovered), day))

    def add_event(self, day, pid, kind, body):
        self.db.execute("INSERT INTO gateway_events (calendar_day, payment_id, kind, body) VALUES (?, ?, ?, ?)",
                        (day, pid, kind, dumps(body)))

    def close_payment(self, pid, status, day):
        self.db.execute("UPDATE payments SET status = ?, closed_day = ? WHERE payment_id = ? AND status = 'open'",
                        (status, day, pid))

    def add_reward(self, pid, r):
        self.db.execute("UPDATE payments SET total_reward = total_reward + ? WHERE payment_id = ?", (float(r), pid))

    def add_daily(self, row):
        self.db.execute("INSERT INTO daily VALUES (:day, :arrivals, :decisions, :open, :recovered, :lost, :at_risk_rupees, "
                        ":recovered_rupees, :lost_rupees, :reward_bills, :actions)", row)

    def commit(self):
        self.db.commit()

    def close(self):
        """Release the file. Windows cannot delete a database file that is still open, so a Reset
        closes the old store before it starts a new file."""
        self.db.close()

    # ---------------------------------------------------------------- reads
    def q(self, sql, args=()):
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def meta(self):
        return {r["key"]: json.loads(r["value"]) for r in self.q("SELECT * FROM meta")}

    def record(self, decision_id):
        """One decision with its Layer 5 output, outcome and a fresh hash check (C6c)."""
        rows = self.q("SELECT a.*, m.output, o.reward, o.recovered, o.resolved_day FROM audit_records a "
                      "JOIN messages m USING (decision_id) LEFT JOIN outcomes o USING (decision_id) "
                      "WHERE a.decision_id = ?", (decision_id,))
        if not rows:
            return None
        r = rows[0]
        rec = json.loads(r["record"])
        return {"decision_id": decision_id, "payment_id": r["payment_id"], "calendar_day": r["calendar_day"],
                "record": rec, "layer5": json.loads(r["output"]),
                "outcome": None if r["reward"] is None else {"reward_observed": r["reward"], "recovered": bool(r["recovered"]),
                                                             "reward_resolved_at": r["resolved_day"]},
                "decision_hash": r["decision_hash"], "hash_verified": decision_hash(rec) == r["decision_hash"]}

    def content_hash(self):
        """SHA-256 over every table's rows in a fixed order (C7 determinism)."""
        h = hashlib.sha256()
        for t in ("meta", "payments", "audit_records", "messages", "outcomes", "gateway_events", "daily"):
            for row in self.db.execute(f"SELECT * FROM {t} ORDER BY 1"):
                h.update(dumps(list(row)).encode())
        return h.hexdigest()
