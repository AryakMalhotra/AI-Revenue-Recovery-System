"""The demo API and dashboard server (decision 73).

Read routes for everything; only three routes change anything, and they only move the simulation:
POST /api/advance (one simulated day), POST /api/run (to the end), POST /api/reset (new database).
No route writes to a decision, a Layer 5 output, an outcome or a gateway event (check C6); /docs lists
every route.
"""
import json
import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .paths import DEMO, asset
from .respond import FailureEvent, Responder
from .runner import Demo

STATIC = os.path.join(DEMO, "static")


def create_app(world="B", db_path=None, respond_only=False, respond_db=None):
    demo = Demo(world=world, db_path=db_path)
    responder = Responder(db_path=respond_db)
    lock = threading.Lock()
    with open(asset("results.json"), encoding="utf-8") as f:
        results = json.load(f)
    app = FastAPI(title="AI Revenue Manager demo", version="1.0",
                  description="Simulated data only. Audit records are read only: no route can change a decision.")
    app.state.demo = demo
    app.state.responder = responder
    st = lambda: demo.store

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    # ---------------------------------------------------------------- simulation controls
    @app.post("/api/advance", summary="Advance one simulated day")
    def advance():
        with lock:
            return demo.advance()

    @app.post("/api/run", summary="Run until every payment is recovered or lost")
    def run():
        with lock:
            demo.run_to_end()
            return demo.summary()

    @app.post("/api/reset", summary="Start again from day 0 with a new database")
    def reset():
        with lock:
            demo.reset()
            return demo.summary()

    # ---------------------------------------------------------------- respond mode (decisions 81 to 85)
    @app.post("/api/respond", summary="Send one failed payment; get the AI's decision, reasons and messages")
    def respond(event: FailureEvent):
        with lock:
            return responder.respond(event)

    @app.get("/api/respond/presets", summary="Example failure events for the Respond tab")
    def presets():
        with open(asset("presets.json"), encoding="utf-8") as f:
            return json.load(f)

    @app.get("/api/respond/history", summary="Recent responses, newest first")
    def respond_history(limit: int = 20):
        return responder.history(max(1, min(limit, 200)))

    @app.get("/api/mode", summary="Which tabs the page shows")
    def mode():
        return {"respond_only": respond_only, "world": demo.world.name}

    # ---------------------------------------------------------------- reads
    @app.get("/api/state", summary="Where the demo is")
    def state():
        s = demo.summary()
        s.update(policy_version=demo.world.policy_version, arrival_days=demo.arrival_days, per_day=demo.per_day,
                 last_day_seconds=demo.last_day_seconds)
        return s

    @app.get("/api/daily", summary="Rupees at risk, recovered and lost, per simulated day")
    def daily():
        rows = st().q("SELECT * FROM daily ORDER BY day")
        for r in rows:
            r["actions"] = json.loads(r["actions"])
        return rows

    @app.get("/api/queue", summary="Decisions taken on one simulated day (default: the latest)")
    def queue(day: int | None = None):
        if day is None:
            day = demo.day - 1
        return {"day": day, "rows": st().q(
            "SELECT a.decision_id, a.payment_id, a.chosen_arm, json_extract(a.record, '$.chosen_arm_name') action, "
            "json_extract(a.record, '$.simulated_day') payment_day, json_extract(a.record, '$.predicted_cause') cause, "
            "json_extract(a.record, '$.cause_confidence') cause_confidence, p.method, p.bill, p.reason_code, p.status, p.closed_day, "
            "o.recovered, o.reward FROM audit_records a JOIN payments p USING (payment_id) "
            "JOIN outcomes o USING (decision_id) WHERE a.calendar_day = ? ORDER BY a.payment_id", (day,))}

    @app.get("/api/payments", summary="All payments in the cohort")
    def payments(status: str | None = None):
        if status:
            return st().q("SELECT * FROM payments WHERE status = ? ORDER BY arrival_day, payment_id", (status,))
        return st().q("SELECT * FROM payments ORDER BY arrival_day, payment_id")

    @app.get("/api/payments/{payment_id}", summary="One payment, its decisions and its gateway events")
    def payment(payment_id: str):
        p = st().q("SELECT * FROM payments WHERE payment_id = ?", (payment_id,))
        if not p:
            raise HTTPException(404, "no such payment")
        dec = st().q("SELECT decision_id, calendar_day, chosen_arm, json_extract(record, '$.chosen_arm_name') action "
                     "FROM audit_records WHERE payment_id = ? ORDER BY calendar_day", (payment_id,))
        ev = st().q("SELECT event_id, calendar_day, kind, body FROM gateway_events WHERE payment_id = ? ORDER BY event_id",
                    (payment_id,))
        for e in ev:
            e["body"] = json.loads(e["body"])
        return {"payment": p[0], "decisions": dec, "gateway_events": ev}

    @app.get("/api/decisions/{decision_id}", summary="One frozen audit record with its Layer 5 output (read only)")
    def decision(decision_id: str):
        r = st().record(decision_id)
        if r is None:
            raise HTTPException(404, "no such decision")
        return r

    @app.get("/api/audit", summary="The audit trail, newest first, each with a fresh hash check")
    def audit(limit: int = 50, offset: int = 0):
        limit = max(1, min(limit, 500))
        rows = st().q("SELECT decision_id FROM audit_records ORDER BY calendar_day DESC, payment_id LIMIT ? OFFSET ?",
                      (limit, offset))
        out = []
        for row in rows:
            r = st().record(row["decision_id"])
            out.append({"decision_id": r["decision_id"], "payment_id": r["payment_id"], "calendar_day": r["calendar_day"],
                        "action": r["record"]["chosen_arm_name"], "masked": len(r["record"]["masked_arms"]),
                        "decision_hash": r["decision_hash"], "hash_verified": r["hash_verified"]})
        total = st().q("SELECT COUNT(*) n FROM audit_records")[0]["n"]
        return {"total": total, "rows": out}

    @app.get("/api/results", summary="Saved research results (from demo/assets/results.json)")
    def research():
        return results

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
