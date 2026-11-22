"""Demo phase checks that run as tests (decision 80): C4 safety, C5 no hand typed numbers, C6 read
only, C7 determinism. C1 to C3 are in demo/parity.py (they need the 30,000 test scenarios).

    python -m pytest demo/tests -q          (from the AI-Revenue-Manager folder)
"""
import json
import os
import re
import sqlite3

import pytest
from fastapi.testclient import TestClient

from demo.app import create_app
from demo.paths import ASSETS, DEMO, SIM, enter_simulator
from demo.runner import Demo
from demo.store import FROZEN_TABLES, decision_hash

enter_simulator()


@pytest.fixture(scope="module", params=["A", "B"])
def finished(request, tmp_path_factory):
    db = str(tmp_path_factory.mktemp("db") / f"w{request.param}.sqlite")
    app = create_app(request.param, db_path=db, respond_db=db + ".respond")
    client = TestClient(app)
    client.post("/api/run")
    return app.state.demo, client


# ---------------------------------------------------------------- C4 safety
def test_c4_no_masked_action_and_every_block_shown(finished):
    demo, client = finished
    assert demo.finished and demo.summary()["open"] == 0 and demo.summary()["payments"] == 300
    rows = demo.store.q("SELECT decision_id, record FROM audit_records")
    blocked_records = blocked_api = 0
    for r in rows:
        rec = json.loads(r["record"])
        masked = {m["arm"] for m in rec["masked_arms"]}
        assert rec["chosen_arm"] not in masked                       # zero masked actions executed
        assert all(m["reason"] for m in rec["masked_arms"])          # every block has its reason
        blocked_records += len(masked)
        blocked_api += len(client.get(f"/api/decisions/{r['decision_id']}").json()["record"]["masked_arms"])
    assert blocked_api == blocked_records > 0


# ---------------------------------------------------------------- C6 read only
def test_c6a_database_refuses_changes(finished):
    demo, _ = finished
    db = demo.store.db
    for t in FROZEN_TABLES:
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(f"UPDATE {t} SET rowid = rowid")
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(f"DELETE FROM {t}")
    with pytest.raises(sqlite3.DatabaseError):
        db.execute("UPDATE audit_records SET chosen_arm = 1")
    d = demo.store.q("SELECT decision_id FROM outcomes LIMIT 1")[0]["decision_id"]
    with pytest.raises(sqlite3.IntegrityError):
        demo.store.add_outcome(d, 99.0, True, 0)                    # a second outcome is refused
    db.rollback()


def test_c6b_api_has_no_write_route(finished):
    demo, client = finished
    app = client.app
    writes = {(r.path, m) for r in app.routes for m in getattr(r, "methods", set()) if m in ("PUT", "PATCH", "DELETE")}
    assert not writes
    posts = {r.path for r in app.routes if "POST" in getattr(r, "methods", set())}
    # advance, run and reset move the simulation; respond adds a new decision (decision 81). None edits a record.
    assert posts == {"/api/advance", "/api/run", "/api/reset", "/api/respond"}
    d = demo.store.q("SELECT decision_id, payment_id FROM audit_records LIMIT 1")[0]
    for path in (f"/api/decisions/{d['decision_id']}", f"/api/payments/{d['payment_id']}", "/api/audit", "/api/results"):
        for method in ("post", "put", "patch", "delete"):
            assert getattr(client, method)(path).status_code == 405


def test_c6c_hash_checked_on_every_read(finished):
    demo, client = finished
    a = client.get("/api/audit?limit=500").json()
    assert a["rows"] and all(r["hash_verified"] for r in a["rows"])
    rec = demo.store.record(a["rows"][0]["decision_id"])["record"]
    tampered = dict(rec, chosen_arm=(rec["chosen_arm"] % 8) + 1)
    assert decision_hash(tampered) != decision_hash(rec)


# ---------------------------------------------------------------- C7 determinism
def test_c7_two_runs_identical(tmp_path):
    d = Demo("B", db_path=str(tmp_path / "x.sqlite"))
    d.run_to_end()
    h1 = d.store.content_hash()
    d.reset()
    d.run_to_end()
    assert d.store.content_hash() == h1


# ---------------------------------------------------------------- C5 no hand typed numbers
BRIEF = {"A": {"myopic_oracle": 2.759, "linucb": 2.744, "ml_rules": 2.214, "fixed_retry": 1.396, "no_action": 0.706},
         "B": {"myopic_oracle": 2.929, "linucb": 2.890, "ml_rules": 2.311, "fixed_retry": 1.396, "no_action": 0.706}}


def test_c5_static_files_hold_no_figures():
    for name in ("index.html", "app.js"):
        with open(os.path.join(DEMO, "static", name), encoding="utf-8") as f:
            assert not re.findall(r"\d+\.\d+", f.read()), name


def test_c5_results_match_the_brief():
    with open(os.path.join(ASSETS, "results.json")) as f:
        r = json.load(f)
    for w, row in BRIEF.items():
        for k, v in row.items():
            assert round(r["comparison"][w][k]["reward"], 3) == v
    assert round(100 * r["gap_closed"]["A"], 1) == 97.3 and round(100 * r["gap_closed"]["B"], 1) == 93.8


@pytest.mark.skipif(not os.path.exists(os.path.join(SIM, "data", "generated", "compare_results.npz")),
                    reason="needs simulator/data/generated (not in a clean clone)")
def test_c5_results_recomputed_from_sources(tmp_path, monkeypatch):
    from demo import bundle
    monkeypatch.setattr(bundle, "asset", lambda n: os.path.join(str(tmp_path), n))
    fresh = bundle.build()
    with open(os.path.join(ASSETS, "results.json")) as f:
        saved = json.load(f)
    assert json.loads(json.dumps(fresh, sort_keys=True)) == saved


def test_simulator_config_unchanged():
    from sim.datasets import config_fingerprint
    assert config_fingerprint() == "b083c5c5c62d5256"
