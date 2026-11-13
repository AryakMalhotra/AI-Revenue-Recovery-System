"""Phase 4 step 5 checks on the audit record (decision 57)."""
import json
import pytest
import numpy as np

from sim.config import load
from sim.engine import Episode
from sim.generator import Generator
from sim.reward import RewardModel
from sim.learners import Learner
from sim.features import ALL
from sim.audit import build_record, validate, frozen_fields_refuse, AuditRecord, decision_id, DECISION_FIELDS

CFG = load("config/simulator.yaml")
GEN, RM = Generator(CFG), RewardModel(CFG)


def _ws(d=29, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(500, d + 1))
    A = np.stack([z.T @ z for _ in range(8)])
    b = rng.normal(size=(8, d + 1))
    return {"idx": np.arange(d), "mu": np.zeros(d), "sd": np.ones(d), "A": A, "b": b, "n": np.full(8, 500)}


def _records(n_scen=20):
    lr = Learner("linucb", 0.1, _ws(), 100)
    lr.freeze()
    out = []
    for s in range(n_scen):
        ep = Episode(CFG, GEN, RM, 6_000_000 + s)
        while not ep.done:
            obs = ep.observe()
            arm, _, rec = build_record(lr, obs, s, "test", 0.0)
            res = ep.step(arm)
            rec.resolve(res["reward"], res["recovered"], obs["day"])
            out.append(rec)
    return lr, out


def test_every_record_is_complete_and_adds_up():
    lr, recs = _records()
    assert recs and all(validate(r, lr) for r in recs)
    for r in recs[:50]:
        d = r.decision
        z = lr.core.z([d["context_vector"][n] for n in ALL])
        theta = lr.core.theta[d["chosen_arm"] - 1]
        assert abs(float(theta[:-1] @ z[:-1]) + d["intercept"] - d["predicted_reward"]) < 1e-9


def test_records_are_read_only():
    _, recs = _records(2)
    r = recs[0]
    assert frozen_fields_refuse(r)
    with pytest.raises(AttributeError):
        r.anything = 1
    with pytest.raises(RuntimeError):
        r.resolve(0.0, False, 0)                       # outcome can be written once only


def test_auditing_changes_no_decision():
    lr_a, lr_b = Learner("linucb", 0.1, _ws(), 100), Learner("linucb", 0.1, _ws(), 100)
    lr_a.freeze(), lr_b.freeze()
    for s in range(15):
        ea, eb = Episode(CFG, GEN, RM, 6_000_000 + s), Episode(CFG, GEN, RM, 6_000_000 + s)
        while not ea.done:
            oa, ob = ea.observe(), eb.observe()
            arm_a, _, _ = build_record(lr_a, oa, s, "test", 0.0)
            arm_b, _ = lr_b.choose(ob["x"], ob["allowed"])
            assert arm_a == arm_b
            assert ea.step(arm_a)["reward"] == eb.step(arm_b)["reward"]
        assert eb.done


def test_ids_are_reproducible_and_records_serialise():
    assert decision_id("v", 1, 2) == decision_id("v", 1, 2) != decision_id("v", 1, 3)
    _, recs = _records(2)
    j = json.loads(json.dumps(recs[0].to_json()))
    assert all(k in j for k in DECISION_FIELDS) and j["reward_resolved_at"] is not None


def test_invalid_records_are_caught():
    lr, recs = _records(2)
    d = recs[0].to_json()
    d["predicted_reward"] += 0.5
    assert not validate(AuditRecord({k: d[k] for k in DECISION_FIELDS}), lr)
