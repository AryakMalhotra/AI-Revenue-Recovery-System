"""Offline checks for CloudflareLayer5 (uses a fake prompt_fn; zero network calls)."""
import copy
import json

import pytest

from demo.layer5_cf import CloudflareAIError, CloudflareLayer5, GenerationCache
from demo.paths import enter_simulator

enter_simulator()


def sample_record(arm=3, name="email", cutoff=14, cause="insufficient_funds", conf=0.62):
    from sim.features import ALL, CAUSES
    cv = {k: 0.0 for k in ALL}
    cv.update(
        one_over_bill=1 / 499.0,
        pm_upi_autopay=1.0,
        pm_enach=0.0,
        days_to_access_cutoff=float(cutoff),
        attempt_number=2.0,
        emails_sent_7d=1.0,
    )
    probs = dict(zip(CAUSES, [conf, 0.0, 0.0, max(0.0, 1.0 - conf - 0.08), 0.005, 0.075]))
    return {
        "decision_id": f"cf-test-{name}-{cutoff}-{conf}",
        "simulated_day": 3,
        "context_vector": cv,
        "predicted_cause": cause,
        "cause_confidence": conf,
        "cause_probabilities": probs,
        "chosen_arm": arm,
        "chosen_arm_name": name,
        "predicted_reward": 0.41234,
        "masked_arms": [{"arm": 5, "name": "grace_period", "reason": "grace period already used this cycle"}],
        "top_feature_contributions": [
            {"feature": "p_insufficient_funds", "value": conf, "contribution": 0.0456},
            {"feature": "days_to_access_cutoff", "value": float(cutoff), "contribution": -0.0214},
        ],
        "why_not_runner_up": {
            "runner_up": 2,
            "name": "retry_on_schedule",
            "score_gap": 0.01849,
            "features": [{"feature": "attempt_number", "favours_chosen_by": 0.0123}],
        },
    }


def good_email():
    return {
        "subject": "Quick note on your StreamBox renewal",
        "body": (
            "Hi,\n\n"
            "Your ₹499 renewal did not go through. When you have a moment, please "
            "complete the payment from your account.\n\n"
            "Questions? Write to support@streambox.example (our Grievance Officer). "
            "We will never ask for your card number, OTP or PIN."
        ),
    }


def test_happy_path_and_cache_hit(tmp_path):
    calls = []

    def fake(messages, schema, seed):
        calls.append(1)
        return good_email()

    l5 = CloudflareLayer5(
        cache=GenerationCache(str(tmp_path / "c.sqlite")),
        model="fake-model",
        prompt_fn=fake,
        client=type("C", (), {"config": type("Cfg", (), {"model": "fake-model"})()})(),
    )
    rec = sample_record()
    out1, meta1 = l5.render_with_meta(rec)
    out2, meta2 = l5.render_with_meta(rec)

    assert len(calls) == 1
    assert meta1["backend"] == "cloudflare" and not meta1["cache_hit"]
    assert meta2["cache_hit"] is True
    assert out1 == out2
    assert out1["customer"]["template_ids"] == []
    assert "Chosen action:" in out1["merchant"]["text"]


def test_repair_retry_catches_t2_and_t3_violations(tmp_path):
    replies = [
        {
            "subject": "Update your StreamBox payment",
            "body": (
                "Hi,\n\nPay ₹500 within 5 days or lose access. "
                "Never share your OTP. Write to support@streambox.example (our Grievance Officer) from your account."
            ),
        },
        good_email(),
    ]
    seen = []

    def fake(messages, schema, seed):
        seen.append(messages)
        return replies[len(seen) - 1]

    l5 = CloudflareLayer5(
        cache=GenerationCache(str(tmp_path / "c.sqlite")),
        model="fake-model",
        prompt_fn=fake,
        client=type("C", (), {"config": type("Cfg", (), {"model": "fake-model"})()})(),
    )
    out, meta = l5.render_with_meta(sample_record())
    assert len(seen) == 2
    feedback = seen[1][-1]["content"]
    assert "T2:" in feedback and "T3:" in feedback
    assert meta["backend"] == "cloudflare" and meta["attempts"] == 2
    assert "₹499" in out["customer"]["body"]


def test_neutral_cause_leak_and_api_error_fall_back_safely(tmp_path):
    def leaky(messages, schema, seed):
        return {
            "subject": "Action needed for StreamBox",
            "body": (
                "Hi,\n\nYour ₹499 renewal failed due to insufficient funds. "
                "Please visit your account. Contact support@streambox.example (our Grievance Officer)."
            ),
        }

    l5_leak = CloudflareLayer5(
        cache=GenerationCache(str(tmp_path / "c1.sqlite")),
        model="fake-model",
        prompt_fn=leaky,
        client=type("C", (), {"config": type("Cfg", (), {"model": "fake-model"})()})(),
    )
    out_leak, meta_leak = l5_leak.render_with_meta(sample_record(conf=0.62))
    assert meta_leak["backend"] == "template_fallback"
    assert any("CAUSE_LEAK" in v for v in meta_leak["violations"])
    assert "insufficient funds" not in out_leak["customer"]["body"].lower()

    def down(messages, schema, seed):
        raise CloudflareAIError("HTTP 503: busy")

    l5_down = CloudflareLayer5(
        cache=GenerationCache(str(tmp_path / "c2.sqlite")),
        model="fake-model",
        prompt_fn=down,
        client=type("C", (), {"config": type("Cfg", (), {"model": "fake-model"})()})(),
    )
    _, meta_down = l5_down.render_with_meta(sample_record())
    assert meta_down["backend"] == "template_fallback"
    assert "503" in meta_down["fallback_reason"]


def test_no_llm_call_for_no_action(tmp_path):
    def boom(messages, schema, seed):
        raise AssertionError("Should not invoke Cloudflare for no_action")

    l5 = CloudflareLayer5(
        cache=GenerationCache(str(tmp_path / "c.sqlite")),
        model="fake-model",
        prompt_fn=boom,
        client=type("C", (), {"config": type("Cfg", (), {"model": "fake-model"})()})(),
    )
    out, meta = l5.render_with_meta(sample_record(arm=8, name="no_action"))
    assert out["customer"] is None and out["agent_note"] is None
    assert meta["backend"] == "template" and meta["attempts"] == 0