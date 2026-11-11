"""Masking rules: fixed policy rules on which arms are allowed (Phase 1 locked list, decisions 4, 19, 21).

Kept separate so the day engine (step 4) and the Layer 4 policy engine use the same code.
Every block is returned with its reason, for the audit log.
"""


def allowed_arms(f, state, cfg):
    m = cfg["masks"]
    blocked = {}
    if f["p_suspected_fraud"] > m["fraud_block_threshold"]["value"]:
        blocked[5] = blocked[6] = "fraud probability above threshold"
    if state.get("grace_used", 0) >= m["grace_per_cycle"]["value"]:
        blocked[5] = "grace period already used this cycle"
    if state.get("discount_used_12m", 0) >= m["discount_per_12_months"]["value"]:
        blocked[6] = "discount already used in the last 12 months"
    if state.get("prompts_sent", 0) >= m["update_prompt_limit"]["value"]:
        blocked[4] = "update prompt limit reached"
    if state.get("escalations", 0) >= m["escalation_limit"]["value"]:
        blocked[7] = "escalation limit reached"
    retry_block = None
    if f["attempt_number"] >= m["general_retry_limit"]["value"]:
        retry_block = "retry limit reached"
    if state.get("debit_pending", False):
        retry_block = "scheduled debit pending"
    if state.get("method") == "upi_autopay" and state.get("retries_today", 0) >= m["upi_same_day_retries"]["value"]:
        blocked[1] = "UPI same day retry limit reached"
    if retry_block:
        blocked[1] = blocked[2] = retry_block
    return [a for a in range(1, 9) if a not in blocked], blocked
