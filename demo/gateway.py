"""A simulated payment gateway inside the demo (decision 76), modelled on the shape of Razorpay's
payment object: id pay_ plus 14 characters, entity, amount in paise, currency INR, status, method and
error_reason. Reason names are the decision 60 set (sim.layer2.CODES).

The gateway never decides whether money comes back: the simulator does (decision 36). The gateway
records what happened and logs every non payment action. Nothing is sent anywhere.
"""
import hashlib

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
METHOD = {"upi_autopay": "upi", "card": "card", "enach": "emandate"}       # Razorpay method names
DESCRIPTION = {   # plain words shown beside each reason code (assumption, display only)
    "insufficient_funds": "Payment declined: not enough balance in the account.",
    "card_expired": "Payment declined: the card has expired.",
    "gateway_technical_error": "Payment failed because of a technical error at the bank or gateway.",
    "payment_risk_check_failed": "Payment blocked by the bank's risk checks.",
    "hard_decline": "Payment declined by the bank; retrying is unlikely to help.",
    "do_not_honor": "The bank declined the payment without giving a reason.",
    "payment_failed": "The payment failed; the bank did not send a specific reason.",
}


def payment_id(seed, attempt=0):
    """Deterministic Razorpay style id: pay_ plus 14 base 62 characters from a hash of the seed."""
    n = int(hashlib.sha256(f"demo|{seed}|{attempt}".encode()).hexdigest(), 16)
    out = ""
    for _ in range(14):
        n, r = divmod(n, 62)
        out += ALPHABET[r]
    return "pay_" + out


def failed_payment(seed, sc, day):
    code = sc.get("code")                  # World B only; World A has no reason codes (decision 37)
    return {"id": payment_id(seed), "entity": "payment", "amount": int(round(sc["bill"] * 100)), "currency": "INR",
            "status": "failed", "method": METHOD[sc["method"]], "description": f"Renewal of {sc['plan']}",
            "error_reason": code, "error_description": DESCRIPTION.get(code, "Reason codes are not modelled in World A."),
            "day": day}


def execute(arm_name, pid, seed, attempt, bill, recovered, words, day):
    """Gateway and messaging events for one executed action. Returns a list of (kind, body)."""
    ev = []
    if arm_name in ("retry_immediately", "retry_on_schedule"):
        ev.append(("payment_attempt", {
            "id": payment_id(seed, attempt), "entity": "payment", "amount": int(round(bill * 100)), "currency": "INR",
            "status": "captured" if recovered else "failed", "attempt": attempt,
            "timing": "now" if arm_name == "retry_immediately" else "debit tomorrow, credited to today's decision",
            "parent_payment": pid, "day": day}))
        return ev
    cust, note = words.get("customer"), words.get("agent_note")
    if arm_name in ("email", "payment_method_update_prompt", "small_discount", "grace_period"):
        ev.append(("email_logged", {"to": "customer (simulated)", "subject": cust["subject"], "tone": cust["tone"],
                                    "action": arm_name, "sent": False, "day": day}))
    if arm_name == "grace_period":
        ev.append(("access_extended", {"payment_id": pid, "action": arm_name, "day": day}))
    if arm_name == "escalate_to_human":
        ev.append(("ticket_opened", {"payment_id": pid, "queue": "billing support (simulated)", "note": note["text"], "day": day}))
    if recovered:
        ev.append(("payment_captured", {"parent_payment": pid, "amount": int(round(bill * 100)), "currency": "INR",
                                        "via": "customer paid after the action", "day": day}))
    return ev
