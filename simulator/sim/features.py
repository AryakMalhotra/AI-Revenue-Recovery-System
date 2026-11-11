"""Feature names and helper features. Shared by the generator (step 2) and the day engine (step 4)."""
import numpy as np

CAUSES = ["insufficient_funds", "expired_card", "do_not_honor",
          "processing_error", "suspected_fraud", "hard_other"]
SOFT_CAUSES = {"insufficient_funds", "do_not_honor", "processing_error"}
METHODS = ["upi_autopay", "card", "enach"]

BASE = [
    "p_insufficient_funds", "p_expired_card", "p_do_not_honor",
    "p_processing_error", "p_suspected_fraud", "p_hard_other",
    "attempt_number", "emails_sent_7d", "days_since_last_attempt",
    "days_since_first_failure", "days_to_next_payday", "days_to_access_cutoff",
    "amount_log", "pm_upi_autopay", "pm_enach", "tenure_log",
    "expected_remaining_months", "billing_annual", "is_entry_plan",
    "engagement_score", "past_email_open_rate", "prior_failures_90d",
    "historical_recovery_rate", "prior_cancellation_count",
]
HELPERS = ["extra_emails_x_months", "extra_retries_x_months", "p_soft_x_months",
           "one_over_bill", "last_day_x_months"]
ALL = BASE + HELPERS
assert len(BASE) == 24 and len(ALL) == 29


def add_helpers(f, bill):
    """Compute the 5 helper features from visible features only (decisions 2, 6, 15).

    expected_remaining_months is CLV / bill, so it counts remaining billing periods
    (months for monthly payers, years for annual payers), as decision 1 defines it.
    """
    m = f["expected_remaining_months"]
    p_soft = f["p_insufficient_funds"] + f["p_do_not_honor"] + f["p_processing_error"]
    f["extra_emails_x_months"] = f["emails_sent_7d"] * m
    f["extra_retries_x_months"] = f["attempt_number"] * m
    f["p_soft_x_months"] = p_soft * m
    f["one_over_bill"] = 1.0 / bill
    f["last_day_x_months"] = float(f["days_to_access_cutoff"] == 1) * m
    return f


def vector(f):
    """Ordered 29 feature vector for the bandit."""
    return np.array([f[k] for k in ALL], dtype=float)
