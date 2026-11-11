"""Stage F checks on the sweep set up (decision 52)."""
from sim.config import load
from sim.sweeps import sweep_points, apply, skipped_points

CFG = load("config/simulator.yaml")


def test_every_sweep_point_applies_and_validates():
    pts = sweep_points(CFG)
    assert pts[0][0] == "base" and len(pts) > 40
    for name, end, value in pts[1:]:
        apply(CFG, name, value)          # validate() raises if a point breaks the config rules


def test_shares_are_rebalanced():
    c = apply(CFG, "population.payment_method_share.upi_autopay", 0.60)
    s = c["population"]["payment_method_share"]
    assert abs(sum(v["value"] for v in s.values()) - 1) < 1e-9 and abs(s["enach"]["value"] - 0.09) < 1e-9
    c = apply(CFG, "hidden_types.total_share", 0.25)
    ht = c["hidden_types"]
    assert abs(sum(ht[t]["value"] for t in ("salary_delayed", "never_responds", "instant_fixer")) - 0.25) < 1e-9


def test_points_equal_to_base_are_skipped_not_lost():
    names = {f"{n}:{e}" for n, e, _ in sweep_points(CFG)[1:]}
    for s in skipped_points(CFG):
        assert s not in names
