"""Load and validate the simulator config, and list every parameter with its source.

Usage:
    python -m sim.config config/simulator.yaml            # validate and print summary
    python -m sim.config config/simulator.yaml --table    # print the parameter to source table (markdown)
"""
import sys
import yaml

ALLOWED_STATUS = {"sourced", "transferred", "assumption", "calibrated", "gap"}


def load(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    return cfg


def parameters(node, prefix=""):
    """Yield (dotted_name, block) for every block that carries a value."""
    if isinstance(node, dict):
        if "value" in node:
            yield prefix, node
            return
        for k, v in node.items():
            yield from parameters(v, f"{prefix}.{k}" if prefix else str(k))


def validate(cfg):
    errors = []
    for name, p in parameters(cfg):
        if "source" not in p:
            errors.append(f"{name}: missing source")
        if p.get("status") not in ALLOWED_STATUS:
            errors.append(f"{name}: status must be one of {sorted(ALLOWED_STATUS)}")
        r = p.get("range")
        # numeric ranges only (a [true, false] range lists the two settings a sweep tries)
        if r is not None and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r):
            lo, hi = r
            if lo > hi:
                errors.append(f"{name}: range low above high")
            v = p["value"]
            if isinstance(v, (int, float)) and not lo <= v <= hi:
                errors.append(f"{name}: value {v} outside range {r}")

    n = len(cfg["features"]["base"]) + len(cfg["features"]["helpers"])
    if len(cfg["features"]["base"]) != 24 or n != 29:
        errors.append(f"features: expected 24 base + 5 helpers = 29, got {n}")
    if len(set(cfg["features"]["base"] + cfg["features"]["helpers"])) != n:
        errors.append("features: duplicate names")
    if not set(cfg["features"]["history_features"]) <= set(cfg["features"]["base"]):
        errors.append("features: history feature not in base list")
    if len(cfg["arms"]) != 8:
        errors.append("arms: expected 8")

    pop = cfg["population"]
    s = sum(p["value"] for p in pop["payment_method_share"].values())
    if abs(s - 1) > 1e-9:
        errors.append(f"population.payment_method_share: sums to {s:.3f}, not 1")
    for m, p in pop["cause_mix"].items():
        if len(p["value"]) != 6 or abs(sum(p["value"]) - 1) > 1e-9:
            errors.append(f"population.cause_mix.{m}: needs 6 shares summing to 1")
    cats = pop["plan_menu"]["value"]
    if abs(sum(c["weight"] for c in cats.values()) - 1) > 1e-9:
        errors.append("population.plan_menu: category weights must sum to 1")
    for name, c in cats.items():
        if not c["monthly"]:
            errors.append(f"population.plan_menu.{name}: needs at least one monthly plan")
        for b in ("monthly", "annual"):
            plans = c[b]
            if plans and abs(sum(x["weight"] for x in plans) - 1) > 1e-9:
                errors.append(f"population.plan_menu.{name}.{b}: weights must sum to 1")
            if any(x["price"] > 15000 for x in plans):
                errors.append(f"population.plan_menu.{name}.{b}: price above RBI 15,000 threshold")

    ht = cfg["hidden_types"]
    parts = sum(ht[k]["value"] for k in ("salary_delayed", "never_responds", "instant_fixer"))
    if abs(parts - ht["total_share"]["value"]) > 1e-9:
        errors.append("hidden_types: type shares do not add up to total_share")

    seeds = sorted((v["start"], v["start"] + v["count"], k) for k, v in cfg["seeds"].items())
    for (s1, e1, k1), (s2, e2, k2) in zip(seeds, seeds[1:]):
        if e1 > s2:
            errors.append(f"seeds: {k1} overlaps {k2}")

    if errors:
        raise ValueError("Config invalid:\n  " + "\n  ".join(errors))


def table(cfg):
    rows = ["| Parameter | Value | Sweep range | Status | Source |", "| --- | --- | --- | --- | --- |"]
    for name, p in parameters(cfg):
        r = p.get("range")
        rows.append(f"| {name} | {p['value']} | {r if r is not None else ''} | {p['status']} | {p['source']} |")
    return "\n".join(rows)


def summary(cfg):
    counts = {}
    gaps = []
    for name, p in parameters(cfg):
        counts[p["status"]] = counts.get(p["status"], 0) + 1
        if p["status"] == "gap":
            gaps.append(name)
    return counts, gaps


if __name__ == "__main__":
    cfg = load(sys.argv[1])
    if "--table" in sys.argv:
        print(table(cfg))
    else:
        counts, gaps = summary(cfg)
        print("Config valid.", counts)
        print("Gaps:", *gaps, sep="\n  ")
