"""Phase 4, decision 60: a trained Layer 2 failure cause classifier and World B.

    python -m sim.layer2          build the three seed blocks, fit the classifier, judge L2-1 to L2-3,
                                  run the generic rate sweep, save data/generated/world_b/layer2.npz

World B is World A plus one thing: every failure carries a gateway reason code drawn from the TRUE
cause with its own stream default_rng([seed, 21]), so nothing else in the scenario shifts.
  specific codes  insufficient_funds, card_expired, gateway_technical_error,
                  payment_risk_check_failed, hard_decline (one per cause, except do_not_honor)
  generic codes   do_not_honor (cards), payment_failed (UPI AutoPay, e-NACH)
A cause other than do_not_honor returns its specific code with probability 1 - g, else the generic
code; the do_not_honor cause always returns the generic code.

The answer key in World B is the exact posterior P(cause | code, method, day), which is
prior(method, day) x P(code | cause) normalised. It is exact because the cause is drawn from
Layer 2's latent belief q and E[q | method, day] = prior (tests/test_layer2.py checks this).

The classifier is a multinomial logistic regression fitted by Newton's method on visible inputs
only; the true cause is used only as the training label. Its six probabilities become the p_
features the bandit sees (the 29 feature vector is unchanged).
"""
import json
import math
import os
import time
import numpy as np
import yaml

from .config import load
from .features import CAUSES, METHODS, add_helpers
from .generator import Generator

L2_CFG = os.path.join("config", "layer2.yaml")
OUT = os.path.join("data", "generated", "world_b")
SPECIFIC = ["insufficient_funds", "card_expired", "gateway_technical_error",
            "payment_risk_check_failed", "hard_decline"]
GENERIC = ["do_not_honor", "payment_failed"]
CODES = SPECIFIC + GENERIC                       # 7 codes, index order used everywhere
DNH = CAUSES.index("do_not_honor")


def load_l2(path=L2_CFG):
    with open(path) as f:
        return yaml.safe_load(f)


def generic_code(method):
    return CODES.index("do_not_honor" if method == "card" else "payment_failed")


def specific_code(cause_idx, l2):
    name = l2["reason_codes"]["specific"]["value"][CAUSES[cause_idx]]
    return CODES.index(name)


def likelihood(method, g, l2):
    """P(code | cause) for one method: a 6 causes x 7 codes matrix."""
    L = np.zeros((6, len(CODES)))
    gen_c = generic_code(method)
    for c in range(6):
        if c == DNH:
            L[c, gen_c] = 1.0
        else:
            L[c, specific_code(c, l2)] = 1 - g
            L[c, gen_c] += g
    return L


def draw_code(seed, cause_idx, method, g, l2):
    """The gateway reason code: its own stream, so nothing else in the scenario shifts."""
    u = np.random.default_rng([seed, l2["reason_codes"]["code_stream"]["value"]]).random()
    if cause_idx == DNH or u < g:
        return generic_code(method)
    return specific_code(cause_idx, l2)


def posterior(prior, method, code, g, l2):
    w = prior * likelihood(method, g, l2)[:, code]
    return w / w.sum()


def bucket(day, l2):
    b1, b2 = l2["classifier"]["day_buckets"]["value"]
    return 0 if day <= b1 else 1 if day <= b2 else 2


# ------------------------------------------------------------ data
def scenarios(gen, start, count):
    """Visible inputs, true cause and prior for a block of scenarios (World A draws, unchanged)."""
    l2 = load_l2()
    dist = l2["classifier"]["distractors"]["value"]
    rows = {"seed": [], "method": [], "day": [], "cause": [], "prior": [], "dist": []}
    for s in range(start, start + count):
        sc = gen.scenario(s)
        rows["seed"].append(s)
        rows["method"].append(METHODS.index(sc["method"]))
        rows["day"].append(sc["day_of_month"])
        rows["cause"].append(sc["cause_idx"])
        rows["prior"].append(gen._prior(sc["method"], sc["day_of_month"]))
        rows["dist"].append([sc["features"][k] for k in dist])
    return {k: np.array(v) for k, v in rows.items()}


def add_codes(block, g, l2):
    """Codes and the exact posterior for a block at generic rate g (same uniform draw for every g)."""
    code = np.array([draw_code(s, c, METHODS[m], g, l2)
                     for s, c, m in zip(block["seed"], block["cause"], block["method"])])
    post = np.array([posterior(p, METHODS[m], k, g, l2)
                     for p, m, k in zip(block["prior"], block["method"], code)])
    out = dict(block)
    out.update(code=code, post=post)
    return out


def design(code, method, day, dist, l2, mu=None, sd=None):
    """Visible inputs only: code one hot, method one hot, generic x method, generic x day bucket,
    standardised distractors, intercept (last column). Returns X, mu, sd."""
    n = len(code)
    code, method = np.asarray(code), np.asarray(method)
    oh_code = np.eye(len(CODES))[code]
    oh_m = np.eye(3)[method]
    generic = np.isin(code, [CODES.index(c) for c in GENERIC]).astype(float)[:, None]
    b = np.array([bucket(d, l2) for d in day])
    oh_b = np.eye(3)[b]
    dist = np.asarray(dist, float).reshape(n, -1)
    if mu is None:
        mu, sd = dist.mean(axis=0), dist.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
    X = np.hstack([oh_code, oh_m, generic * oh_m, generic * oh_b, (dist - mu) / sd, np.ones((n, 1))])
    return X, mu, sd


# ------------------------------------------------------------ classifier
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxClassifier:
    """Multinomial logistic regression, class 0 fixed at zero (reference), fitted by Newton's method.
    W has shape (d, 5) for classes 1 to 5; the last input column is the unpenalised intercept."""

    def __init__(self, W=None, T=1.0, mu=None, sd=None):
        self.W, self.T, self.mu, self.sd = W, T, mu, sd

    def logits(self, X):
        return np.hstack([np.zeros((len(X), 1)), X @ self.W])

    def proba(self, X, T=None):
        return softmax(self.logits(X) / (self.T if T is None else T))

    @staticmethod
    def _objective(W, X, Y, pen):
        Z = np.hstack([np.zeros((len(X), 1)), X @ W])
        Z = Z - Z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(Z).sum(axis=1))
        nll = float(np.mean(lse - (Z * Y).sum(axis=1)))
        return nll + 0.5 * float((pen[:, None] * W * W).sum())

    def fit(self, X, y, l2=1e-3, steps=30, tol=1e-8):
        n, d = X.shape
        K = 6
        Y = np.eye(K)[y]
        pen = np.full(d, l2)
        pen[-1] = 0.0                                   # intercept unpenalised
        W = np.zeros((d, K - 1))
        f = self._objective(W, X, Y, pen)
        self.history = [f]
        for _ in range(steps):
            P = softmax(np.hstack([np.zeros((n, 1)), X @ W]))[:, 1:]
            G = X.T @ (P - Y[:, 1:]) / n + pen[:, None] * W          # d x 5
            if np.sqrt((G * G).sum()) < tol:
                break
            H = np.zeros(((K - 1) * d, (K - 1) * d))
            for j in range(K - 1):
                for k in range(j, K - 1):
                    w = P[:, j] * ((j == k) - P[:, k])
                    B = (X * w[:, None]).T @ X / n
                    if j == k:
                        B = B + np.diag(pen)
                    H[j * d:(j + 1) * d, k * d:(k + 1) * d] = B
                    H[k * d:(k + 1) * d, j * d:(j + 1) * d] = B.T
            g = G.T.reshape(-1)                                       # class major
            step = np.linalg.solve(H, g).reshape(K - 1, d).T
            t = 1.0
            while True:                                               # backtracking line search
                W_new = W - t * step
                f_new = self._objective(W_new, X, Y, pen)
                if f_new <= f - 1e-4 * t * float(g @ step.T.reshape(-1)) or t < 1e-6:
                    break
                t /= 2
            W, f = W_new, f_new
            self.history.append(f)
        self.W = W
        self.grad_norm = float(np.sqrt((G * G).sum()))
        return self

    def fit_temperature(self, X, y, lo=0.25, hi=4.0, iters=60):
        """Golden section search on log T for the calibration log loss."""
        Z = self.logits(X)

        def nll(logT):
            P = softmax(Z / math.exp(logT))
            return -float(np.mean(np.log(np.maximum(P[np.arange(len(y)), y], 1e-300))))

        a, b = math.log(lo), math.log(hi)
        r = (math.sqrt(5) - 1) / 2
        c, d = b - r * (b - a), a + r * (b - a)
        fc, fd = nll(c), nll(d)
        for _ in range(iters):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - r * (b - a)
                fc = nll(c)
            else:
                a, c, fc = c, d, fd
                d = a + r * (b - a)
                fd = nll(d)
        self.T = math.exp((a + b) / 2)
        return self.T

    # one scenario at a time (World B generator)
    def predict_one(self, code, method_idx, day, dist, l2):
        X, _, _ = design([code], [method_idx], [day], [dist], l2, self.mu, self.sd)
        return self.proba(X)[0]

    def save(self, path, **extra):
        np.savez(path, W=self.W, T=self.T, mu=self.mu, sd=self.sd, **extra)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["W"], float(d["T"]), d["mu"], d["sd"])


def fit_classifier(train, calib, l2):
    X, mu, sd = design(train["code"], train["method"], train["day"], train["dist"], l2)
    clf = SoftmaxClassifier(mu=mu, sd=sd)
    c = l2["classifier"]
    clf.fit(X, train["cause"], l2=c["l2"]["value"], steps=c["newton_steps"]["value"])
    Xc, _, _ = design(calib["code"], calib["method"], calib["day"], calib["dist"], l2, mu, sd)
    lo, hi = c["temperature_range"]["value"]
    clf.fit_temperature(Xc, calib["cause"], lo, hi)
    return clf


def evaluate(clf, block, l2):
    X, _, _ = design(block["code"], block["method"], block["day"], block["dist"], l2, clf.mu, clf.sd)
    P, P1 = clf.proba(X), clf.proba(X, T=1.0)
    y = block["cause"]
    pred, post_pred, prior_pred = P.argmax(1), block["post"].argmax(1), block["prior"].argmax(1)
    conf = np.zeros((6, 6), int)
    np.add.at(conf, (y, pred), 1)
    return {
        "accuracy": float((pred == y).mean()),
        "posterior_accuracy": float((post_pred == y).mean()),
        "method_day_accuracy": float((prior_pred == y).mean()),
        "ece": float(Generator.ece(P.max(1), pred == y)),
        "ece_before_scaling": float(Generator.ece(P1.max(1), P1.argmax(1) == y)),
        "posterior_ece": float(Generator.ece(block["post"].max(1), post_pred == y)),
        "agree_with_posterior": float((pred == post_pred).mean()),
        "mean_abs_gap_to_posterior": float(np.abs(P - block["post"]).sum(1).mean() / 2),
        "per_method": {METHODS[m]: float((pred[block["method"] == m] == y[block["method"] == m]).mean())
                       for m in range(3)},
        "generic_share": float(np.isin(block["code"], [CODES.index(c) for c in GENERIC]).mean()),
        "confusion": conf.tolist(),
    }


# ------------------------------------------------------------ World B generator
class CodedGenerator(Generator):
    """World A scenario plus a reason code; q becomes the exact posterior (answer key) and the p_
    features become the classifier's output. Everything else is untouched."""

    def __init__(self, cfg, clf, l2=None, g=None):
        super().__init__(cfg)
        self.clf, self.l2 = clf, (l2 or load_l2())
        self.g = self.l2["reason_codes"]["generic_rate"]["value"] if g is None else g
        self.dist = self.l2["classifier"]["distractors"]["value"]

    def scenario(self, seed):
        sc = super().scenario(seed)
        m, day = sc["method"], sc["day_of_month"]
        code = draw_code(seed, sc["cause_idx"], m, self.g, self.l2)
        prior = self._prior(m, day)
        f = sc["features"]
        p = self.clf.predict_one(code, METHODS.index(m), day, [f[k] for k in self.dist], self.l2)
        for c, v in zip(CAUSES, p):
            f[f"p_{c}"] = float(v)
        add_helpers(f, sc["bill"])
        sc["q_latent"] = sc["q"]
        sc["q"] = posterior(prior, m, code, self.g, self.l2)
        sc["code"] = CODES[code]
        return sc


# ------------------------------------------------------------ the decision 60 checks
def main():
    t0 = time.time()
    cfg, l2 = load("config/simulator.yaml"), load_l2()
    gen = Generator(cfg)
    sd, ch = l2["seeds"], l2["checks"]
    g0 = l2["reason_codes"]["generic_rate"]["value"]
    os.makedirs(OUT, exist_ok=True)
    print("Decision 60: Layer 2 classifier (World B reason codes)", flush=True)
    blocks = {k: scenarios(gen, sd[k]["start"], sd[k]["count"]) for k in ("train", "calibration", "test")}
    print(f"  scenarios built: train {sd['train']['count']:,}, calibration {sd['calibration']['count']:,}, "
          f"test {sd['test']['count']:,} ({time.time() - t0:.0f} s)\n", flush=True)

    results = {}
    for g in ch["generic_rate_sweep"]["value"]:
        b = {k: add_codes(v, g, l2) for k, v in blocks.items()}
        clf = fit_classifier(b["train"], b["calibration"], l2)
        r = evaluate(clf, b["test"], l2)
        r.update(temperature=clf.T, newton_steps=len(clf.history) - 1, grad_norm=clf.grad_norm)
        results[g] = r
        if g == g0:
            clf.save(os.path.join(OUT, "layer2.npz"), g=g)
            main_r = r
        print(f"  g {g:.2f}: accuracy {r['accuracy']:.4f} (exact posterior {r['posterior_accuracy']:.4f}, "
              f"method and day only {r['method_day_accuracy']:.4f}); ECE {r['ece']:.4f} "
              f"(before scaling {r['ece_before_scaling']:.4f}); T {r['temperature']:.3f}; "
              f"generic share {r['generic_share']:.3f}", flush=True)

    r = main_r
    l2_1 = r["accuracy"] >= r["posterior_accuracy"] - ch["L2_1_margin"]["value"]
    l2_2 = r["ece"] <= ch["L2_2_max_ece"]["value"]
    need3 = ch["L2_3_baseline"]["value"] + ch["L2_3_gain"]["value"]
    l2_3 = r["accuracy"] >= need3
    print(f"\nAt g = {g0} (decision 60), 50,000 test scenarios")
    print(f"  Newton steps {r['newton_steps']}, final gradient norm {r['grad_norm']:.1e}, temperature {r['temperature']:.3f}")
    print(f"  agreement with the exact posterior's top guess {r['agree_with_posterior']:.4f}; "
          f"mean total variation gap {r['mean_abs_gap_to_posterior']:.4f}")
    print("  accuracy per method: " + ", ".join(f"{k} {v:.4f}" for k, v in r["per_method"].items()))
    print("  confusion matrix (rows true cause, columns predicted; order " + ", ".join(CAUSES) + ")")
    for c, row in zip(CAUSES, r["confusion"]):
        print(f"    {c:20s} " + " ".join(f"{v:6d}" for v in row))
    print(f"  posterior ECE on the same rows (sampling floor) {r['posterior_ece']:.4f}")
    print(f"  L2-1 accuracy {r['accuracy']:.4f} >= exact posterior {r['posterior_accuracy']:.4f} - "
          f"{ch['L2_1_margin']['value']}  ->  {'PASS' if l2_1 else 'FAIL'}")
    print(f"  L2-2 ECE after scaling {r['ece']:.4f} <= {ch['L2_2_max_ece']['value']}  ->  {'PASS' if l2_2 else 'FAIL'}")
    print(f"  L2-3 accuracy {r['accuracy']:.4f} >= {need3:.3f}  ->  {'PASS' if l2_3 else 'FAIL'}")
    out = {"g": g0, "L2_1": bool(l2_1), "L2_2": bool(l2_2), "L2_3": bool(l2_3),
           "sweep": {str(k): v for k, v in results.items()}}
    with open(os.path.join(OUT, "layer2_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved {os.path.join(OUT, 'layer2.npz')} and layer2_results.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
