"""Phase 3, Stage E: lookahead oracles (decision 50).

The myopic oracle picks the best arm for today only. Grace and scheduled retries pay off on later
days, so a one day view undervalues them. This module plans over the whole episode.

Key fact: the only random event in an episode is recovery, and recovery ends it. So, given the
information a planner holds, a policy is fully described by what it does on the path where the
payment keeps failing, and the expected total reward of that path can be computed exactly:
    V = sum over days t of  P(still unrecovered at t) x expected reward on day t
using the same answer key belief as the myopic oracle (decision 45).

Planners (same day logic as the engine: sim.engine.day_features, next_counters, episode_ends):
- myopic:   today's best arm (the Phase 2 oracle)
- rollout:  for every allowed arm today, its reward plus the value of following the myopic oracle
            from tomorrow on; pick the best. A rollout never does worse in expectation than the
            policy it rolls out (standard result for rollout algorithms), and it sees the later
            value of grace and scheduled retries.
- exact:    full dynamic programming over every reachable state. Feasible only when the true cause
            and type are known (then the chances do not depend on history), so it is used to
            measure how close the rollout gets to the true optimum (informed setting only).

Information levels:
- visible:  the answer key belief over (cause, type), updated after each failed day
- informed: the true cause and type are known (not the coins): an upper reference for what any
            method could reach with perfect diagnosis

    python -m sim.lookahead                 full Stage E run (T6 on 30,000 test scenarios plus exact
                                            values on the first 3,000); uses every CPU core
    python -m sim.lookahead 3000            a quicker run on the first 3,000 (not the T6 verdict)
    python -m sim.lookahead --feasibility   repeat the exact planning feasibility test (2 scenarios)
"""
import os
import sys
import time
import numpy as np

from .config import load
from .engine import Episode, day_features, next_counters, episode_ends
from .generator import Generator
from .masks import allowed_arms
from .reward import RewardModel


def pick(values):
    """Best arm; exact ties go to no action, then the lowest arm number (as the myopic oracle)."""
    top = max(values.values())
    tied = [a for a, v in values.items() if v >= top - 1e-9]
    return 8 if 8 in tied else min(tied)


class Planner:
    def __init__(self, cfg, rm):
        self.cfg, self.rm = cfg, rm
        self.grace_days = cfg["episode"]["grace_extension_days"]["value"]

    # ------------------------------------------------------------ one day
    def options(self, sc, c, belief, hist):
        """Features today and, for every allowed arm: expected reward, chance of recovery, table."""
        f = day_features(sc, c, hist)
        allowed, _ = allowed_arms(f, c, self.cfg)
        out = {}
        for a in allowed:
            table = self.rm.chance_table(f, a)
            chance = float((belief * table).sum())
            out[a] = (self.rm.expected_reward(f, a, belief, table), chance, table)
        return f, out

    def after(self, f, c, a, table, belief):
        """Tomorrow's counters and belief on the path where today's attempt failed, or None if over."""
        nxt = next_counters(c, a, False, self.grace_days)
        if episode_ends(f, a, False, nxt["t"]):
            return None
        return nxt, self.rm.update(belief, table)

    # ------------------------------------------------------------ policies
    def myopic_arm(self, sc, c, belief, hist):
        f, out = self.options(sc, c, belief, hist)
        return pick({a: v[0] for a, v in out.items()})

    def value(self, sc, c, belief, hist, chooser):
        """Exact expected total reward from (c, belief) onward, following `chooser` each day."""
        total, alive = 0.0, 1.0
        while True:
            f, out = self.options(sc, c, belief, hist)
            a = chooser(sc, c, belief, hist, f, out)
            r, chance, table = out[a]
            total += alive * r
            nxt = self.after(f, c, a, table, belief)
            if nxt is None:
                return total
            alive *= 1.0 - chance
            c, belief = nxt

    def _myopic_chooser(self, sc, c, belief, hist, f, out):
        return pick({a: v[0] for a, v in out.items()})

    def rollout_values(self, sc, c, belief, hist):
        """Q value of each allowed arm today: reward plus the myopic oracle's value from tomorrow."""
        f, out = self.options(sc, c, belief, hist)
        q = {}
        for a, (r, chance, table) in out.items():
            nxt = self.after(f, c, a, table, belief)
            q[a] = r if nxt is None else r + (1.0 - chance) * self.value(sc, *nxt, hist, self._myopic_chooser)
        return q

    def _rollout_chooser(self, sc, c, belief, hist, f, out):
        return pick(self.rollout_values(sc, c, belief, hist))

    def rollout_arm(self, sc, c, belief, hist):
        return pick(self.rollout_values(sc, c, belief, hist))

    # ------------------------------------------------------------ exact (informed only)
    def exact_value(self, sc, c, onehot, hist, memo):
        """Optimal expected total reward when the true cause and type are known (onehot belief):
        chances then depend only on the counters, so dynamic programming over counters is exact."""
        key = (c["t"], c["attempts"], c["last_attempt_day"],
               tuple(d for d in c["email_days"] if d >= c["t"] - 7), c["cutoff_day"], c["grace_used"],
               c["prompts_sent"], c["escalations"], c["discount_used_12m"], c["debit_pending"])
        if key in memo:
            return memo[key]
        f, out = self.options(sc, c, onehot, hist)
        best = -np.inf
        for a, (r, chance, table) in out.items():
            nxt = next_counters(c, a, False, self.grace_days)
            v = r
            if not episode_ends(f, a, False, nxt["t"]):
                v += (1.0 - chance) * self.exact_value(sc, nxt, onehot, hist, memo)
            best = max(best, v)
        memo[key] = best
        return best


# ------------------------------------------------------------ helpers for a scenario
def start(cfg, gen, rm, seed):
    """A fresh episode, its counters, the visible belief and the informed (onehot) belief."""
    ep = Episode(cfg, gen, rm, seed)
    onehot = np.zeros((6, 4))
    onehot[ep.cause_i, ep.type_i] = 1.0
    return ep, dict(ep.state), ep.belief.copy(), onehot


def play(cfg, gen, rm, planner, seed, kind):
    """Play one episode through the real engine (real coins) with the myopic or rollout planner,
    on visible information. Returns (total reward, recovered, arms used, money arrival day)."""
    ep = Episode(cfg, gen, rm, seed)
    choose = planner.myopic_arm if kind == "myopic" else planner.rollout_arm
    while not ep.done:
        a = choose(ep.sc, dict(ep.state), ep.belief, ep.hist)
        ep.step(a)
    last = ep.history[-1]
    arrival = last["day"] + (1 if last["arm"] == 2 else 0) if ep.recovered else None
    return sum(r["reward"] for r in ep.history), ep.recovered, [r["arm"] for r in ep.history], arrival


# ------------------------------------------------------------ worker functions (process pool)
_W = {}


def _init():
    cfg = load("config/simulator.yaml")
    rm = RewardModel(cfg)
    _W.update(cfg=cfg, gen=Generator(cfg), rm=rm, pl=Planner(cfg, rm))


def _play_chunk(args):
    seeds, kind = args
    w = _W
    return [play(w["cfg"], w["gen"], w["rm"], w["pl"], s, kind) for s in seeds]


def _values_chunk(seeds):
    """Exact expected totals from day 0 for myopic and rollout, visible and informed."""
    w = _W
    pl, out = w["pl"], []
    for s in seeds:
        ep, c, vis, oh = start(w["cfg"], w["gen"], w["rm"], s)
        row = {}
        for info, b in (("visible", vis), ("informed", oh)):
            row[f"myopic_{info}"] = pl.value(ep.sc, c, b, ep.hist, pl._myopic_chooser)
            row[f"rollout_{info}"] = pl.value(ep.sc, c, b, ep.hist, pl._rollout_chooser)
        out.append(row)
    return out


def _exact_chunk(seeds):
    w = _W
    pl, out = w["pl"], []
    for s in seeds:
        ep, c, vis, oh = start(w["cfg"], w["gen"], w["rm"], s)
        t0 = time.time()
        memo = {}
        v = pl.exact_value(ep.sc, c, oh, ep.hist, memo)
        out.append({"exact_informed": v, "states": len(memo), "seconds": time.time() - t0,
                    "rollout_informed": pl.value(ep.sc, c, oh, ep.hist, pl._rollout_chooser),
                    "myopic_informed": pl.value(ep.sc, c, oh, ep.hist, pl._myopic_chooser)})
    return out


def run_pool(fn, jobs, workers):
    if workers <= 1:
        _init()
        return [fn(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        return list(ex.map(fn, jobs))


def chunks(seq, k):
    seq = list(seq)
    return [seq[i:i + k] for i in range(0, len(seq), k)]


# ------------------------------------------------------------ report
def feasibility(cfg, cap_seconds=120):
    _init()
    w, pl = _W, _W["pl"]
    ts = cfg["seeds"]["test_set"]["start"]

    class Stop(Exception):
        pass
    orig = pl.options
    for s in (ts, ts + 1):
        ep, c, vis, oh = start(w["cfg"], w["gen"], w["rm"], s)
        memo, t0 = {}, time.time()

        def capped(*a, **k):
            if time.time() - t0 > cap_seconds:
                raise Stop
            return orig(*a, **k)
        pl.options = capped
        try:
            v = pl.exact_value(ep.sc, c, oh, ep.hist, memo)
            print(f"  seed {s}: exact value {v:.3f}, {len(memo):,} states, {time.time() - t0:.0f} s")
        except Stop:
            print(f"  seed {s}: not finished in {cap_seconds} s; {len(memo):,} states solved so far")
        pl.options = orig


def main(n=None, workers=None):
    from .reward import ARMS
    cfg = load("config/simulator.yaml")
    ts = cfg["seeds"]["test_set"]
    n = n or ts["count"]
    workers = workers or os.cpu_count() or 1
    seeds = list(range(ts["start"], ts["start"] + n))
    print(f"Phase 3 Stage E: lookahead oracle on {n:,} test scenarios ({workers} worker processes)\n")

    res = {}
    for kind in ("myopic", "rollout"):
        t0 = time.time()
        print(f"  playing the {kind} oracle ...", flush=True)
        parts = run_pool(_play_chunk, [(c, kind) for c in chunks(seeds, 250)], workers)
        res[kind] = [x for p in parts for x in p]
        print(f"    done in {time.time() - t0:.0f} s", flush=True)

    # T6: 10 chunks of 3,000 (fewer when n is smaller)
    size = 3000
    rew = {k: np.array([x[0] for x in v]) for k, v in res.items()}
    groups = chunks(range(n), size)
    print("\nT6 Mean episode reward per chunk of 3,000 (rollout must be at least the myopic oracle in every chunk)")
    ok = True
    for i, g in enumerate(groups, 1):
        m, r = rew["myopic"][g].mean(), rew["rollout"][g].mean()
        d = rew["rollout"][g] - rew["myopic"][g]
        ok &= r >= m
        print(f"  chunk {i:2d}: myopic {m:.3f}, rollout {r:.3f}, difference {r - m:+.3f} (se {d.std() / np.sqrt(len(g)):.3f})")
    d = rew["rollout"] - rew["myopic"]
    verdict = "PASS" if ok else "FAIL"
    if n < ts["count"]:
        verdict += " (preview only; the verdict needs all 30,000)"
    print(f"  all: myopic {rew['myopic'].mean():.3f}, rollout {rew['rollout'].mean():.3f}, "
          f"difference {d.mean():+.3f} (se {d.std() / np.sqrt(n):.3f})  ->  {verdict}\n")

    print("Recovery, timing and arm use (real engine, real coins)")
    for kind, rows in res.items():
        rec = np.mean([x[1] for x in rows])
        arr = np.array([x[3] for x in rows if x[1]])
        arms = np.bincount([a for x in rows for a in x[2]], minlength=9)[1:]
        grace_eps = np.mean([5 in x[2] for x in rows])
        print(f"  {kind:8s} recovered {rec:.3f}; recoveries within 10 days {np.mean(arr <= 10):.3f}; "
              f"grace used in {grace_eps:.1%} of episodes")
        print("           arm share: " + ", ".join(f"{ARMS[a]} {c / arms.sum():.3f}" for a, c in zip(ARMS, arms)))

    m = min(n, 3000)
    t0 = time.time()
    print(f"\nExact expected value from day 0, first {m:,} test scenarios (no coin noise) ...", flush=True)
    vals = [x for p in run_pool(_values_chunk, chunks(seeds[:m], 100), workers) for x in p]
    print(f"    done in {time.time() - t0:.0f} s")
    keys = ["myopic_visible", "rollout_visible", "myopic_informed", "rollout_informed"]
    mean = {k: float(np.mean([v[k] for v in vals])) for k in keys}
    for k in keys:
        print(f"  {k:17s} {mean[k]:.3f} bills per episode")
    plan_gap = np.array([v["rollout_visible"] - v["myopic_visible"] for v in vals])
    info_gap = np.array([v["rollout_informed"] - v["rollout_visible"] for v in vals])
    print(f"  planning gain (rollout minus myopic, visible): {plan_gap.mean():+.3f} "
          f"({plan_gap.mean() / mean['myopic_visible']:.1%}); scenarios where rollout is lower: {(plan_gap < -1e-9).mean():.1%}")
    print(f"  value of perfect diagnosis (informed minus visible, rollout): {info_gap.mean():+.3f} "
          f"({info_gap.mean() / mean['rollout_visible']:.1%})")


if __name__ == "__main__":
    if "--feasibility" in sys.argv:
        print("Exact planning feasibility test (true cause and type known), 120 s cap per scenario:")
        feasibility(load("config/simulator.yaml"))
    else:
        args = [a for a in sys.argv[1:] if a.isdigit()]
        main(int(args[0]) if args else None)
