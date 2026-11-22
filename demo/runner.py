"""The live demo (decision 72): a cohort of failed renewals, advanced one simulated day at a time.

    demo = Demo(world="B")
    demo.advance()          # one day for every open payment
    demo.run_to_end()       # until every payment is recovered or lost
    demo.reset()            # a new database, back to day 0

The state is a pure function of (world, cohort, day), so a reset and replay always rebuilds it.
Cohort (decision 79, assumptions): seeds from 20,000,000; 10 new failures a day for 30 days.
"""
import os
import time
from collections import Counter

from . import gateway
from .paths import DATA, enter_simulator
from .pipeline import Layer5, decide
from .store import Store
from .world import load_world

SEED_START, PER_DAY, ARRIVAL_DAYS = 20_000_000, 10, 30


class Demo:
    def __init__(self, world="B", per_day=PER_DAY, arrival_days=ARRIVAL_DAYS, db_path=None):
        enter_simulator()
        self.world = load_world(world)
        self.l5 = Layer5()
        self.per_day, self.arrival_days = per_day, arrival_days
        self.db_path = db_path or os.path.join(DATA, f"demo_world_{self.world.name}.sqlite")
        self.reset()

    # ---------------------------------------------------------------- lifecycle
    def reset(self):
        if getattr(self, "store", None) is not None:
            self.store.close()                     # Windows: the file must be closed before it is replaced
        self.store = Store(self.db_path)
        self.day = 0
        self.episodes, self.payments = {}, {}
        self.last_day_seconds = None
        self.store.put_meta(world=self.world.name, policy_version=self.world.policy_version, seed_start=SEED_START,
                            per_day=self.per_day, arrival_days=self.arrival_days, day=0)
        self.store.commit()

    @property
    def finished(self):
        return self.day >= self.arrival_days and not self.episodes

    def run_to_end(self):
        while not self.finished:
            self.advance()

    # ---------------------------------------------------------------- one simulated day
    def advance(self):
        if self.finished:
            return self.summary()
        from sim.engine import Episode
        w, d, st = self.world, self.day, self.store
        t0 = time.perf_counter()
        arrivals = 0
        if d < self.arrival_days:
            for i in range(self.per_day):
                seed = SEED_START + d * self.per_day + i
                ep = Episode(w.cfg, w.gen, w.rm, seed)
                pay = gateway.failed_payment(seed, ep.sc, d)
                pid = pay["id"]
                st.add_payment(pid, seed, d, ep.sc["method"], ep.sc["bill"], ep.sc["plan"], pay["error_reason"])
                st.add_event(d, pid, "payment_failed", pay)
                self.episodes[pid] = ep
                self.payments[pid] = {"seed": seed, "bill": ep.sc["bill"], "attempt": 0}
                arrivals += 1
        actions = Counter()
        for pid in sorted(self.episodes):
            ep, p = self.episodes[pid], self.payments[pid]
            rec, words, out, obs = decide(w, ep, self.l5)        # layers 1 to 5, then the engine's outcome
            rj = rec.to_json()
            st.add_decision(pid, d, rj, words)
            if rj["chosen_arm"] in (1, 2):
                p["attempt"] += 1
            for kind, body in gateway.execute(rj["chosen_arm_name"], pid, p["seed"], p["attempt"], p["bill"],
                                              out["recovered"], words, d):
                st.add_event(d, pid, kind, body)
            st.add_outcome(rj["decision_id"], out["reward"], out["recovered"], d)
            st.add_reward(pid, out["reward"])
            actions[rj["chosen_arm_name"]] += 1
            if out["done"]:
                status = "recovered" if out["recovered"] else "lost"
                st.close_payment(pid, status, d)
                if status == "lost":
                    st.add_event(d, pid, "access_cut", {"payment_id": pid, "day": d})
                del self.episodes[pid]
        tot = st.q("SELECT status, COUNT(*) n, COALESCE(SUM(bill), 0) rupees FROM payments GROUP BY status")
        by = {r["status"]: r for r in tot}
        g = lambda s, k: by[s][k] if s in by else 0
        reward = st.q("SELECT COALESCE(SUM(total_reward), 0) r FROM payments")[0]["r"]
        st.add_daily({"day": d, "arrivals": arrivals, "decisions": sum(actions.values()), "open": g("open", "n"),
                      "recovered": g("recovered", "n"), "lost": g("lost", "n"), "at_risk_rupees": g("open", "rupees"),
                      "recovered_rupees": g("recovered", "rupees"), "lost_rupees": g("lost", "rupees"),
                      "reward_bills": reward, "actions": __import__("json").dumps(dict(sorted(actions.items())))})
        self.day = d + 1
        self.last_day_seconds = time.perf_counter() - t0          # report only; kept out of the database
        st.put_meta(day=self.day)
        st.commit()
        return self.summary()

    def summary(self):
        s = self.store.q("SELECT COUNT(*) n, SUM(status='open') open, SUM(status='recovered') recovered, "
                         "SUM(status='lost') lost, COALESCE(SUM(total_reward), 0) reward FROM payments")[0]
        n = s["n"] or 0
        return {"world": self.world.name, "day": self.day, "finished": self.finished, "payments": n,
                "open": s["open"] or 0, "recovered": s["recovered"] or 0, "lost": s["lost"] or 0,
                "mean_reward_bills": (s["reward"] / n) if n else 0.0,
                "decisions": self.store.q("SELECT COUNT(*) n FROM audit_records")[0]["n"]}
