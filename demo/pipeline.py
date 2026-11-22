"""One decision through the pipeline (layers 1 to 5 plus the outcome). Shared by the live runner and
the parity checks, so the checks test the code the dashboard runs.

    rec, words, out = decide(world, episode, l5)

Steps: observe (Layer 1 features, Layer 2 probabilities, masks), build_record (Layer 4 choice and the
frozen audit record), Layer 5 render from the record, step (the engine decides the outcome; it raises
on a masked action), resolve the outcome once.
"""
from .paths import enter_simulator


class Layer5:
    def __init__(self):
        enter_simulator()
        from sim.config import load
        from sim.layer5 import PhraseBank, load_phrases, render
        from sim.layer5_facts import load_l5
        self.cfg, self.l5, self.pb, self._render = load("config/simulator.yaml"), load_l5(), PhraseBank(load_phrases()), render

    def render(self, record_json):
        return self._render(record_json, self.cfg, self.l5, self.pb)


def decide(world, ep, l5=None):
    from sim.audit import build_record
    obs = ep.observe()
    seed = ep.sc["seed"]
    arm, z, rec = build_record(world.learner, obs, seed, world.policy_version, bonus_applied=0.0)
    words = l5.render(rec.to_json()) if l5 is not None else None   # Layer 5 reads the decision only
    out = ep.step(arm)                                              # raises if arm is masked (S2)
    rec.resolve(out["reward"], out["recovered"], obs["day"])
    return rec, words, out, obs
