"""
Path A (#1): deterministic hedge-rule engine.

The swarm proposes rule modules (sigma thresholds + tranche sizes). The gate
keeps a rule set only if it (a) reproduces known/labeled hedge decisions above
a threshold AND (b) is 100% explainable — every nonzero action traces to a
named rule that fired. That second condition is what makes it board-defensible.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from core import Gate, GateResult


@dataclass(frozen=True)
class RuleModule:
    """One ladder rung: when z crosses `threshold` (in sigma), add `size` to
    the cumulative hedge, up to 1.0 total."""
    name: str
    threshold: float
    size: float


@dataclass
class RuleEngine:
    """Composes rungs into a decision per observation, with an audit trail."""
    rungs: tuple[RuleModule, ...]

    def decide(self, z: float) -> tuple[float, list[str]]:
        hedge = 0.0
        fired: list[str] = []
        for r in sorted(self.rungs, key=lambda r: r.threshold):
            if z >= r.threshold:
                hedge = min(1.0, hedge + r.size)
                fired.append(r.name)
        return hedge, fired

    def decisions(self, zs: np.ndarray):
        out = [self.decide(float(z)) for z in zs]
        actions = np.array([a for a, _ in out])
        fired = [f for _, f in out]
        return actions, fired


@dataclass
class LabelMatchGate(Gate):
    """Deterministic gate: match known decisions within tolerance, and require
    full explainability (no nonzero action without a fired rule)."""
    zs: np.ndarray
    known_actions: np.ndarray     # ground-truth hedge fraction per observation
    tolerance: float = 0.1        # per-observation match band
    min_match_rate: float = 0.90  # must match at least this share

    def evaluate(self, engine: RuleEngine) -> GateResult:
        actions, fired = engine.decisions(self.zs)
        within = np.abs(actions - self.known_actions) <= self.tolerance
        match_rate = float(within.mean())
        # explainability: any nonzero action must have at least one rule fire
        unexplained = int(np.sum([(a > 0) and (len(f) == 0) for a, f in zip(actions, fired)]))
        explainable = unexplained == 0
        passed = bool(match_rate >= self.min_match_rate and explainable)
        return GateResult(
            passed=passed,
            score=match_rate,
            audit={
                "match_rate": round(match_rate, 4),
                "explainable": explainable,
                "unexplained_actions": unexplained,
                "rungs": [(r.name, r.threshold, r.size) for r in engine.rungs],
            },
        )


def make_proposer(rng: np.random.Generator):
    """Stand-in for the swarm: mutates a 3-rung ladder around the seed
    (+1.0 / +1.5 / +2.0 sigma)."""
    def proposer(i: int) -> RuleEngine:
        thresholds = np.sort(rng.uniform(0.5, 2.5, size=3))
        sizes = rng.uniform(0.2, 0.45, size=3)
        rungs = tuple(
            RuleModule(name=f"tranche_{k+1}", threshold=float(t), size=float(s))
            for k, (t, s) in enumerate(zip(thresholds, sizes))
        )
        return RuleEngine(rungs=rungs)
    return proposer
