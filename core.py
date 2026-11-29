"""
Shared swarm + gate core.

This is the piece both paths stand on — and the kernel of the OpenClaw
"swarm-as-a-service" idea (#9). Two rules it enforces:

  1. The gate is deterministic and blocks. Nothing is kept unless the gate
     passes it. Agent self-reports never count.
  2. Candidates are pruned/validated *before* any expensive step. Here the
     "proposer" is a cheap stand-in for a swarm of LLM agents; swap it for
     real agents later without touching the gate or the runner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class GateResult:
    passed: bool
    score: float            # higher = better; only meaningful when passed
    audit: dict             # per-check detail, so every verdict is explainable


class Gate(Protocol):
    def evaluate(self, candidate: Any) -> GateResult: ...


@dataclass
class Survivor:
    score: float
    candidate: Any
    audit: dict


@dataclass
class SwarmRunner:
    """Generic generate-and-gate loop.

    proposer:   iteration index -> candidate (stand-in for the agent swarm)
    gate:       deterministic scorer that blocks
    is_valid:   cheap pre-check run BEFORE the gate (the cost-control step)
    """
    proposer: Callable[[int], Any]
    gate: Gate
    n_iterations: int = 500
    keep_top: int = 5
    is_valid: Callable[[Any], bool] = lambda c: True

    stats: dict = field(default_factory=lambda: {"proposed": 0, "pruned": 0, "gated": 0, "passed": 0})

    def run(self) -> list[Survivor]:
        survivors: list[Survivor] = []
        for i in range(self.n_iterations):
            cand = self.proposer(i)
            self.stats["proposed"] += 1
            if not self.is_valid(cand):          # prune before the gate runs
                self.stats["pruned"] += 1
                continue
            self.stats["gated"] += 1
            res = self.gate.evaluate(cand)
            if res.passed:
                self.stats["passed"] += 1
                survivors.append(Survivor(res.score, cand, res.audit))
        survivors.sort(key=lambda s: s.score, reverse=True)
        return survivors[: self.keep_top]
