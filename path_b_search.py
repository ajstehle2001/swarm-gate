"""
Path B (#6): signal search with a walk-forward, overfit-penalized gate.

The swarm proposes signal configs (how to turn features into a position). The
gate splits the series into sequential folds, scores out-of-sample, and REJECTS
any config whose in-sample result wildly exceeds its out-of-sample result. This
is the discipline the last two prediction attempts lacked: the gate's job is to
reject the curve-fit winner a human would fall in love with.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from core import Gate, GateResult


@dataclass(frozen=True)
class SignalCandidate:
    """position = clip(w_z * z + w_mom * momentum, -1, 1), entered when
    |signal| exceeds `entry`."""
    w_z: float
    w_mom: float
    entry: float

    def positions(self, z: np.ndarray, mom: np.ndarray) -> np.ndarray:
        raw = self.w_z * z + self.w_mom * mom
        pos = np.clip(raw, -1.0, 1.0)
        pos[np.abs(raw) < self.entry] = 0.0
        return pos


def _sharpe(returns: np.ndarray, ann: float = 52.0) -> float:
    """Annualized Sharpe. `ann` = periods per year (52 for weekly, 13 for
    4-week). NOTE: on OVERLAPPING returns this is a RANKING SCORE, not a
    tradable Sharpe -- overlap makes consecutive rows dependent. The tradable
    number comes from the non-overlapping sampler (non-overlapping sampling)."""
    if returns.size == 0 or returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(ann))


@dataclass
class WalkForwardGate(Gate):
    """Adversarial gate: a real edge shows up in-sample AND survives out-of-sample
    AND is consistent across folds. Requiring all three keeps random configs out —
    so if nothing passes, that is an honest 'no durable edge', not a gate bug."""
    z: np.ndarray
    mom: np.ndarray
    fwd_ret: np.ndarray        # next-period return per observation
    n_folds: int = 4
    min_sharpe: float = 0.5        # floor the signal must clear BOTH in-sample and OOS
    max_overfit_gap: float = 0.75  # reject if |in-sample Sharpe - OOS Sharpe| exceeds this
    min_consistency: float = 0.75  # share of OOS folds that must be positive
    ann: float = 52.0              # periods/year for annualization (13 for 4-week returns)

    def evaluate(self, cand: SignalCandidate) -> GateResult:
        idx = np.arange(self.z.size)
        if self.z.size < 2 * self.n_folds:
            raise ValueError(f"need >= {2 * self.n_folds} rows for {self.n_folds} folds, got {self.z.size}")
        folds = np.array_split(idx, self.n_folds)
        is_sharpes, oos_sharpes = [], []
        for f in range(1, self.n_folds):            # walk forward: train < test
            train = np.concatenate(folds[:f])
            test = folds[f]
            pos_tr = cand.positions(self.z[train], self.mom[train])
            pos_te = cand.positions(self.z[test], self.mom[test])
            is_sharpes.append(_sharpe(pos_tr * self.fwd_ret[train], self.ann))
            oos_sharpes.append(_sharpe(pos_te * self.fwd_ret[test], self.ann))
        is_s = float(np.mean(is_sharpes))
        oos_s = float(np.mean(oos_sharpes))
        gap = abs(is_s - oos_s)
        consistency = float(np.mean([s > 0 for s in oos_sharpes]))
        passed = bool(
            oos_s >= self.min_sharpe
            and is_s >= self.min_sharpe          # must work in-sample too (kills OOS-luck)
            and gap <= self.max_overfit_gap      # and be stable between the two
            and consistency >= self.min_consistency
        )
        return GateResult(
            passed=passed,
            score=oos_s,
            audit={
                "in_sample_sharpe": round(is_s, 3),
                "oos_sharpe": round(oos_s, 3),
                "overfit_gap": round(gap, 3),
                "oos_consistency": round(consistency, 3),
                "config": {"w_z": cand.w_z, "w_mom": cand.w_mom, "entry": cand.entry},
            },
        )


def make_proposer(rng: np.random.Generator):
    """Stand-in for the swarm: random signal configs."""
    def proposer(i: int) -> SignalCandidate:
        return SignalCandidate(
            w_z=float(rng.uniform(-1.5, 1.5)),
            w_mom=float(rng.uniform(-1.5, 1.5)),
            entry=float(rng.uniform(0.0, 0.8)),
        )
    return proposer
