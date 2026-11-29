"""Run Path A and Path B on the SAME synthetic mean-reverting series.
Replace make_synthetic_data() with your real VPS series (z from the storage-curve
state writer, forward returns, and your known/historical hedge actions).
    python3 compare.py
"""
from __future__ import annotations

import numpy as np

from core import SwarmRunner
import path_a_rules as A
import path_b_search as B

SEED = 7
N_WEEKS = 300


def make_synthetic_data(rng: np.random.Generator):
    # Price with a storage-curve-ish drift + noise; z = rolling standardized price.
    shock = rng.normal(0, 1, N_WEEKS).cumsum() * 0.15
    price = 3.0 + shock + rng.normal(0, 0.25, N_WEEKS)
    z = (price - price.mean()) / price.std()
    mom = np.concatenate([[0.0], np.diff(price)])          # 1-week momentum
    mom = (mom - mom.mean()) / (mom.std() + 1e-9)

    # Ground-truth hedge ladder for Path A labels (what the swarm should recover):
    # add tranches at +1.0 / +1.5 / +2.0 sigma, sizes ~1/3 each, small label noise.
    truth = A.RuleEngine(rungs=(
        A.RuleModule("t1", 1.0, 0.33),
        A.RuleModule("t2", 1.5, 0.33),
        A.RuleModule("t3", 2.0, 0.34),
    ))
    known_actions, _ = truth.decisions(z)
    known_actions = np.clip(known_actions + rng.normal(0, 0.02, N_WEEKS), 0, 1)

    # Forward returns for Path B: weak, regime-dependent link to z (so naive fits
    # look great in-sample and fall apart out-of-sample).
    regime = np.where(np.arange(N_WEEKS) < N_WEEKS // 2, 1.0, -0.6)
    fwd_ret = 0.004 * regime * z + rng.normal(0, 0.03, N_WEEKS)

    return z, mom, fwd_ret, known_actions


def run_path_a(z, known_actions):
    rng = np.random.default_rng(SEED)
    gate = A.LabelMatchGate(zs=z, known_actions=known_actions, tolerance=0.1, min_match_rate=0.90)
    # cheap pre-check: reject degenerate ladders before the gate runs
    is_valid = lambda e: sum(r.size for r in e.rungs) <= 1.2
    runner = SwarmRunner(proposer=A.make_proposer(rng), gate=gate,
                         n_iterations=2000, keep_top=3, is_valid=is_valid)
    return runner.run(), runner.stats


def run_path_b(z, mom, fwd_ret):
    rng = np.random.default_rng(SEED)
    gate = B.WalkForwardGate(z=z, mom=mom, fwd_ret=fwd_ret, n_folds=4,
                             min_sharpe=0.5, max_overfit_gap=0.75, min_consistency=0.75)
    runner = SwarmRunner(proposer=B.make_proposer(rng), gate=gate,
                         n_iterations=2000, keep_top=3)
    return runner.run(), runner.stats


def main():
    rng = np.random.default_rng(SEED)
    z, mom, fwd_ret, known_actions = make_synthetic_data(rng)

    a_survivors, a_stats = run_path_a(z, known_actions)
    b_survivors, b_stats = run_path_b(z, mom, fwd_ret)

    print("=" * 66)
    print("PATH A — deterministic hedge-rule engine")
    print("gate: match known decisions >=90% AND 100% explainable")
    print(f"funnel: {a_stats}")
    if a_survivors:
        best = a_survivors[0]
        print(f"best match_rate: {best.score:.3f}  explainable: {best.audit['explainable']}")
        print("recovered ladder:")
        for name, thr, size in best.audit["rungs"]:
            print(f"   {name}: fire at +{thr:.2f} sigma, add {size:.2f}")
    else:
        print("no rule set cleared the gate")

    print("=" * 66)
    print("PATH B — signal search, walk-forward + overfit penalty")
    print("gate: in-sample AND OOS Sharpe >=0.5, |gap| <=0.75, 75%+ folds positive")
    print(f"funnel: {b_stats}")
    if b_survivors:
        best = b_survivors[0]
        a = best.audit
        print(f"best OOS Sharpe: {a['oos_sharpe']}  (in-sample {a['in_sample_sharpe']}, "
              f"gap {a['overfit_gap']}, consistency {a['oos_consistency']})")
        print(f"config: {a['config']}")
    else:
        print("no signal cleared the gate  ->  honest null result: no durable edge found")

    print("=" * 66)
    print("READ-OUT")
    print(f"  Path A kept {len(a_survivors)} rule set(s); every action is rule-traceable.")
    print(f"  Path B kept {len(b_survivors)} signal(s) after the overfit gate "
          f"(from {b_stats['passed']} that passed, {b_stats['gated']} tested).")


if __name__ == "__main__":
    main()
