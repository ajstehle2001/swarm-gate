"""Null-baseline test for Path B: is the best surviving signal real, or just
the luckiest of 2,000 random tries? Run AFTER compare.py.
    python3 null_test.py
"""
from __future__ import annotations

import numpy as np

from compare import make_synthetic_data, SEED
from null_baseline import permutation_pvalue

GATE = dict(n_folds=4, min_sharpe=0.5, max_overfit_gap=0.75, min_consistency=0.75)
N_PERM = 200


def main():
    z, mom, fwd_ret, _ = make_synthetic_data(np.random.default_rng(SEED))
    observed, null, pval = permutation_pvalue(
        z, mom, fwd_ret, n_configs=2000, n_perm=N_PERM, seed=SEED, gate_kwargs=GATE
    )

    print("=" * 66)
    print("PATH B — null-baseline (permutation) test")
    print(f"observed best OOS Sharpe (real data): {observed:.3f}")
    print(f"null best OOS Sharpe (shuffled): mean {null.mean():.3f}, "
          f"95th pct {np.percentile(null, 95):.3f}, max {null.max():.3f}")
    print(f"p-value: {pval:.3f}  ({N_PERM} permutations)")
    if pval <= 0.05:
        print("verdict: unlikely to be luck (p<=0.05) -> candidate worth real validation")
    else:
        print("verdict: consistent with luck (p>0.05) -> treat as NO durable edge")


if __name__ == "__main__":
    main()
