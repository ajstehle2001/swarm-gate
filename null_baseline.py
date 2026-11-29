"""
Null-baseline (permutation) test for Path B.

Honest answer to the open question: could the best surviving signal have arisen
by luck from searching 2,000 random configs? We FIX the candidate set, then
shuffle the forward returns many times. Each shuffle destroys any real
z/momentum -> return relationship, so the best OOS Sharpe achievable on shuffled
data shows what pure luck + search looks like. If the real best beats that null
distribution (low p-value), the edge is unlikely to be a search artifact.

Vectorized: positions for all configs are computed once as a (C, T) matrix, so
each permutation is a couple of numpy ops instead of a Python loop over configs.

Caveat: a plain shuffle also destroys time-series autocorrelation. For a
production test on real data, use a block/stationary bootstrap instead to
preserve it. This simple permutation is a first-pass, order-of-magnitude check.
"""
from __future__ import annotations

import numpy as np

from path_b_search import make_proposer


def _positions_matrix(configs, z, mom):
    """(C, T) position matrix: clip(w_z*z + w_mom*mom, -1, 1), zeroed below entry."""
    w_z = np.array([c.w_z for c in configs])[:, None]
    w_mom = np.array([c.w_mom for c in configs])[:, None]
    entry = np.array([c.entry for c in configs])[:, None]
    raw = w_z * z[None, :] + w_mom * mom[None, :]
    pos = np.clip(raw, -1.0, 1.0)
    pos[np.abs(raw) < entry] = 0.0
    return pos


def _best_oos(pos, fwd_ret, folds, ann=52.0):
    """Best OOS Sharpe over all configs: mean of per-test-fold Sharpe per config,
    then the max across configs. Mirrors WalkForwardGate's walk-forward OOS.
    `ann` = periods/year (52 weekly, 13 for 4-week); cancels in the p-value but
    keeps the reported magnitude consistent with the gate."""
    oos = np.zeros(pos.shape[0])
    n = 0
    for f in range(1, len(folds)):
        test = folds[f]
        r = pos[:, test] * fwd_ret[test][None, :]      # (C, n_test)
        mean, std = r.mean(axis=1), r.std(axis=1)
        sharpe = np.zeros_like(mean)
        np.divide(mean, std, out=sharpe, where=std > 0)  # 0 where std == 0, no warning
        oos += sharpe * np.sqrt(ann)
        n += 1
    return (oos / n).max()


def _permute(x, block_len, rng):
    """block_len<=1: plain element shuffle (breaks ALL structure).
    block_len>1: reorder contiguous blocks, so within-block autocorrelation is
    PRESERVED in the null -- the correct null for overlapping/autocorrelated
    returns, where a plain shuffle would make a nothing-signal look significant."""
    if block_len <= 1:
        y = x.copy()
        rng.shuffle(y)
        return y
    T = len(x)
    nb = int(np.ceil(T / block_len))
    starts = np.arange(nb) * block_len
    order = rng.permutation(nb)
    return np.concatenate([x[s:s + block_len] for s in starts[order]])[:T]


def permutation_pvalue(z, mom, fwd_ret, n_configs=2000, n_perm=200, seed=7,
                       gate_kwargs=None, block_len=1):
    """Returns (observed_best, null_distribution, p_value).

    observed_best: best OOS Sharpe over all configs on the REAL data
    null:          best OOS Sharpe over the SAME configs on each shuffled target
    p_value:       (# null >= observed + 1) / (n_perm + 1)  -- +1 is the standard
                   small-sample correction so p is never exactly 0
    block_len:     1 = element shuffle; >1 = block permutation that keeps
                   fwd_ret autocorrelation (use >= the return horizon).
    """
    gate_kwargs = gate_kwargs or {}
    n_folds = gate_kwargs.get("n_folds", 4)
    ann = gate_kwargs.get("ann", 52.0)                       # match the gate's annualization
    proposer = make_proposer(np.random.default_rng(seed))   # ONE rng, advanced per draw
    configs = [proposer(i) for i in range(n_configs)]        # -> n_configs DISTINCT configs
    pos = _positions_matrix(configs, z, mom)
    folds = np.array_split(np.arange(z.size), n_folds)

    observed = _best_oos(pos, fwd_ret, folds, ann)

    perm_rng = np.random.default_rng(seed + 1)
    null = np.empty(n_perm)
    for k in range(n_perm):
        null[k] = _best_oos(pos, _permute(fwd_ret, block_len, perm_rng), folds, ann)

    pval = float((np.sum(null >= observed) + 1) / (n_perm + 1))
    return observed, null, pval
