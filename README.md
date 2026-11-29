# swarm-gate

Cheap agents propose candidates; a deterministic **gate** keeps only what
survives a fixed battery of statistical tests. The gate — not the agents —
is the asset. Nothing an agent produces is trusted until it passes the gate.

## The diagnostic chain

A candidate must survive every stage, in order; each stage can only reject:

1. **Walk-forward gate** — scored only on data it never saw while fitting.
2. **Overfit penalty** — extra free parameters must earn their keep.
3. **Block-permutation null** — significance vs. a shuffled baseline that
   respects autocorrelation from overlapping returns.
4. **Leak check** — placebo and lagged variants must fail; if they pass,
   the signal was look-ahead.
5. **Honest measure** — reported on non-overlapping returns, net of costs.
6. **Regime / concentration** — the edge must hold across periods, not one
   lucky window.

Significance is not magnitude; a permutation test cannot detect leakage;
selection bias and wrong annualization inflate Sharpe.

## Files

- core.py — SwarmRunner, the Gate contract, pre-prune of invalid proposals
- path_a_rules.py — deterministic rule-engine path with a label-match gate
- path_b_search.py — signal-search path: walk-forward gate, cost-aware Sharpe
- null_baseline.py — block-permutation p-values for overlapping returns
- compare.py — runs both paths on a synthetic series, side by side
- null_test.py — permutation null on the synthetic candidate
- leak_check.py — placebo and lagged variants must fail (leak detector)
- honest_edge.py — overlapping vs non-overlapping Sharpe, net of costs
- regime_check.py — the edge must hold across sub-periods, not one window

## Run the demo

    pip install -r requirements.txt
    python compare.py
    python null_test.py
    python leak_check.py
    python honest_edge.py
    python regime_check.py

## Scope

Runs on synthetic data by design — it demonstrates the method, not a tradable
signal. Every stage of the chain runs here on synthetic data: the
proposer/gate (compare.py), the block-permutation null (null_test.py), and the
leak, honest-measure and regime checks. The same chain is applied to private
data in separate, non-public work.

## License

MIT
