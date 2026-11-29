"""Regime / concentration: an edge must hold across periods, not rest on
one lucky window.

We split the sample into equal blocks, measure the signal's PnL in each,
and report how concentrated the total is. If one block carries almost all
of it, the 'edge' is a regime artifact, not a repeatable signal.
Synthetic data; numpy only.
"""
import numpy as np

ANN = 52.0
BLOCKS = 5


def _series(n=1040, beta=0.22, seed=7):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    fwd = -beta * z + rng.standard_normal(n)
    return z, fwd


def _sharpe(r):
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return 0.0 if sd == 0 else (r.mean() / sd) * np.sqrt(ANN)


def main():
    z, fwd = _series()
    pnl = -np.sign(z) * fwd
    parts = np.array_split(pnl, BLOCKS)

    print(f"{'block':<8}{'sum PnL':>10}{'Sharpe':>10}")
    sums = []
    for i, p in enumerate(parts, 1):
        sums.append(p.sum())
        print(f"{i:<8}{p.sum():>10.2f}{_sharpe(p):>10.2f}")

    sums = np.array(sums)
    total = sums.sum()
    top = sums.max() / total if total > 0 else float("nan")
    pos_blocks = int((sums > 0).sum())
    print(f"\ntotal PnL: {total:.2f}")
    print(f"largest single block: {top:.0%} of total")
    print(f"profitable blocks: {pos_blocks}/{BLOCKS}")
    print("\nPASS: edge is spread across blocks, not one window."
          if (top < 0.6 and pos_blocks >= 4) else
          "\nCHECK: PnL is concentrated -- treat as a regime artifact.")


if __name__ == "__main__":
    main()
