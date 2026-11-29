"""Honest measure: overlapping windows inflate Sharpe; non-overlapping
sampling, net of costs, gives the number you can believe.

Holding a 4-week view and re-measuring every week reuses the same return
four times, so the naive Sharpe is overstated. Sampling every 4th week
(no overlap) and charging a round-trip cost deflates it to an honest level.
Synthetic data; numpy only.
"""
import numpy as np

ANN = 52.0
HORIZON = 4         # weeks held
COST = 0.0010       # round-trip cost per trade, in return units


def _series(n=1040, beta=0.65, seed=3):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    r1 = -beta * z + rng.standard_normal(n)        # 1-week reversion
    return z, r1


def _sharpe(r, ann):
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return 0.0 if sd == 0 else (r.mean() / sd) * np.sqrt(ann)


def main():
    z, r1 = _series()
    n = len(r1)
    fwd = np.array([r1[t:t + HORIZON].sum() for t in range(n - HORIZON)])
    pos = -np.sign(z[:len(fwd)])
    pnl = pos * fwd

    naive = _sharpe(pnl, ANN)                       # overlapping, no cost

    idx = np.arange(0, len(pnl), HORIZON)           # non-overlapping sample
    net = pnl[idx] - COST                           # charge the cost
    honest = _sharpe(net, ANN / HORIZON)            # annualize honestly

    print(f"naive overlapping Sharpe (no cost): {naive:6.2f}")
    print(f"honest non-overlapping, net of cost: {honest:6.2f}")
    print(f"\ninflation factor: {naive / honest:.1f}x" if honest > 0
          else "\nhonest edge is not positive once costs are charged.")


if __name__ == "__main__":
    main()
