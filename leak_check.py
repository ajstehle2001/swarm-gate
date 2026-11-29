"""Leak check: placebo and lagged variants of a signal must FAIL.

If a variant that should carry no information (outcomes shuffled, or the
signal misaligned to the future) still looks profitable, the pipeline is
leaking look-ahead. A genuine signal survives only the honest alignment.
Synthetic data; numpy only.
"""
import numpy as np

ANN = 52.0  # weekly


def _series(n=1040, beta=0.25, seed=0):
    """A mean-reverting world: a high standardized signal z[t], known at t,
    predicts a slightly negative next return fwd[t] (t -> t+1)."""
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
    pos = -np.sign(z)                       # trade against the stretch
    honest = _sharpe(pos * fwd)

    rng = np.random.default_rng(1)
    placebo = _sharpe(pos * rng.permutation(fwd))      # shuffled outcomes
    lag = _sharpe(-np.sign(np.roll(z, 5)) * fwd)       # stale, misaligned
    leak = _sharpe(np.sign(fwd) * fwd)                 # peeks at the outcome

    print(f"{'variant':<22}{'ann. Sharpe':>12}")
    for name, s in [("honest", honest), ("placebo (shuffled)", placebo),
                    ("lagged / misaligned", lag), ("LEAK (peeks at fwd)", leak)]:
        print(f"{name:<22}{s:>12.2f}")

    ok = abs(placebo) < 0.5 and abs(lag) < 0.5 and leak > 3 * max(honest, 0.1)
    print("\nPASS: placebo and lag are ~0; the leak variant is implausibly\n"
          "      high -- which is exactly how a leak announces itself."
          if ok else "\nCHECK: variants did not behave as expected.")


if __name__ == "__main__":
    main()
