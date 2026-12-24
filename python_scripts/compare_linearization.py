"""
Compare, for a selective conditional metric (here the selective FPR at a fixed
threshold), the smallest target alpha that can be certified at level delta by:

  1. STRATIFIED  : exact one-sided Clopper-Pearson bound on the stratum
                   A = {Y = 0, kappa >= theta}  (route 1, our approach;
                   = LTT Sec. 3.2 exact-binomial p-value on the stratum).
  2. LIN-HB      : linearized bounded loss + LTT Hoeffding-Bentkus p-value
                   (LTT Sec. 2.2).
  3. LIN-EB      : linearized loss + empirical Bernstein UCB (Maurer & Pontil, 2009).
  4. LIN-WSR     : linearized loss + betting test in the style of
                   Waudby-Smith & Ramdas (2024), with simple predictable bets.

Linearization (Foster & Stine 2008; Xu et al. 2025, Prop. 42; Wang et al. 2026):
  for a fixed alpha and P(A) > 0,
      FPR <= alpha  <=>  E[ 1_A * (1{f=1} - alpha) ] <= 0
                    <=>  E[ L_alpha ] <= alpha,  with
      L_alpha := 1_A * (1{f=1} - alpha) + alpha  in [0, 1].
  So H0: FPR > alpha  <=>  E[L_alpha] > alpha, testable with any valid p-value
  for the mean of a [0,1]-bounded variable.

The "certified level" of a method is the smallest alpha on a fine bisection
for which its test rejects H0 at level delta (for the stratified method, this
is exactly the Clopper-Pearson upper bound).

Usage:
    python compare_linearization.py               # simulation table
    python compare_linearization.py --reps 200    # more repetitions

To use real data, call `certified_levels(in_stratum, counted_error, delta)`
with two boolean arrays over the calibration set:
    in_stratum[i]    = (Y_i == 0) and (kappa_i >= theta)   # for FPR
    counted_error[i] = (f(X_i) == 1)                        # false positive
(for FNR: Y_i == 1 and f(X_i) == 0; for 1 - PPV: f(X_i) == 1 and Y_i == 0).

NOTE: quick reference implementations. Before publishing numbers, re-run
LIN-HB with the official LTT code and LIN-WSR with a reference implementation
of betting confidence bounds (e.g. the `confseq` package).
"""

import argparse
import numpy as np
from scipy.stats import beta, binom


# ---------------------------------------------------------------- route 1
def clopper_pearson_upper(m, c, delta):
    """One-sided (1 - delta) upper bound on a binomial proportion, c errors out of m."""
    if m == 0 or c == m:
        return 1.0
    return float(beta.ppf(1 - delta, c + 1, m - c))


# ---------------------------------------------------------------- route 2 p-values
def _kl_bernoulli(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def pvalue_hb(x, alpha):
    """LTT Hoeffding-Bentkus p-value for H0: E[x] > alpha, x in [0, 1] (LTT, Sec. 2.2)."""
    n, rhat = len(x), float(np.mean(x))
    if rhat >= alpha:
        return 1.0
    p_hoeffding = np.exp(-n * _kl_bernoulli(rhat, alpha))
    p_bentkus = np.e * binom.cdf(np.ceil(n * rhat), n, alpha)
    return float(min(p_hoeffding, p_bentkus))


def rejects_eb(x, alpha, delta):
    """Empirical Bernstein (Maurer & Pontil 2009) one-sided UCB <= alpha ?"""
    n = len(x)
    v = float(np.var(x, ddof=1))
    log_term = np.log(2 / delta)
    ucb = np.mean(x) + np.sqrt(2 * v * log_term / n) + 7 * log_term / (3 * (n - 1))
    return ucb <= alpha


def pvalue_wsr(x, alpha, delta, rng=None):
    """
    Betting test of H0: E[x] >= alpha for x in [0, 1].
    Capital K_t = prod_i (1 + lam_i (alpha - x_i)) is a nonnegative supermartingale
    under H0 if lam_i is predictable and lam_i in [0, 1/(1-alpha)); Ville's inequality
    gives the valid p-value 1 / max_t K_t. Bets: WSR-style plug-in, capped at 0.5/(1-alpha).
    The data are shuffled first (order does not matter for i.i.d. data).
    """
    if rng is not None:
        x = x[rng.permutation(len(x))]
    n = len(x)
    capital, max_capital = 1.0, 1.0
    mu_hat, var_hat = 0.5, 0.25
    for i, xi in enumerate(x):
        lam = min(np.sqrt(2 * np.log(1 / delta) / (var_hat * n)), 0.5 / (1 - alpha))
        capital *= 1 + lam * (alpha - xi)
        max_capital = max(max_capital, capital)
        mu_hat = (mu_hat * (i + 1) + xi) / (i + 2)
        var_hat = (var_hat * (i + 1) + (xi - mu_hat) ** 2) / (i + 2)
    return 1.0 / max_capital


# ---------------------------------------------------------------- certified levels
def _smallest_certified(rejects, lo=1e-4, hi=0.999, iters=30):
    """Smallest alpha such that rejects(alpha) is True (bisection; assumes monotonicity)."""
    if not rejects(hi):
        return 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if rejects(mid):
            hi = mid
        else:
            lo = mid
    return hi


def certified_levels(in_stratum, counted_error, delta, seed=0):
    """Certified upper level of the conditional metric for each method."""
    a = np.asarray(in_stratum, dtype=float)
    e = np.asarray(counted_error, dtype=float)
    rng = np.random.default_rng(seed)

    def lin_loss(alpha):
        return a * (e - alpha) + alpha  # in [0, 1], mean <= alpha  <=>  metric <= alpha

    m, c = int(a.sum()), int((a * e).sum())
    return {
        "stratified": clopper_pearson_upper(m, c, delta),
        "lin_hb": _smallest_certified(lambda al: pvalue_hb(lin_loss(al), al) <= delta),
        "lin_eb": _smallest_certified(lambda al: rejects_eb(lin_loss(al), al, delta)),
        "lin_wsr": _smallest_certified(
            lambda al: pvalue_wsr(lin_loss(al), al, delta, rng) <= delta),
    }


# ---------------------------------------------------------------- simulation
def simulate(n, p_neg, coverage, fpr, delta, reps, seed=0):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ["stratified", "lin_hb", "lin_eb", "lin_wsr"]}
    for r in range(reps):
        negative = rng.random(n) < p_neg
        selected = rng.random(n) < coverage
        false_pos = rng.random(n) < fpr  # among negatives, i.i.d. with prob = true FPR
        res = certified_levels(negative & selected, false_pos, delta, seed=r)
        for k, v in res.items():
            out[k].append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delta", type=float, default=0.005)
    parser.add_argument("--coverage", type=float, default=0.4)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()

    settings = [  # (n, share of negatives, true selective FPR)
        (2000, 0.9, 0.05),
        (20000, 0.9, 0.05),
        (2000, 0.5, 0.05),
        (20000, 0.1, 0.05),
        (5000, 0.9, 0.15),
    ]
    print(f"delta={args.delta}, coverage={args.coverage}, reps={args.reps}")
    print(f"{'n':>6} {'p_neg':>6} {'FPR':>5} | {'strat':>7} {'lin-HB':>7} {'lin-EB':>7} {'lin-WSR':>7}")
    for n, p_neg, fpr in settings:
        r = simulate(n, p_neg, args.coverage, fpr, args.delta, args.reps)
        print(f"{n:>6} {p_neg:>6} {fpr:>5} | "
              f"{100*r['stratified']:6.1f}% {100*r['lin_hb']:6.1f}% "
              f"{100*r['lin_eb']:6.1f}% {100*r['lin_wsr']:6.1f}%")


if __name__ == "__main__":
    main()
