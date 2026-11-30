"""Forecast MSE and high-volatility MSE in original variance-proxy units, plus each model's MSE gain over the historical control."""

import numpy as np
import math


def mse(target, forecast):
    """Mean squared error in original variance-proxy units."""
    target, forecast = np.asarray(target, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.mean((forecast - target) ** 2))


def high_vol_mse(target, forecast, cutoff):
    """MSE on examples whose realized target exceeds the training cutoff, plus how many qualify. Descriptive only."""
    target, forecast = np.asarray(target, dtype=float), np.asarray(forecast, dtype=float)
    mask = target > cutoff
    n = int(mask.sum())
    return (mse(target[mask], forecast[mask]) if n else float("nan")), n


def gain_over_control(mse_control, mse_model):
    """How much a model lowers MSE relative to the historical control (positive is better)."""
    return mse_control - mse_model


def retained_gain(mse_control, mse_student, mse_teacher):
    """G = (MSE_HC - MSE_student) / (MSE_HC - MSE_teacher). Research target: G >= 0.90."""
    return (mse_control - mse_student) / (mse_control - mse_teacher)



def to_forecast(ratio_pred, var60):
    """Model output is a ratio to trailing 60-obs variance; forecast = ratio * var60."""
    return np.asarray(ratio_pred, dtype=float).reshape(-1) * np.asarray(var60, dtype=float)


def r_squared(target, forecast):
    """Squared correlation between forecasts and realized v(t,5), as reported in Table 5."""
    target, forecast = np.asarray(target, dtype=float), np.asarray(forecast, dtype=float)
    if np.std(forecast) == 0:
        return float("nan")
    return float(np.corrcoef(target, forecast)[0, 1] ** 2)


def score(target, forecast, mse_control, cutoff):
    """One row of the results table for a single model and seed."""
    m = mse(target, forecast)
    hv, n_hv = high_vol_mse(target, forecast, cutoff)
    return {"mse": m, "vs_hc": 1 - m / mse_control, "high_vol_mse": hv, "high_vol_n": n_hv, "r_squared": r_squared(target, forecast)}


def loss_differential(target, forecast_1, forecast_2):
    """d_t = e1_t^2 - e2_t^2. Positive mean means model 2 has lower MSE."""
    target = np.asarray(target, dtype=float)
    e1 = np.asarray(forecast_1, dtype=float) - target
    e2 = np.asarray(forecast_2, dtype=float) - target
    return e1 ** 2 - e2 ** 2


def default_lag(n, horizon=5):
    """Newey-West lag: at least h-1 for overlapping h-step targets, else the usual 4(n/100)^(2/9) rule."""
    return max(horizon - 1, int(math.floor(4 * (n / 100) ** (2 / 9))))


def newey_west_var(d, lag):
    """Long-run variance of d with Bartlett weights (always nonnegative)."""
    d = np.asarray(d, dtype=float)
    u = d - d.mean()
    n = len(u)
    lrv = u @ u / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * (u[k:] @ u[:-k]) / n
    return float(lrv)


def diebold_mariano(target, forecast_1, forecast_2, horizon=5, lag=None):
    """
    Diebold-Mariano test of equal MSE with HAC (Newey-West) variance.
    H0: E[d_t] = 0. Two-sided p-value from the normal distribution.
    stat > 0 means model 2 is more accurate.
    """
    d = loss_differential(target, forecast_1, forecast_2)
    n = len(d)
    lag = default_lag(n, horizon) if lag is None else lag
    lrv = newey_west_var(d, lag)
    stat = d.mean() / math.sqrt(lrv / n)
    p = math.erfc(abs(stat) / math.sqrt(2))  # = 2 * (1 - Phi(|stat|))
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat), "p_value": float(p), "lag": lag, "n": n}


def block_bootstrap(target, forecast_1, forecast_2, block=10, n_boot=10000, seed=0, ci=0.95):
    """
    Moving-block bootstrap (Kunsch 1989) of the mean loss differential, as a DM cross-check.
    Blocks of `block` consecutive dates keep the overlap and volatility clustering.
    Returns a percentile CI for mean d and a two-sided p-value from the centered distribution.
    """
    d = loss_differential(target, forecast_1, forecast_2)
    n = len(d)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, (1 + ci) / 2])
    p = float(np.mean(np.abs(boot - boot.mean()) >= abs(d.mean())))
    return {"mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_value": p, "block": block, "n_boot": n_boot}


def paired_test(target, forecast_1, forecast_2, horizon=5, block=10, n_boot=10000, seed=0):
    """DM and block bootstrap for one pair of forecasts, flattened into one row."""
    dm = diebold_mariano(target, forecast_1, forecast_2, horizon=horizon)
    bs = block_bootstrap(target, forecast_1, forecast_2, block=block, n_boot=n_boot, seed=seed)
    return {"mean_diff": dm["mean_diff"], "dm_stat": dm["dm_stat"], "dm_p": dm["p_value"], "nw_lag": dm["lag"], "boot_ci_low": bs["ci_low"], "boot_ci_high": bs["ci_high"], "boot_p": bs["p_value"], "n": dm["n"]}