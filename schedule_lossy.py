"""ECE 4800/5280: independent Gradescope lossy battery scheduler.

Uses a *physically exact* state-of-charge convex LP for hours with nonnegative
predicted electricity prices. When any forecast price is negative, switches
to an exact charge/discharge mixed-integer LP (MILP), because the SOC
reformulation's objective is not necessarily convex for negative prices.

Mathematical basis: Al Taha & Bitar, "When are Lossy Energy Storage Optimization
Models Convex?", arXiv:2403.14010v2, Theorems 1 and 2, Table I.

Requires only numpy and scipy at runtime. The three-feature ridge price model
is embedded, so this file can be uploaded separately without imports from
any other project Python files.

Returns a 24x1 numpy array of grid exchanges, +charging and -discharging.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

CAPACITY = 5.0   # MWh
POWER = 2.5      # MWh/hour exchange with grid
ETA_IN = 0.95
ETA_OUT = 0.95
HOURS = 24

_WEIGHTS = np.array([8.98908238498077, 22.08878929815885, 0.696259703694661])
_FEATURE_MEAN = np.array([16013.782787836582, 32.39223963324053, 0.5372562674094707])
_FEATURE_STD = np.array([8934.598503310564, 33.26417482742417, 5485.562730297539])
_INTERCEPT = 32.36040806987001


def predict_hourly_prices(net_load_forecast, past_net_load_forecasts,
                          past_realized_da_prices):
    """Forecast 24 prices from only the permitted real-time scheduler inputs."""
    fc = np.asarray(net_load_forecast, dtype=float).reshape(HOURS)
    old_fc = np.asarray(past_net_load_forecasts, dtype=float).reshape(HOURS, 7)
    old_prices = np.asarray(past_realized_da_prices, dtype=float).reshape(HOURS, 7)
    prev_and_now = np.concatenate((old_fc[:, 0], fc))
    ramp_2h = fc - prev_and_now[22:46]
    features = np.column_stack((fc, old_prices[:, 0], ramp_2h))
    return ((features - _FEATURE_MEAN) / _FEATURE_STD) @ _WEIGHTS + _INTERCEPT


def _check_physical_schedule(p, initial_energy):
    """Validate against the exact nonlinear model used by the evaluator."""
    p = np.asarray(p, dtype=float).reshape(HOURS)
    increments = ETA_IN * np.maximum(p, 0.0) + np.minimum(p, 0.0) / ETA_OUT
    states = float(initial_energy) + np.r_[0.0, np.cumsum(increments)]
    if (not np.all(np.isfinite(p)) or np.any(np.abs(p) > POWER + 1e-6)
            or states.min() < -1e-6 or states.max() > CAPACITY + 1e-6):
        raise RuntimeError('Lossy schedule does not satisfy exact battery physics')
    return p


def optimize_soc_convex(prices, initial_energy):
    """Exact SOC-based LP for nonnegative hourly forecast prices.

    Let x[t] be SOC *after* hour t and delta[t] = x[t]-x[t-1].
    Recover physical grid exchange by:
        p[t] = delta[t]/ETA_IN, if delta[t]>=0 (charging)
             = ETA_OUT*delta[t], otherwise (discharging).
    The SOC constraints are affine. The hourly cost is the convex maximum of
    two affine functions when the electricity price is nonnegative.
    """
    prices = np.asarray(prices, dtype=float).reshape(HOURS)
    energy = float(initial_energy)
    if np.any(prices < 0):
        raise ValueError('SOC LP requires nonnegative forecast prices')
    # delta = D @ x + shift; x = 24 end-of-hour battery energy states.
    D = np.eye(HOURS)
    D[np.arange(1, HOURS), np.arange(HOURS-1)] = -1.0
    shift = np.zeros(HOURS)
    shift[0] = -energy
    charge_slope = prices / ETA_IN
    discharge_slope = prices * ETA_OUT

    # Decision z = [x_1,...,x_24, epigraph_1,...,epigraph_24].
    # q[t] >= (price[t]/ETA_IN)*delta[t] and
    # q[t] >= (price[t]*ETA_OUT)*delta[t].
    zeros = np.zeros((HOURS, HOURS))
    minus_eye = -np.eye(HOURS)
    A_ub = np.vstack((
        np.hstack((D, zeros)),
        np.hstack((-D, zeros)),
        np.hstack((charge_slope[:, None] * D, minus_eye)),
        np.hstack((discharge_slope[:, None] * D, minus_eye)),
    ))
    b_ub = np.r_[
        np.full(HOURS, ETA_IN * POWER) - shift,
        np.full(HOURS, POWER / ETA_OUT) + shift,
        -charge_slope * shift,
        -discharge_slope * shift,
    ]
    result = linprog(
        c=np.r_[np.zeros(HOURS), np.ones(HOURS)],
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=[(0.0, CAPACITY)] * HOURS + [(None, None)] * HOURS,
        method='highs',
    )
    if not result.success or result.x is None:
        raise RuntimeError(f'SOC LP failed: {result.message}')
    states = np.r_[energy, result.x[:HOURS]]
    delta = np.diff(states)
    p = np.where(delta >= 0.0, delta / ETA_IN, ETA_OUT * delta)
    return _check_physical_schedule(p, energy)


def optimize_exact_milp(prices, initial_energy):
    """Exact MILP for arbitrary forecast prices, including negatives.

    c,d >=0 denote charge and discharge; y in {0,1} selects the mode.
    Enforcing c<=POWER*y and d<=POWER*(1-y) forbids simultaneous actions.
    SOC = initial + cumulative(ETA_IN*c - d/ETA_OUT).
    """
    prices = np.asarray(prices, dtype=float).reshape(HOURS)
    energy = float(initial_energy)
    nvars = 3 * HOURS
    costs = np.r_[prices, -prices, np.zeros(HOURS)]
    A = lil_matrix((4 * HOURS, nvars), dtype=float)
    lower = np.full(4 * HOURS, -np.inf)
    upper = np.zeros(4 * HOURS)
    for t in range(HOURS):
        A[t, t] = 1.0
        A[t, 2 * HOURS + t] = -POWER        # c_t - POWER*y_t <= 0
        A[HOURS + t, HOURS + t] = 1.0
        A[HOURS + t, 2 * HOURS + t] = POWER # d_t + POWER*y_t <= POWER
        upper[HOURS + t] = POWER
        A[2 * HOURS + t, :t+1] = ETA_IN
        A[2 * HOURS + t, HOURS:HOURS+t+1] = -1.0 / ETA_OUT
        upper[2 * HOURS + t] = CAPACITY - energy
        A[3 * HOURS + t, :t+1] = ETA_IN
        A[3 * HOURS + t, HOURS:HOURS+t+1] = -1.0 / ETA_OUT
        lower[3 * HOURS + t] = -energy
        upper[3 * HOURS + t] = np.inf

    integrality = np.r_[np.zeros(2*HOURS, dtype=int), np.ones(HOURS, dtype=int)]
    result = milp(
        c=costs,
        integrality=integrality,
        bounds=Bounds(np.zeros(nvars),
                      np.r_[np.full(2*HOURS, POWER), np.ones(HOURS)]),
        constraints=LinearConstraint(A.tocsr(), lower, upper),
        options={'time_limit': 5.0, 'mip_rel_gap': 1e-9},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f'Exact MILP did not certify optimality: {result.message}')
    p = result.x[:HOURS] - result.x[HOURS:2*HOURS]
    return _check_physical_schedule(p, energy)


def optimize_predicted_prices(predicted_prices, initial_energy):
    """Return exact lossless-compensated lossy schedule in grid MWh exchanges."""
    prices = np.asarray(predicted_prices, dtype=float).reshape(HOURS)
    energy = float(initial_energy)
    if not np.all(np.isfinite(prices)):
        raise ValueError('Forecast contains nonfinite prices')
    if not np.isfinite(energy) or energy < -1e-6 or energy > CAPACITY + 1e-6:
        raise ValueError('initial_energy outside battery capacity')
    energy = float(np.clip(energy, 0.0, CAPACITY))
    if np.all(prices >= 0.0):
        return optimize_soc_convex(prices, energy)
    return optimize_exact_milp(prices, energy)


def schedule_lossy(month, day, weekday, initial_energy, days_remaining,
                   net_load_forecast, past_net_load_forecasts,
                   past_realized_net_load, past_realized_da_prices):
    """Gradescope's required 9-input interface; return a (24, 1) array."""
    # A no-trade fallback is physically feasible for every legal initial state.
    try:
        forecast = predict_hourly_prices(net_load_forecast,
                                         past_net_load_forecasts,
                                         past_realized_da_prices)
        schedule = optimize_predicted_prices(forecast, initial_energy)
    except (ValueError, RuntimeError, TypeError, OverflowError):
        schedule = np.zeros(HOURS, dtype=float)
    return np.asarray(schedule, dtype=float).reshape(HOURS, 1)
