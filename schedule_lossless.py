"""ECE 4800/5280: independent Gradescope lossless battery scheduler.

Exports the exact nine-input function specified by Final_Project_2026.pdf.
The price forecast uses the provided team's fitted three-feature ridge model.
No training CSV, model file, network, or companion module is required at runtime.

Battery: 5 MWh, 2.5 MWh/hour maximum charge/discharge, initially supplied by
Gradescope through ``initial_energy``. Positive p means charging, negative
p means discharging. Output is a (24, 1) numpy array of grid MWh exchanges.

Training source/reproducibility: price_predictor_3feature.py, provided in the
companion ZIP. The fitted parameters were supplied by the project group.
"""

import numpy as np
from scipy.optimize import linprog

CAPACITY = 5.0  # MWh
POWER = 2.5  # MWh exchanged with grid in each one-hour interval
HOURS = 24

# Ridge regression on standardized: [net load forecast, yesterday's DA price,
# two-hour trailing ramp of the current-day net-load forecast].
# These parameters were learned from the released training_data.csv only.
_WEIGHTS = np.array([8.98908238498077, 22.08878929815885, 0.696259703694661])
_FEATURE_MEAN = np.array([16013.782787836582, 32.39223963324053, 0.5372562674094707])
_FEATURE_STD = np.array([8934.598503310564, 33.26417482742417, 5485.562730297539])
_INTERCEPT = 32.36040806987001


def predict_hourly_prices(net_load_forecast, past_net_load_forecasts,
                          past_realized_da_prices):
    """Predict 24 DA prices using only data available before trading.

    The history matrices are 24 x 7, most recent day in column zero.
    For the first two hours' ramp, we use yesterday's last two forecast hours.
    """
    fc = np.asarray(net_load_forecast, dtype=float).reshape(HOURS)
    old_fc = np.asarray(past_net_load_forecasts, dtype=float).reshape(HOURS, 7)
    old_prices = np.asarray(past_realized_da_prices, dtype=float).reshape(HOURS, 7)
    prev_and_now = np.concatenate((old_fc[:, 0], fc))
    ramp_2h = fc - prev_and_now[22:46]
    features = np.column_stack((fc, old_prices[:, 0], ramp_2h))
    return ((features - _FEATURE_MEAN) / _FEATURE_STD) @ _WEIGHTS + _INTERCEPT


def optimize_predicted_prices(predicted_prices, initial_energy):
    """Solve the exact lossless daily LP and return a flat 24-vector.

    min sum_t forecast_price[t] * p[t]
    subject to -2.5 <= p[t] <= 2.5,
               0 <= initial_energy + sum_{k<=t} p[k] <= 5.
    """
    prices = np.asarray(predicted_prices, dtype=float).reshape(HOURS)
    energy = float(initial_energy)
    if not np.all(np.isfinite(prices)):
        raise ValueError('Forecast contains nonfinite prices')
    if not np.isfinite(energy) or energy < -1e-6 or energy > CAPACITY + 1e-6:
        raise ValueError('initial_energy outside battery capacity')
    energy = float(np.clip(energy, 0.0, CAPACITY))
    cumulative = np.tril(np.ones((HOURS, HOURS)))
    result = linprog(
        c=prices,
        A_ub=np.vstack((cumulative, -cumulative)),
        b_ub=np.concatenate((np.full(HOURS, CAPACITY - energy),
                             np.full(HOURS, energy))),
        bounds=[(-POWER, POWER)] * HOURS,
        method='highs',
    )
    if not result.success or result.x is None:
        raise RuntimeError(f'Lossless optimization failed: {result.message}')
    p = np.asarray(result.x, dtype=float)
    states = energy + np.concatenate(([0.0], np.cumsum(p)))
    if (not np.all(np.isfinite(p)) or np.max(np.abs(p)) > POWER + 1e-6
            or np.min(states) < -1e-6 or np.max(states) > CAPACITY + 1e-6):
        raise RuntimeError('Lossless solver returned an infeasible schedule')
    return p


def schedule_lossless(month, day, weekday, initial_energy, days_remaining,
                      net_load_forecast, past_net_load_forecasts,
                      past_realized_net_load, past_realized_da_prices):
    """Gradescope's required interface; return exactly 24 x 1 grid exchanges.

    Calendar variables, days_remaining, and past_realized_net_load are allowed
    inputs but are not used by the selected fitted three-feature predictor.
    """
    # A zero schedule is always safe and prevents a single rare numerical
    # solver failure from terminating the evaluation with score -infinity.
    try:
        forecast = predict_hourly_prices(net_load_forecast,
                                         past_net_load_forecasts,
                                         past_realized_da_prices)
        schedule = optimize_predicted_prices(forecast, initial_energy)
    except (ValueError, RuntimeError, TypeError, OverflowError):
        schedule = np.zeros(HOURS, dtype=float)
    return np.asarray(schedule, dtype=float).reshape(HOURS, 1)
