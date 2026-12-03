"""v3 day-ahead price predictor (ECE 4800/5280 battery project).

Predicts the 24 hourly day-ahead prices ($/MWh) of the trading day from the same
inputs the scheduler receives. Only numpy is needed. The trained weights are built in
below, so no model file is required.

This is the model behind our best Gradescope submission (v3_pred_max_min_mean):
    lossless $119,507.92, lossy $107,429.48
(the 3-feature v1 model in price_predictor_3feature.py scored $119,273.19 / $106,983.75).

Model: two-stage ("feedback") pooled ridge regression (penalty 1) on standardized
features, one set of weights shared by all 24 hours.

  Stage 1 = the v1 model, on 3 features:
    net_load_forecast  today's day-ahead net-load forecast at hour h (MW)
    price_yesterday    yesterday's realized day-ahead price at hour h ($/MWh)
    ramp_past_2h       forecast[h] - forecast[h-2]; hours 1-2 reach back into
                       yesterday's forecast (MW)

  Stage 2 = the same 3 features plus 3 summaries of the stage-1 prediction for the day
  (the same value in all 24 hours):
    pred_max           max over the day of the stage-1 prediction
    pred_min           min over the day of the stage-1 prediction
    pred_mean          mean over the day of the stage-1 prediction

    price[h] = b + sum_j w_j * (feature_j[h] - mean_j) / std_j     (for each stage)

All features come from the scheduler inputs only, so there is no look-ahead.

Training: all days of training_data.csv except the first 7 (no full past week).
Stage 1 is fit on all of them. Stage 2 is fit on out-of-fold stage-1 predictions
(4 consecutive blocks; each block is predicted by a stage-1 model fit on the other
days, leaving out the 7 days after the block), so stage 2 learns from predictions that
are as noisy as the ones it will see on new days.

Usage:
    from price_predictor_6feature_daily_max_min_mean import predict_prices
    prices = predict_prices(net_load_forecast, past_net_load_forecasts, past_realized_da_prices)

    # or with the scheduler's full argument list:
    prices = predict_prices_from_inputs(month, day, weekday, initial_energy, days_remaining,
                                        net_load_forecast, past_net_load_forecasts,
                                        past_realized_net_load, past_realized_da_prices)

    # retrain from the CSV (gives the same weights):  python price_predictor_6feature_daily_max_min_mean.py training_data.csv

Past arrays are 24 x 7 with column 0 = yesterday (column 6 = seven days ago).
"""
import numpy as np

STAGE1_FEATURES = ["net_load_forecast", "price_yesterday", "ramp_past_2h"]
STAGE2_FEATURES = STAGE1_FEATURES + ["pred_max", "pred_min", "pred_mean"]
RIDGE = 1.0
N_BLOCKS = 4   # out-of-fold blocks used to train stage 2
GAP = 7        # days after each block left out of its stage-1 fit

# Trained weights (standardized-feature space)
STAGE1 = {
    "w": np.array([8.98908238498077, 22.08878929815885, 0.696259703694661]),
    "mean": np.array([16013.782787836582, 32.39223963324053, 0.5372562674094707]),
    "std": np.array([8934.598503310564, 33.26417482742417, 5485.562730297539]),
    "b": 32.36040806987001,
}
STAGE2 = {
    "w": np.array([10.452721480834937, 18.906787323025874, 1.1373884248909019,
                   -3.930129207100765, -5.830854243065061, 10.716118937868371]),
    "mean": np.array([16013.782787836582, 32.39223963324053, 0.5372562674094707,
                      68.60903397910843, 1.8497907070646185, 32.26997794815731]),
    "std": np.array([8934.598503310564, 33.26417482742417, 5485.562730297539,
                     46.48792527500702, 20.212155844810702, 16.95614419624572]),
    "b": 32.36040806987001,
}


def build_features(net_load_forecast, past_net_load_forecasts, past_realized_da_prices):
    """Stage-1 features: (24, 3) matrix, one row per hour, columns in the order of STAGE1_FEATURES."""
    fc = np.asarray(net_load_forecast, dtype=float).reshape(24)
    past_fc = np.asarray(past_net_load_forecasts, dtype=float).reshape(24, 7)
    past_price = np.asarray(past_realized_da_prices, dtype=float).reshape(24, 7)
    both_days = np.concatenate([past_fc[:, 0], fc])        # yesterday's 24 h, then today's 24 h
    ramp_2h = fc - both_days[22:46]                        # forecast[h] - forecast[h-2]
    return np.column_stack([fc, past_price[:, 0], ramp_2h])


def stage2_features(X1, pred1):
    """Stage-2 features: stage-1 features plus the day's max, min, mean of the stage-1 prediction."""
    pred1 = np.asarray(pred1, dtype=float).reshape(24)
    summary = np.tile([pred1.max(), pred1.min(), pred1.mean()], (24, 1))
    return np.hstack([X1, summary])


def _apply(p, X):
    return ((X - p["mean"]) / p["std"]) @ p["w"] + p["b"]


def predict_prices(net_load_forecast, past_net_load_forecasts, past_realized_da_prices,
                   stage1=STAGE1, stage2=STAGE2):
    """Predicted prices for the 24 hours of the trading day, shape (24,)."""
    X1 = build_features(net_load_forecast, past_net_load_forecasts, past_realized_da_prices)
    pred1 = _apply(stage1, X1)
    return _apply(stage2, stage2_features(X1, pred1))


def predict_prices_from_inputs(month, day, weekday, initial_energy, days_remaining,
                               net_load_forecast, past_net_load_forecasts,
                               past_realized_net_load, past_realized_da_prices):
    """Same as predict_prices, but takes the scheduler's 9 inputs in order."""
    return predict_prices(net_load_forecast, past_net_load_forecasts, past_realized_da_prices)


def fit_ridge(X, y, ridge=RIDGE):
    """Ridge fit. X: (n_days, 24, k) features, y: (n_days, 24) prices.
    Returns a dict like STAGE1. The intercept is not penalized."""
    X = np.asarray(X, dtype=float).reshape(-1, X.shape[-1])
    y = np.asarray(y, dtype=float).reshape(-1)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std
    w = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return {"w": w, "mean": mean, "std": std, "b": float(y.mean())}


def fit(X1, y, ridge=RIDGE):
    """Two-stage fit. X1: (n_days, 24, 3) stage-1 features of consecutive days, y: (n_days, 24).
    Returns (stage1, stage2)."""
    n = len(X1)
    stage1 = fit_ridge(X1, y, ridge)
    oof = np.zeros_like(y, dtype=float)
    for block in np.array_split(np.arange(n), N_BLOCKS):
        gap = set(range(block[-1] + 1, block[-1] + 1 + GAP))
        rest = np.array([k for k in range(n) if k not in set(block) and k not in gap])
        m = fit_ridge(X1[rest], y[rest], ridge)
        oof[block] = [_apply(m, X1[k]) for k in block]
    X2 = np.array([stage2_features(X1[k], oof[k]) for k in range(n)])
    return stage1, fit_ridge(X2, y, ridge)


def training_set(csv_path):
    """Stage-1 features and targets for every day with a full past week (day 8 onward).
    CSV columns: month, day_of_month, day_of_week, hour, da_net_load_forecast_mw,
    realized_net_load_mw, da_price_usd_per_mwh (24 rows per day, in order)."""
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    fc = raw[:, 4].reshape(-1, 24)
    price = raw[:, 6].reshape(-1, 24)
    X, y = [], []
    for d in range(7, len(fc)):
        past_fc = fc[d - 7:d][::-1].T          # (24, 7), column 0 = yesterday
        past_price = price[d - 7:d][::-1].T
        X.append(build_features(fc[d], past_fc, past_price))
        y.append(price[d])
    return np.array(X), np.array(y)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: python price_predictor_6feature_daily_max_min_mean.py training_data.csv")
    X1, y = training_set(sys.argv[1])
    s1, s2 = fit(X1, y)
    pred = np.array([_apply(s2, stage2_features(X1[k], _apply(s1, X1[k]))) for k in range(len(y))])
    print(f"trained on {len(y)} days")
    for name, p in (("stage 1", s1), ("stage 2", s2)):
        print(name)
        print("  weights  ", p["w"].tolist())
        print("  mean     ", p["mean"].tolist())
        print("  std      ", p["std"].tolist())
        print("  intercept", p["b"])
    print(f"in-sample RMSE ${np.sqrt(np.mean((pred - y) ** 2)):.2f}/MWh")
    diff = max(max(np.abs(p["w"] - q["w"]).max(), np.abs(p["mean"] - q["mean"]).max(),
                   np.abs(p["std"] - q["std"]).max(), abs(p["b"] - q["b"]))
               for p, q in ((s1, STAGE1), (s2, STAGE2)))
    print("max |difference| from built-in weights:", float(diff))
