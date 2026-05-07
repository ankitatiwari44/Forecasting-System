import pandas as pd
import numpy as np


FEATURES = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_4',
    'rolling_std_4',
    'month',
    'week',
    'quarter'
]


def create_future_features(history):

    latest = history.copy()

    lag_1 = latest[-1]

    lag_7 = (
        latest[-7]
        if len(latest) >= 7
        else latest[-1]
    )

    lag_30 = (
        latest[-30]
        if len(latest) >= 30
        else latest[-1]
    )

    rolling_mean_4 = np.mean(latest[-4:])

    rolling_std_4 = np.std(latest[-4:])

    return (
        lag_1,
        lag_7,
        lag_30,
        rolling_mean_4,
        rolling_std_4
    )


def forecast_next_8_weeks(model, state_df):

    history = list(state_df['Sales'].values)

    last_date = state_df['Date'].max()

    forecasts = []

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=8,
        freq='W'
    )

    for future_date in future_dates:

        (
            lag_1,
            lag_7,
            lag_30,
            rolling_mean_4,
            rolling_std_4
        ) = create_future_features(history)

        future_row = pd.DataFrame({
            'lag_1': [lag_1],
            'lag_7': [lag_7],
            'lag_30': [lag_30],
            'rolling_mean_4': [rolling_mean_4],
            'rolling_std_4': [rolling_std_4],
            'month': [future_date.month],
            'week': [future_date.isocalendar().week],
            'quarter': [future_date.quarter]
        })

        prediction = model.predict(
            future_row[FEATURES]
        )[0]

        forecasts.append({
            'Date': future_date,
            'Predicted_Sales': prediction
        })

        history.append(prediction)

    forecast_df = pd.DataFrame(forecasts)

    return forecast_df