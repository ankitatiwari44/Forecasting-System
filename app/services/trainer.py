import joblib
import pandas as pd

from app.models.xgboost_model import train_xgboost
from app.models.arima_model import train_arima
from app.models.prophet_model import train_prophet
from app.models.lstm_model import train_lstm

from app.services.evaluator import evaluate

from app.services.forecast_service import (
    forecast_next_8_weeks
)


def train_all_models(df):

    results = []

    states = df['State'].unique()

    for state in states:

        print(f"\n========== {state} ==========")

        state_df = df[
            df['State'] == state
        ].copy()

        split_index = int(len(state_df) * 0.8)

        train_df = state_df[:split_index]
        valid_df = state_df[split_index:]

        models = {
            'XGBoost': train_xgboost,
            'ARIMA': train_arima,
            'Prophet': train_prophet,
            'LSTM': train_lstm
        }

        best_rmse = float('inf')
        best_model = None
        best_name = None

        for model_name, trainer in models.items():

            try:

                model, preds, actuals = trainer(
                    train_df,
                    valid_df
                )

                metrics = evaluate(
                    actuals,
                    preds
                )

                print(
                    f"{model_name}",
                    metrics
                )

                if metrics['RMSE'] < best_rmse:

                    best_rmse = metrics['RMSE']
                    best_model = model
                    best_name = model_name

            except Exception as e:

                print(
                    f"{model_name} failed:",
                    e
                )

        print(
            f"Best Model for {state}:",
            best_name
        )

        results.append({
            'State': state,
            'Best_Model': best_name,
            'RMSE': best_rmse
        })

        # Save Model
        if best_name == "LSTM":

            best_model.save(
                f'app/saved_models/{state}_lstm.h5'
            )

        else:

            joblib.dump(
                best_model,
                f'app/saved_models/{state}.pkl'
            )

        # Forecast Next 8 Weeks
        if best_name != "LSTM":

            forecast_df = forecast_next_8_weeks(
                best_model,
                state_df
            )

            forecast_df.to_csv(
                f'outputs/forecasts/'
                f'{state}_forecast.csv',
                index=False
            )

            print(forecast_df)

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        'outputs/metrics/model_results.csv',
        index=False
    )

    print("\nFinal Results")

    print(metrics_df)