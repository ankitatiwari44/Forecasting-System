from statsmodels.tsa.statespace.sarimax import SARIMAX


def train_arima(train_df, valid_df):

    model = SARIMAX(
        train_df['Sales'],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12)
    )

    fitted_model = model.fit(disp=False)

    preds = fitted_model.forecast(
        steps=len(valid_df)
    )

    return fitted_model, preds, valid_df['Sales']