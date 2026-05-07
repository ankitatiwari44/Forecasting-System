from prophet import Prophet


def train_prophet(train_df, valid_df):

    prophet_train = train_df[['Date', 'Sales']]

    prophet_train.columns = ['ds', 'y']

    model = Prophet()

    model.fit(prophet_train)

    future = valid_df[['Date']]
    future.columns = ['ds']

    forecast = model.predict(future)

    preds = forecast['yhat']

    return model, preds, valid_df['Sales']