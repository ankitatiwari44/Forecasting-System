from xgboost import XGBRegressor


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


def train_xgboost(train_df, valid_df):

    X_train = train_df[FEATURES]
    y_train = train_df['Sales']

    X_valid = valid_df[FEATURES]
    y_valid = valid_df['Sales']

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_valid)

    return model, preds, y_valid