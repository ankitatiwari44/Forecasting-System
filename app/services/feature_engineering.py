import pandas as pd


def create_features(df):

    df = df.sort_values(['State', 'Date'])

    # Lag Features
    df['lag_1'] = df.groupby('State')['Sales'].shift(1)
    df['lag_7'] = df.groupby('State')['Sales'].shift(7)
    df['lag_30'] = df.groupby('State')['Sales'].shift(30)

    # Rolling Features
    df['rolling_mean_4'] = (
        df.groupby('State')['Sales']
        .transform(lambda x: x.rolling(4).mean())
    )

    df['rolling_std_4'] = (
        df.groupby('State')['Sales']
        .transform(lambda x: x.rolling(4).std())
    )

    # Date Features
    df['month'] = df['Date'].dt.month
    df['week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['Date'].dt.quarter

    df.dropna(inplace=True)

    return df