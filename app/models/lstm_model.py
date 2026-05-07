import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)

from sklearn.preprocessing import MinMaxScaler


def create_sequences(data, seq_length):

    X = []
    y = []

    for i in range(len(data) - seq_length):

        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])

    return np.array(X), np.array(y)


def train_lstm(train_df, valid_df):

    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(
        train_df[['Sales']]
    )

    seq_length = 4

    X_train, y_train = create_sequences(
        train_scaled,
        seq_length
    )

    model = Sequential([
        LSTM(64, return_sequences=True,
             input_shape=(seq_length, 1)),
        Dropout(0.2),

        LSTM(32),

        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=8,
        verbose=0
    )

    valid_scaled = scaler.transform(
        valid_df[['Sales']]
    )

    X_valid, y_valid = create_sequences(
        valid_scaled,
        seq_length
    )

    preds = model.predict(X_valid)

    preds = scaler.inverse_transform(preds)

    y_valid = scaler.inverse_transform(y_valid)

    return model, preds.flatten(), y_valid.flatten()