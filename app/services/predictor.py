import joblib


def load_model(state):

    model_path = f'app/saved_models/{state}.pkl'

    model = joblib.load(model_path)

    return model