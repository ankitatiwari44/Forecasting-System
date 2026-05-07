from fastapi import APIRouter
import pandas as pd


router = APIRouter()


@router.get("/forecast/{state}")
def forecast(state: str):

    filepath = (
        f'outputs/forecasts/'
        f'{state}_forecast.csv'
    )

    df = pd.read_csv(filepath)

    return {
        "state": state,
        "forecast": df.to_dict(
            orient='records'
        )
    }