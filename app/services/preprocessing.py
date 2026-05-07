import pandas as pd


def load_and_preprocess(filepath):

    df = pd.read_excel(filepath)

    df['Date'] = pd.to_datetime(df['Date'])

    df['Total'] = (
        df['Total']
        .astype(str)
        .str.replace(',', '')
        .astype(float)
    )

    weekly_df = (
        df.groupby(
            ['State', pd.Grouper(key='Date', freq='W')]
        )['Total']
        .sum()
        .reset_index()
    )

    weekly_df.rename(
        columns={'Total': 'Sales'},
        inplace=True
    )

    return weekly_df