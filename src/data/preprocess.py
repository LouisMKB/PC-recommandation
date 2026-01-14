import pandas as pd

def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    

    df["total_reviews"] = df["Positive"] + df["Negative"]

    df = df[df["total_reviews"] > 0]
    df = df[df["Price"] <= 200]

    for col in ["Genres", "Tags", "Categories"]:
        df[col] = df[col].fillna("")
    df = df.reset_index(drop=True)
    return df
