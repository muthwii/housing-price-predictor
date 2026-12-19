"""Clean the raw CSV and write train / validation / test splits (70 / 15 / 15)."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import FEATURES, PROCESSED_DIR, RAW_DATA, TARGET, setup_mlflow


def split_by_house(df, test_size):
    """Split so that repeat sales of one house never land on both sides."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    first, second = next(splitter.split(df, groups=df["id"]))
    return df.iloc[first], df.iloc[second]


def main():
    df = pd.read_csv(RAW_DATA)
    raw_rows = len(df)
    # Drop obvious data-entry errors: no bedrooms, no bathrooms, or 33 bedrooms.
    df = df[(df["bedrooms"].between(1, 15)) & (df["bathrooms"] > 0)]
    df = df.dropna(subset=FEATURES + [TARGET])
    print(f"Loaded {raw_rows} rows, kept {len(df)} after cleaning")

    train, rest = split_by_house(df, 0.30)
    val, test = split_by_house(rest, 0.50)

    PROCESSED_DIR.mkdir(exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows")

    setup_mlflow()  # create the experiment once, before the training tasks start


if __name__ == "__main__":
    main()
