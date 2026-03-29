from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "heart_attack_prediction_dataset.csv"
OUTPUT_PATH = ROOT / "armaghan" / "results" / "cleaned_heart_attack_data.csv"

TARGET = "Heart Attack Risk (Binary)"


def load_raw_data():
    return pd.read_csv(DATA_PATH)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Clean Gender into binary 0/1
    gender_map = {
        "Male": 1,
        "Female": 0,
        "1.0": 1,
        "0.0": 0,
        "1": 1,
        "0": 0
    }

    df["Gender"] = df["Gender"].astype(str).str.strip().map(gender_map)

    # Drop target-adjacent column
    df = df.drop(columns=["Heart Attack Risk (Text)"])

    # Drop rows with missing values for this first-pass baseline
    df = df.dropna().copy()

    # Cast binary columns to int
    binary_cols = [
        "Diabetes",
        "Family History",
        "Smoking",
        "Obesity",
        "Previous Heart Problems",
        "Medication Use",
        "Gender",
        TARGET
    ]

    for col in binary_cols:
        df[col] = df[col].astype(int)

    return df


def save_clean_data(df: pd.DataFrame):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)


def main():
    raw_df = load_raw_data()
    cleaned_df = clean_data(raw_df)

    rows_before = len(raw_df)
    rows_after = len(cleaned_df)
    dropped_rows = rows_before - rows_after

    print("Raw shape:", raw_df.shape)
    print("Cleaned shape:", cleaned_df.shape)
    print("Rows dropped:", dropped_rows)

    print("\nColumns after cleaning:")
    print(cleaned_df.columns.tolist())

    print("\nMissing values after cleaning:")
    print(cleaned_df.isnull().sum().sort_values(ascending=False))

    print("\nTarget distribution after cleaning:")
    print(cleaned_df[TARGET].value_counts())

    print("\nGender unique values after cleaning:")
    print(sorted(cleaned_df["Gender"].unique()))

    save_clean_data(cleaned_df)
    print(f"\nCleaned file saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()