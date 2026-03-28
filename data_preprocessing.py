import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(file_path, target_column):
    df = pd.read_csv(file_path)

    df = df.drop_duplicates()

    df = df.fillna(df.mean(numeric_only=True))

    columns_to_drop = [target_column]
    if "Heart Attack Risk (Text)" in df.columns:
        columns_to_drop.append("Heart Attack Risk (Text)")

    X = df.drop(columns=columns_to_drop)
    y = df[target_column]

    if "Gender" in X.columns:
        X["Gender"] = X["Gender"].astype(str)

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test