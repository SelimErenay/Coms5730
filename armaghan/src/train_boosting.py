from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)
from sklearn.utils.class_weight import compute_sample_weight

from armaghan.src.preprocess import load_raw_data, clean_data

ROOT = Path(__file__).resolve().parents[2]
TARGET = "Heart Attack Risk (Binary)"
RANDOM_STATE = 42


def print_class_distribution(y, name):
    counts = y.value_counts().sort_index()
    proportions = y.value_counts(normalize=True).sort_index()

    print(f"\n{name} class counts:")
    print(counts)

    print(f"\n{name} class proportions:")
    print(proportions.round(4))


def get_feature_lists(df: pd.DataFrame):
    categorical_cols = [
        "Diabetes",
        "Family History",
        "Smoking",
        "Obesity",
        "Alcohol Consumption",
        "Diet",
        "Previous Heart Problems",
        "Medication Use",
        "Gender"
    ]

    numeric_cols = [col for col in df.columns if col not in categorical_cols + [TARGET]]

    return categorical_cols, numeric_cols


def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def encode_features(X_train, X_val, X_test, categorical_cols):
    X_train_enc = pd.get_dummies(X_train, columns=categorical_cols, drop_first=False)
    X_val_enc = pd.get_dummies(X_val, columns=categorical_cols, drop_first=False)
    X_test_enc = pd.get_dummies(X_test, columns=categorical_cols, drop_first=False)

    train_columns = X_train_enc.columns
    X_val_enc = X_val_enc.reindex(columns=train_columns, fill_value=0)
    X_test_enc = X_test_enc.reindex(columns=train_columns, fill_value=0)

    return X_train_enc, X_val_enc, X_test_enc


def evaluate_model(model, X, y, dataset_name):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    results = {
        "dataset": dataset_name,
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
    }

    return results


def print_results(title, results_dict):
    print(f"\n{title}")
    print("-" * len(title))
    for key, value in results_dict.items():
        if key != "dataset":
            print(f"{key}: {value:.4f}")


def main():
    raw_df = load_raw_data()
    cleaned_df = clean_data(raw_df)

    print("Raw shape:", raw_df.shape)
    print("Cleaned shape:", cleaned_df.shape)

    categorical_cols, numeric_cols = get_feature_lists(cleaned_df)

    print("\nCategorical columns:")
    print(categorical_cols)

    print("\nNumeric columns:")
    print(numeric_cols)

    X = cleaned_df.drop(columns=[TARGET]).copy()
    y = cleaned_df[TARGET].astype(int).copy()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("\nSplit shapes before encoding:")
    print("X_train:", X_train.shape)
    print("X_val:  ", X_val.shape)
    print("X_test: ", X_test.shape)

    print_class_distribution(y_train, "Train")
    print_class_distribution(y_val, "Validation")
    print_class_distribution(y_test, "Test")

    X_train_enc, X_val_enc, X_test_enc = encode_features(
        X_train, X_val, X_test, categorical_cols
    )

    print("\nEncoded shapes:")
    print("X_train_enc:", X_train_enc.shape)
    print("X_val_enc:  ", X_val_enc.shape)
    print("X_test_enc: ", X_test_enc.shape)

    print("\nAny missing values after encoding?")
    print("Train:", X_train_enc.isnull().sum().sum())
    print("Val:  ", X_val_enc.isnull().sum().sum())
    print("Test: ", X_test_enc.isnull().sum().sum())

    # -----------------------------
    # Model 1: no imbalance handling
    # -----------------------------
    model_plain = GradientBoostingClassifier(random_state=RANDOM_STATE)
    model_plain.fit(X_train_enc, y_train)

    val_results_plain = evaluate_model(model_plain, X_val_enc, y_val, "validation")
    print_results("Gradient Boosting - No imbalance handling (Validation)", val_results_plain)

    # -----------------------------
    # Model 2: with imbalance handling using sample weights
    # -----------------------------
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    model_weighted = GradientBoostingClassifier(random_state=RANDOM_STATE)
    model_weighted.fit(X_train_enc, y_train, sample_weight=sample_weights)

    val_results_weighted = evaluate_model(model_weighted, X_val_enc, y_val, "validation")
    print_results("Gradient Boosting - Weighted training (Validation)", val_results_weighted)


if __name__ == "__main__":
    main()