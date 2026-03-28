from data_preprocessing import load_and_preprocess_data
from RandomForest import train_random_forest, evaluate_random_forest, plot_feature_importance


def main():
    file_path = "data/heart_attack_prediction_dataset.csv"
    target_column = "Heart Attack Risk (Binary)"

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(
        file_path, target_column
    )

    model = train_random_forest(
        X_train,
        y_train,
        n_estimators=200,
        max_depth=None,
        criterion="gini",
        class_weight={0: 1, 1: 3},
        random_state=42
    )

    evaluate_random_forest(model, X_val, y_val, dataset_name="Validation")
    evaluate_random_forest(model, X_test, y_test, dataset_name="Test")

    plot_feature_importance(model, X_train.columns, top_n=10)


if __name__ == "__main__":
    main()