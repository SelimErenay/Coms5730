from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)
import matplotlib.pyplot as plt


def train_random_forest(X_train, y_train, **kwargs):
    model = RandomForestClassifier(
        n_estimators=kwargs.get("n_estimators", 100),
        max_depth=kwargs.get("max_depth", None),
        min_samples_split=kwargs.get("min_samples_split", 2),
        min_samples_leaf=kwargs.get("min_samples_leaf", 1),
        max_features=kwargs.get("max_features", "sqrt"),
        criterion=kwargs.get("criterion", "gini"),
        class_weight=kwargs.get("class_weight", None),
        random_state=kwargs.get("random_state", 42)
    )

    model.fit(X_train, y_train)
    return model


def evaluate_random_forest(model, X, y, dataset_name="Dataset"):
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    accuracy = accuracy_score(y, preds)
    roc_auc = roc_auc_score(y, probs)
    pr_auc = average_precision_score(y, probs)
    cm = confusion_matrix(y, preds)

    print(f"\n--- {dataset_name} Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(classification_report(y, preds))
    print(cm)

    return {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "predictions": preds,
        "probabilities": probs
    }


def plot_feature_importance(model, feature_names, top_n=None):
    importances = model.feature_importances_

    feature_importance_pairs = list(zip(feature_names, importances))
    feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)

    if top_n is not None:
        feature_importance_pairs = feature_importance_pairs[:top_n]

    sorted_features = [x[0] for x in feature_importance_pairs]
    sorted_importances = [x[1] for x in feature_importance_pairs]

    plt.figure(figsize=(10, 6))
    plt.barh(sorted_features[::-1], sorted_importances[::-1])
    plt.xlabel("Importance")
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.show()