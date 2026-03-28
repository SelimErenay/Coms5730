import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("data/heart_attack_prediction_dataset.csv")
    target_col = "Heart Attack Risk (Binary)"

    print("Shape:")
    print(df.shape)
    print()

    print("Columns:")
    print(df.columns.tolist())
    print()

    print("Missing Values:")
    print(df.isnull().sum())
    print()

    print("Duplicate Rows:")
    print(df.duplicated().sum())
    print()

    print("Class Distribution:")
    print(df[target_col].value_counts())
    print()

    print("Class Distribution (Normalized):")
    print(df[target_col].value_counts(normalize=True))
    print()

    print("Summary Statistics:")
    print(df.describe())
    print()

    print("Mean Values by Class:")
    print(df.groupby(target_col).mean(numeric_only=True))
    print()

    numeric_df = df.select_dtypes(include=["number"]).drop(
        columns=["Heart Attack Risk (Text)"], errors="ignore"
    )

    corr = numeric_df.corr()

    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.show()

    target_corr = corr[target_col].sort_values(ascending=False)
    print("Feature Correlation With Target:")
    print(target_corr)
    print()

    features_to_plot = [
        "Age",
        "BMI",
        "Cholesterol",
        "Triglycerides",
        "Exercise Hours Per Week",
        "Sedentary Hours Per Day",
        "Systolic blood pressure",
        "Diastolic blood pressure"
    ]

    for feature in features_to_plot:
        if feature in df.columns:
            plt.figure()
            sns.boxplot(x=target_col, y=feature, data=df)
            plt.title(f"{feature} vs {target_col}")
            plt.tight_layout()
            plt.show()

    categorical_features = [
        "Gender",
        "Diabetes",
        "Family History",
        "Smoking",
        "Obesity",
        "Alcohol Consumption",
        "Previous Heart Problems",
        "Medication Use",
        "Diet"
    ]

    for feature in categorical_features:
        if feature in df.columns:
            plt.figure()
            sns.countplot(data=df, x=feature, hue=target_col)
            plt.title(f"{feature} vs {target_col}")
            plt.tight_layout()
            plt.show()


if __name__ == "__main__":
    main()