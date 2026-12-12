
# ====================================================
# cleaning.py
# ====================================================

import numpy as np
import pandas as pd


TARGET_COLUMN = "attack_cat"

EXCLUDED_COLUMNS = [
    "id",
    "label",
    "attack_cat"
]

# Features selected for outlier investigation
OUTLIER_FEATURES = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload"
]

IQR_MULTIPLIER = 3.0


# =====================================================
# 1. DATA QUALITY AUDIT
# =====================================================

def audit_data(df, dataset_name):

    print("\n" + "=" * 55)
    print(f"DATA QUALITY AUDIT: {dataset_name}")
    print("=" * 55)

    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    missing = df.isnull().sum()

    print(missing[missing > 0])

    if missing.sum() == 0:
        print("No missing values found.")

    numeric_df = df.select_dtypes(include=["number"])

    infinite_count = np.isinf(numeric_df).sum().sum()

    print("\nInfinite values:", infinite_count)

    print("\nExact duplicates:", df.duplicated().sum())

    if "id" in df.columns:

        print(
            "Duplicates excluding ID:",
            df.drop(columns=["id"]).duplicated().sum()
        )

    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]

    print("\nConstant columns:", constant_columns)


# =====================================================
# 2. CLEAN TEXT VALUES
# =====================================================

def clean_text_values(df):

    df = df.copy()

    text_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for col in text_columns:

        df[col] = df[col].apply(
            lambda x: x.strip() if isinstance(x, str) else x
        )

        df[col] = df[col].replace("", np.nan)

    return df


# =====================================================
# 3. HANDLE INFINITE VALUES
# =====================================================

def handle_infinite_values(df):

    df = df.copy()

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    df[numeric_columns] = df[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


# =====================================================
# 4. REMOVE CONSTANT INPUT FEATURES
# =====================================================

def remove_constant_features(train_df, test_df):

    feature_columns = [
        col for col in train_df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    constant_columns = [
        col for col in feature_columns
        if train_df[col].nunique(dropna=False) <= 1
    ]

    if constant_columns:

        print("\nRemoving constant features:", constant_columns)

        train_df = train_df.drop(columns=constant_columns)
        test_df = test_df.drop(columns=constant_columns)

    return train_df, test_df


# =====================================================
# 5. REMOVE SAME-LABEL DUPLICATES
# =====================================================

def remove_duplicate_records(train_df):

    train_df = train_df.copy()

    feature_columns = [
        col for col in train_df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    # Features + attack category define a duplicate
    duplicate_columns = feature_columns + [TARGET_COLUMN]

    before = len(train_df)

    train_df = train_df.drop_duplicates(
        subset=duplicate_columns,
        keep="first"
    )

    removed = before - len(train_df)

    print("\nDuplicate removal:")
    print("Records before:", before)
    print("Duplicate records removed:", removed)
    print("Records remaining:", len(train_df))

    return train_df


# =====================================================
# 6. REMOVE OUTLIERS USING TRAINING IQR BOUNDS
# =====================================================

def remove_outliers(train_df):

    train_df = train_df.copy()

    selected_features = [
        col for col in OUTLIER_FEATURES
        if col in train_df.columns
    ]

    if not selected_features:
        print("\nNo selected outlier features found.")
        return train_df

    # Learn IQR bounds from training data only
    Q1 = train_df[selected_features].quantile(0.25)
    Q3 = train_df[selected_features].quantile(0.75)

    IQR = Q3 - Q1

    lower_bounds = Q1 - IQR_MULTIPLIER * IQR
    upper_bounds = Q3 + IQR_MULTIPLIER * IQR

    # A row is flagged if ANY selected feature is outside its bounds
    outlier_mask = (
        (train_df[selected_features] < lower_bounds) |
        (train_df[selected_features] > upper_bounds)
    ).any(axis=1)

    before = len(train_df)
    removed_df = train_df[outlier_mask].copy()

    print("\nOutlier removal:")
    print("Detection method: IQR")
    print("IQR multiplier:", IQR_MULTIPLIER)
    print("Features examined:", selected_features)
    print("Potential outlier rows:", len(removed_df))

    if not removed_df.empty:

        print("\nOutlier records by attack category:")
        print(removed_df[TARGET_COLUMN].value_counts())

    # Remove flagged rows
    train_df = train_df[~outlier_mask].copy()

    print("\nOutlier records removed:", before - len(train_df))
    print("Records remaining:", len(train_df))

    return train_df


# =====================================================
# 7. MAIN CLEANING FUNCTION
# =====================================================

def clean_datasets(train_df, test_df):

    train_df = train_df.copy()
    test_df = test_df.copy()

    print("\nORIGINAL TRAINING DISTRIBUTION:")
    print(train_df[TARGET_COLUMN].value_counts())

    audit_data(train_df, "TRAINING DATA")
    audit_data(test_df, "TESTING DATA")

    # Clean formatting
    train_df = clean_text_values(train_df)
    test_df = clean_text_values(test_df)

    # Replace infinite values
    train_df = handle_infinite_values(train_df)
    test_df = handle_infinite_values(test_df)

    # Remove constant features using training data
    train_df, test_df = remove_constant_features(
        train_df,
        test_df
    )

    # Check target values
    if train_df[TARGET_COLUMN].isnull().any():
        raise ValueError("Training target contains missing values.")

    if test_df[TARGET_COLUMN].isnull().any():
        raise ValueError("Testing target contains missing values.")

    # Remove duplicates from training only
    train_df = remove_duplicate_records(train_df)

    # Remove training outliers
    train_df = remove_outliers(train_df)

    # Verify feature columns
    if set(train_df.columns) != set(test_df.columns):
        raise ValueError("Training and testing columns do not match.")

    test_df = test_df[train_df.columns]

    print("\nFINAL TRAINING DISTRIBUTION:")
    print(train_df[TARGET_COLUMN].value_counts())

    print("\n" + "=" * 55)
    print("CLEANING COMPLETED")
    print("=" * 55)

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    return train_df, test_df


# =====================================================
# 8. TEST CLEANING MODULE
# =====================================================

if __name__ == "__main__":

    from pathlib import Path

    project_dir = Path(__file__).resolve().parent.parent

    train_df = pd.read_csv(
        project_dir / "data" / "UNSW_NB15_training-set.csv"
    )

    test_df = pd.read_csv(
        project_dir / "data" / "UNSW_NB15_testing-set.csv"
    )

    train_df, test_df = clean_datasets(
        train_df,
        test_df
    )

    print("\nCleaning module tested successfully!")
