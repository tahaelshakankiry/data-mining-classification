
# =====================================================
# preprocessing.py
# =====================================================

import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from cleaning import clean_datasets


# =====================================================
# 1. DATASET PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_DIR / "data" / "UNSW_NB15_training-set.csv"
TEST_PATH = PROJECT_DIR / "data" / "UNSW_NB15_testing-set.csv"


# =====================================================
# 2. LOAD AND CLEAN DATASETS
# =====================================================

def load_datasets():

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    train_df, test_df = clean_datasets(
        train_df,
        test_df
    )

    return train_df, test_df


# =====================================================
# 3. SEPARATE FEATURES AND TARGET
# =====================================================

def split_features_target(train_df, test_df):

    excluded_columns = ["id", "label", "attack_cat"]

    X_train = train_df.drop(
        columns=excluded_columns
    )

    y_train = train_df["attack_cat"]

    X_test = test_df.drop(
        columns=excluded_columns
    )

    y_test = test_df["attack_cat"]

    X_test = X_test[X_train.columns]

    return X_train, y_train, X_test, y_test


# =====================================================
# 4. IDENTIFY FEATURE TYPES
# =====================================================

def get_feature_columns(X_train):

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    return numeric_features, categorical_features


# =====================================================
# 5. CREATE PREPROCESSING PIPELINE
# =====================================================

def create_preprocessor(X_train, scale_numeric=True):

    numeric_features, categorical_features = (
        get_feature_columns(X_train)
    )

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:

        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features)
        ]
    )

    return preprocessor


# =====================================================
# 6. TEST PREPROCESSING
# =====================================================

if __name__ == "__main__":

    train_df, test_df = load_datasets()

    X_train, y_train, X_test, y_test = (
        split_features_target(train_df, test_df)
    )

    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=True
    )

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("\nPreprocessing Results")

    print("Training shape:", X_train_processed.shape)
    print("Testing shape:", X_test_processed.shape)

    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)

    print("\nPreprocessing completed successfully!")
