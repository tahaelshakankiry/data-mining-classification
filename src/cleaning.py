
import pandas as pd
import numpy as np


# =====================================================
# 1. LOAD THE DATASETS
# =====================================================

train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# =====================================================
# 2. CHECK MISSING VALUES
# =====================================================

print("\n" + "=" * 60)
print("MISSING VALUES CHECK")
print("=" * 60)

train_missing = train_df.isnull().sum()
test_missing = test_df.isnull().sum()

print("\nTraining missing values:")
print(train_missing[train_missing > 0])

print("Total missing values in training:", train_missing.sum())

print("\nTesting missing values:")
print(test_missing[test_missing > 0])

print("Total missing values in testing:", test_missing.sum())


# =====================================================
# 3. CHECK INFINITE VALUES
# =====================================================

print("\n" + "=" * 60)
print("INFINITE VALUES CHECK")
print("=" * 60)

train_numeric = train_df.select_dtypes(include="number")
test_numeric = test_df.select_dtypes(include="number")

train_inf = np.isinf(train_numeric).sum().sum()
test_inf = np.isinf(test_numeric).sum().sum()

print("Infinite values in training:", train_inf)
print("Infinite values in testing:", test_inf)


# =====================================================
# 4. CHECK DUPLICATE RECORDS
# =====================================================

print("\n" + "=" * 60)
print("DUPLICATE RECORDS CHECK")
print("=" * 60)

# Exact duplicates including ID
train_duplicates = train_df.duplicated().sum()
test_duplicates = test_df.duplicated().sum()

print("Exact training duplicates:", train_duplicates)
print("Exact testing duplicates:", test_duplicates)

# Duplicates after excluding ID
train_without_id = train_df.drop(columns=["id"], errors="ignore")
test_without_id = test_df.drop(columns=["id"], errors="ignore")

train_duplicates_no_id = train_without_id.duplicated().sum()
test_duplicates_no_id = test_without_id.duplicated().sum()

print("\nTraining duplicates excluding ID:",
      train_duplicates_no_id)

print("Testing duplicates excluding ID:",
      test_duplicates_no_id)


# =====================================================
# 5. CHECK CONSTANT COLUMNS
# =====================================================

print("\n" + "=" * 60)
print("CONSTANT COLUMNS CHECK")
print("=" * 60)

constant_columns = [
    col for col in train_df.columns
    if train_df[col].nunique(dropna=False) <= 1
]

if constant_columns:
    print("Constant columns found:", constant_columns)
else:
    print("No constant columns found.")


# =====================================================
# 6. CHECK DATA TYPES
# =====================================================

print("\n" + "=" * 60)
print("DATA TYPES CHECK")
print("=" * 60)

print(train_df.dtypes)

print("\nCategorical columns:")

categorical_columns = train_df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print(categorical_columns)

print("\nNumerical columns:")

numeric_columns = train_df.select_dtypes(
    include="number"
).columns.tolist()

print(numeric_columns)


# =====================================================
# 7. CHECK CATEGORICAL VALUES
# =====================================================

print("\n" + "=" * 60)
print("CATEGORICAL VALUES CHECK")
print("=" * 60)

for col in categorical_columns:

    print(f"\nColumn: {col}")

    print("Number of unique values:",
          train_df[col].nunique())

    print("Most common values:")

    print(train_df[col].value_counts().head(15))

    # Check for leading/trailing whitespace
    string_values = train_df[col].dropna().astype(str)

    whitespace_count = (
        string_values != string_values.str.strip()
    ).sum()

    print("Values with extra spaces:", whitespace_count)


# =====================================================
# 8. CHECK INVALID NEGATIVE VALUES
# =====================================================

print("\n" + "=" * 60)
print("NEGATIVE VALUES CHECK")
print("=" * 60)

# Features that should not contain negative values
non_negative_features = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len"
]

for col in non_negative_features:

    if col in train_df.columns:

        negative_count = (train_df[col] < 0).sum()

        if negative_count > 0:
            print(f"{col}: {negative_count} negative values")

if not any(
    (train_df[col] < 0).any()
    for col in non_negative_features
    if col in train_df.columns
):
    print("No negative values found in checked features.")


# =====================================================
# 9. CHECK OUTLIERS USING IQR
# =====================================================

print("\n" + "=" * 60)
print("OUTLIER CHECK")
print("=" * 60)

# Exclude identifiers and target columns
features_for_outliers = train_df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

numeric_for_outliers = features_for_outliers.select_dtypes(
    include="number"
)

for col in numeric_for_outliers.columns:

    Q1 = numeric_for_outliers[col].quantile(0.25)

    Q3 = numeric_for_outliers[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR

    outliers = (
        (numeric_for_outliers[col] < lower_bound) |
        (numeric_for_outliers[col] > upper_bound)
    ).sum()

    if outliers > 0:

        print(f"\nFeature: {col}")

        print("Lower bound:", lower_bound)

        print("Upper bound:", upper_bound)

        print("Potential outliers:", outliers)


# =====================================================
# 10. CHECK TARGET LABELS
# =====================================================

print("\n" + "=" * 60)
print("TARGET LABELS CHECK")
print("=" * 60)

print("\nTraining attack categories:")
print(train_df["attack_cat"].value_counts())

print("\nTesting attack categories:")
print(test_df["attack_cat"].value_counts())

print("\nTraining missing target values:")
print(train_df["attack_cat"].isnull().sum())

print("\nTesting missing target values:")
print(test_df["attack_cat"].isnull().sum())


# Check consistency between label and attack_cat

train_inconsistent = (
    ((train_df["label"] == 0) &
     (train_df["attack_cat"] != "Normal")) |

    ((train_df["label"] == 1) &
     (train_df["attack_cat"] == "Normal"))
)

test_inconsistent = (
    ((test_df["label"] == 0) &
     (test_df["attack_cat"] != "Normal")) |

    ((test_df["label"] == 1) &
     (test_df["attack_cat"] == "Normal"))
)

print("\nInconsistent training target records:",
      train_inconsistent.sum())

print("Inconsistent testing target records:",
      test_inconsistent.sum())


# =====================================================
# 11. COMPARE TRAINING AND TESTING COLUMNS
# =====================================================

print("\n" + "=" * 60)
print("TRAINING / TESTING SCHEMA CHECK")
print("=" * 60)

train_columns = set(train_df.columns)

test_columns = set(test_df.columns)

print("Columns missing from testing:",
      train_columns - test_columns)

print("Extra columns in testing:",
      test_columns - train_columns)

print("\nTraining and testing column order matches:",
      train_df.columns.equals(test_df.columns))


# =====================================================
# 12. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("CLEANING AUDIT COMPLETED")
print("=" * 60)

print("Original training shape:", train_df.shape)

print("Original testing shape:", test_df.shape)

print("No original dataset was modified.")

print("Review the results before applying cleaning operations.")
