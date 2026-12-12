
import pandas as pd
from collections import Counter

from preprocessing import load_datasets, split_features_target


def analyze_duplicates(df, dataset_name):
    print(f"\n{'=' * 60}")
    print(f"DUPLICATE ANALYSIS: {dataset_name}")
    print(f"{'=' * 60}")

    # Features only: exclude ID and both target columns
    feature_columns = [
        col for col in df.columns
        if col not in ["id", "label", "attack_cat"]
    ]

    # Find records with identical features
    duplicate_mask = df.duplicated(
        subset=feature_columns,
        keep=False
    )

    duplicate_records = df[duplicate_mask]

    print("Total records:", len(df))
    print("Records involved in duplicate feature groups:",
          len(duplicate_records))
    print("Unique feature records:",
          df[feature_columns].drop_duplicates().shape[0])

    if duplicate_records.empty:
        print("No duplicate feature records found.")
        return

    # Check whether identical features have conflicting attack categories
    grouped = duplicate_records.groupby(
        feature_columns,
        dropna=False
    )

    conflicting_groups = grouped["attack_cat"].nunique()
    conflicting_groups = conflicting_groups[conflicting_groups > 1]

    print("\nDuplicate feature groups:", len(grouped))
    print("Groups with conflicting attack categories:",
          len(conflicting_groups))

    # Show the most common attack categories among duplicate records
    print("\nAttack category distribution in duplicate records:")
    print(duplicate_records["attack_cat"].value_counts())

    # Show examples of conflicting labels
    if len(conflicting_groups) > 0:
        print("\nExamples of conflicting duplicate records:")
        conflict_keys = list(conflicting_groups.index[:5])

        for key in conflict_keys:
            if not isinstance(key, tuple):
                key = (key,)

            mask = pd.Series(True, index=df.index)

            for col, value in zip(feature_columns, key):
                if pd.isna(value):
                    mask &= df[col].isna()
                else:
                    mask &= df[col].eq(value)

            print(df.loc[mask, feature_columns + ["attack_cat"]])


def main():
    train_df, test_df = load_datasets()

    analyze_duplicates(train_df, "TRAINING DATA")
    analyze_duplicates(test_df, "TESTING DATA")


if __name__ == "__main__":
    main()
