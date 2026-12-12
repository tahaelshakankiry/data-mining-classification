
# =====================================================
# class_imbalance.py
# =====================================================

import numpy as np
import pandas as pd

from sklearn.utils.class_weight import compute_class_weight

from preprocessing import (
    load_datasets,
    split_features_target
)


# =====================================================
# 1. DISPLAY CLASS DISTRIBUTION
# =====================================================

def display_class_distribution(y_train):

    class_counts = y_train.value_counts()

    class_percentages = (
        y_train.value_counts(normalize=True) * 100
    )

    distribution = pd.DataFrame({
        "Count": class_counts,
        "Percentage": class_percentages
    })

    print("\nClass Distribution:")
    print(distribution.round(2))

    return distribution


# =====================================================
# 2. CALCULATE CLASS WEIGHTS
# =====================================================

def calculate_class_weights(y_train):

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = dict(zip(classes, weights))

    return class_weights


# =====================================================
# 3. DISPLAY CLASS WEIGHTS
# =====================================================

def display_class_weights(class_weights):

    print("\nCalculated Class Weights:")

    for category, weight in class_weights.items():

        print(f"{category}: {weight:.4f}")


# =====================================================
# 4. TEST CLASS IMBALANCE MODULE
# =====================================================

if __name__ == "__main__":

    train_df, test_df = load_datasets()

    X_train, y_train, X_test, y_test = (
        split_features_target(train_df, test_df)
    )

    distribution = display_class_distribution(
        y_train
    )

    class_weights = calculate_class_weights(
        y_train
    )

    display_class_weights(class_weights)

    print("\nNumber of classes:", len(class_weights))

    print("Training records:", len(y_train))

    print("\nClass imbalance analysis completed!")
