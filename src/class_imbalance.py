
import pandas as pd
import numpy as np

from sklearn.utils.class_weight import compute_class_weight


# load training dataset

train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")

y_train = train_df["attack_cat"]



# display class distribution

print("=" * 50)
print("CLASS DISTRIBUTION")
print("=" * 50)

class_counts = y_train.value_counts()

print(class_counts)


# calculate class percentage

class_percentages = (
    y_train.value_counts(normalize=True) * 100
)

print("\nClass percentages:")
print(class_percentages.round(2))



# calculate weights


classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))



# display weights

print("\nCalculated class weights:")

for category, weight in class_weights.items():

    print(f"{category}: {weight:.4f}")



# final summary


print("\n" + "=" * 50)
print("CLASS IMBALANCE ANALYSIS COMPLETED")
print("=" * 50)

print("Number of classes:", len(classes))

print("Total training records:", len(y_train))

print("Highest class count:", class_counts.max())

print("Lowest class count:", class_counts.min())

print("Class weights calculated successfully!")
