
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Load the official training and testing datasets
train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# Separate input features (X) and target (y)
# Remove attack_cat, label, and id from the input features

X_train = train_df.drop(columns=["attack_cat", "label", "id"])
y_train = train_df["attack_cat"]

X_test = test_df.drop(columns=["attack_cat", "label", "id"])
y_test = test_df["attack_cat"]


# Identify numerical and categorical columns

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("Number of numerical features:", len(numeric_features))
print("Number of categorical features:", len(categorical_features))



# Create the preprocessing transformer

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# 5. Fit preprocessing on training data and transform it

X_train_processed = preprocessor.fit_transform(X_train)


# 6. Transform testing data using the same preprocessing

X_test_processed = preprocessor.transform(X_test)


# 7. Display the results

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)

print("Preprocessing completed successfully!")
