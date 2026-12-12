
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read the training dataset
df = pd.read_csv("data/UNSW_NB15_training-set.csv")

# Display the number of rows and columns
print("Dataset Shape:", df.shape)

# Display the data type of each column
print(df.dtypes)

# Count records in each attack category
print(df["attack_cat"].value_counts())

# Count normal and attack records
print(df["label"].value_counts())


# Plot the distribution of attack categories
plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    y="attack_cat",
    order=df["attack_cat"].value_counts().index
)

plt.title("Distribution of Network Traffic Categories")
plt.xlabel("Number of Records")
plt.ylabel("Attack Category")
plt.tight_layout()
plt.show()


# Plot histograms of selected numerical features
numeric_columns = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate"]

df[numeric_columns].hist(figsize=(12, 8), bins=30)

plt.suptitle("Numerical Features Distribution")
plt.tight_layout()
plt.show()


#Calculate and visualize correlations
plt.figure(figsize=(14, 10))

correlation = df.select_dtypes(include="number").corr()

sns.heatmap(correlation, cmap="coolwarm", center=0)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()
