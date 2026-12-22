import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load raw dataset
df = pd.read_csv("raw_sales.csv")

print("Original records:", len(df))
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates().copy()

# Handle missing values
df["Sales"] = df["Sales"].fillna(df["Sales"].median())
df["Category"] = df["Category"].fillna(df["Category"].mode()[0])
df["Region"] = df["Region"].fillna(df["Region"].mode()[0])

# Detect outliers using IQR
q1 = df["Sales"].quantile(0.25)
q3 = df["Sales"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outliers = df[(df["Sales"] < lower) | (df["Sales"] > upper)]
print("Outliers detected:", len(outliers))

# Remove flagged outliers for this demonstration
df = df[df["Sales"].between(lower, upper)].copy()

# Save cleaned dataset
df.to_csv("cleaned_sales.csv", index=False)

# Create dashboard
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

df.groupby("Category")["Sales"].sum().plot(
    kind="bar", ax=axes[0, 0]
)
axes[0, 0].set_title("Sales by Category")

df.groupby("Region")["Sales"].sum().plot(
    kind="bar", ax=axes[0, 1]
)
axes[0, 1].set_title("Sales by Region")

sns.histplot(data=df, x="Sales", bins=10, ax=axes[1, 0])
axes[1, 0].set_title("Sales Distribution")

sns.boxplot(data=df, y="Sales", ax=axes[1, 1])
axes[1, 1].set_title("Sales Boxplot")

fig.suptitle("Sales Analysis Dashboard", fontsize=18)
plt.tight_layout()
plt.savefig("dashboard.png", dpi=300)
plt.close()

print("Cleaned records:", len(df))
print("Total sales:", df["Sales"].sum())
print("Top category:", df.groupby("Category")["Sales"].sum().idxmax())
print("Top region:", df.groupby("Region")["Sales"].sum().idxmax())
