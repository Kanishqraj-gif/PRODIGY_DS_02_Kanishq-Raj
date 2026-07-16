import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Create Output Folder
# -------------------------------
os.makedirs("Output", exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("Data/train.csv")

# -------------------------------
# Dataset Overview
# -------------------------------
print("=" * 50)
print("First Five Rows")
print("=" * 50)
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------------
# Data Cleaning
# -------------------------------

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column due to excessive missing values
df.drop("Cabin", axis=1, inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# -------------------------------
# Set Plot Style
# -------------------------------
sns.set(style="whitegrid")

# -------------------------------
# 1. Survival Count
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(data=df, x="Survived")
plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Number of Passengers")
plt.savefig("Output/survival_count.png")
plt.close()

# -------------------------------
# 2. Survival by Gender
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.savefig("Output/survival_gender.png")
plt.close()

# -------------------------------
# 3. Survival by Passenger Class
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
plt.savefig("Output/passenger_class.png")
plt.close()

# -------------------------------
# 4. Age Distribution
# -------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("Output/age_distribution.png")
plt.close()

# -------------------------------
# 5. Fare Distribution
# -------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Distribution")
plt.savefig("Output/fare_boxplot.png")
plt.close()

# -------------------------------
# 6. Correlation Heatmap
# -------------------------------
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(8,6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)
plt.title("Correlation Heatmap")
plt.savefig("Output/correlation_heatmap.png")
plt.close()

# -------------------------------
# 7. Age vs Survival
# -------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Survived", y="Age")
plt.title("Age vs Survival")
plt.savefig("Output/age_vs_survival.png")
plt.close()

# -------------------------------
# 8. Fare vs Passenger Class
# -------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Pclass", y="Fare")
plt.title("Fare vs Passenger Class")
plt.savefig("Output/fare_vs_class.png")
plt.close()

# -------------------------------
# 9. Embarked vs Survival
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(data=df, x="Embarked", hue="Survived")
plt.title("Embarked vs Survival")
plt.savefig("Output/embarked_vs_survival.png")
plt.close()

# -------------------------------
# Insights
# -------------------------------
print("\n" + "=" * 50)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 50)

print("\nKey Insights:")
print("1. Female passengers had a higher survival rate than male passengers.")
print("2. First-class passengers survived more frequently than second and third class.")
print("3. Most passengers were between 20 and 40 years old.")
print("4. Fare distribution contains several outliers.")
print("5. Passenger class strongly influenced survival.")
print("6. Missing values were successfully handled.")
print("\nAll graphs have been saved in the Output folder.")