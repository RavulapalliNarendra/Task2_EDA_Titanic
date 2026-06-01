import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure output directory exists
os.makedirs("screenshots", exist_ok=True)

# Load dataset
# NOTE: File is located under Titanic/ in this project.
df = pd.read_csv("Titanic/Titanic-Dataset.csv")


# First 5 rows
print(df.head())

# Dataset information
print(df.info())

# Statistical summary
print(df.describe())

# Missing values
print(df.isnull().sum())

# Histogram
df.hist(figsize=(10, 8))
plt.savefig("screenshots/histogram.png")
plt.show()

# Survival Count
sns.countplot(x='Survived', data=df)
plt.savefig("screenshots/survival.png")
plt.show()

# Boxplot
sns.boxplot(x=df['Fare'])
plt.savefig("screenshots/boxplot.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap='coolwarm')

plt.savefig("screenshots/heatmap.png")
plt.show()

