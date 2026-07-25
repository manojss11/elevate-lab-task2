import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Load the dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Display first 5 rows
print(df.head())

# Shape of the dataset
print("\nShape of the dataset:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Data types
print("\nData Types:")
print(df.dtypes)
# Fill missing values in Age with the median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing values in Embarked with the mode (most frequent value)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop the Cabin column because it has too many missing values
df.drop("Cabin", axis=1, inplace=True)

# Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
# Create a LabelEncoder object
le = LabelEncoder()

# Convert 'Sex' column into numbers
df["Sex"] = le.fit_transform(df["Sex"])

# Convert 'Embarked' column into numbers
df["Embarked"] = le.fit_transform(df["Embarked"])

# Display the first 5 rows after encoding
print("\nDataset After Encoding:")
print(df.head())
# Create a StandardScaler object
scaler = StandardScaler()

# Standardize the Age and Fare columns
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

# Display the first 5 rows after standardization
print("\nDataset After Standardization:")
print(df.head())
# Create boxplots for Age and Fare

plt.figure(figsize=(10,5))

# Age Boxplot
plt.subplot(1,2,1)
sns.boxplot(y=df["Age"])
plt.title("Boxplot of Age")

# Fare Boxplot
plt.subplot(1,2,2)
sns.boxplot(y=df["Fare"])
plt.title("Boxplot of Fare")

plt.tight_layout()
plt.show()
# Function to remove outliers using the IQR method
def remove_outliers(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    return data[(data[column] >= lower) & (data[column] <= upper)]

# Remove outliers from Age and Fare
df = remove_outliers(df, "Age")
df = remove_outliers(df, "Fare")

# Display the new shape of the dataset
print("\nShape After Removing Outliers:")
print(df.shape)
# Function to remove outliers using IQR
def remove_outliers(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    return data[(data[column] >= lower) & (data[column] <= upper)]

# Remove outliers
df = remove_outliers(df, "Age")
df = remove_outliers(df, "Fare")

print("\nShape after removing outliers:")
print(df.shape)
# Save the cleaned dataset
df.to_csv("Titanic_Cleaned.csv", index=False)

print("\nCleaned dataset saved as Titanic_Cleaned.csv")