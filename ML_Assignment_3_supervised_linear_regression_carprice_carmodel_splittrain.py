
print("------ASSIGNMENT 3_SUPERVISED LEARNING_LINEAR REGRESSION-----")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("carprices_model_updated.csv")

print("Original Data:")
print(df.head())

# Features: Car Model, Mileage, Age
X = df[["Car Model", "Mileage", "Age(yrs)"]]
y = df["Sell Price($)"]

print("------Data preprocessing-----")

print("------transforming categorical data to numeric-----")
# """OneHotEncode Car Model"""
encoder = OneHotEncoder(drop="first", sparse_output=False)
X_encoded = encoder.fit_transform(X[["Car Model"]])

# """Convert encoded array to DataFrame"""
encoded_df = pd.DataFrame(X_encoded, columns=encoder.get_feature_names_out(["Car Model"]))

# """Combine with numeric features"""
X_final = pd.concat([encoded_df, X[["Mileage", "Age(yrs)"]].reset_index(drop=True)], axis=1)

print("---Processed Features---")
print(X_final.head())

# Train/Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_final, y, train_size=0.8, random_state=42)

# """Train Linear Regression"""
print("------Train Linear Regression model-----")

model = LinearRegression()
model.fit(X_train, y_train)

# """Predict on Test Set"""

print("------Predict on Test Set-----")

y_pred = model.predict(X_test)

print("\nTest Data (Encoded):")
print(X_test)
print("\nPredicted Prices:")
print(y_pred)


# """Evaluate Model"""

print("------Evaluate Model-----")

r2 = r2_score(y_test, y_pred)
print("R² Score on Test Data:", r2)

print("1.The model explains 95% of the variation in selling price for the test set")
print("2.This is a strong indicator that the model is capturing the relationship between Mileage, Age, and Car Model effectivelprint")
print("3.the predictions are very close to the actual prices for those unseen test rows.")


# -------------------------------
# """Visualizations"""
# -------------------------------
print("Visualization to analyse - "
      "pie-chart ,"
      "Histogram,"
      "Boxplot,"
      "Heatmap,"
      "scatterplot")

# Pie chart: distribution of car models
plt.figure(figsize=(6,6))
df["Car Model"].value_counts().plot.pie(autopct="%1.1f%%", startangle=90, colors=sns.color_palette("pastel"))
plt.title("Car Model Distribution")
plt.ylabel("")
plt.show()

# Histogram: distribution of selling prices
plt.figure(figsize=(8,6))
plt.hist(df["Sell Price($)"], bins=10, color="skyblue", edgecolor="black")
plt.xlabel("Sell Price ($)")
plt.ylabel("Total number of Car")
plt.title("Distribution of Selling Prices")
plt.show()


# Boxplot: Selling Price vs Car Model
plt.figure(figsize=(8,6))
sns.boxplot(x="Car Model", y="Sell Price($)", hue="Car Model", data=df, palette="pastel", legend=False)

plt.title("Selling Price Distribution by Car Model")
plt.xlabel("Car Model")
plt.ylabel("Sell Price ($)")
plt.show()


# Heatmap: correlation between numeric features
plt.figure(figsize=(8,6))
corr = df[["Mileage", "Age(yrs)", "Sell Price($)"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()


# Scatter plot: Selling Price vs Mileage
plt.figure(figsize=(8,6))
sns.scatterplot(x="Mileage", y="Sell Price($)", hue="Car Model", data=df, palette="Set2", s=100)

plt.title("Selling Price vs Mileage by Car Model")
plt.xlabel("Mileage")
plt.ylabel("Sell Price ($)")
plt.legend(title="Car Model")
plt.show()
