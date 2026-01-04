import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1. Load dataset from CSV file
# Ensure the path matches your folder structure exactly
data = pd.read_csv("02_data_science/salary_prediction/expeience_salary.csv")

# 2. Define features and target variable
# Note: Verified 'yearsExperience' spelling from dataset
X = data[["yearsExperience"]] 
y = data[["salary"]]

# 3. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and train the model in some kind of curve fitting
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make predictions
data["predicted_salary"] = model.predict(X)

# 6. Print Model Constants
# Using [0][0] and [0] to extract numbers from numpy arrays for rounding
print("Model Coefficient (Slope):", round(model.coef_[0][0], 2))
print("Model Intercept (Base Salary):", round(model.intercept_[0], 2))

# 7. Visualize the results
plt.scatter(X, y, color='blue', label='Actual Salary')
plt.plot(X, data["predicted_salary"], color='red', label='Predicted Salary')

# Formatting the plot
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Salary vs Experience Prediction (Linear Regression)')
plt.legend()
plt.grid(True)

# 8. Display the plot
plt.show()