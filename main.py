import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and target
X = data[["Hours"]]
y = data["Score"]

# Train model
model = LinearRegression()
model.fit(X, y)

# User input
hours = float(input("Enter study hours: "))

# Predict score
prediction = model.predict([[hours]])

print(f"Predicted Score: {prediction[0]:.2f}")