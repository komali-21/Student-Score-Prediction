import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression

# Load the dataset
data = pd.read_csv("dataset.csv")

# Input features and target
X = data[["Hours_Studied", "Attendance", "Previous_Score"]]
y = data["Final_Score"]

# Train the model
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)
accuracy = r2_score(y, predictions)

# Get user input
hours = float(input("Enter study hours (0-24): "))
attendance = float(input("Enter attendance (0-100): "))
previous_score = float(input("Enter previous score (0-100): "))

if hours < 0 or hours > 24:
    print("Invalid study hours.")
    exit()

if attendance < 0 or attendance > 100:
    print("Attendance must be between 0 and 100.")
    exit()

if previous_score < 0 or previous_score > 100:
    print("Previous score must be between 0 and 100.")
    exit()
# Predict the final score
prediction = model.predict([[hours, attendance, previous_score]])

print("\n----- Prediction Result -----")
print(f"Study Hours      : {hours}")
print(f"Attendance       : {attendance}%")
print(f"Previous Score   : {previous_score}")
print(f"Predicted Score  : {prediction[0]:.2f}")
print("-----------------------------")

print(f"Model Accuracy (R² Score): {accuracy:.2f}")

plt.scatter(data["Hours_Studied"], data["Final_Score"])
plt.xlabel("Hours Studied")
plt.ylabel("Final Score")
plt.title("Hours Studied vs Final Score")
plt.show()
