# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the CSV dataset
data = pd.read_csv("iris_dataset.csv")

# Separate features and target
X = data.drop("species", axis=1)  # features
y = data["species"]               # target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate model accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")

# Predict a new sample
sample = [[5.1, 3.5, 1.4, 0.2]]  # Example input
predicted_species = model.predict(sample)[0]
print(f"Predicted Species for {sample}: {predicted_species}")
