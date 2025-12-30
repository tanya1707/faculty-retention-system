import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
df = pd.read_csv("../data/faculty_retention.csv")

# Convert Status into numeric
# Example: Left = 1, Stayed = 0
df['Status'] = df['Status'].map({
    'Left': 1,
    'Stayed': 0,
    'Resigned': 1,
    'Active': 0
}).fillna(0).astype(int)

# Select features
# Using only SatisfactionScore for prediction
X = df[['SatisfactionScore']]
y = df['Status']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save trained model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved successfully!")
