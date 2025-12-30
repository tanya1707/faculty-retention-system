import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/faculty_retention.csv")

# Select useful columns
df = df[['Department', 'SatisfactionScore', 'ReasonForLeaving', 'Status']]

# Fill missing values
df['ReasonForLeaving'] = df['ReasonForLeaving'].fillna("None")

# Split X and Y
X = df[['Department', 'SatisfactionScore', 'ReasonForLeaving']]
y = df['Status']

# Preprocessing: encode categorical columns
preprocess = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Department', 'ReasonForLeaving'])
    ],
    remainder='passthrough'
)

# Build pipeline with RandomForest
model = Pipeline([
    ('preprocess', preprocess),
    ('classifier', RandomForestClassifier())
])

# Train model
model.fit(X, y)

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))

print("🎉 Model trained successfully and saved as model/model.pkl!")
