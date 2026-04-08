import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv('Employee Dataset.csv')

# Prepare features and target
X = df[['age', 'healthy_eating', 'active_lifestyle']]
y = df['salary']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(random_state=42, n_jobs=-1)
}

# Evaluate models
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = r2_score(y_test, pred)

# Print results
print('Dataset shape:', df.shape)
for name, score in results.items():
    print(f'{name} R²: {score:.4f}')
print('Scores for plot:', list(results.values()))