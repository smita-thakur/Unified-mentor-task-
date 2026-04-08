import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('Employee Dataset.csv')
print("Dataset loaded:", df.shape)
print(df.head())

X = df[['age', 'healthy_eating', 'active_lifestyle']]
y = df['salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print('Linear Regression R2:', r2_score(y_test, lr_pred))

dt = DecisionTreeRegressor()
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
print('Decision Tree R2:', r2_score(y_test, dt_pred))

rf = RandomForestRegressor()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print('Random Forest R2:', r2_score(y_test, rf_pred))

models = ['Linear Regression', 'Decision Tree', 'Random Forest']
scores = [r2_score(y_test, lr_pred), r2_score(y_test, dt_pred), r2_score(y_test, rf_pred)]

plt.bar(models, scores)
plt.title('Model Comparison')
plt.ylabel('R2 Score')
plt.show()
