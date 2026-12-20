# Lab 12: supplementary diamond price regression (reconstructed for Lab 14)
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

df = pd.read_csv(Path(__file__).with_name('diamonds.csv'))
df = df.loc[:, ~df.columns.str.startswith('Unnamed:')].drop_duplicates().dropna()
df = df[(df[['x', 'y', 'z']] > 0).all(axis=1)]
X = df.drop(columns='price')
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
cat = X.select_dtypes(exclude='number').columns.tolist()
prep = ColumnTransformer([('categorical', OneHotEncoder(handle_unknown='ignore'), cat)], remainder='passthrough')
model = Pipeline([('preprocess', prep), ('regressor', RandomForestRegressor(n_estimators=30, max_depth=16, random_state=42, n_jobs=2))])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f'Clean records: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}')
print(f'MAE: {mean_absolute_error(y_test, pred):.2f}')
print(f'RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.2f}')
print(f'R2: {r2_score(y_test, pred):.4f}')
print(f'Example prediction: ${model.predict(X_test.iloc[[0]])[0]:.2f}')
