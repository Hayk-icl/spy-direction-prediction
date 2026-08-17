import yfinance as yf
import pandas as pd

data = yf.download("SPY", period="3y")

sorted_data = data.sort_index()
sorted_data.columns = sorted_data.columns.get_level_values(0)
sorted_data.columns.name = None

#print(sorted_data.head())

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.plot(sorted_data.index, sorted_data["Close"])
plt.title("SPY Close Price")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.show()

#FEATURES

#Lagged Returns
sorted_data["return_1d"] = sorted_data["Close"].pct_change(1)
sorted_data["return_5d"] = sorted_data["Close"].pct_change(5)
sorted_data["return_10d"] = sorted_data["Close"].pct_change(10)

#Moving Averages
sorted_data["ma_10"] = sorted_data["Close"].rolling(window=10).mean()
sorted_data["ma_50"] = sorted_data["Close"].rolling(window=50).mean()

#Volatility
sorted_data["volatility_10d"] = sorted_data["return_1d"].rolling(window=10).std()

#Prediction Target
next_close = sorted_data["Close"].shift(-5)
sorted_data["target"] = (next_close > sorted_data["Close"]).astype(float)
sorted_data["target"] = sorted_data["target"].where(next_close.notna())

#Cleaning Data
model_data = sorted_data.dropna()

#print(sorted_data.shape)
#print(model_data.shape)


#ML

feature_cols = ["return_1d" , "return_5d" , "return_10d" , "ma_10" , "ma_50" , "volatility_10d"]

X = model_data[feature_cols]
y = model_data["target"]

split_index = int(len(model_data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

#print(sorted_data.tail(10))

#Data Standardisation
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

tscv = TimeSeriesSplit(n_splits=5)

print(y_test.value_counts(normalize=True))

#linear Model
from sklearn.linear_model import LogisticRegression

model_lr = LogisticRegression()
model_lr.fit(X_train_scaled, y_train)
predictions_lr = model_lr.predict(X_test_scaled)

print("\nLogistic Regression")
print("Accuracy: ", accuracy_score(y_test, predictions_lr))
print(pd.Series(predictions_lr).value_counts())

scores_lr = cross_val_score(model_lr, X, y, cv=tscv, scoring="accuracy")
print(scores_lr)
print("Mean:", scores_lr.mean())

#Better Model
from xgboost import XGBClassifier

model_xgb = XGBClassifier()
model_xgb.fit(X_train, y_train)
predictions_xgb = model_xgb.predict(X_test)

print("\nXGBoost")
print("Accuracy: ", accuracy_score(y_test, predictions_xgb))
print(pd.Series(predictions_xgb).value_counts())

scores_xgb = cross_val_score(model_xgb, X, y, cv=tscv, scoring="accuracy")
print(scores_xgb)
print("Mean:", scores_xgb.mean())