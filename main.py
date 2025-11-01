from tensorflow import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import os
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

data = pd.read_csv('data/MicrosoftStock.csv')
print(data.head())
print(data.info())
print(data.describe())

plt.figure(figsize=(12, 6))
plt.plot(data['date'], data['open'], label='Open', color='blue')
plt.plot(data['date'], data['close'], label='Close', color='red')
plt.title('Microsoft Stock Price | Open-Close over Time')
plt.legend()
# plt.show()

plt.figure(figsize=(12, 6))
plt.plot(data['date'], data['volume'], label='High', color='orange')
plt.title('Microsoft Stock Price | Stock Volume over Time')
plt.legend()
# plt.show()

numeric_data = data.select_dtypes(include=["int64", "float64"])

plt.figure(figsize=(12, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix of Numeric Features')
# plt.show()

data['date'] = pd.to_datetime(data['date'])
prediction = data.loc[
    (data['date'] > '2013-01-01') &
    (data['date'] < '2018-01-01')
]

plt.figure(figsize=(12, 6))
plt.plot(prediction['date'], prediction['close'], label='Close', color='blue')
plt.xlabel('Date')
plt.ylabel('Close')
plt.title('Microsoft Stock Price | Open-Close over Time')
plt.legend()
# plt.show()

# Prepare data for LSTM Model
stock_close = data.filter(['close'])
dataset = stock_close.values
training_data_len = int(np.ceil(len(dataset) * .95))

scaler = StandardScaler()
scaled_data = scaler.fit_transform(dataset)

train_data = scaled_data[:training_data_len]
X_train, y_train = [], []

# Sliding Window 60 days
for i in range(60, len(train_data)):
    X_train.append(train_data[i-60:i, 0])
    y_train.append(train_data[i, 0])
X_train, y_train = np.array(X_train), np.array(y_train)

# Reshape the data
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

#Build Model
model = keras.models.Sequential()
model.add(keras.layers.LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(keras.layers.LSTM(64, return_sequences=False))
model.add(keras.layers.Dense(128, activation='relu'))
model.add(keras.layers.Dropout(.5))
model.add(keras.layers.Dense(1))

model.summary()
model.compile(optimizer='adam', loss='mae', metrics=[keras.metrics.RootMeanSquaredError()])

history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=.2)

test_data = scaled_data[training_data_len - 60:]
X_test, y_test = [], dataset[training_data_len:]

for i in range(60, len(test_data)):
    X_test.append(test_data[i-60:i, 0])
X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)

train = data[:training_data_len]
test = data[training_data_len:]

test = test.copy()
test['Predictions'] = predictions

plt.figure(figsize=(12, 6))
plt.plot(train['date'], train['close'], label='Actual Close', color='blue')
plt.plot(test['date'], test['close'], label='Test Close', color='orange')
plt.plot(test['date'], test['Predictions'], label='Predicted Close', color='red')
plt.xlabel('Date')
plt.ylabel('Close Prise')
plt.title('Microsoft Stock Price | Actual vs Predicted')
plt.legend()
plt.show()
