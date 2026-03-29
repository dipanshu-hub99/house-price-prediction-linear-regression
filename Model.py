import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv("Data.csv")

X = data[['area', 'bedrooms', 'bathrooms']]
y = data['price']   


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(predictions)


error = mean_absolute_error(y_test, predictions)
print("Error:", error)

new_house = [[2000, 3, 2]]
price = model.predict(new_house)

print("Predicted Price:", price)

import matplotlib.pyplot as plt

plt.scatter(data['area'], data['price'])
plt.xlabel("Area")
plt.ylabel("Price")
plt.show()