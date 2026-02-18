import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv('dataset.csv')
X = data[['SquareFeet', 'Bedrooms']]
y = data['Price']

model = LinearRegression()
model.fit(X, y)

print(f"Accuracy: {model.score(X, y)}")
