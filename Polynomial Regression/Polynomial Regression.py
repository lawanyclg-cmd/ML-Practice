import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

X = 6 * np.random.rand(100, 1) - 3
y =0.5 * X**2 + 1.5*X + 2 + np.random.randn(100, 1)
# quadratic equation used- y=0.5x^2+1.5x+2+outliers

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.25,random_state=42)

poly_features = PolynomialFeatures(degree=2, include_bias=True)
model = LinearRegression()

X_poly = poly_features.fit_transform(X_train)
X_poly_test = poly_features.transform(X_test)

model.fit(X_poly,y_train)
y_pred = model.predict(X_poly_test)
score = r2_score(y_test,y_pred)
print(score)

plt.scatter(X_train,y_train)
plt.plot(X_test,y_pred)
plt.show()



