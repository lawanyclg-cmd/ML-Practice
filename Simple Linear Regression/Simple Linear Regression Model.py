import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import seaborn as sns
from sklearn.metrics import r2_score

path = "D:/Python-ML/Numpy and pandas/height-weight.csv"
data = pd.read_csv(path)
print(data.head())

X = data[['Weight']]
y = data['Height']
print(X.shape)


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.50,random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

plt.scatter(X_test,y_test)
plt.plot(X_test,y_pred)
plt.show()

score=r2_score(y_test,y_pred)
print(score)

#display adjusted R-squared
1 - (1-score)*(len(y_test)-1)/(len(y_test)-X_test.shape[1]-1)


