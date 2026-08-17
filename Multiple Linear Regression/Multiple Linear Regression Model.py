import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

file = "D:/Python-ML/Simple Linear Regression/NHANES Weight and Height.csv"
df = pd.DataFrame(pd.read_csv(file))
print(df.isna().sum())
features = ['Weight (kg)', 'BMI(kg/m**2)']
X = df[features]
y = df['Standing Height (cm)']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.25,random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Standing Height (cm)')
plt.ylabel('Predicted Standing Height (cm)')
plt.title('Actual vs Predicted Standing Height')
plt.show()

score = r2_score(y_test,y_pred)
print(score)