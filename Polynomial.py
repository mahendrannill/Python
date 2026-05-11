# -*- coding: utf-8 -*-
"""
Created on Sat Apr 25 20:54:35 2026

@author: MahendranVootala
"""

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y = np.array([245000,312000,279000,308000,199000,219000,405000,324000,400000,398000])

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size= 0.2,random_state=42)


poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly,y_train)

print(X_test)

y_pred = model.predict(X_test_poly)
#y_pred = model.predict([[11000]])

mse = mean_squared_error(y_test,y_pred)

#print ( mse)
print (X_test_poly,y_pred,mse)