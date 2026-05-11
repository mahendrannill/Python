# -*- coding: utf-8 -*-
"""
Created on Sat Apr 25 23:36:48 2026

@author: MahendranVootala
"""

from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

X = np.array([[1400],[1600],[1700],[1875],[1100],[1550],[2350],[2450]])
y = np.array([245000,312000,279000,308000,199000,219000,405000,324000])

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size= 0.2,random_state=42)


ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train,y_train)
ridge_pred = ridge_model.predict(X_test)
ridge_mse = mean_squared_error (y_test, ridge_pred)
print(y_test,ridge_pred,ridge_mse)



lasso_model = Ridge(alpha=0.1)
lasso_model.fit(X_train,y_train)
lasso_pred = lasso_model.predict(X_test)
lasso_mse = mean_squared_error (y_test, lasso_pred)
print(y_test,lasso_pred,lasso_mse)