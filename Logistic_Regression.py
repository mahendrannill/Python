# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 01:31:04 2026

@author: MahendranVootala
"""


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y = np.array([1,1,0,0,0,1,0,1,1,1])

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size= 0.2,random_state=42)

model = LogisticRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test,y_pred)
conf_matrix = confusion_matrix(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)

print (X_test,accuracy, conf_matrix,mse)