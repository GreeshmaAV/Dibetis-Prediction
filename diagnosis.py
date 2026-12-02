# Medical Diagnosis System
# Diabetes Prediction using SVM and ANN

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import SVC

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load Dataset
data = pd.read_csv("diabetes.csv")

print("First 5 rows of dataset:")
print(data.head())

# Data Visualization
sns.countplot(x='Outcome', data=data)
plt.title("Diabetes Outcome Distribution")
plt.show()

# Split Features and Target
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SVM MODEL
svm_model = SVC(kernel='rbf')
svm_model.fit(X_train, y_train)

y_pred_svm = svm_model.predict(X_test)

print("\n    SVM Results    ")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))
print("Classification Report:\n", classification_report(y_test, y_pred_svm))

# ANN MODEL
# SIMPLE ANN 
ann = Sequential()

# Single neuron 
ann.add(Dense(1, activation='sigmoid', input_shape=(X_train.shape[1],)))

ann.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

ann.fit(X_train, y_train, epochs=50, batch_size=10, verbose=1)

y_pred_ann = ann.predict(X_test)
y_pred_ann = (y_pred_ann > 0.5).astype(int)

print("\n    ANN (Perceptron) Results    ")
print("Accuracy:", accuracy_score(y_test, y_pred_ann))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_ann))
print("Classification Report:\n", classification_report(y_test, y_pred_ann))

# Model Comparison
svm_acc = accuracy_score(y_test, y_pred_svm)
ann_acc = accuracy_score(y_test, y_pred_ann)

print("\n    Model Comparison    ")
print("SVM Accuracy:", svm_acc)
print("ANN Accuracy:", ann_acc)

if ann_acc > svm_acc:
    print("Best Model: ANN")
else:
    print("Best Model: SVM")
