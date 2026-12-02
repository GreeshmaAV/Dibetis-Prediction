# Diabetes Prediction System
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

data = pd.read_csv("diabetes.csv")

print("First 5 rows of dataset:")
print(data.head())

# Data Visualization
sns.countplot(x='Outcome', data=data)
plt.title("Diabetes Outcome Distribution")
plt.savefig("diabetes_outcome_distribution.png")
plt.close()

X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SVM MODEL
svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['linear']
}

svm_grid = GridSearchCV(
    SVC(),
    svm_params,
    cv=5,
    scoring='accuracy'
)

svm_grid.fit(X_train, y_train)
svm_best = svm_grid.best_estimator_

# Predictions
y_pred_svm = svm_best.predict(X_test)
y_train_pred_svm = svm_best.predict(X_train)

# Accuracy
svm_test_acc = accuracy_score(y_test, y_pred_svm)

print("\n SVM Results (Linear Kernel)")
print("Best Parameters:", svm_grid.best_params_)
#print("Training Accuracy:", svm_train_acc)
print("Test Accuracy:", svm_test_acc)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))
print("Classification Report:\n", classification_report(y_test, y_pred_svm))

# SIMPLE ANN MODEL 
ann_model = MLPClassifier(
    hidden_layer_sizes=(),     #  No hidden layer
    activation='logistic',     # Sigmoid activation
    solver='adam',
    max_iter=300,
    random_state=42
)

ann_model.fit(X_train, y_train)

y_pred_ann = ann_model.predict(X_test)
y_train_pred_ann = ann_model.predict(X_train)

#ann_train_acc = accuracy_score(y_train, y_train_pred_ann),traing accuracy
ann_test_acc = accuracy_score(y_test, y_pred_ann)

print("\n Simple ANN Results ")
#print("Training Accuracy:", ann_train_acc)
print("Test Accuracy:", ann_test_acc)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_ann))
print("Classification Report:\n", classification_report(y_test, y_pred_ann))

print("\n Model Comparison ")
#print("SVM Training Accuracy:", svm_train_acc)
print("SVM Test Accuracy:", svm_test_acc)
#print("ANN Training Accuracy:", ann_train_acc)
print("ANN Test Accuracy:", ann_test_acc)

if ann_test_acc > svm_test_acc:
    print("Best Model: Simple ANN")
else:
    print("Best Model: Linear SVM")
