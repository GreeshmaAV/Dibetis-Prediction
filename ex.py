import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import SVC

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------
# Load Dataset
# -------------------------
data = pd.read_csv("diabetes.csv")

# Features and target
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SVM - Tuned with Cross-Validation (Stable)
param_grid = {
    'C': [5, 10],
    'gamma': [0.05, 0.1],
    'kernel': ['rbf']
}

svm = SVC()
grid = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)

best_svm = grid.best_estimator_
print("Best SVM Parameters:", grid.best_params_)

y_pred_svm = best_svm.predict(X_test)

print("\n===== SVM Results =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred_svm)*100, 2), "%")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))
print("Classification Report:\n", classification_report(y_test, y_pred_svm))

# -------------------------
# Simple ANN - Single-Layer Perceptron with Early Stopping
# -------------------------
ann = Sequential()
ann.add(Dense(1, activation='sigmoid', input_shape=(X_train.shape[1],)))

ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Early stopping to avoid overfitting
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

ann.fit(
    X_train, y_train,
    epochs=100,
    batch_size=10,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

y_pred_ann = ann.predict(X_test)
y_pred_ann = (y_pred_ann > 0.5).astype(int)

print("\n===== ANN (Perceptron) Results =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred_ann)*100, 2), "%")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_ann))
print("Classification Report:\n", classification_report(y_test, y_pred_ann))

# Model Comparison
svm_acc = accuracy_score(y_test, y_pred_svm)
ann_acc = accuracy_score(y_test, y_pred_ann)

print("\n===== Model Comparison =====")
print("SVM Accuracy: {:.2f}%".format(svm_acc*100))
print("ANN Accuracy: {:.2f}%".format(ann_acc*100))

if svm_acc > ann_acc:
    print("Best Model: SVM (RBF Kernel)")
else:
    print("Best Model: ANN (Perceptron)")
