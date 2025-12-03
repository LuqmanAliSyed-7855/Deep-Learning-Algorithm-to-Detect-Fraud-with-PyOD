# Importing necessary libraries for data handling, visualization, and deep learning
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import seaborn as sns
from pyod.models.auto_encoder import AutoEncoder
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os


# Loading the dataset from the specified path
df = pd.read_csv("D:/datasets/creditcard.csv")

# Previewing the dataset to understand its structure
print(df.head())

# Selecting features for model training
model_features = df.columns.drop('Class')
X = df[model_features]
y = df['Class']

# Checking for class imbalance in the dataset
print(y.value_counts())

# Scaling the feature data using StandardScaler to normalize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Setting up the AutoEncoder model configuration
contamination = 0.01
hidden_neuron_list = [64, 32, 32, 64]

# Initializing the AutoEncoder model from PyOD
clf = AutoEncoder(contamination=contamination, hidden_neuron_list=hidden_neuron_list, verbose=1)

# Training the AutoEncoder model on the training data
clf.fit(X_train)

# Predicting outliers in the test data using the trained model
y_pred = clf.predict(X_test)

# Evaluating model performance using confusion matrix and classification report
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Analyzing the fraudulent transactions by showing instances flagged as anomalies
fraudulent_transactions = X_test[y_pred == 1]

# Convert fraudulent transactions from ndarray to DataFrame for better visualization
fraudulent_transactions_df = pd.DataFrame(fraudulent_transactions, columns=model_features)

# Displaying the first few fraudulent transactions
print(fraudulent_transactions_df.head())

# Visualizing the confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix for Fraud Detection')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# Visualizing anomaly scores in the test set
y_scores = clf.decision_scores_
plt.figure(figsize=(10, 6))
plt.plot(y_scores, color='green')
plt.axhline(y=clf.threshold_, color='red', linestyle='dotted', label='Threshold')
plt.title('Anomaly Scores with Threshold')
plt.xlabel('Test Instances')
plt.ylabel('Anomaly Scores')
plt.legend()
plt.show()

# Visualizing the anomaly scores distribution
plt.figure(figsize=(10, 6))
sns.histplot(y_scores, kde=True)
plt.title('Distribution of Anomaly Scores')
plt.xlabel('Anomaly Score')
plt.ylabel('Frequency')
plt.show()

