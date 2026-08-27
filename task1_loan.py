import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load the Datasets
print("Loading datasets...")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

# Drop Loan_ID as it doesn't help with predictions
if 'Loan_ID' in train_df.columns:
    train_df = train_df.drop(columns=['Loan_ID'])
if 'Loan_ID' in test_df.columns:
    test_ids = test_df['Loan_ID'] # Keep IDs for reference if needed
    test_df = test_df.drop(columns=['Loan_ID'])

# 2. Handle Missing Values
# Fill numeric missing values with median, categorical with mode
for col in train_df.columns:
    if train_df[col].dtype == 'object':
        train_df[col] = train_df[col].fillna(train_df[col].mode()[0])
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(train_df[col].mode()[0])
    else:
        train_df[col] = train_df[col].fillna(train_df[col].median())
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(train_df[col].median())

# 3. Separate Features and Target (Loan_Status)
target_col = 'Loan_Status'
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]

# Encode target variable (Y/N -> 1/0)
le_target = LabelEncoder()
y_train = le_target.fit_transform(y_train)

# 4. Encode Categorical Features
categorical_cols = X_train.select_dtypes(include=['object']).columns

# Combine to ensure identical one-hot encoding across train and test
combined = pd.concat([X_train, test_df], axis=0)
combined = pd.get_dummies(combined, columns=categorical_cols, drop_first=True)

# Split back to X_train and X_test
X_train = combined.iloc[:len(X_train)].values
X_test = combined.iloc[len(X_train):].values

# 5. Scale Features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------
# MODEL A: K-Nearest Neighbors (KNN)
# -------------------------------------------------------------
print("\n--- Training KNN Model ---")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Predict on training data (to verify fit) and test set
knn_train_acc = knn.score(X_train_scaled, y_train)
knn_test_preds = knn.predict(X_test_scaled)

print(f"KNN Training Accuracy: {knn_train_acc * 100:.2f}%")

# -------------------------------------------------------------
# MODEL B: Neural Network (Keras / TensorFlow)
# -------------------------------------------------------------
print("\n--- Training Neural Network ---")
nn_model = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Binary output (0 or 1)
])

nn_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train the network
history = nn_model.fit(
    X_train_scaled, 
    y_train, 
    epochs=30, 
    batch_size=16, 
    verbose=0
)

nn_train_loss, nn_train_acc = nn_model.evaluate(X_train_scaled, y_train, verbose=0)
print(f"Neural Network Training Accuracy: {nn_train_acc * 100:.2f}%")

# Generate test predictions
nn_test_preds_prob = nn_model.predict(X_test_scaled, verbose=0)
nn_test_preds = (nn_test_preds_prob > 0.5).astype(int).flatten()

print("\nTask 1 processing complete!")