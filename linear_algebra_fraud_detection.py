"""
Linear Algebra in Fraud Detection Systems
Python code transcribed from the code screenshots in the presentation.

Authors: Raashi Kamdar, Kavya Shah, Keesha Badani

PART 1: PCA-based anomaly detection (slides 20–22)
Requires transactions_data.csv with columns: client_id, date, amount.

PART 2: SVD-based anomaly detection (slides 26–27)
Uses synthetic transaction data generated in the script.

Install dependencies:
pip install pandas numpy scikit-learn matplotlib
"""

# ============================================================
# PART 1: PCA-BASED FRAUD / ANOMALY DETECTION
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# --- 1. Load and Prepare Data ---
df = pd.read_csv('transactions_data.csv', low_memory=False)
df['amount'] = df['amount'].replace(r'[\$,]', '', regex=True).astype(float)
df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y %H:%M')

# --- 2. Create Features ---
df = df.sort_values(['client_id', 'date'])
df['time_gap'] = (
    df.groupby('client_id')['date']
    .diff()
    .dt.total_seconds()
    .fillna(0)
)

features = ['amount', 'time_gap']
X = df[features].copy()
X.dropna(inplace=True)

# --- 3. Scale Data and Apply PCA ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=1)
X_pca = pca.fit_transform(X_scaled)  # PCA-transformed data

print("--- PCA Transformed Matrix (First 5 rows) ---")
print(pd.DataFrame(X_pca, columns=['Principal Component 1']).head())

# --- 4. Reconstruct Data and Find Anomalies ---
X_reconstructed = pca.inverse_transform(X_pca)  # Reconstructed data
anomaly_score = np.mean((X_scaled - X_reconstructed) ** 2, axis=1)
df['anomaly_score'] = pd.Series(anomaly_score, index=X.index)

print("\n--- Reconstructed Matrix (First 5 rows) ---")
print(pd.DataFrame(
    X_reconstructed,
    columns=[f'Reconstructed_{f}' for f in features]
).head())

# --- 5. Identify Fraudulent Transactions ---
threshold = df['anomaly_score'].quantile(0.995)
df['is_fraud'] = (df['anomaly_score'] > threshold).astype(int)

fraud_transactions = df[df['is_fraud'] == 1].sort_values(
    'anomaly_score', ascending=False
)

print("\n--- Fraudulent Transactions Detected ---")
print(fraud_transactions[
    ['date', 'client_id', 'amount', 'time_gap', 'anomaly_score']
])

# --- 7. Plot the Graph ---
# The presentation's slide numbering skips Step 6.
plt.figure(figsize=(12, 7))
plt.scatter(
    df.index, df['anomaly_score'],
    c=df['is_fraud'], cmap='coolwarm', s=10, alpha=0.6
)
plt.axhline(
    y=threshold, color='r', linestyle='--',
    label=f'Fraud Threshold ({threshold:.2f})'
)
plt.title('Anomaly Scores for All Transactions')
plt.xlabel('Transaction Index')
plt.ylabel('Anomaly Score')
plt.legend()
plt.show()


# ============================================================
# PART 2: SVD-BASED FRAUD / ANOMALY DETECTION
# ============================================================

# This example uses synthetic data and does not need the CSV file.
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Create synthetic transaction data
# Columns: [amount, time, transaction_count]
np.random.seed(42)
normal_data = np.random.normal([100, 12, 5], [10, 2, 1], (5, 3))
fraud_data = np.random.normal([250, 3, 15], [10, 1, 2], (2, 3))  # anomalies
X = np.vstack((normal_data, fraud_data))

# Step 2: Apply SVD
U, S, VT = np.linalg.svd(X, full_matrices=False)
print(U, S, VT)

# Step 3: Reconstruct using top k singular values
k = 2
X_approx = U[:, :k] @ np.diag(S[:k]) @ VT[:k, :]

# Step 4: Compute reconstruction error
error = np.linalg.norm(X - X_approx, axis=1)
print(error)

# Step 5: Plot reconstruction error
plt.figure(figsize=(7, 4))
plt.bar(range(len(error)), error, color='gray')
plt.axhline(
    np.mean(error) + 2 * np.std(error),
    color='red', linestyle='--', label='Fraud Threshold'
)
plt.title(f'SVD-based Fraud Detection (k={k})')
plt.xlabel('Transaction Index')
plt.ylabel('Reconstruction Error')
plt.legend()
plt.show()
