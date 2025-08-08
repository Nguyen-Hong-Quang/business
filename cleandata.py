import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ================= 1. Read and clean data =================
df = pd.read_excel("D:/pycham/dirty_sales_promo_data.xlsx")
df.columns = df.columns.str.strip()

df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Revenue'] = pd.to_numeric(df['Revenue'], errors='coerce')
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')

df.dropna(subset=['CustomerID', 'Date', 'Revenue', 'Quantity'], inplace=True)
df = df[df['Revenue'] > 0]
df = df[df['Quantity'] > 0]

df['CustomerID'] = df['CustomerID'].str.strip()
df['Product'] = df['Product'].str.lower().str.strip()
df['Region'] = df['Region'].fillna('Unknown').str.title().str.strip()
df['Promotion'] = df['Promotion'].fillna('no').str.lower().str.strip()
df['Promotion'] = df['Promotion'].apply(lambda x: 1 if x == 'yes' else 0)
df['Month'] = df['Date'].dt.month

# ================= 2. RFM Analysis =================
snapshot_date = df['Date'].max() + pd.DateOffset(days=1)

rfm = df.groupby('CustomerID').agg({
    'Date': lambda x: (snapshot_date - x.max()).days,
    'Quantity': 'sum',
    'Revenue': 'sum'
}).rename(columns={
    'Date': 'Recency',
    'Quantity': 'Frequency',
    'Revenue': 'Monetary'
})

# ================= 3. Customer clustering (KMeans) =================
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

labels = {
    0: 'Loyal Customers',
    1: 'At-Risk Customers',
    2: 'Potential Customers'
}
rfm['Segment'] = rfm['Cluster'].map(labels)

# ================= 4. Forecasting Revenue using Linear Regression=================
#Get input and target features
df_ml = df.copy()
df_ml['Region_code'] = df_ml['Region'].astype('category').cat.codes
df_ml['Product_code'] = df_ml['Product'].astype('category').cat.codes

X = df_ml[['Quantity', 'Promotion', 'Month', 'Region_code', 'Product_code']]
y = df_ml['Revenue']

# Split train/test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction & Evaluation
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nLinear Regression Model Evaluation:")
print(f"- RMSE: {rmse:.2f}")
print(f"- R²: {r2:.2f}")

# ================= 5. Try to guess=================
sample = pd.DataFrame({
    'Quantity': [30],
    'Promotion': [1],
    'Month': [8],
    'Region_code': [2],
    'Product_code': [5]
})

sample_pred = model.predict(sample)[0]
print(f"\n Revenue forecast for sample product: {sample_pred:,.0f} VND")

# ================= 6. Chart=================
# Chart of customer numbers by group
plt.figure(figsize=(6, 4))
sns.countplot(data=rfm, x='Segment', palette='Set2')
plt.title("Number of customers by group")
plt.tight_layout()
plt.show()

#Recency vs Monetary Scatter Plot
plt.figure(figsize=(8, 6))
sns.scatterplot(data=rfm, x='Recency', y='Monetary', hue='Segment', s=100, edgecolor='k', palette='Set1')
plt.title("Customer groups by Recency and Monetary")
plt.tight_layout()
plt.show()

# Actual and predicted price comparison chart
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor='k')
plt.xlabel("Actual price")
plt.ylabel("Price prediction")
plt.title("Compare Actual and Predicted Prices")
plt.grid(True)
plt.tight_layout()
plt.show()

# ================= 7. Export file=================
rfm.to_csv("D:/pycham/customer_segments_final.csv", encoding='utf-8-sig')
df_ml.to_excel("D:/pycham/cleaned_sales_data_with_ml.xlsx", index=False)

print("\n Saved file:")
print("- customer_segments_final.csv")
print("- cleaned_sales_data_with_ml.xlsx")
