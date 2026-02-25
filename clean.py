import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

file_path = 'transactions.csv'
output_file = 'cleaned_data.csv'
samples = 1000000

df = pd.read_csv(file_path, nrows=samples)

# Date Conversion
df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601', errors='coerce')
df = df.dropna(subset=['timestamp'])

# Feature Engineering
df['hour_sin'] = np.sin(2 * np.pi * df['timestamp'].dt.hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['timestamp'].dt.hour / 24)
df['amount_log'] = np.log1p(df['amount'])

# Categorical Encoding
le_merchant = LabelEncoder()
df['merchant_encoded'] = le_merchant.fit_transform(df['merchant'].astype(str).fillna('Unknown'))

le_type = LabelEncoder()
df['merchant_type_encoded'] = le_type.fit_transform(df['merchant_type'].astype(str).fillna('Unknown'))

le_target = LabelEncoder()
df['target'] = le_target.fit_transform(df['merchant_category'])

# Prepare Final Table
features = ['amount_log', 'merchant_encoded', 'merchant_type_encoded', 'hour_sin', 'hour_cos']

# Combine features and target into one DataFrame
cleaned_df = df[features + ['target']]

cleaned_df.to_csv(output_file, index=False)
