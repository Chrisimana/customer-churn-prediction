import numpy as np
import pandas as pd

SERVICE_COLS = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

# Layanan yang hanya bisa aktif bila pelanggan memiliki layanan internet
INTERNET_DEPENDENT = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                      'TechSupport', 'StreamingTV', 'StreamingMovies']


def add_features(df):
    # Feature engineering baris-per-baris
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.loc[df['tenure'] == 0, 'TotalCharges'] = 0
    df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'])

    df['n_services'] = (df[SERVICE_COLS] == 'Yes').sum(axis=1)
    df['has_internet'] = (df['InternetService'] != 'No').astype(int)
    df['avg_charge_per_month'] = (df['TotalCharges'] / df['tenure'].replace(0, np.nan)).fillna(df['MonthlyCharges'])
    df['tenure_group'] = pd.cut(df['tenure'], bins=[-1, 6, 12, 24, 48, 72],
                                labels=['0-6', '7-12', '13-24', '25-48', '49-72']).astype(str)
    return df


def _split_cat_name(rest, cat_cols):
    # 'Contract_Month-to-month' -> ('Contract', 'Month-to-month').
    matches = [c for c in cat_cols if rest.startswith(c + '_')]
    if not matches:
        return None, rest
    col = max(matches, key=len)
    return col, rest[len(col) + 1:]


def pretty_feature_names(feature_names, cat_cols):
    # Nama fitur hasil ColumnTransformer -> nama yang mudah dibaca.
    names = []
    for name in feature_names:
        kind, rest = name.split('__', 1)
        if kind == 'num':
            names.append(rest)
        else:
            col, cat = _split_cat_name(rest, cat_cols)
            names.append(f'{col} = {cat}' if col else rest)
    return names


def instance_labels(feature_names, cat_cols, raw_row, encoded_row):
    #Label fitur untuk SATU pelanggan, dengan nilai aslinya (bukan nilai ter-scaling).
    labels = []
    for name, value in zip(feature_names, encoded_row):
        kind, rest = name.split('__', 1)
        if kind == 'num':
            labels.append(f'{rest} = {float(raw_row[rest]):g}')
        else:
            col, cat = _split_cat_name(rest, cat_cols)
            sign = '=' if value >= 0.5 else '≠'
            labels.append(f'{col} {sign} {cat}' if col else rest)
    return labels
