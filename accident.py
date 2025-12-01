import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('acc_16.csv')

print("\n--- SHAPE OF DATA ---")
print(df.shape)

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- NULL VALUES ---")
print(df.isnull().sum())

print("\n--- SUMMARY STATISTICS ---")
print(df.describe())
duplicates = df.duplicated().sum()
print(f"\n--- DUPLICATE ROWS: {duplicates} ---")

numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(12, 8))
corr = numeric_df.corr()
plt.imshow(corr, cmap='viridis', interpolation='nearest')
plt.title("Correlation Heatmap")
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.tight_layout()
plt.show()


if 'MAXSEV_IM' in df.columns:
    plt.figure(figsize=(6, 4))
    df['MAXSEV_IM'].value_counts().sort_index().plot(kind='bar')
    plt.title("Distribution of Accident Severity (MAXSEV_IM)")
    plt.xlabel("Severity Level")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


if 'WEATHR_IM' in df.columns:
    plt.figure(figsize=(6, 4))
    df['WEATHR_IM'].value_counts().sort_index().plot(kind='bar')
    plt.title("Weather Conditions During Accidents")
    plt.xlabel("Weather Code")
    plt.ylabel("Number of Accidents")
    plt.tight_layout()
    plt.show()


if 'LGTCON_IM' in df.columns:
    plt.figure(figsize=(6, 4))
    df['LGTCON_IM'].value_counts().sort_index().plot(kind='bar')
    plt.title("Light Conditions During Accidents")
    plt.xlabel("Light Condition Code")
    plt.ylabel("Number of Accidents")
    plt.tight_layout()
    plt.show()


if 'ALCHL_IM' in df.columns:
    plt.figure(figsize=(6, 4))
    df['ALCHL_IM'].value_counts().sort_index().plot(kind='bar')
    plt.title("Alcohol Involvement in Accidents")
    plt.xlabel("Alcohol Use Code")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


if 'URBANICITY' in df.columns:
    plt.figure(figsize=(6, 4))
    df['URBANICITY'].value_counts().sort_index().plot(kind='bar')
    plt.title("Urban vs Rural Accident Distribution")
    plt.xlabel("Urbanicity Code")
    plt.ylabel("Accidents")
    plt.tight_layout()
    plt.show()


if 'REGION' in df.columns:
    plt.figure(figsize=(6, 4))
    df['REGION'].value_counts().sort_index().plot(kind='bar')
    plt.title("Accidents by Region")
    plt.xlabel("Region")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

print("\n--- EDA Completed Successfully ---")
