# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Create results directories if they don't exist
os.makedirs('../results/plots', exist_ok=True)

# %%
# Load dataset
df = pd.read_csv('../data/heloc_dataset.csv')
print(f"Dataset shape: {df.shape}")
df.head()

# %%
# Encode Target Variable
# Good -> 1, Bad -> 0
target_map = {'Good': 1, 'Bad': 0}
df['RiskPerformance'] = df['RiskPerformance'].map(target_map)

# Check for unmapped values
print(df['RiskPerformance'].value_counts(dropna=False))

# %%
# Handle Special Values
# -9, -8, -7 are special codes in HELOC. 
# We will treat them as NaN for now to analyze missingness, 
# or we can keep them if we use tree-based models that can handle them.
# However, for correlation and distribution, it's often better to see them as missing or separate.
# Let's replace -9, -8, -7 with NaN for analysis purposes.

special_values = [-9, -8, -7]
df_nan = df.replace(special_values, np.nan)

# Missing Value Analysis
missing_values = df_nan.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({'Missing Values': missing_values, 'Percentage': missing_percentage})
missing_df = missing_df[missing_df['Missing Values'] > 0].sort_values(by='Percentage', ascending=False)

print("Missing Values Summary:")
print(missing_df)

plt.figure(figsize=(10, 6))
sns.barplot(x=missing_df.index, y=missing_df['Percentage'])
plt.xticks(rotation=90)
plt.title('Percentage of Missing Values (Special Codes treated as NaN)')
plt.ylabel('Percentage')
plt.tight_layout()
plt.savefig('../results/plots/missing_values.png')
plt.show()

# %%
# Class Imbalance Analysis
plt.figure(figsize=(6, 4))
sns.countplot(x='RiskPerformance', data=df)
plt.title('Class Distribution (1=Good, 0=Bad)')
plt.savefig('../results/plots/class_imbalance.png')
plt.show()

print(df['RiskPerformance'].value_counts(normalize=True))

# %%
# Feature Distribution Analysis
# Plot histograms for numerical features
numerical_features = df.columns.drop('RiskPerformance')
df_nan[numerical_features].hist(bins=30, figsize=(20, 20))
plt.suptitle('Feature Distributions', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('../results/plots/feature_distributions.png')
plt.show()

# %%
# Correlation Heatmap
plt.figure(figsize=(16, 14))
corr = df_nan.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='coolwarm', vmax=.3, center=0,
            square=True, linewidths=.5, cbar_kws={"shrink": .5}, annot=False)
plt.title('Correlation Heatmap')
plt.savefig('../results/plots/correlation_heatmap.png')
plt.show()

# %%
# Save processed dataframe for next steps (optional, or just reload)
# We will do preprocessing in the next notebook, so we just explored here.
