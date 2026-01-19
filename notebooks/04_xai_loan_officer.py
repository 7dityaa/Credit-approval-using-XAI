# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# %%
# Load Models and Data
print("Loading models and data...")
gb_pipeline = joblib.load('../results/models/gb_pipeline.pkl')

X_train = pd.read_csv('../results/models/X_train.csv')
X_test = pd.read_csv('../results/models/X_test.csv')
y_test = pd.read_csv('../results/models/y_test.csv')
y_train = pd.read_csv('../data/heloc_dataset.csv')['RiskPerformance'].map({'Good': 1, 'Bad': 0}) 
# Note: y_train above needs to match X_train indices. 
# We should have saved y_train in 02. Let's assume we can reload and split same way or just use the X_train index if preserved.
# In 02 we saved X_train with index=False. So we lost the index.
# We should have saved y_train. 
# Let's reload dataset and split again to be sure, or just use X_train and predict on it to get "model's view" of the class.
# Using model predictions for prototypes is often better for "model justification".

# Let's predict on X_train to get the model's classification of the training data
preprocessor = gb_pipeline.named_steps['imputer']
classifier = gb_pipeline.named_steps['classifier']

# Transform X_train
X_train_transformed = preprocessor.transform(X_train)
y_train_pred = classifier.predict(X_train_transformed)

# We want to explain a rejected applicant from Test set
# Let's find a rejected applicant (Predicted 0)
y_test_pred = gb_pipeline.predict(X_test)
rejected_indices = np.where(y_test_pred == 0)[0]

if len(rejected_indices) > 0:
    applicant_idx = rejected_indices[0]
    applicant_data = X_test.iloc[applicant_idx]
    print(f"Selected Applicant Index: {applicant_idx}")
else:
    print("No rejected applicants found in test set.")
    exit()

# %%
# Find Prototypes using Nearest Neighbors (ProtoDash alternative)
# We want to find:
# 1. Similar Rejected Customers (Why me? Others like you were also rejected)
# 2. Similar Approved Customers (What do successful applicants look like?)

# Fit NN on Rejected Training Data
X_train_rejected = X_train_transformed[y_train_pred == 0]
nbrs_rejected = NearestNeighbors(n_neighbors=3, algorithm='ball_tree').fit(X_train_rejected)

# Fit NN on Approved Training Data
X_train_approved = X_train_transformed[y_train_pred == 1]
nbrs_approved = NearestNeighbors(n_neighbors=3, algorithm='ball_tree').fit(X_train_approved)

# Transform applicant
applicant_transformed = preprocessor.transform(applicant_data.values.reshape(1, -1))

# Find neighbors
dist_rej, ind_rej = nbrs_rejected.kneighbors(applicant_transformed)
dist_app, ind_app = nbrs_approved.kneighbors(applicant_transformed)

# Get the actual data of neighbors
# Note: X_train_rejected is numpy array from transform. We might want original features for display.
# We need to map back to original X_train.
# We can do this by using boolean indexing on X_train.

X_train_rejected_orig = X_train[y_train_pred == 0]
X_train_approved_orig = X_train[y_train_pred == 1]

prototypes_rejected = X_train_rejected_orig.iloc[ind_rej[0]]
prototypes_approved = X_train_approved_orig.iloc[ind_app[0]]

# %%
# Visualization
# Combine Applicant, Prototypes Rejected, Prototypes Approved
comparison_df = pd.concat([
    applicant_data.to_frame().T,
    prototypes_rejected,
    prototypes_approved
])

comparison_df['Type'] = ['Applicant'] + ['Proto_Rejected']*3 + ['Proto_Approved']*3
comparison_df = comparison_df.reset_index(drop=True)

print("Comparison of Applicant with Prototypes:")
print(comparison_df.head())

# Plotting specific features (e.g., top distinguishing ones)
# We can select features with high variance or known importance.
important_features = ['ExternalRiskEstimate', 'NetFractionRevolvingBurden', 'NumSatisfactoryTrades', 'AverageMInFile']

# Normalize for plotting
plot_df = comparison_df[important_features + ['Type']].copy()
# Melt
plot_df_melted = plot_df.melt(id_vars='Type', var_name='Feature', value_name='Value')

plt.figure(figsize=(12, 6))
sns.barplot(x='Feature', y='Value', hue='Type', data=plot_df_melted)
plt.title('Case-Based Explanation: Applicant vs Similar Rejected & Approved')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('../results/explanations/protodash_simulated.png')
plt.show()

# %%
# Save the comparison for dashboard
comparison_df.to_csv('../results/explanations/loan_officer_prototypes.csv', index=False)
