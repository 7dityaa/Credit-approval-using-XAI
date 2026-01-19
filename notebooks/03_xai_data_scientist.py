# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Create results directories
os.makedirs('../results/explanations', exist_ok=True)

# %%
# Load Models and Data
print("Loading models and data...")
logreg_pipeline = joblib.load('../results/models/logreg_pipeline.pkl')
gb_pipeline = joblib.load('../results/models/gb_pipeline.pkl')

X_train = pd.read_csv('../results/models/X_train.csv')
X_test = pd.read_csv('../results/models/X_test.csv')
y_test = pd.read_csv('../results/models/y_test.csv')

# Feature names
feature_names = X_train.columns.tolist()

print("Models and data loaded.")

# %%
# 1. Logistic Regression Coefficients
# We need to access the classifier step and the feature names after preprocessing.
# Since we have a pipeline with Imputer and Scaler, the coefficients correspond to the scaled features.

logreg_model = logreg_pipeline.named_steps['classifier']
coefficients = logreg_model.coef_[0]

# Create DataFrame for plotting
coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
coef_df['AbsCoefficient'] = coef_df['Coefficient'].abs()
coef_df = coef_df.sort_values(by='AbsCoefficient', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Coefficient', y='Feature', data=coef_df.head(20))
plt.title('Top 20 Feature Importance - Logistic Regression (Coefficients)')
plt.tight_layout()
plt.savefig('../results/explanations/logreg_coefficients.png')
plt.show()

# %%
# 2. SHAP for Gradient Boosting (Global Importance)
# We use TreeExplainer for GB. 
# Note: We need to pass the transformed data to the explainer if the model expects it.
# However, the GB model in the pipeline expects transformed data (Imputed).
# We should apply the preprocessing steps (Imputer) to X_train/X_test before passing to SHAP.

# Extract preprocessor
preprocessor = gb_pipeline.named_steps['imputer'] # SMOTE is not applied at inference
# Apply preprocessing
X_train_transformed = preprocessor.transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

# Create DataFrame with feature names
X_train_transformed_df = pd.DataFrame(X_train_transformed, columns=feature_names)
X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=feature_names)

gb_model = gb_pipeline.named_steps['classifier']

# Initialize SHAP Explainer
explainer_gb = shap.TreeExplainer(gb_model)
shap_values_gb = explainer_gb.shap_values(X_test_transformed_df)

# For binary classification, shap_values might be a list of two arrays (for class 0 and 1) or just one.
# GradientBoostingClassifier in sklearn (deviance loss) usually returns raw values (log odds) for class 1?
# Let's check shape.
if isinstance(shap_values_gb, list):
    # If list, take class 1 (Good)
    shap_values_gb = shap_values_gb[1]

# Summary Plot
plt.figure()
shap.summary_plot(shap_values_gb, X_test_transformed_df, show=False)
plt.title('SHAP Summary Plot - Gradient Boosting')
plt.tight_layout()
plt.savefig('../results/explanations/shap_summary_gb.png')
plt.show()

# %%
# 3. SHAP for Logistic Regression
# Use LinearExplainer. We need the scaled data.

# Extract preprocessor steps for LogReg
imputer = logreg_pipeline.named_steps['imputer']
scaler = logreg_pipeline.named_steps['scaler']

# Apply preprocessing
X_train_scaled = scaler.transform(imputer.transform(X_train))
X_test_scaled = scaler.transform(imputer.transform(X_test))

X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_names)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_names)

# Linear Explainer
# We need to handle the masker. We can use X_train_scaled as background.
explainer_lr = shap.LinearExplainer(logreg_model, X_train_scaled_df)
shap_values_lr = explainer_lr.shap_values(X_test_scaled_df)

# Summary Plot
plt.figure()
shap.summary_plot(shap_values_lr, X_test_scaled_df, show=False)
plt.title('SHAP Summary Plot - Logistic Regression')
plt.tight_layout()
plt.savefig('../results/explanations/shap_summary_lr.png')
plt.show()

# %%
# 4. Explanation Consistency Analysis
# Compare top features from SHAP GB vs SHAP LR

# Get mean absolute SHAP values per feature
mean_shap_gb = np.abs(shap_values_gb).mean(axis=0)
mean_shap_lr = np.abs(shap_values_lr).mean(axis=0)

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_GB': mean_shap_gb,
    'SHAP_LR': mean_shap_lr
})

# Rank features
importance_df['Rank_GB'] = importance_df['SHAP_GB'].rank(ascending=False)
importance_df['Rank_LR'] = importance_df['SHAP_LR'].rank(ascending=False)

print("Top 10 Features Comparison:")
print(importance_df.sort_values(by='Rank_GB').head(10))

# Scatter plot of ranks
plt.figure(figsize=(8, 8))
sns.scatterplot(x='Rank_GB', y='Rank_LR', data=importance_df)
plt.xlabel('Rank Gradient Boosting')
plt.ylabel('Rank Logistic Regression')
plt.title('Feature Importance Rank Consistency')
for i in range(importance_df.shape[0]):
    plt.text(
        importance_df.Rank_GB.iloc[i]+0.2, 
        importance_df.Rank_LR.iloc[i], 
        importance_df.Feature.iloc[i], 
        fontsize=9
    )
plt.gca().invert_xaxis()
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('../results/explanations/consistency_analysis.png')
plt.show()
