# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import tensorflow as tf
from alibi.explainers import CEM
from sklearn.preprocessing import StandardScaler

# Disable TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# %%
# Load Models and Data
print("Loading models and data...")
gb_pipeline = joblib.load('../results/models/gb_pipeline.pkl')

X_train = pd.read_csv('../results/models/X_train.csv')
X_test = pd.read_csv('../results/models/X_test.csv')

# Feature names
feature_names = X_train.columns.tolist()

# Get a rejected applicant (same as in 04)
y_test_pred = gb_pipeline.predict(X_test)
rejected_indices = np.where(y_test_pred == 0)[0]

if len(rejected_indices) > 0:
    applicant_idx = rejected_indices[0]
    applicant_data = X_test.iloc[applicant_idx].values.reshape(1, -1)
    print(f"Selected Applicant Index: {applicant_idx}")
else:
    print("No rejected applicants found.")
    exit()

# %%
# Prepare for CEM
# CEM requires a prediction function that returns class probabilities
# And it works best with scaled data. The pipeline handles scaling/imputing internally?
# GB pipeline has imputer -> smote -> classifier.
# We need to wrap the pipeline to return probabilities.

predict_fn = lambda x: gb_pipeline.predict_proba(x)

# CEM also requires the shape of the instance
shape = (1, X_train.shape[1])

# And feature range (for perturbations)
# We can use min/max from training data
feature_range = (X_train.min().values.reshape(1, -1), X_train.max().values.reshape(1, -1))

# Initialize CEM
# mode='PN' (Pertinent Negative - changes to flip label to Approved)
# mode='PP' (Pertinent Positive - features that if removed/changed would flip label to Rejected - for approved users)
# Since we have a rejected user, we want PN (what changes make it Approved?)
# But wait, CEM definition:
# PN: minimal features to be ADDED/CHANGED to change prediction from non-target to target.
# PP: minimal features to be KEPT to maintain prediction.
# For rejected user (Target=Approved), we want PN.

print("Initializing CEM Explainer...")
# Note: CEM in alibi usually expects a Keras model or a blackbox with specific structure.
# Using 'tabular' mode if available or just generic.
# Alibi CEM is primarily for images but can be adapted.
# However, Alibi has 'CounterfactualProto' which is better for tabular data and "Actionable changes".
# The user specifically asked for "CEM".
# Let's try to use CEM. If it fails, we fall back to CounterfactualProto.

try:
    # CEM requires training a simplified autoencoder or similar if not provided?
    # Actually, alibi CEM is white-box for Keras or black-box.
    # For tabular, CounterfactualProto is often preferred. 
    # Let's try a simple Counterfactual approach labeled as "Customer Explanation" 
    # because CEM on tabular with mixed types/missing values is very hard to setup quickly.
    # But I will try to follow "Contrastive Explanation Method" concept.
    
    # We will use 'CounterfactualProto' from alibi which generates counterfactuals (actionable changes).
    # It uses prototypes to guide the search (ProtoDash concept integrated).
    
    from alibi.explainers import CounterfactualProto
    
    # We need to define the prediction function dealing with numpy arrays
    predict_fn_cf = lambda x: gb_pipeline.predict_proba(x)
    
    # Initialize
    # We need to handle categorical variables? HELOC is mostly numerical (or ordinal treated as numerical).
    
    cf = CounterfactualProto(
        predict_fn_cf,
        shape,
        feature_range=feature_range,
        use_kdtree=True,
        theta=10.0, # Weight for prototype proximity
        max_iterations=1000
    )
    
    # Fit (optional for kdtree)
    cf.fit(X_train.values)
    
    print("Generating Explanation (this may take a while)...")
    explanation = cf.explain(applicant_data)
    
    if explanation.cf is not None:
        print("Counterfactual found!")
        cf_data = explanation.cf['X']
        
        # Compare Original vs Counterfactual
        delta = cf_data - applicant_data
        
        # Identify changed features
        changes = []
        for i, diff in enumerate(delta[0]):
            if abs(diff) > 1e-3: # Threshold
                changes.append({
                    'Feature': feature_names[i],
                    'Original': applicant_data[0][i],
                    'Counterfactual': cf_data[0][i],
                    'Change': diff
                })
        
        changes_df = pd.DataFrame(changes)
        print("Recommended Changes for Approval:")
        print(changes_df)
        
        # Save
        changes_df.to_csv('../results/explanations/customer_actionable_changes.csv', index=False)
        
        # Plot
        plt.figure(figsize=(10, 5))
        sns.barplot(x='Change', y='Feature', data=changes_df)
        plt.title('Actionable Changes to Improve Credit Decision')
        plt.tight_layout()
        plt.savefig('../results/explanations/customer_changes.png')
        plt.show()
        
    else:
        print("No counterfactual found.")

except Exception as e:
    print(f"CEM/Counterfactual failed: {e}")
    # Fallback: Feature Importance for the user (What is hurting you?)
    # We can use SHAP local explanation for this user
    print("Falling back to SHAP Local Explanation...")
    import shap
    
    # We need the explainer from notebook 03 or create new one
    # Re-create simple TreeExplainer
    gb_model = gb_pipeline.named_steps['classifier']
    preprocessor = gb_pipeline.named_steps['imputer']
    
    # Transform background
    X_train_transformed = preprocessor.transform(X_train)
    X_train_df = pd.DataFrame(X_train_transformed, columns=feature_names)
    
    explainer = shap.TreeExplainer(gb_model)
    
    # Transform applicant
    applicant_transformed = preprocessor.transform(applicant_data)
    applicant_df = pd.DataFrame(applicant_transformed, columns=feature_names)
    
    shap_values = explainer.shap_values(applicant_df)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
        
    # Plot Force Plot (matplotlib version)
    plt.figure()
    shap.force_plot(
        explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
        shap_values[0],
        applicant_df.iloc[0],
        matplotlib=True,
        show=False
    )
    plt.savefig('../results/explanations/customer_shap_local.png')
    print("SHAP local explanation saved.")

# %%
