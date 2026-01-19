# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, f1_score, accuracy_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Helper function for path resolution
def get_path(relative_path):
    if '__file__' in globals():
        script_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(script_dir, relative_path))
    return relative_path

# Create results directories
os.makedirs(get_path('../results/plots'), exist_ok=True)
os.makedirs(get_path('../results/models'), exist_ok=True)

# %%
# Load dataset
df = pd.read_csv(get_path('../data/heloc_dataset.csv'))

# Encode Target
target_map = {'Good': 1, 'Bad': 0}
df['RiskPerformance'] = df['RiskPerformance'].map(target_map)

# Handle Special Values (-9, -8, -7) as NaN for imputation
special_values = [-9, -8, -7]
df_clean = df.replace(special_values, np.nan)

# Separate Features and Target
X = df_clean.drop('RiskPerformance', axis=1)
y = df['RiskPerformance']

print("Class distribution:\n", y.value_counts(normalize=True))

# %%
# Split Data (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# %%
# Preprocessing & Model Pipelines

# We need to impute missing values. We'll use SimpleImputer(strategy='median')
# For LogReg, we need scaling.
# For GradientBoosting, scaling is not strictly necessary but doesn't hurt.
# We will use SMOTE for class imbalance in the training set.

from sklearn.impute import SimpleImputer

# Pipeline for Logistic Regression
# Steps: Impute -> Scale -> SMOTE -> LogReg
# Note: SMOTE should be applied only during training, imblearn pipeline handles this.

logreg_pipeline = ImbPipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# Pipeline for Gradient Boosting
# Steps: Impute -> SMOTE -> GBDT
gb_pipeline = ImbPipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('smote', SMOTE(random_state=42)),
    ('classifier', GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.1, max_depth=3))
])

# %%
# Train Logistic Regression
print("Training Logistic Regression...")
logreg_pipeline.fit(X_train, y_train)
print("Logistic Regression trained.")

# Train Gradient Boosting
print("Training Gradient Boosting...")
gb_pipeline.fit(X_train, y_train)
print("Gradient Boosting trained.")

# %%
# Evaluation Function
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print(f"--- {model_name} Performance ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(get_path(f'../results/plots/confusion_matrix_{model_name.replace(" ", "_")}.png'))
    plt.show()
    
    return y_prob

# %%
# Evaluate LogReg
y_prob_lr = evaluate_model(logreg_pipeline, X_test, y_test, "Logistic Regression")

# Evaluate Gradient Boosting
y_prob_gb = evaluate_model(gb_pipeline, X_test, y_test, "Gradient Boosting")

# %%
# ROC Curve Comparison
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_gb, tpr_gb, _ = roc_curve(y_test, y_prob_gb)

plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, y_prob_lr):.4f})')
plt.plot(fpr_gb, tpr_gb, label=f'Gradient Boosting (AUC = {roc_auc_score(y_test, y_prob_gb):.4f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.savefig(get_path('../results/plots/roc_comparison.png'))
plt.show()

# %%
# Save Models and Data for XAI
# We save the trained pipelines and the test data for use in XAI notebooks
joblib.dump(logreg_pipeline, get_path('../results/models/logreg_pipeline.pkl'))
joblib.dump(gb_pipeline, get_path('../results/models/gb_pipeline.pkl'))

# Save test data
X_test.to_csv(get_path('../results/models/X_test.csv'), index=False)
y_test.to_csv(get_path('../results/models/y_test.csv'), index=False)
X_train.to_csv(get_path('../results/models/X_train.csv'), index=False) # XAI methods often need training data reference

print("Models and data saved.")
