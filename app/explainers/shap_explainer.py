import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class ShapExplainer:
    def __init__(self, model, X_train):
        self.model = model
        self.X_train = X_train
        # Prepare background data (summary) for faster SHAP
        # Note: Depending on model type (Tree vs Linear), we use different explainers
        
        # Access the actual classifier from pipeline
        if 'classifier' in model.named_steps:
            self.classifier = model.named_steps['classifier']
            self.preprocessor = model.named_steps['imputer'] # And SMOTE is ignored for inference
        else:
            self.classifier = model
            self.preprocessor = None
            
        # We need to transform X_train if there's a preprocessor
        if self.preprocessor:
            try:
                self.X_train_transformed = self.preprocessor.transform(X_train)
                # If there's a scaler (like in LogReg), we need to handle that too
                if 'scaler' in model.named_steps:
                    self.X_train_transformed = model.named_steps['scaler'].transform(self.X_train_transformed)
            except:
                self.X_train_transformed = X_train # Fallback
        else:
            self.X_train_transformed = X_train

        # Initialize Explainer
        try:
            # TreeExplainer for GB, Linear for LogReg, Kernel for generic
            if hasattr(self.classifier, 'feature_importances_'):
                self.explainer = shap.TreeExplainer(self.classifier)
            elif hasattr(self.classifier, 'coef_'):
                # Linear explainer requires background data usually
                self.explainer = shap.LinearExplainer(self.classifier, self.X_train_transformed)
            else:
                self.explainer = shap.KernelExplainer(self.classifier.predict_proba, self.X_train_transformed[:50]) # Slow
        except Exception as e:
            print(f"SHAP Init Error: {e}")
            self.explainer = None

    def explain_local(self, applicant_data):
        """Generates local SHAP values for a single instance."""
        if not self.explainer:
            return None
            
        # Transform input
        if self.preprocessor:
             X_transformed = self.preprocessor.transform(applicant_data)
             if 'scaler' in self.model.named_steps:
                    X_transformed = self.model.named_steps['scaler'].transform(X_transformed)
        else:
            X_transformed = applicant_data
            
        shap_values = self.explainer.shap_values(X_transformed)
        
        # Handle different SHAP output formats (list for classification vs array)
        if isinstance(shap_values, list):
            # For binary classification, index 1 is usually the positive class
            sv = shap_values[1]
            ev = self.explainer.expected_value[1]
        else:
            sv = shap_values
            ev = self.explainer.expected_value
            
        return sv, ev, X_transformed

    def plot_force(self, applicant_data):
        """Returns a matplotlib figure for force plot (static) or data for JS."""
        # SHAP force plots are JS based. In Streamlit we usually use st_shap.
        # We will return the values needed for st_shap.
        sv, ev, X_trans = self.explain_local(applicant_data)
        return ev, sv, X_trans
