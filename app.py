import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image

# Set Page Config
st.set_page_config(page_title="Credit Approval XAI System", layout="wide")

st.title("Credit Approval Explainable AI System")
st.markdown("""
This dashboard provides transparent, fair, and interpretable credit decisions for three key stakeholders:
- **Data Scientists**: Global model behavior and fairness.
- **Loan Officers**: Case-based justification for decisions.
- **Customers**: Actionable feedback for improvement.
""")

# Sidebar
st.sidebar.title("Navigation")
role = st.sidebar.radio("Select Stakeholder View", ["Data Scientist", "Loan Officer", "Customer"])

# Paths
RESULTS_DIR = "results"
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
EXPLANATIONS_DIR = os.path.join(RESULTS_DIR, "explanations")

# --- Data Scientist View ---
if role == "Data Scientist":
    st.header("Data Scientist Perspective: Global Model Understanding")
    
    st.subheader("1. Model Performance")
    col1, col2 = st.columns(2)
    with col1:
        st.image(os.path.join(PLOTS_DIR, "roc_comparison.png"), caption="ROC Curve Comparison")
    with col2:
        st.image(os.path.join(PLOTS_DIR, "confusion_matrix_Gradient_Boosting.png"), caption="Confusion Matrix (GB)")
        
    st.subheader("2. Feature Importance (Logistic Regression)")
    st.image(os.path.join(EXPLANATIONS_DIR, "logreg_coefficients.png"), caption="Top Features (LogReg Coefficients)")
    
    st.subheader("3. Global SHAP Summary")
    col3, col4 = st.columns(2)
    with col3:
        st.image(os.path.join(EXPLANATIONS_DIR, "shap_summary_gb.png"), caption="SHAP Summary (Gradient Boosting)")
    with col4:
        st.image(os.path.join(EXPLANATIONS_DIR, "shap_summary_lr.png"), caption="SHAP Summary (Logistic Regression)")
        
    st.subheader("4. Consistency Analysis")
    st.image(os.path.join(EXPLANATIONS_DIR, "consistency_analysis.png"), caption="Feature Importance Rank Consistency")
    st.markdown("This plot compares feature rankings between the two models to ensure reliability.")

# --- Loan Officer View ---
elif role == "Loan Officer":
    st.header("Loan Officer Perspective: Decision Justification")
    
    st.markdown("### Review Applicant Case")
    # In a real app, we would select an ID. Here we show the processed example.
    
    try:
        comparison_df = pd.read_csv(os.path.join(EXPLANATIONS_DIR, "loan_officer_prototypes.csv"))
        st.dataframe(comparison_df)
        
        st.markdown("### Similar Cases Analysis (ProtoDash/KNN)")
        st.image(os.path.join(EXPLANATIONS_DIR, "protodash_simulated.png"), caption="Comparison with Similar Rejected & Approved Cases")
        
        st.info("The chart above shows how the current applicant (Blue) compares to similar rejected applicants (Orange) and similar approved applicants (Green). This helps justify the decision by referencing historical precedents.")
    except Exception as e:
        st.error(f"Could not load explanation data: {e}")

# --- Customer View ---
elif role == "Customer":
    st.header("Customer Perspective: Actionable Feedback")
    
    st.markdown("### Your Credit Decision Status: **Rejected**")
    st.markdown("We regret to inform you that your application was not approved. However, we want to help you understand why and how to improve.")
    
    try:
        changes_df = pd.read_csv(os.path.join(EXPLANATIONS_DIR, "customer_actionable_changes.csv"))
        
        st.subheader("Recommended Actions")
        st.markdown("Making the following changes to your profile would likely lead to an approval:")
        
        # Format the dataframe for better readability
        display_df = changes_df[['Feature', 'Original', 'Counterfactual', 'Change']].copy()
        display_df['Original'] = display_df['Original'].round(2)
        display_df['Counterfactual'] = display_df['Counterfactual'].round(2)
        display_df['Change'] = display_df['Change'].round(2)
        
        st.table(display_df)
        
        st.subheader("Visual Guide")
        st.image(os.path.join(EXPLANATIONS_DIR, "customer_changes.png"), caption="Required Feature Adjustments")
        
    except Exception as e:
        st.warning("Actionable plan not available. Here is a breakdown of contributing factors:")
        try:
            st.image(os.path.join(EXPLANATIONS_DIR, "customer_shap_local.png"), caption="Contributing Factors (SHAP)")
        except:
            st.error("No explanation available.")

# Footer
st.markdown("---")
st.markdown("Built with Python, Streamlit, SHAP, Alibi, and Scikit-Learn.")
