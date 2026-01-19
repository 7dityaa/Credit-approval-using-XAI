import streamlit as st
import pandas as pd
import numpy as np
import streamlit.components.v1 as components
import shap
import matplotlib.pyplot as plt

# Custom Modules
from model_loader import ModelLoader
from predictor import Predictor
from explainers.shap_explainer import ShapExplainer
from explainers.protodash_explainer import ProtoDashExplainer
from explainers.cem_explainer import CemExplainer
from utils import generate_pdf_report

# --- Page Config ---
st.set_page_config(
    page_title="Credit Approval AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# --- Load Resources (Cached) ---
@st.cache_resource
def load_resources():
    loader = ModelLoader()
    gb_model, logreg_model, X_train = loader.load_models()
    
    # Generate y_train labels using the model predictions on X_train
    # This ensures (1) size matches X_train (8367 rows) and (2) prototypes reflect model logic
    y_train = gb_model.predict(X_train)
        
    return gb_model, logreg_model, X_train, y_train

try:
    gb_model, logreg_model, X_train, y_train = load_resources()
    predictor = Predictor(gb_model) # Default to GB
    shap_explainer = ShapExplainer(gb_model, X_train)
    proto_explainer = ProtoDashExplainer(X_train, y_train, gb_model)
    cem_explainer = CemExplainer(gb_model, X_train)
except Exception as e:
    st.error(f"Failed to load system resources: {e}")
    st.stop()

# --- Sidebar: Input Form ---
st.sidebar.header("📝 Applicant Details")
st.sidebar.markdown("Enter financial details below:")

def user_input_features():
    # Dynamic form based on X_train columns
    # Grouping features for better UX (simplified grouping)
    
    inputs = {}
    
    # Common features with sensible defaults (median)
    defaults = X_train.median()
    
    with st.sidebar.form("application_form"):
        # Top Drivers First
        inputs['ExternalRiskEstimate'] = st.slider("External Risk Estimate", 0, 100, int(defaults['ExternalRiskEstimate']))
        inputs['NetFractionRevolvingBurden'] = st.slider("Revolving Burden (%)", 0, 100, int(defaults['NetFractionRevolvingBurden']))
        inputs['NumSatisfactoryTrades'] = st.number_input("Num Satisfactory Trades", 0, 100, int(defaults['NumSatisfactoryTrades']))
        inputs['MSinceOldestTradeOpen'] = st.number_input("Months Since Oldest Trade", 0, 500, int(defaults['MSinceOldestTradeOpen']))
        
        with st.expander("Advanced Features"):
            for col in X_train.columns:
                if col not in inputs:
                    inputs[col] = st.number_input(f"{col}", value=float(defaults[col]))
        
        submitted = st.form_submit_button("🚀 Analyze Application")
        
    return pd.DataFrame([inputs]), submitted

input_df, submitted = user_input_features()

# --- Main Content ---
st.title("💳 Credit Approval AI Assistant")
st.markdown("**Explainable AI for Transparent Financial Decisions**")

if submitted:
    input_df = input_df[X_train.columns]
    
    # 1. Prediction
    result = predictor.predict(input_df)

    if 'error' in result:
        st.error(f"Prediction Error: {result['error']}")
    else:
        # 2. Display Result
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### Decision")
            color = "green" if result['status'] == "Approved" else "red"
            st.markdown(f"<h1 style='color:{color};'>{result['status']}</h1>", unsafe_allow_html=True)
            
        with col2:
            st.markdown("### Probability")
            st.metric("Approval Confidence", f"{result['probability']:.1%}")
            
        with col3:
            st.markdown("### Risk Level")
            risk = "Low" if result['probability'] > 0.7 else "Medium" if result['probability'] > 0.4 else "High"
            st.metric("Risk Assessment", risk)
            
        st.markdown("---")
        
        # 3. Explainability Tabs
        tab1, tab2, tab3 = st.tabs(["🧑‍💻 Data Scientist", "🏦 Loan Officer", "👤 Customer"])
        
        # --- Tab 1: Data Scientist (SHAP) ---
        with tab1:
            st.header("Model Transparency (SHAP)")
            st.markdown("Detailed breakdown of feature contributions.")
            
            # Force Plot
            try:
                st.subheader("Local Feature Contribution")
                ev, sv, X_trans = shap_explainer.plot_force(input_df)
                
                # Visualize using matplotlib as fallback or streamlit-shap if installed
                # For robustness without extra install, we use matplotlib bar
                
                fig, ax = plt.subplots(figsize=(10, 5))
                # Create a simple bar chart of top contributors
                feature_names = X_train.columns
                indices = np.argsort(np.abs(sv[0]))[-10:] # Top 10
                
                plt.barh(range(len(indices)), sv[0][indices], color=np.where(sv[0][indices] > 0, 'green', 'red'))
                plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
                plt.xlabel("SHAP Value (Impact on Model Output)")
                st.pyplot(fig)
                
            except Exception as e:
                st.warning(f"Could not generate SHAP plot: {e}")
                
        # --- Tab 2: Loan Officer (ProtoDash/KNN) ---
        with tab2:
            st.header("Decision Support (Similar Cases)")
            st.markdown("Comparison with similar historical applications.")
            
            try:
                prototypes = proto_explainer.find_prototypes(input_df)
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.subheader("Similar Rejected Profiles")
                    st.dataframe(prototypes['rejected'].head(3))
                with col_b:
                    st.subheader("Similar Approved Profiles")
                    st.dataframe(prototypes['approved'].head(3))
                    
                st.info("💡 Insight: If the applicant is closer to the 'Rejected' group, it justifies the decision based on historical precedent.")
            except Exception as e:
                st.warning(f"Could not find prototypes: {e}")

        # --- Tab 3: Customer (Actionable) ---
        with tab3:
            st.header("Actionable Feedback")
            
            if result['status'] == "Approved":
                st.success("Congratulations! Your profile meets our criteria.")
            else:
                st.markdown("### Why was I rejected?")
                st.write("Based on your profile, here are the key factors impacting the decision:")
                
                changes = cem_explainer.generate_explanation(input_df, result['status'])
                st.table(changes)
                
                st.markdown("### Recommended Next Steps")
                st.markdown("""
                1. **Reduce Revolving Burden**: Pay down credit card balances.
                2. **Maintain Good History**: Avoid new delinquencies.
                3. **Check Credit Report**: Ensure 'ExternalRiskEstimate' (Credit Score) is accurate.
                """)
                
        # 4. Report Generation
        if st.button("📄 Download Explanation Report"):
            pdf_path = generate_pdf_report(input_df.iloc[0].to_dict(), result, {})
            with open(pdf_path, "rb") as f:
                st.download_button("Download PDF", f, file_name="credit_decision_report.pdf")

else:
    st.info("👈 Please enter applicant details in the sidebar and click 'Analyze Application'.")

# --- Footer / Ethics ---
st.markdown("---")
st.markdown("""
**⚠️ Ethical Disclaimer**: This AI system provides decision support only. Final credit decisions should be reviewed by a human loan officer. 
The model assumes the provided data is accurate and may not reflect recent financial changes. 
We monitor for fairness to ensure no discrimination based on protected attributes.
""")
