# Credit Approval AI Assistant

A production-ready Explainable AI (XAI) system for credit approval, featuring a modular architecture and interactive Streamlit dashboard.

## 🏗️ Architecture

The project follows a strict modular structure for scalability and maintainability:

```
xai-credit-approval/
│
├── app/                        # Application Source Code
│   ├── main.py                 # Streamlit Entry Point
│   ├── model_loader.py         # Artifact Management
│   ├── predictor.py            # Inference Engine
│   ├── explainers/             # XAI Modules
│   │   ├── shap_explainer.py   # Data Scientist Views
│   │   ├── protodash_explainer.py # Loan Officer Views
│   │   └── cem_explainer.py    # Customer Views
│   └── utils.py                # Helpers (PDF Generation)
│
├── models/                     # Serialized ML Models
│   ├── logistic_model.pkl      # Baseline Model
│   ├── gradient_boost_model.pkl# Champion Model
│   └── X_train.csv             # Reference Data
│
├── data/                       # Raw Datasets
├── notebooks/                  # Research & Training
├── results/                    # Generated Reports
└── requirements.txt            # Dependencies
```

## 🚀 Key Features

### 1. Multi-Stakeholder Explanations

- **Data Scientists**: Visualize global feature importance and local SHAP force plots to understand model behavior.
- **Loan Officers**: "ProtoDash" logic finds similar past applicants (Nearest Neighbors) to justify decisions based on precedent.
- **Customers**: Actionable feedback identifying exactly which factors contributed to a rejection.

### 2. Interactive Dashboard

- **Real-time Prediction**: Instant Approved/Rejected status with probability scores.
- **Dynamic Input Form**: Automatically generated form based on model features.
- **PDF Reporting**: Downloadable explanation reports for compliance.

### 3. Ethical AI

- Includes explicit disclaimers regarding "Decision Support" vs "Final Authority".
- Transparent breakdown of risk factors.

## 🛠️ Installation & Usage

1. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:

   ```bash
      streamlit run app/main.py
   ```

3. **Access**:
   Open your browser at `http://localhost:8501`.

## 🧪 Technical Details

- **Models**: Gradient Boosting (Primary) and Logistic Regression (Baseline).
- **Preprocessing**: Imputation (Median), SMOTE (Training only), Scaling.
- **Stack**: Python 3.9+, Streamlit, Scikit-Learn, SHAP, FPDF.

---

_Developed for AI Portfolio._

venv\Scripts\activate
