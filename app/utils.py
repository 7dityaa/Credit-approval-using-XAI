from fpdf import FPDF
import pandas as pd
import os

def generate_pdf_report(applicant_data, prediction_result, explanations, filename="explanation_report.pdf"):
    """
    Generates a PDF report with prediction and explanations.
    """
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Credit Approval Explanation Report", ln=1, align='C')
    pdf.ln(10)
    
    # Decision
    pdf.set_font("Arial", 'B', 14)
    status = prediction_result['status']
    color = "Green" if status == "Approved" else "Red"
    pdf.cell(200, 10, txt=f"Decision: {status}", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Probability: {prediction_result['probability']:.2f}", ln=1)
    pdf.ln(10)
    
    # Applicant Data
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Applicant Details (Key Features)", ln=1)
    pdf.set_font("Arial", size=10)
    
    # Show top 5 features for brevity
    count = 0
    for key, value in applicant_data.items():
        if count < 10:
            pdf.cell(200, 8, txt=f"{key}: {value}", ln=1)
            count += 1
    pdf.ln(10)
    
    # Explanations Summary
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Explanation Summary", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, txt="This decision was based on a combination of your credit history, utilization, and trade lines. See the dashboard for interactive charts.")
    
    # Save
    save_dir = "results/explanations"
    os.makedirs(save_dir, exist_ok=True)
    full_path = os.path.join(save_dir, filename)
    pdf.output(full_path)
    return full_path
