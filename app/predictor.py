import pandas as pd
import numpy as np

class Predictor:
    def __init__(self, model):
        self.model = model
        
    def predict(self, input_data):
        """
        Predicts approval status and probability.
        
        Args:
            input_data (dict or pd.DataFrame): User input features.
            
        Returns:
            dict: {
                'prediction': int (0 or 1),
                'probability': float,
                'status': str ('Approved' or 'Rejected')
            }
        """
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data
            
        # Ensure column order matches training if possible, though sklearn pipelines usually handle by position
        # We assume input_data has correct columns.
        
        try:
            # Predict
            pred = self.model.predict(df)[0]
            prob = self.model.predict_proba(df)[0][1] # Probability of class 1 (Good/Approved)
            
            return {
                'prediction': int(pred),
                'probability': float(prob),
                'status': 'Approved' if pred == 1 else 'Rejected'
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': str(e)}

    def format_input(self, input_dict):
        """Helper to ensure input dict is ready for dataframe conversion."""
        return pd.DataFrame([input_dict])
