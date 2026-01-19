import joblib
import pandas as pd
import os

class ModelLoader:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.gb_model = None
        self.logreg_model = None
        self.X_train = None
        
    def load_models(self):
        """Loads the trained models and training data."""
        gb_path = os.path.join(self.models_dir, 'gradient_boost_model.pkl')
        logreg_path = os.path.join(self.models_dir, 'logistic_model.pkl')
        xtrain_path = os.path.join(self.models_dir, 'X_train.csv')
        
        if not os.path.exists(gb_path) or not os.path.exists(logreg_path):
            raise FileNotFoundError("Model files not found in models directory.")
            
        self.gb_model = joblib.load(gb_path)
        self.logreg_model = joblib.load(logreg_path)
        
        if os.path.exists(xtrain_path):
            self.X_train = pd.read_csv(xtrain_path)
            
        return self.gb_model, self.logreg_model, self.X_train

    def get_scaler(self):
        """Extracts scaler from the pipeline if needed."""
        # Since we use pipelines, the scaler is built-in. 
        # This method is here if we need to access it explicitly.
        if self.gb_model:
             # Assuming 'scaler' is a named step, but in our pipeline it might be inside Imputer or implicit
             # Our pipeline was: Imputer -> SMOTE -> Classifier (GB) or Imputer -> Scaler -> SMOTE -> LogReg
             # We return the pipeline itself usually, but if specific scaler object is needed:
             try:
                 return self.logreg_model.named_steps['scaler']
             except:
                 return None
        return None
