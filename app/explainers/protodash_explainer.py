import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

class ProtoDashExplainer:
    def __init__(self, X_train, y_train, pipeline):
        self.X_train = X_train
        # Assume y_train is a Series or matching array
        self.y_train = y_train
        self.pipeline = pipeline
        
        # Preprocess training data once
        self.preprocessor = pipeline.named_steps['imputer']
        self.X_train_transformed = self.preprocessor.transform(X_train)
        
        # If scaler exists (LogReg), apply it. GB usually doesn't have scaler in our pipeline but check.
        if 'scaler' in pipeline.named_steps:
             self.scaler = pipeline.named_steps['scaler']
             self.X_train_transformed = self.scaler.transform(self.X_train_transformed)
        else:
            self.scaler = None
            
        # Fit Nearest Neighbors for Approved and Rejected classes
        # Get predictions on training set to find 'actual' prototypes based on model behavior
        # Or use ground truth? User said "Show 3-5 similar past customers". 
        # Usually better to use model's predicted class to explain model, but ground truth explains reality.
        # Let's use ground truth labels for "Past Customers".
        
        # Ensure y_train is aligned
        if isinstance(y_train, str): # if it's a path
            self.y_train = pd.read_csv(y_train).values.ravel()
        elif isinstance(y_train, pd.DataFrame):
            self.y_train = y_train.values.ravel()
            
        self.X_rejected = self.X_train_transformed[self.y_train == 0]
        self.X_approved = self.X_train_transformed[self.y_train == 1]
        
        self.nbrs_rejected = NearestNeighbors(n_neighbors=5).fit(self.X_rejected)
        self.nbrs_approved = NearestNeighbors(n_neighbors=5).fit(self.X_approved)
        
    def find_prototypes(self, applicant_data):
        """Finds similar applicants."""
        # Transform input
        X_input = self.preprocessor.transform(applicant_data)
        if self.scaler:
            X_input = self.scaler.transform(X_input)
            
        # Find neighbors
        dist_rej, ind_rej = self.nbrs_rejected.kneighbors(X_input)
        dist_app, ind_app = self.nbrs_approved.kneighbors(X_input)
        
        # Retrieve original data for these indices
        # We need to map back to original X_train indices to get raw values
        
        # Get the actual indices in X_train
        rej_indices = [np.where(self.y_train == 0)[0][i] for i in ind_rej[0]]
        app_indices = [np.where(self.y_train == 1)[0][i] for i in ind_app[0]]
        
        prototypes = {
            'rejected': self.X_train.iloc[rej_indices].copy(),
            'approved': self.X_train.iloc[app_indices].copy(),
            'weights_rejected': 1 / (1 + dist_rej[0]), # Simple similarity score
            'weights_approved': 1 / (1 + dist_app[0])
        }
        
        return prototypes
