import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

class SalesModel:
    def __init__(self):
        self.model = LinearRegression()
        self.trained = False
    
    def train(self, df):
        """
        Train the model on preprocessed dataframe.
        Expects df to have columns: revenue, purchases, total_views, day_of_week, month
        """
        # Features: day_of_week, month, purchases, total_views
        X = df[['day_of_week', 'month', 'purchases', 'total_views']]
        # Target: revenue
        y = df['revenue']
        self.model.fit(X, y)
        self.trained = True
    
    def predict(self, df):
        """
        Predict revenue using the model.
        Expects df to have the same feature columns used in training.
        """
        if not self.trained:
            raise Exception("Model is not trained yet.")
        X = df[['day_of_week', 'month', 'purchases', 'total_views']]
        preds = self.model.predict(X)
        return preds
    
    def save_model(self, path='model.joblib'):
        joblib.dump(self.model, path)
    
    def load_model(self, path='model.joblib'):
        self.model = joblib.load(path)
        self.trained = True

# Optional: test run
if __name__ == "__main__":
    from ingest_data import load_data, preprocess_data
    df = load_data()
    df_processed = preprocess_data(df)
    
    model = SalesModel()
    model.train(df_processed)
    preds = model.predict(df_processed)
    print(preds)
    model.save_model()
