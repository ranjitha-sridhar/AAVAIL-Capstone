import pytest
import pandas as pd
from src.model import SalesModel

def test_model_prediction():
    model = SalesModel()
    X = pd.DataFrame({'feature1': [1,2], 'feature2':[3,4]})
    y = pd.Series([5, 6])
    model.train(X, y)
    preds = model.predict(X)
    assert len(preds) == 2