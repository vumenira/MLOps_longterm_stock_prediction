import mlflow
import pandas as pd


class QuantileForecaster(mlflow.pyfunc.PythonModel):
    """MLflow wrapper so the baseline and LightGBM load and predict the same way."""

    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.model.predict(model_input)
