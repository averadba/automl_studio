"""Snowflake Model Registry custom model wrapping a ScoringPackage.

Kept dependency-light: it is shipped to Snowflake via ``code_paths`` along
with the ``registry`` and ``preprocessing`` packages.
"""
from __future__ import annotations

import joblib
import pandas as pd
from snowflake.ml.model import custom_model


class StudioModel(custom_model.CustomModel):
    """Applies the registered preprocessing, model, calibrator and decision threshold."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        self.package = joblib.load(self.context.path("package"))

    @custom_model.inference_api
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.package.predict(X).reset_index(drop=True)
