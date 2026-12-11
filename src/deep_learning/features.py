"""Clinical feature engineering (row-wise only -> zero data leakage)."""
from sklearn.base import BaseEstimator, TransformerMixin


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds 6 clinically motivated cardiovascular risk features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        X_out["pulse_pressure"] = X_out["sysBP"] - X_out["diaBP"]
        X_out["mean_arterial_pressure"] = X_out["diaBP"] + (X_out["pulse_pressure"] / 3.0)
        X_out["age_sysBP"] = X_out["age"] * X_out["sysBP"]
        X_out["chol_bmi_ratio"] = X_out["totChol"] / (X_out["BMI"] + 1e-5)
        X_out["glucose_bmi"] = X_out["glucose"] * X_out["BMI"]
        X_out["risk_factor_count"] = (
            X_out["currentSmoker"]
            + X_out["prevalentHyp"]
            + X_out["diabetes"]
            + X_out["prevalentStroke"]
            + X_out["BPMeds"]
        )
        return X_out
