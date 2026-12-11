"""Leak-free cleaning transformers (fit on TRAIN only, then transform val/test)."""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

CONTINUOUS_COLS = [
    "age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose",
]
CATEGORICAL_BINARY_COLS = [
    "male", "education", "currentSmoker", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes",
]
TARGET_COL = "TenYearCHD"


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """Median for continuous features, mode for categorical/binary (fit on train only)."""

    def __init__(self, cont_cols=None, cat_cols=None):
        self.cont_cols = cont_cols if cont_cols is not None else CONTINUOUS_COLS
        self.cat_cols = cat_cols if cat_cols is not None else CATEGORICAL_BINARY_COLS

    def fit(self, X, y=None):
        self.cont_imputer_ = SimpleImputer(strategy="median")
        self.cat_imputer_ = SimpleImputer(strategy="most_frequent")
        self.cont_imputer_.fit(X[self.cont_cols])
        self.cat_imputer_.fit(X[self.cat_cols])
        return self

    def transform(self, X):
        X_out = X.copy()
        X_out[self.cont_cols] = self.cont_imputer_.transform(X_out[self.cont_cols])
        X_out[self.cat_cols] = self.cat_imputer_.transform(X_out[self.cat_cols])
        return X_out


class IQROutlierCapper(BaseEstimator, TransformerMixin):
    """Caps outliers at Q1 - 1.5*IQR / Q3 + 1.5*IQR (bounds computed on train only)."""

    def __init__(self, cols=None, factor=1.5):
        self.cols = cols if cols is not None else CONTINUOUS_COLS
        self.factor = factor

    def fit(self, X, y=None):
        self.bounds_ = {}
        for col in self.cols:
            q1 = X[col].quantile(0.25)
            q3 = X[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        X_out = X.copy()
        for col, (lower, upper) in self.bounds_.items():
            if col in X_out.columns:
                X_out[col] = X_out[col].clip(lower=lower, upper=upper)
        return X_out
