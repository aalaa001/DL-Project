from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from deep_learning.data_cleaning import IQROutlierCapper, MissingValueHandler
from deep_learning.features import ClinicalFeatureEngineer


def build_preprocessing_pipeline(use_feature_engineering=False):
    """Impute -> IQR cap -> (optional clinical features) -> StandardScaler."""
    steps = [
        ("imputer", MissingValueHandler()),
        ("iqr_capper", IQROutlierCapper()),
    ]
    if use_feature_engineering:
        steps.append(("feature_eng", ClinicalFeatureEngineer()))
    steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)
