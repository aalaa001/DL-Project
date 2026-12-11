import pandas as pd
from sklearn.model_selection import train_test_split

from deep_learning.data_cleaning import TARGET_COL
from deep_learning.paths import DATA_PATH


def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_and_split_data(path=DATA_PATH, split_seed=42):
    """Stratified 70% Train / 15% Val / 15% Test. Test is evaluated once at the end."""
    df = load_dataset(path)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int).values

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=split_seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=split_seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
