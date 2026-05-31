from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessing_pipeline(feature_names: list[str], scale: bool = True) -> Pipeline:
    """Median imputation + optional scaling; fit on train only."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocessor = ColumnTransformer(
        transformers=[("num", Pipeline(numeric_steps), feature_names)],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocessor)])
