"""Train baselines + random forest (week 2)."""

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from novasense.config import load_config, resolve_path
from novasense.data_io import load_numerical
from novasense.evaluate import compute_metrics, metrics_row, save_confusion_matrix
from novasense.preprocess import build_preprocessing_pipeline
from novasense.split import stratified_train_val_test


def _fit_predict(pipeline, X_train, y_train, X_val, y_val):
    pipeline.fit(X_train, y_train)
    return compute_metrics(y_val, pipeline.predict(X_val))


def run_week2_training():
    cfg = load_config()
    seed = cfg["seed"]
    X, y = load_numerical()
    feature_names = list(X.columns)

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_train_val_test(
        X, y,
        train_ratio=cfg["split"]["train_ratio"],
        val_ratio=cfg["split"]["val_ratio"],
        test_ratio=cfg["split"]["test_ratio"],
        random_state=seed,
    )

    reports_dir = resolve_path(cfg, cfg["outputs"]["reports_dir"])
    models_dir = resolve_path(cfg, cfg["outputs"]["models_dir"])
    figures_dir = resolve_path(cfg, cfg["outputs"]["figures_dir"])

    scale = cfg["preprocess"]["scale_numeric"]
    rows = []

    for name, clf in [
        ("majority", DummyClassifier(strategy="most_frequent")),
        ("logistic", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ]:
        pipe = Pipeline([
            ("preprocess", build_preprocessing_pipeline(feature_names, scale=scale)),
            ("clf", clf),
        ])
        rows.append(metrics_row(name, "val", _fit_predict(pipe, X_train, y_train, X_val, y_val)))
        if name == "logistic":
            joblib.dump(pipe, models_dir / "logistic.joblib")

    rf_cfg = cfg["models"]["random_forest"]
    rf = Pipeline([
        ("preprocess", build_preprocessing_pipeline(feature_names, scale=scale)),
        ("clf", RandomForestClassifier(
            n_estimators=rf_cfg["n_estimators"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            class_weight=rf_cfg["class_weight"],
            random_state=seed,
            n_jobs=-1,
        )),
    ])
    rf.fit(X_train, y_train)
    y_val_pred = rf.predict(X_val)
    rows.append(metrics_row("random_forest", "val", compute_metrics(y_val, y_val_pred)))

    joblib.dump(rf, models_dir / "rf_model.joblib")
    save_confusion_matrix(y_val, y_val_pred, figures_dir / "week2" / "confusion_matrix.png")

    pd.DataFrame(rows).to_csv(reports_dir / "baseline_metrics.csv", index=False)
    print("week 2 ok -> models/rf_model.joblib, reports/baseline_metrics.csv")


def main():
    run_week2_training()


if __name__ == "__main__":
    main()
