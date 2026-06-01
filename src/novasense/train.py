"""Train baselines (week 2) and tree ensemble comparison (week 3)."""

from __future__ import annotations

from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from novasense.label_shift import LabelShiftClassifier
from xgboost import XGBClassifier

from novasense.config import load_config, resolve_path
from novasense.data_io import load_numerical
from novasense.evaluate import (
    classification_report_str,
    compute_metrics,
    metrics_row,
    pick_champion,
    save_confusion_matrix,
)
from novasense.plots import plot_model_leaderboard
from novasense.preprocess import build_preprocessing_pipeline
from novasense.split import stratified_train_val_test
from novasense.train_reports import write_cv_report, write_selection_policy, write_test_report

WEEK3_PIPELINE = ("random_forest", "gradient_boosting")
WEEK3_EARLY_STOP = ("lightgbm", "xgboost", "catboost")
MODEL_FILES = {
    "random_forest": "rf_model.joblib",
    "gradient_boosting": "gbm_model.joblib",
    "lightgbm": "lgbm_model.joblib",
    "xgboost": "xgb_model.joblib",
    "catboost": "catboost_model.joblib",
}


class PreprocessThenClassifier:
    """Preprocessor + booster (early stopping uses validation outside Pipeline)."""

    def __init__(self, preprocess: Pipeline, classifier: Any, min_label: int | None = None):
        self.preprocess = preprocess
        self.classifier = classifier
        self.min_label = min_label

    def predict(self, X):
        pred = self.classifier.predict(self.preprocess.transform(X))
        if self.min_label is not None:
            pred = pred + self.min_label
        return pred


def _pipeline(feature_names: list[str], scale: bool, clf) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessing_pipeline(feature_names, scale=scale)),
        ("clf", clf),
    ])


def _cv_estimators(name: str) -> int:
    """Cap boosting rounds for cross-validation (no early stopping in CV)."""
    return 500


def _classifier(name: str, cfg: dict, seed: int, *, for_cv: bool = False):
    m = cfg["models"]
    if name == "random_forest":
        rf = m["random_forest"]
        return RandomForestClassifier(
            n_estimators=rf["n_estimators"],
            min_samples_leaf=rf["min_samples_leaf"],
            class_weight=rf["class_weight"],
            random_state=seed,
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        gb = m["gradient_boosting"]
        kwargs = dict(
            max_iter=gb["max_iter"],
            learning_rate=gb["learning_rate"],
            max_depth=gb["max_depth"],
            min_samples_leaf=gb["min_samples_leaf"],
            random_state=seed,
        )
        if not for_cv and gb.get("early_stopping"):
            kwargs |= dict(
                early_stopping=True,
                n_iter_no_change=gb["n_iter_no_change"],
                validation_fraction=gb["validation_fraction"],
            )
        return HistGradientBoostingClassifier(**kwargs)
    if name == "lightgbm":
        lg = m["lightgbm"]
        return LGBMClassifier(
            n_estimators=_cv_estimators(name) if for_cv else lg["n_estimators"],
            learning_rate=lg["learning_rate"],
            num_leaves=lg["num_leaves"],
            min_child_samples=lg["min_child_samples"],
            subsample=lg["subsample"],
            colsample_bytree=lg["colsample_bytree"],
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if name == "xgboost":
        xg = m["xgboost"]
        kwargs = dict(
            n_estimators=_cv_estimators(name) if for_cv else xg["n_estimators"],
            learning_rate=xg["learning_rate"],
            max_depth=xg["max_depth"],
            min_child_weight=xg["min_child_weight"],
            subsample=xg["subsample"],
            colsample_bytree=xg["colsample_bytree"],
            reg_alpha=xg["reg_alpha"],
            reg_lambda=xg["reg_lambda"],
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        if not for_cv:
            kwargs["early_stopping_rounds"] = xg["early_stopping_rounds"]
        return XGBClassifier(**kwargs)
    if name == "catboost":
        cb = m["catboost"]
        return CatBoostClassifier(
            iterations=_cv_estimators(name) if for_cv else cb["iterations"],
            learning_rate=cb["learning_rate"],
            depth=cb["depth"],
            l2_leaf_reg=cb["l2_leaf_reg"],
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"Unknown model: {name}")


def _load_data(cfg):
    X, y = load_numerical()
    features = list(X.columns)
    splits = stratified_train_val_test(
        X, y,
        train_ratio=cfg["split"]["train_ratio"],
        val_ratio=cfg["split"]["val_ratio"],
        test_ratio=cfg["split"]["test_ratio"],
        random_state=cfg["seed"],
    )
    return features, splits


def _fit_sklearn(name, cfg, seed, features, scale, X_train, y_train, X_val, y_val):
    pipe = _pipeline(features, scale, _classifier(name, cfg, seed))
    pipe.fit(X_train, y_train)
    metrics = compute_metrics(y_val, pipe.predict(X_val))
    return pipe, metrics


def _fit_early_stop(name, cfg, seed, features, scale, X_train, y_train, X_val, y_val):
    pre = build_preprocessing_pipeline(features, scale=scale)
    pre.fit(X_train, y_train)
    Xt_tr, Xt_va = pre.transform(X_train), pre.transform(X_val)
    rounds = cfg["models"][name]["early_stopping_rounds"]
    clf = _classifier(name, cfg, seed)
    min_label = None
    y_tr, y_va = y_train, y_val

    if name == "xgboost":
        min_label = int(y_train.min())
        y_tr = y_train - min_label
        y_va = y_val - min_label

    if name == "lightgbm":
        clf.fit(
            Xt_tr, y_tr,
            eval_set=[(Xt_va, y_va)],
            callbacks=[lgb.early_stopping(rounds, verbose=False)],
        )
        best_iter = getattr(clf, "best_iteration_", None)
    elif name == "xgboost":
        clf.fit(Xt_tr, y_tr, eval_set=[(Xt_va, y_va)], verbose=False)
        best_iter = getattr(clf, "best_iteration", None)
    else:  # catboost
        clf.fit(
            Xt_tr, y_tr,
            eval_set=(Xt_va, y_va),
            early_stopping_rounds=rounds,
        )
        best_iter = getattr(clf, "best_iteration_", None)

    bundle = PreprocessThenClassifier(pre, clf, min_label)
    metrics = compute_metrics(y_val, bundle.predict(X_val))
    return bundle, metrics, best_iter


def _run_cv(name, cfg, seed, features, scale, X_train, y_train, n_folds):
    clf = _classifier(name, cfg, seed, for_cv=True)
    if name == "xgboost":
        clf = LabelShiftClassifier(estimator=clf)
    est = _pipeline(features, scale, clf)
    scores = cross_validate(
        est, X_train, y_train,
        cv=StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed),
        scoring={"mcc": "matthews_corrcoef", "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"},
        n_jobs=-1,
    )
    return {
        "model": name,
        **{f"{k}_mean": float(np.mean(scores[f"test_{k}"])) for k in ("mcc", "f1_macro", "f1_weighted")},
        **{f"{k}_std": float(np.std(scores[f"test_{k}"])) for k in ("mcc", "f1_macro", "f1_weighted")},
    }


def run_week2_training():
    cfg = load_config()
    seed = cfg["seed"]
    features, (X_train, X_val, _, y_train, y_val, _) = _load_data(cfg)
    reports = resolve_path(cfg, cfg["outputs"]["reports_dir"])
    models = resolve_path(cfg, cfg["outputs"]["models_dir"])
    figures = resolve_path(cfg, cfg["outputs"]["figures_dir"])
    scale = cfg["preprocess"]["scale_numeric"]
    rows = []

    for name, clf in [
        ("majority", DummyClassifier(strategy="most_frequent")),
        ("logistic", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ]:
        pipe = _pipeline(features, scale, clf)
        pipe.fit(X_train, y_train)
        rows.append(metrics_row(name, "val", compute_metrics(y_val, pipe.predict(X_val))))
        if name == "logistic":
            joblib.dump(pipe, models / "logistic.joblib")

    rf, rf_metrics = _fit_sklearn("random_forest", cfg, seed, features, scale, X_train, y_train, X_val, y_val)
    y_pred = rf.predict(X_val)
    rows.append(metrics_row("random_forest", "val", rf_metrics))
    joblib.dump(rf, models / "rf_model.joblib")
    save_confusion_matrix(y_val, y_pred, figures / "week2" / "confusion_matrix.png")

    pd.DataFrame(rows).to_csv(reports / "baseline_metrics.csv", index=False)
    print("week 2 ok -> models/rf_model.joblib, reports/baseline_metrics.csv")


def run_week3_training():
    cfg = load_config()
    seed = cfg["seed"]
    features, (X_train, X_val, X_test, y_train, y_val, y_test) = _load_data(cfg)
    reports = resolve_path(cfg, cfg["outputs"]["reports_dir"])
    models = resolve_path(cfg, cfg["outputs"]["models_dir"])
    week3_fig = resolve_path(cfg, cfg["outputs"]["figures_dir"]) / "week3"
    week3_fig.mkdir(parents=True, exist_ok=True)
    scale = cfg["preprocess"]["scale_numeric"]
    primary = cfg["evaluation"]["primary_metric"]

    fitted, rows = {}, {}
    best_iters = {}

    for name in WEEK3_PIPELINE:
        pipe, metrics = _fit_sklearn(name, cfg, seed, features, scale, X_train, y_train, X_val, y_val)
        fitted[name] = pipe
        rows[name] = metrics
        joblib.dump(pipe, models / MODEL_FILES[name])

    for name in WEEK3_EARLY_STOP:
        bundle, metrics, best_iter = _fit_early_stop(name, cfg, seed, features, scale, X_train, y_train, X_val, y_val)
        fitted[name] = bundle
        rows[name] = metrics
        best_iters[name] = best_iter
        joblib.dump(bundle, models / MODEL_FILES[name])

    leaderboard = pd.DataFrame([
        metrics_row(name, "val", metrics) for name, metrics in rows.items()
    ])
    leaderboard.to_csv(reports / "model_leaderboard.csv", index=False)
    plot_model_leaderboard(leaderboard, week3_fig / "leaderboard_mcc.png")
    plot_model_leaderboard(leaderboard, week3_fig / "leaderboard_f1_macro.png", metric="f1_macro")

    champion = pick_champion(leaderboard, metric=primary)
    joblib.dump(fitted[champion], models / "champion_model.joblib")

    y_test_pred = fitted[champion].predict(X_test)
    test_metrics = compute_metrics(y_test, y_test_pred)
    leaderboard = pd.concat([
        leaderboard,
        pd.DataFrame([metrics_row(champion, "test", test_metrics)]),
    ], ignore_index=True)
    leaderboard.to_csv(reports / "model_leaderboard.csv", index=False)

    save_confusion_matrix(y_test, y_test_pred, week3_fig / "confusion_matrix_test.png", title=f"Champion ({champion}) — test")
    write_test_report(
        reports, champion, test_metrics,
        classification_report_str(y_test, y_test_pred),
        primary, best_iters.get(champion),
    )

    n_folds = cfg["evaluation"]["cv_folds"]
    top_two = leaderboard[leaderboard["split"] == "val"].sort_values("mcc", ascending=False)["model"].head(2)
    cv_df = pd.DataFrame([_run_cv(n, cfg, seed, features, scale, X_train, y_train, n_folds) for n in top_two])
    cv_df.to_csv(reports / "cv_summary.csv", index=False)
    write_cv_report(reports, cv_df, n_folds)
    write_selection_policy(reports, champion, primary)

    val_best = leaderboard[leaderboard["split"] == "val"].sort_values("mcc", ascending=False).iloc[0]
    print(f"week 3 ok — champion: {champion}")
    print(f"  val  MCC={val_best['mcc']:.3f}  test MCC={test_metrics['mcc']:.3f}  macro F1={test_metrics['f1_macro']:.3f}")


if __name__ == "__main__":
    run_week3_training()
