"""Wraps a classifier that expects 0-based labels; NOVA classes stay 1–4 outside."""

from sklearn.base import BaseEstimator, ClassifierMixin, clone


class LabelShiftClassifier(BaseEstimator, ClassifierMixin):
    """Shift labels to 0..K-1 for fit; shift predictions back on predict."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_ = sorted(set(y))
        self.min_label_ = min(self.classes_)
        y_shifted = y - self.min_label_
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_shifted)
        return self

    def predict(self, X):
        return self.estimator_.predict(X) + self.min_label_
