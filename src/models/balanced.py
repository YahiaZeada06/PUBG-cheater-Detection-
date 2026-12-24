"""Classifier wrapper that recomputes balanced sample weights on every fit.

Notebook 03 balances the classes by passing ``training_weights(y_fold)`` to each
fit inside its own cross-validation loop. ``GridSearchCV`` and
``cross_val_predict`` fit the estimator themselves, so the same rule is placed
inside the estimator: whenever ``fit`` is called, the weights are calculated from
the labels of *that* training set only. Validation and test rows are never
reweighted, and the scheme is identical for every classifier.
"""

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import training_weights


class BalancedClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` with balanced sample weights from the current training labels.

    Hyperparameters of the inner model are tuned as ``estimator__<name>``, e.g.
    ``classifier__estimator__max_depth`` inside the team pipeline.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, sample_weight=training_weights(y))
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        check_is_fitted(self)
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self)
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):
        check_is_fitted(self)
        return self.estimator_.feature_importances_
