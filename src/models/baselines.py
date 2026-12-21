"""The eight baseline pipelines from ``notebooks/03_model_comparison.ipynb``.

Same classifiers, default settings, seed and preprocessing as Youssef's notebook,
expressed as importable code so that evaluation and tuning start from exactly the
same definitions. The only structural change is that each classifier is wrapped in
:class:`BalancedClassifier`, which reproduces the notebook's per-fold balanced
sample weights inside ``fit``.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.models.balanced import BalancedClassifier
from src.preprocessing import make_preprocessor

SEED = 42

# Display name -> (needs nonnegative inputs, is a lecture/course model)
MODEL_INFO = {
    "Logistic Regression": (False, True),
    "Gaussian NB": (False, True),
    "Bernoulli NB": (False, True),
    "Multinomial NB": (True, True),
    "Decision Tree (Gini)": (False, True),
    "Decision Tree (Entropy)": (False, True),
    "Random Forest": (False, True),
    "XGBoost": (False, False),
}
COURSE_MODELS = [name for name, (_, course) in MODEL_INFO.items() if course]


def make_classifier(name, n_jobs=-1):
    """Return the untuned classifier used in notebook 03."""
    classifiers = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
        "Gaussian NB": GaussianNB,
        "Bernoulli NB": lambda: BernoulliNB(binarize=0.0),
        "Multinomial NB": MultinomialNB,
        "Decision Tree (Gini)": lambda: DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "Decision Tree (Entropy)": lambda: DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "Random Forest": lambda: RandomForestClassifier(random_state=SEED, n_jobs=n_jobs),
        "XGBoost": lambda: XGBClassifier(eval_metric="logloss", tree_method="hist",
                                         random_state=SEED, n_jobs=n_jobs),
    }
    return classifiers[name]()


def make_pipeline(name, n_jobs=-1):
    """Pipeline(prep -> balanced classifier) that takes the nine raw inputs."""
    nonnegative, _ = MODEL_INFO[name]
    return Pipeline([
        ("prep", make_preprocessor(nonnegative=nonnegative)),
        ("classifier", BalancedClassifier(make_classifier(name, n_jobs=n_jobs))),
    ])


def make_baseline_models(n_jobs=-1):
    """Return {name: unfitted pipeline} in the notebook's order."""
    return {name: make_pipeline(name, n_jobs=n_jobs) for name in MODEL_INFO}


def slug(name):
    """File-name form of a model name (same rule as notebook 03)."""
    return name.lower().replace(" (", "_").replace(")", "").replace(" ", "_")
