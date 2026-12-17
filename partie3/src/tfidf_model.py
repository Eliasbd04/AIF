"""Modèle A : TF-IDF + régression logistique (pipeline scikit-learn)."""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def build_pipeline(**params):
    """Pipeline texte brut -> genre.

    Les params suivent la convention sklearn, par exemple
    tfidfvectorizer__ngram_range=(1, 2) ou logisticregression__C=10.
    """
    pipe = make_pipeline(
        TfidfVectorizer(stop_words="english", sublinear_tf=True),
        LogisticRegression(max_iter=2000),
    )
    return pipe.set_params(**params)


def save(pipe, path):
    joblib.dump(pipe, path)


def load(path):
    return joblib.load(path)


def predict(pipe, plots):
    """plots : liste de résumés -> liste de genres."""
    return list(pipe.predict(plots))
