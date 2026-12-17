"""Routes Flask de la partie 3.

À brancher dans l'app commune de la partie 1 :
    from api.part3 import part3
    app.register_blueprint(part3)

Pour tester seul en local, depuis la racine du repo :
    python -m api.part3
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flask import Blueprint, Flask, jsonify, request

from src import reco
from src.embedder import load_minilm

GENRE_MODEL = os.environ.get("GENRE_MODEL", "tfidf")   # "tfidf" ou "distilbert"
MOVIES = ROOT / "data" / "movies.csv"
INDEX = ROOT / "index" / "plots.ann"

# Tout est chargé une seule fois, au démarrage de l'API.
if GENRE_MODEL == "distilbert":
    from src import distilbert_model as dbm
    _tok, _model = dbm.load(ROOT / "models" / "distilbert_genre")
    predict_genre = lambda plots: dbm.predict(_tok, _model, plots)
else:
    from src import tfidf_model
    _pipe = tfidf_model.load(ROOT / "models" / "tfidf_logreg.joblib")
    predict_genre = lambda plots: tfidf_model.predict(_pipe, plots)

encoder = load_minilm()
index, movies = reco.load(str(INDEX), MOVIES)

part3 = Blueprint("part3", __name__)


def _get_plot():
    plot = (request.get_json(silent=True) or {}).get("plot", "").strip()
    return plot or None


@part3.route("/predict_genre_plot", methods=["POST"])
def predict_genre_plot():
    plot = _get_plot()
    if plot is None:
        return jsonify(error="champ 'plot' manquant"), 400
    return jsonify(genre=predict_genre([plot])[0])


@part3.route("/recommend_plot", methods=["POST"])
def recommend_plot():
    plot = _get_plot()
    if plot is None:
        return jsonify(error="champ 'plot' manquant"), 400
    k = int(request.get_json().get("k", 5))
    return jsonify(movies=reco.recommend(plot, k, encoder, index, movies))


if __name__ == "__main__":
    app = Flask(__name__)
    app.register_blueprint(part3)
    app.run(host="0.0.0.0", port=5000)
