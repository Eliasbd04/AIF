"""Construit l'index Annoy des résumés (étape 4).

Usage, depuis la racine du repo :
    python scripts/build_index.py

Lit data/movies.csv, encode les 5 375 résumés avec MiniLM et écrit index/plots.ann.
L'id d'un film dans l'index est son movie_id, la correspondance id -> film est donc movies.csv.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.embedder import encode, load_minilm
from src.reco import build_index

MOVIES = ROOT / "data" / "movies.csv"
INDEX = ROOT / "index" / "plots.ann"


def genre_agreement(index, genres, k=10):
    """Part des k voisins (le film lui-même exclu) qui ont le même genre, en moyenne."""
    scores = []
    for i in range(len(genres)):
        neighbors = index.get_nns_by_item(i, k + 1)[1:]
        scores.append(np.mean(genres[neighbors] == genres[i]))
    return float(np.mean(scores))


if __name__ == "__main__":
    movies = pd.read_csv(MOVIES)
    assert (movies.movie_id == np.arange(len(movies))).all(), "movie_id doit être le numéro de ligne"

    print(f"encodage de {len(movies)} résumés...")
    encoder = load_minilm()
    vectors = encode(encoder, movies.movie_plot)
    print("vecteurs :", vectors.shape)

    index = build_index(vectors, movies.movie_id, n_trees=10)
    INDEX.parent.mkdir(exist_ok=True)
    index.save(str(INDEX))
    print("index écrit :", INDEX)

    genres = movies.genre.to_numpy()
    chance = (movies.genre.value_counts(normalize=True) ** 2).sum()
    print(f"genre agreement@10 : {genre_agreement(index, genres):.3f} (voisins au hasard : {chance:.3f})")
