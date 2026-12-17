"""Recommandation à partir d'un résumé : MiniLM -> Annoy -> movies.csv."""
import pandas as pd
from annoy import AnnoyIndex

from src.embedder import DIM, encode


def build_index(vectors, ids, n_trees=10):
    """vectors[i] est rangé dans l'index sous l'id ids[i] (= movie_id)."""
    index = AnnoyIndex(DIM, "angular")
    for movie_id, v in zip(ids, vectors):
        index.add_item(int(movie_id), v)
    index.build(n_trees)
    return index


def load(index_path, csv_path):
    index = AnnoyIndex(DIM, "angular")
    index.load(index_path)
    movies = pd.read_csv(csv_path).set_index("movie_id")
    return index, movies


def recommend(text, k, encoder, index, movies):
    """Les k films dont le résumé est le plus proche de `text`."""
    v = encode(encoder, [text])[0]
    ids, dists = index.get_nns_by_vector(v, k, include_distances=True)
    out = movies.loc[ids, ["movie_poster_path", "genre", "movie_plot"]].reset_index()
    out["distance"] = dists
    return out.to_dict("records")
