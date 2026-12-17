"""Les mêmes mesures pour le modèle A et le modèle B."""
import json
import os
import time

from sklearn.metrics import accuracy_score, f1_score


def evaluate(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def time_per_plot(predict_fn, plots, repeats=3):
    """Temps moyen de prédiction pour UN résumé, en millisecondes (prédiction une par une)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for p in plots:
            predict_fn([p])
        best = min(best, time.perf_counter() - start)
    return round(1000 * best / len(plots), 2)


def size_mb(path):
    """Taille d'un fichier ou d'un dossier, en Mo."""
    if os.path.isfile(path):
        return round(os.path.getsize(path) / 1e6, 1)
    total = sum(os.path.getsize(os.path.join(d, f))
                for d, _, files in os.walk(path) for f in files)
    return round(total / 1e6, 1)


def save_json(results, path):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
