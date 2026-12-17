# Partie 3 : genre et recommandation à partir du résumé

## Organisation

```
data/raw/movie_plots.csv                 dataset brut (pas sur GitHub)
data/raw/sorted_movie_posters_paligema/  affiches (pas sur GitHub)
notebooks/0_prepare_data.ipynb           -> data/movies.csv
notebooks/1_train_tfidf.ipynb            -> models/tfidf_logreg.joblib, results/tfidf_metrics.json
notebooks/2_train_distilbert.ipynb       (Colab GPU) -> models/distilbert_genre/, results/distilbert_metrics.json
notebooks/3_compare.ipynb                -> results/comparison.csv, comparison.png
scripts/build_index.py                   -> index/plots.ann
src/                                     code partagé par les notebooks et l'API
api/part3.py                             routes Flask (Blueprint)
webapp/part3_tab.py                      onglet Gradio
```

`data/`, `models/` et `index/` ne sont pas versionnés (voir `.gitignore`) : on les met sur le Drive de l'équipe.

## Lancer en local

Depuis la racine du repo :

```bash
pip install -r requirements.txt
# 1. copier movie_plots.csv et sorted_movie_posters_paligema/ dans data/raw/
# 2. exécuter notebooks/0_prepare_data.ipynb puis 1_train_tfidf.ipynb
# 3. exécuter 2_train_distilbert.ipynb sur Colab, rapatrier models/distilbert_genre/ et results/
# 4. exécuter 3_compare.ipynb
python scripts/build_index.py
GENRE_MODEL=tfidf python -m api.part3          # API sur http://localhost:5000
python -m webapp.part3_tab                     # interface sur http://localhost:7860
```

Tester l'API sans l'interface :

```bash
curl -X POST localhost:5000/predict_genre_plot -H "Content-Type: application/json" \
     -d '{"plot": "A masked killer hunts teenagers in a small town."}'
curl -X POST localhost:5000/recommend_plot -H "Content-Type: application/json" \
     -d '{"plot": "A ghost haunts a family house.", "k": 5}'
```

## Routes

| route | entrée | sortie |
|---|---|---|
| `POST /predict_genre_plot` | `{"plot": "..."}` | `{"genre": "horror"}` |
| `POST /recommend_plot` | `{"plot": "...", "k": 5}` | `{"movies": [{"movie_id", "movie_poster_path", "genre", "movie_plot", "distance"}, ...]}` |

## Résultats (test, mêmes films pour les deux modèles)

À remplir avec la sortie de `3_compare.ipynb`.

| modèle | accuracy | macro-F1 | ms / résumé (CPU) | taille (Mo) |
|---|---|---|---|---|
| TF-IDF + LogReg | | | | |
| DistilBERT fine-tuné | | | | |

Choix du modèle déployé : à justifier.

Recommandation : genre agreement@10 de l'index MiniLM = ... (voisins au hasard : ...), affiché par `build_index.py`.

## Choix de méthode

- Doublons retirés sur `movie_poster_path` (10 films avaient deux résumés reformulés), avant le split.
- Split train/test 80/20 stratifié par genre, fixé dans `movies.csv`.
- TF-IDF : hyperparamètres choisis par validation croisée 5 plis sur le train (macro-F1).
- DistilBERT : 10 % du train en validation, nombre d'epochs choisi par early stopping sur le macro-F1 de validation (la validation croisée serait trop coûteuse sur GPU).
- Recommandation : MiniLM (`all-MiniLM-L6-v2`) plutôt que le `[CLS]` de DistilBERT. Le modèle fine-tuné regroupe les films par genre et perd les nuances à l'intérieur d'un genre, alors que MiniLM est entraîné pour que deux textes de sens proche aient des vecteurs proches.
