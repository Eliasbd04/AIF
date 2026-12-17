"""MiniLM : transforme un texte en vecteur de 384 nombres.

On utilise le MÊME modèle pour construire l'index et pour encoder la requête de l'utilisateur.
"""
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384


def load_minilm(device="cpu"):
    return SentenceTransformer(MODEL_NAME, device=device)


def encode(model, texts, batch_size=64):
    """Vecteurs normalisés (norme 1), comme dans le TP NLP 2."""
    return model.encode(list(texts), batch_size=batch_size,
                        normalize_embeddings=True, show_progress_bar=False)
