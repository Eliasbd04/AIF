"""Modèle B : DistilBERT fine-tuné pour prédire le genre."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = "distilbert-base-uncased"
MAX_LEN = 512  # les résumés font ~300 mots en médiane, 512 tokens est le max de DistilBERT

# La numérotation des genres est définie ici et nulle part ailleurs.
# Le notebook d'entraînement l'importe, et elle est sauvée dans config.json.
GENRES = [
    "action", "animation", "comedy", "documentary", "drama",
    "fantasy", "horror", "romance", "science fiction", "thriller",
]
label2id = {g: i for i, g in enumerate(GENRES)}
id2label = {i: g for g, i in label2id.items()}


def new_model():
    """DistilBERT pré-entraîné + une tête de classification à 10 sorties (pas encore entraînée)."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(GENRES), id2label=id2label, label2id=label2id
    )
    return tokenizer, model


def save(tokenizer, model, folder):
    tokenizer.save_pretrained(folder)
    model.save_pretrained(folder)


def load(folder, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval()
    return tokenizer, model


@torch.no_grad()
def predict(tokenizer, model, plots, batch_size=32):
    """plots : liste de résumés -> liste de genres."""
    device = next(model.parameters()).device
    preds = []
    for i in range(0, len(plots), batch_size):
        enc = tokenizer(list(plots[i:i + batch_size]), truncation=True,
                        max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        ids = model(**enc).logits.argmax(-1)
        preds += [model.config.id2label[int(j)] for j in ids]
    return preds
