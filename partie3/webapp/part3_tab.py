"""Onglet Gradio de la partie 3.

Dans le fichier Gradio commun :
    from webapp.part3_tab import part3_tab
    with gr.Blocks() as demo:
        part3_tab()

Pour tester seul (l'API doit tourner) :
    python -m webapp.part3_tab
"""
import os
from pathlib import Path

import gradio as gr
import requests

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.environ.get("API_URL", "http://localhost:5000")
POSTERS = ROOT / "data" / "raw" / "sorted_movie_posters_paligema"


def genre_from_plot(plot):
    r = requests.post(f"{API_URL}/predict_genre_plot", json={"plot": plot})
    return r.json().get("genre", r.json().get("error"))


def recommend_from_plot(plot, k):
    r = requests.post(f"{API_URL}/recommend_plot", json={"plot": plot, "k": int(k)})
    return [(str(POSTERS / m["movie_poster_path"]), m["genre"]) for m in r.json().get("movies", [])]


def part3_tab():
    with gr.Tab("Résumé"):
        plot = gr.Textbox(label="Résumé du film", lines=5,
                          placeholder="A ghost haunts a family who just moved into an old house...")
        k = gr.Slider(1, 10, value=5, step=1, label="Nombre de recommandations")
        with gr.Row():
            btn_genre = gr.Button("Prédire le genre")
            btn_reco = gr.Button("Recommander")
        genre = gr.Textbox(label="Genre prédit")
        gallery = gr.Gallery(label="Films proches", columns=5, height="auto")
        btn_genre.click(genre_from_plot, inputs=plot, outputs=genre)
        btn_reco.click(recommend_from_plot, inputs=[plot, k], outputs=gallery)


if __name__ == "__main__":
    with gr.Blocks(title="Partie 3") as demo:
        part3_tab()
    demo.launch(server_name="0.0.0.0", server_port=7860, allowed_paths=[str(POSTERS)])
