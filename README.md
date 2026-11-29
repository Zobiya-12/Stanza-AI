# Stanza AI: Poem Theme Classifier

A web app that uses a RoBERTa model to score a poem on six themes:
**Friendship, Life, Love, Nature, Sadness and War**. A poem can have more than one theme.

## Features

- Separate score for each theme (scores need not add up to 100%)
- Ticks themes scoring 50% or higher, or shows "No clear theme"
- Chat-style interface with sample stanzas
- Flask `/predict` API

## Tech stack

Python, Flask, PyTorch, Hugging Face Transformers, HTML, CSS and JavaScript

## Dataset

I hand-selected the poems and built a dataset of about 520.
The themes overlap and are unevenly represented. Friendship has the fewest examples.
The dataset is not included in this repository.

## Setup

The trained model is not included in this repository, so you need your own copy to run the app.

1. Clone the repository and open its folder.
2. Install the dependencies:

       pip install -r requirements.txt

3. Put the model, tokenizer files and `labels.json` in `models/roberta_poem_final_2/`.
   The label order in `labels.json` must match the order used in training.
4. Start the app:

       python app.py

5. Open http://127.0.0.1:5000

## API

`POST /predict` with JSON:

    {"poem": "Your poem text"}

The response contains `top_labels` (all themes, highest score first), `top_scores` (0 to 1),
`overall_theme` (the highest-scoring theme, even if its score is low) and `message`.

## Training script

`train.py` is a revised version of the original notebook code. It splits the data 70/15/15
and reports F1 scores. A model trained with it may differ from one trained with the notebook.

    pip install pandas numpy scikit-learn accelerate
    python train.py cleaned_dataset.csv

The CSV needs `poem_text` and `sub_theme` columns. Running the script saves to
`models/roberta_poem_final_2/` and can overwrite a model already there, so back it up first.

## Project structure

    app.py                 Flask server and API
    prediction.py          Model loading and prediction
    preprocess.py          Text cleaning
    train.py               Training and evaluation
    templates/index.html   Web interface
    requirements.txt       App dependencies

## Limitations

- Evaluation results have not been published yet.
- Input beyond 256 tokens is ignored, so long poems are only partly analyzed.
- Scores are model outputs, not guaranteed probabilities of being correct.
- Input beyond 256 tokens is ignored, so long poems are only partly analyzed.
- Scores are model outputs, not guaranteed probabilities of being correct.
