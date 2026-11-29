# Stanza: Poem Theme Classifier

A Flask web app that uses a fine-tuned RoBERTa model to score poems on themes
(Friendship, Life, Love, Nature, Sadness, War). A poem can have more than one.

## Run locally

1. Install: `pip install -r requirements.txt`
2. Put the trained model, tokenizer files and `labels.json` in `models/roberta_poem_final_2/`.
   The model is not included in this repository.
3. Start: `python app.py`
4. Open http://127.0.0.1:5000

`labels.json` must use the same label order as training.

## Project files

- `train.py`: trains and evaluates the model (`python train.py cleaned_dataset.csv`; also needs `pandas`, `numpy`, `scikit-learn`, `accelerate`)
- `preprocess.py`: shared text cleaning
- `app.py`: web server and `/predict` endpoint
- `prediction.py`: model loading and prediction
- `templates/index.html`: interface

## Dataset and results

About 520 hand-selected poems. Evaluation scores have not been added yet.
