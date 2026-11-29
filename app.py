"""
app.py
---------
Flask backend serving the frontend and exposing the /predict API endpoint.
"""

from flask import Flask, request, jsonify, render_template
from prediction import predict_theme  # Import from prediction.py

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # reject huge requests

# -------------------------------
# SERVE FRONTEND
# -------------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# -------------------------------
# PREDICT API ENDPOINT
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON body:
    {
        "poem": "poem text..."
    }
    """
    data = request.get_json(silent=True) or {}
    poem = data.get("poem") if isinstance(data, dict) else None
    poem = poem.strip() if isinstance(poem, str) else ""

    if len(poem) > 10000:
        return jsonify({"error": "Poem is too long"}), 400

    if not poem:
        return jsonify({"error": "No poem text provided"}), 400

    main_theme, scores = predict_theme(poem)

    top_labels = [s["label"] for s in scores]
    top_scores = [s["probability"] / 100.0 for s in scores]  # Decimal values for frontend percentage rendering

    # Commentary mapped to model themes
    compliments = {
        "friendship": "Wholesome vibes detected! Pure appreciation for genuine connections 🤝",
        "life": "Deep and philosophical. Captures the complex beauty of existence 🧠",
        "love": "Dripping with emotion! Someone's heart is working overtime 💖",
        "nature": "Poet of the wilderness! Earthy, vivid, and grounding imagery 🍃",
        "sadness": "Melancholic and touching. Turning heavy emotion into beautiful art 🌧️",
        "war": "Heavy, impactful, and resonant with conflict and history ⚔️"
    }

    return jsonify({
        "top_labels": top_labels,
        "top_scores": top_scores,
        "overall_theme": main_theme,
        "message": compliments.get(main_theme.lower(), "Beautifully written poem!")
    })

# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)