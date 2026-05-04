
from flask import Flask, request, jsonify
import threading
import json
import logging
from utils import generate_embedding

# Create Flask app
app = Flask(__name__)

# Silence Flask logs
# Without this floods your screen
# with a log for every request
app.logger.disabled = True
logging.getLogger("werkzeug").setLevel(
    logging.ERROR
)

# ── ENDPOINT 1: Health check ───────────────
# Weaviate calls this first to check
# if Flask is alive and ready
@app.route("/.well-known/ready", methods=["GET"])
def ready():
    return "Ready", 200

# ── ENDPOINT 2: Another health check ──────
# Different Weaviate versions check
# different URLs for health
@app.route("/meta", methods=["GET"])
def meta():
    return jsonify({"status": "Ready"}), 200

# ── ENDPOINT 3: Embed text ─────────────────
# Weaviate calls this when:
# 1. Adding a chunk to collection
# 2. Searching with near_text()
# Weaviate sends text
# Flask returns vector
@app.route("/vectors", methods=["POST"])
def vectorize():
    try:
        try:
            data = request.json.get("text")
        except:
            data = request.data.decode("utf-8")
        text = json.loads(data)
        if isinstance(text, str):
            text = [text]
        else:
            text = text["text"]
        embeddings = generate_embedding(text)
        return jsonify({"vector": embeddings})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── ENDPOINT 4: Rerank documents ───────────
# Called after search to reorder results
# more accurately by relevance
@app.route("/rerank", methods=["POST"])
def rerank():
    try:
        try:
            data = request.json
            if data is None:
                data = json.loads(
                    request.data.decode("utf-8")
                )
        except:
            data = json.loads(
                request.data.decode("utf-8")
            )
        query     = data["query"]
        documents = data["documents"]
        if not documents:
            return jsonify({"scores": []})
        query_words = set(query.lower().split())
        results = []
        for doc in documents:
            doc_words = set(doc.lower().split())
            matches   = len(
                query_words.intersection(doc_words)
            )
            score = matches / max(len(query_words), 1)
            results.append({
                "document": doc,
                "score"   : float(score)
            })
        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )
        return jsonify({"scores": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── START FLASK ────────────────────────────
# Run in background thread so notebook
# does not freeze
def run_app():
    app.run(
        host ="0.0.0.0",
        port =5000,
        debug=False
    )

flask_thread = threading.Thread(target=run_app)
flask_thread.daemon = True
flask_thread.start()
print("Flask started at port 5000!")
