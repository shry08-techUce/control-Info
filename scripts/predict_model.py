
import json
import sys
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = ROOT / "models" / "og_token_model.joblib"
METADATA_FILE = ROOT / "models" / "model_metadata.json"

# Temporary threshold for development.
# Tune this using real validation data before production.
CONFIDENCE_THRESHOLD = 0.55


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Trained model not found. Train the model first.")

    if not METADATA_FILE.exists():
        raise FileNotFoundError("Model metadata not found.")

    model = joblib.load(MODEL_FILE)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


def classify_tokens(model, metadata, tokens, context):

    results = []

    for token in tokens:

        text = f"TOKEN {token} CONTEXT {context}"

        probabilities = model.predict_proba([text])[0]

        best_index = probabilities.argmax()

        predicted_label = model.classes_[best_index]
        confidence = float(probabilities[best_index])

        if confidence < CONFIDENCE_THRESHOLD:
            final_label = "Unknown"
        else:
            final_label = predicted_label

        results.append({
            "token": token,
            "label": final_label,
            "suggested_label": predicted_label,
            "confidence": round(confidence, 4)
        })

    return {
        "model_version": metadata["model_version"],
        "results": results
    }


def main():

    try:
        request = json.loads(sys.stdin.read())

        context = request["context"]
        tokens = request["tokens"]

        if not isinstance(context, str):
            raise ValueError("Context must be a string.")

        if not isinstance(tokens, list):
            raise ValueError("Tokens must be an array.")

        if not all(isinstance(token, str) for token in tokens):
            raise ValueError("Every token must be a string.")

        model, metadata = load_model()

        response = classify_tokens(
            model,
            metadata,
            tokens,
            context
        )

        print(json.dumps(response))

    except Exception as error:
        print(json.dumps({
            "error": str(error)
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
