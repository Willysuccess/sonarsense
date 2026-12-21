import json
import math
from functools import lru_cache
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "sonar_svc_pipeline.joblib"
MODEL = None
FEATURE_COUNT = 60
MAX_ROWS = 250
MAX_BODY_BYTES = 2 * 1024 * 1024


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)


def response(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def validate_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Provide at least one sonar scan.")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"Process no more than {MAX_ROWS} scans at a time.")
    cleaned = []
    for row in rows:
        if not isinstance(row, list) or len(row) != FEATURE_COUNT:
            raise ValueError(f"Every scan must contain exactly {FEATURE_COUNT} measurements.")
        values = []
        for value in row:
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("All measurements must be numeric.") from exc
            if not math.isfinite(number) or number < 0 or number > 1:
                raise ValueError("Measurements must be finite numbers between 0 and 1.")
            values.append(number)
        cleaned.append(values)
    return cleaned


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        response(self, 204, {})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body is empty or larger than 2 MB.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            if "features" in payload:
                rows = [payload["features"]]
            else:
                rows = payload.get("rows")
            rows = validate_rows(rows)
            model = get_model()
            probabilities = model.predict_proba(np.asarray(rows, dtype=np.float64))
            predictions = (probabilities[:, 1] >= 0.5).astype(int)
            results = []
            for prediction, probability in zip(predictions, probabilities):
                mine_probability = float(probability[1])
                label = "Mine" if int(prediction) == 1 else "Rock"
                results.append({
                    "prediction": label,
                    "mine_probability": round(mine_probability, 6),
                    "confidence": round(max(mine_probability, 1 - mine_probability), 6),
                })
            response(self, 200, {"results": results})
        except json.JSONDecodeError:
            response(self, 400, {"error": "Request body must be valid JSON."})
        except ValueError as exc:
            response(self, 400, {"error": str(exc)})
        except Exception as exc:
            response(self, 500, {"error": "The inference service could not load or run the model."})

    def log_message(self, format, *args):
        return
