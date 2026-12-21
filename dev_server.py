import json
import math
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = joblib.load(ROOT / "model" / "sonar_svc_pipeline.joblib")
MAX_ROWS = 250


def clean_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Provide at least one sonar scan.")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"Process no more than {MAX_ROWS} scans at a time.")
    result = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 60:
            raise ValueError("Every scan must contain exactly 60 measurements.")
        values = [float(value) for value in row]
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
            raise ValueError("Measurements must be finite numbers between 0 and 1.")
        result.append(values)
    return result


class Handler(SimpleHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            rows = [payload["features"]] if "features" in payload else payload.get("rows")
            rows = clean_rows(rows)
            probabilities = MODEL.predict_proba(np.asarray(rows, dtype=np.float64))
            predictions = (probabilities[:, 1] >= 0.5).astype(int)
            results = []
            for prediction, probability in zip(predictions, probabilities):
                mine_probability = float(probability[1])
                results.append({
                    "prediction": "Mine" if int(prediction) == 1 else "Rock",
                    "mine_probability": round(mine_probability, 6),
                    "confidence": round(max(mine_probability, 1 - mine_probability), 6),
                })
            self.send_json(200, {"results": results})
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "3000"))
    print(f"SonarSense preview running on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
