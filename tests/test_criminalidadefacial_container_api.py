from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from criminalidadefacial.container_api import create_handler


class _StubScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score_jpeg(self, payload: bytes) -> dict[str, object]:
        self.calls += 1
        return {
            "ok": True,
            "best_cosine": 0.71,
            "best_relative_percent": 99.2,
            "aggregate_relative_percent": 96.4,
            "distinctiveness_percent": 82.1,
            "estimated_false_match_rate": 0.008,
            "match_strength": "raridade_alta",
            "top_matches": [
                {
                    "match_id": 42,
                    "subject_id": "public-id",
                    "cosine": 0.71,
                    "relative_percent": 99.2,
                    "image_url": "/api/reference/42",
                    "path": "C:/must-not-leak.jpg",
                }
            ],
            "embedding": [0.1, 0.2],
        }


@contextmanager
def _server(scorer: _StubScorer, max_upload_bytes: int = 32):
    server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(scorer, max_upload_bytes=max_upload_bytes))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _post(url: str, body: bytes, content_type: str):
    return urlopen(Request(url, data=body, method="POST", headers={"Content-Type": content_type}), timeout=3)


def test_score_handler_rejects_unsupported_mime_and_large_body_before_scorer_runs() -> None:
    scorer = _StubScorer()
    with _server(scorer, max_upload_bytes=4) as base:
        try:
            _post(f"{base}/api/score", b"12345", "image/jpeg")
        except HTTPError as error:
            assert error.code == 413
        try:
            _post(f"{base}/api/score", b"123", "application/octet-stream")
        except HTTPError as error:
            assert error.code == 400

    assert scorer.calls == 0


def test_score_handler_returns_only_public_score_contract() -> None:
    scorer = _StubScorer()
    with _server(scorer) as base:
        with _post(f"{base}/api/score", b"jpeg", "image/jpeg") as response:
            payload = json.loads(response.read())

    assert payload["ok"] is True
    assert "embedding" not in payload
    assert "path" not in payload["top_matches"][0]
    assert payload["top_matches"][0]["image_url"].startswith("/api/reference/")


def test_health_endpoint_does_not_disclose_runtime_paths() -> None:
    scorer = _StubScorer()
    with _server(scorer) as base:
        with urlopen(f"{base}/health", timeout=3) as response:
            payload = json.loads(response.read())

    assert payload == {"ok": True}
