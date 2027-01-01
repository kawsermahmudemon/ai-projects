import base64
import io
import json
from pathlib import Path

import automl.api
import joblib
import pytest
from fastapi.testclient import TestClient

from studio.app import STATIC, create_app

DOG = (STATIC / "sample-dog.jpg").read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(per_minute=0)) as client:
        yield client


def test_front_page_and_every_referenced_file(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "AI Projects" in page.text
    for path in STATIC.rglob("*"):
        if path.is_file():
            assert client.get(f"/{path.relative_to(STATIC).as_posix()}").status_code == 200


def test_security_headers(client: TestClient) -> None:
    headers = client.get("/").headers
    assert "script-src 'self';" in headers["content-security-policy"]
    assert headers["x-content-type-options"] == "nosniff" and headers["x-frame-options"] == "DENY"
    assert client.get("/api/overview").headers["cache-control"] == "no-store"


def test_embedding_can_be_allowed(monkeypatch) -> None:
    monkeypatch.setenv("FRAME_ANCESTORS", "https://huggingface.co")
    headers = TestClient(create_app()).get("/healthz").headers
    assert "frame-ancestors https://huggingface.co" in headers["content-security-policy"]
    assert "x-frame-options" not in headers


def test_overview_matches_the_training_reports(client: TestClient) -> None:
    metrics = json.loads((Path(__file__).parents[1] / "deep-learning/digits/artifacts/metrics.json").read_text())
    assert client.get("/api/overview").json()["digits_accuracy"] == metrics["test_accuracy"]


def test_large_uploads_are_refused_even_without_a_length(client: TestClient) -> None:
    def endless():
        for _ in range(10 * 16 + 2):
            yield b"x" * 65536

    response = client.post("/api/digits/predict", content=endless())
    assert response.status_code == 413 and "10 MB" in response.json()["detail"]


def test_rate_limit_applies_to_writes_only() -> None:
    client = TestClient(create_app(per_minute=3))
    codes = [client.post("/api/llm/tokenize", json={"text": "a"}).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert client.get("/api/overview").status_code == 200


def test_errors_are_readable(client: TestClient) -> None:
    broken = client.post("/api/digits/predict", files={"image": ("a.png", b"nope")})
    assert broken.status_code == 422 and "not a readable" in broken.json()["detail"]
    blank = client.post("/api/nlp/analyse", json={"text": "  "})
    assert blank.status_code == 422 and blank.json()["detail"] == "text: write some text first"
    assert client.post("/api/genai/images", json={"steps": 9999}).status_code == 422


def test_digits(client: TestClient) -> None:
    import numpy as np
    from PIL import Image

    data = np.load(Path(__file__).parent / "data" / "mnist_test_200.npz")
    buffer = io.BytesIO()
    Image.fromarray(data["images"][0]).save(buffer, "PNG")
    body = client.post("/api/digits/predict", files={"image": ("d.png", buffer.getvalue())}).json()
    assert body["digit"] == data["labels"][0]
    assert len(body["evidence"]) == 14 and sum(body["probabilities"]) == pytest.approx(1, abs=1e-3)


def test_images(client: TestClient) -> None:
    body = client.post("/api/genai/images", json={"label": 2, "count": 3, "steps": 4}).json()
    assert body["frame_steps"] == [0, 1, 2, 3, 4]
    assert all(len(base64.b64decode(frame)) == 3 * 784 for frame in body["frames"])


def test_writer_streams_tokens(client: TestClient) -> None:
    response = client.post("/api/llm/generate", json={"prompt": "KING", "max_new_tokens": 5, "seed": 1})
    tokens = [json.loads(line) for line in response.text.splitlines()]
    assert len(tokens) == 5 and all(len(t["top"]) == 5 for t in tokens)
    assert client.post("/api/llm/tokenize", json={"text": "hello"}).json()["bytes"] == 5


def test_text(client: TestClient) -> None:
    body = client.post("/api/nlp/analyse", json={"text": "Shakib scored a brilliant century in Dhaka."}).json()
    assert body["topic"]["label"] in ("sports", "world") and any(e["text"] == "Dhaka" for e in body["entities"])
    assert client.post("/api/nlp/summary", json={"text": "One. Two."}).status_code == 422


def test_tables_from_upload_to_download(client: TestClient) -> None:
    rows = "\n".join(f"{i % 9},{'yes' if i % 9 > 4 else 'no'},{i % 2 == 0}" for i in range(120))
    file = {"file": ("t.csv", f"score,passed,flag\n{rows}".encode())}
    profile = client.post("/api/automl/profile", files=file).json()
    assert profile["rows"] == 120 and len(profile["columns"]) == 3
    form = {"target": "passed"}
    trained = client.post("/api/automl/train", files=file, data=form).json()
    assert trained["test"]["accuracy"] == 1 and trained["warnings"]
    rows = json.dumps([{"score": 8, "flag": "True"}, {"score": 1}])
    automl.api._models.clear()  # another server, which has never seen this table, must give the same answer
    answer = client.post("/api/automl/predict", files=file, data={**form, "rows": rows}).json()
    assert [p["prediction"] for p in answer["predictions"]] == ["yes", "no"]
    model = client.post("/api/automl/download", files=file, data=form).content
    assert joblib.load(io.BytesIO(model))["target"] == "passed"
    assert client.post("/api/automl/profile").status_code == 422


@pytest.mark.parametrize("rows", ["nonsense", "{}", "[]", "[1]", '[{"score": [1]}]'])
def test_bad_rows_are_refused(client: TestClient, rows: str) -> None:
    form = {"sample": "iris", "target": "species", "rows": rows}
    assert client.post("/api/automl/predict", data=form).status_code == 422


@pytest.mark.parametrize(("sample", "target"), [("iris", "species"), ("diabetes", "progression")])
def test_sample_tables(client: TestClient, sample: str, target: str) -> None:
    response = client.post("/api/automl/train", data={"sample": sample, "target": target})
    assert response.status_code == 200 and response.json()["fields"]


def test_chat_keeps_nothing_on_the_server(client: TestClient) -> None:
    file = {"file": ("../../secret.txt", b"The password hint is blue mango.")}
    added = client.post("/api/chat/documents", files=file).json()
    assert added["name"] == "secret.txt" and not added["shortened"]
    question = {"message": "What is the password hint?"}
    document = {"name": added["name"], "text": added["text"]}
    assert "mango" in client.post("/api/chat/messages", json={**question, "documents": [document]}).json()["text"]
    assert "mango" not in client.post("/api/chat/messages", json=question).json()["text"]


def test_chat_follow_up_needs_the_topic(client: TestClient) -> None:
    first = client.post("/api/chat/messages", json={"message": "What is overfitting?"}).json()
    follow = {"message": "tell me more", "history": [{"question": "What is overfitting?", "answer": first["text"]}]}
    assert client.post("/api/chat/messages", json=follow).json()["kind"] == "unknown"
    reply = client.post("/api/chat/messages", json={**follow, "topic": first["topic"]}).json()
    assert reply["sources"][0]["heading"] == "Overfitting"


def test_visitors_behind_a_proxy_have_separate_limits(monkeypatch) -> None:
    monkeypatch.setenv("CLIENT_IP_HEADER", "x-real-ip")
    client = TestClient(create_app(per_minute=1))
    codes = [
        client.post("/api/llm/tokenize", json={"text": "a"}, headers={"x-real-ip": ip}).status_code
        for ip in ("1.1.1.1", "1.1.1.1", "2.2.2.2")
    ]
    assert codes == [200, 429, 200]


def test_vercel_entry_point() -> None:
    from studio.vercel import app

    assert TestClient(app).get("/healthz").json() == {"status": "ok"}


@pytest.mark.download
def test_vision(client: TestClient) -> None:
    ids = [mode["id"] for mode in client.get("/api/vision/modes").json()["modes"]]
    assert len(ids) == 8
    body = client.post("/api/vision/apply", files={"image": ("d.jpg", DOG)}, data={"mode": "objects"}).json()
    assert body["findings"][0]["label"] == "dog" and body["image"].startswith("data:image/jpeg;base64,")
    bad = client.post("/api/vision/apply", files={"image": ("d.jpg", DOG)}, data={"mode": "nope"})
    assert bad.status_code == 422
