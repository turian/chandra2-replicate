import io
import json
import threading
import time
import zipfile
from pathlib import Path

import pytest
import requests
from test_predict import make_pdf

import chandra_batch as client


def plan(pages, sizes=None):
    selected = {Path(n): list(range(1, c + 1)) for n, c in pages.items()}
    batches = client.plan_batches(selected, {p: (sizes or {}).get(p.name, 1) for p in selected})
    return [[(p.pdf.name, p.pages[0], p.pages[-1], p.first) for p in b] for b in batches]


def test_batches_respect_the_page_limit():
    assert plan({"a": 200, "b": 100, "c": 1}) == [
        [("a", 1, 200, True), ("b", 1, 100, True)],
        [("c", 1, 1, True)],
    ]
    assert plan({"a": 700, "b": 50}) == [
        [("a", 1, 300, True)],
        [("a", 301, 600, False)],
        [("a", 601, 700, False), ("b", 1, 50, True)],
    ]


def test_batches_respect_the_upload_limit():
    assert len(plan({"a": 1, "b": 1, "c": 1}, {"a": 60_000_000, "b": 60_000_000})) == 2


class FakeReplicate:
    """Replicate's API, without the network."""

    calls: list = []
    fail_page = None
    delays: dict[str, float] = {}

    def __init__(self, token):
        self.outputs = {}
        self._lock = threading.Lock()
        self._next_id = 0
        self.stop = threading.Event()

    def latest_version(self):
        return "v1"

    def upload(self, pdf):
        return {"id": pdf.name, "urls": {"get": f"https://api.replicate.com/v1/files/{pdf.name}"}}

    def call(self, method, url, **kwargs):
        with self._lock:
            FakeReplicate.calls.append((method, url))

    def cancel_all(self):
        self.stop.set()

    def predict(self, version, inputs, show):
        with self._lock:
            FakeReplicate.calls.append(inputs)
            self._next_id += 1
            pred_id = f"p{self._next_id}"
        page_ranges = json.loads(inputs["page_ranges"])
        delay = max((self.delays.get(v, 0.0) for v in page_ranges.values()), default=0.0)
        if delay:
            time.sleep(delay)
        buffer, documents = io.BytesIO(), []
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, pages in page_ranges.items():
                numbers = [int(p) for p in pages.split(",")]
                stem = Path(name).stem
                archive.writestr(
                    f"{stem}.md", f"> **Note: OCR\n\n{name} {numbers[0]}-{numbers[-1]}\n"
                )
                rows = [
                    {"number": n, "status": "failed", "error": "boom", "warnings": []}
                    if n == self.fail_page
                    else {"number": n, "status": "ok", "error": None, "warnings": []}
                    for n in numbers
                ]
                documents.append(
                    {"name": name, "output": f"{stem}.md", "error": None, "pages": rows}
                )
        m_key, r_key = f"m-{pred_id}", f"r-{pred_id}"
        with self._lock:
            self.outputs[m_key] = json.dumps({"documents": documents}).encode()
            self.outputs[r_key] = buffer.getvalue()
        output = {"manifest": m_key, "results": r_key}
        return {
            "id": pred_id,
            "status": "succeeded",
            "output": output,
            "metrics": {"predict_time": 1},
        }

    def download(self, url):
        with self._lock:
            return self.outputs[url]


@pytest.fixture
def replicate(monkeypatch):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_secret")
    monkeypatch.setattr(client, "Replicate", FakeReplicate)
    monkeypatch.setattr(FakeReplicate, "calls", [])
    monkeypatch.setattr(FakeReplicate, "fail_page", None)
    monkeypatch.setattr(FakeReplicate, "delays", {})
    return FakeReplicate


def test_long_pdf_is_split_and_rejoined(replicate, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(client, "MAX_PAGES", 2)
    pdf, out = make_pdf(tmp_path / "a.pdf", 5), tmp_path / "out"
    assert client.main([str(pdf), "--out", str(out)]) == 0
    assert (out / "a.md").read_text() == "> **Note: OCR\n\na.pdf 1-2\n\na.pdf 3-4\n\na.pdf 5-5\n"
    assert ("DELETE", "https://api.replicate.com/v1/files/a.pdf") in replicate.calls
    assert "r8_secret" not in capsys.readouterr().out


def test_existing_output_is_skipped_unless_forced(replicate, tmp_path):
    pdf, out = make_pdf(tmp_path / "a.pdf", 1), tmp_path / "out"
    out.mkdir()
    (out / "a.md").write_text("mine")
    assert client.main([str(pdf), "--out", str(out)]) == 0
    assert (out / "a.md").read_text() == "mine" and not replicate.calls
    assert client.main([str(pdf), "--out", str(out), "--force"]) == 0
    assert (out / "a.md").read_text() != "mine"


def test_failures_exit_1_but_good_pdfs_are_written(replicate, tmp_path, monkeypatch, capsys):
    broken, out = tmp_path / "broken.pdf", tmp_path / "out"
    broken.write_bytes(b"nope")
    good = make_pdf(tmp_path / "good.pdf", 2)
    assert client.main([str(broken), str(good), "--out", str(out)]) == 1
    assert [p.name for p in out.glob("*.md")] == ["good.md"]
    assert "broken.pdf" in capsys.readouterr().err

    monkeypatch.setattr(replicate, "fail_page", 2)
    assert client.main([str(good), "--out", str(out), "--force"]) == 1
    assert "good.pdf page 2: boom" in capsys.readouterr().err


def test_page_selection(replicate, tmp_path):
    pdf, out = make_pdf(tmp_path / "a.pdf", 5), str(tmp_path / "out")
    assert client.main([str(pdf), "--out", out, "--pages", "a.pdf=2,4-5"]) == 0
    inputs = next(c for c in replicate.calls if isinstance(c, dict))
    assert json.loads(inputs["page_ranges"]) == {"a.pdf": "2,4,5"}
    assert client.main([str(pdf), "--out", out, "--force", "--pages", "a.pdf=9"]) == 1


def test_missing_token(monkeypatch, tmp_path):
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    assert client.main([str(make_pdf(tmp_path / "a.pdf", 1)), "--out", str(tmp_path / "o")]) == 2


def test_limits_match_the_model():
    import predict

    assert client.MAX_PAGES == predict.MAX_PAGES


def test_downloads_survive_a_dropped_connection_and_never_carry_the_token(monkeypatch):
    seen = []

    def get(url, **kwargs):
        seen.append(kwargs)
        if len(seen) == 1:
            raise requests.ConnectionError("reset")
        response = requests.Response()
        response.status_code, response._content = 200, b"zip"
        return response

    monkeypatch.setattr(client.requests, "get", get)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    api = client.Replicate("r8_secret")
    assert api.download("https://replicate.delivery/x/results.zip") == b"zip"
    assert all("headers" not in kwargs for kwargs in seen)


def test_gives_up_and_cancels_when_a_call_never_starts(monkeypatch):
    calls = []

    class Response:
        def json(self):
            return {"id": "p1", "status": "starting"}

    def call(self, method, url, **kwargs):
        calls.append((method, url.rsplit("/", 1)[-1]))
        return Response()

    monkeypatch.setattr(client.Replicate, "call", call)
    monkeypatch.setattr(client, "START_LIMIT_S", -1)
    with pytest.raises(RuntimeError, match="Not started"):
        client.Replicate("token").predict("v1", {}, lambda prediction: None)
    assert calls == [("POST", "predictions"), ("POST", "cancel")]


def test_downloads_read_files_sent_inside_the_reply():
    api = client.Replicate("token")
    assert api.download("data:application/zip;base64,UEsFBg==") == b"PK\x05\x06"


def test_parallel_calls_rejoin_split_pdf_in_page_order_and_respect_manifest_dir(
    replicate, tmp_path, monkeypatch
):
    monkeypatch.setattr(client, "MAX_PAGES", 2)
    # First part finishes last, last part finishes first — rejoined output must stay 1-2, 3-4, 5-5.
    monkeypatch.setattr(replicate, "delays", {"1,2": 0.08, "3,4": 0.04, "5": 0.0})
    pdf, out, manifests = make_pdf(tmp_path / "a.pdf", 5), tmp_path / "out", tmp_path / "manifests"
    code = client.main(
        [str(pdf), "--out", str(out), "--manifest-dir", str(manifests), "--parallel", "3"]
    )
    assert code == 0
    assert (out / "a.md").read_text() == "> **Note: OCR\n\na.pdf 1-2\n\na.pdf 3-4\n\na.pdf 5-5\n"
    assert list(out.glob("manifest-*.json")) == []
    assert len(list(manifests.glob("manifest-*.json"))) == 3


def test_cancel_all_cancels_every_active_prediction(monkeypatch):
    canceled = []

    def call(self, method, url, **kwargs):
        canceled.append((method, url.rsplit("/", 2)[-2:]))
        return None

    monkeypatch.setattr(client.Replicate, "call", call)
    api = client.Replicate("token")
    api._active.update({"p1", "p2"})
    api.cancel_all()
    assert api.stop.is_set()
    assert sorted(canceled) == [("POST", ["p1", "cancel"]), ("POST", ["p2", "cancel"])]
