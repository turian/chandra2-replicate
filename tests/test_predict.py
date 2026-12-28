import json
import sys
import zipfile
from types import SimpleNamespace

import pytest
from chandra.model.schema import GenerationResult
from fpdf import FPDF

import predict

# No repetition, or the check for looping output would (rightly) flag it.
TEXT = (
    "Audio source separation recovers individual instruments from one mixture. Most systems "
    "estimate magnitude spectrograms first, then borrow phase directly, which leaves audible "
    "interference. Iterative algorithms refine that guess by alternating projections onto "
    "consistent transforms. We compare three constraints across speech recordings, measuring "
    "distortion after every iteration. Results favour combining them, although gains shrink "
    "when noise dominates and masks become unreliable."
)


def make_pdf(path, pages, password=None, text=TEXT):
    """Page n is 200 + n mm wide, so a fake model can tell pages apart by image width."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    if password:
        pdf.set_encryption(owner_password="owner", user_password=password)
    for n in range(1, pages + 1):
        pdf.add_page(format=(200 + n, 280))
        if text:
            pdf.multi_cell(0, 6, f"Page {n}. {text}")
    pdf.output(str(path))
    return path


def html(text):
    return f'<div data-bbox="0 0 9 9" data-label="Text"><p>{text}</p></div>'


class Model:
    """Stands in for vLLM. `answers` maps a page number to its successive answers."""

    def __init__(self, answers=None):
        self.answers = answers or {}
        self.calls = []

    def __call__(self, batch, max_retries, temperature, top_p):
        number = round(batch[0].image.width / 192 * 25.4) - 200
        self.calls.append((number, temperature, top_p))
        queue = self.answers.get(number)
        answer = (queue.pop(0) if len(queue) > 1 else queue[0]) if queue else None
        if answer == "error":
            return [GenerationResult(raw="", token_count=0, error=True)]
        if answer is None:
            answer = html(f"Page {number}. {TEXT}")
        tokens = 100 if "</div>" in answer else predict.settings.MAX_OUTPUT_TOKENS
        return [GenerationResult(raw=answer, token_count=tokens)]


@pytest.fixture
def convert(monkeypatch):
    def run(pdfs, answers=None, **options):
        model = Model(answers)
        monkeypatch.setattr(predict, "generate_vllm", model)
        monkeypatch.setattr(predict.time, "sleep", lambda s: None)
        monkeypatch.setattr(predict.Runner, "server_running", lambda self: True)
        monkeypatch.setattr(predict.Runner, "require_server", lambda self: None)
        monkeypatch.setattr(predict, "version", lambda package: "test")
        inputs = {
            "page_ranges": "",
            "page_markers": True,
            "include_headers_footers": False,
            "ocr_warning": True,
            "max_retries": 2,
            "filenames": "",
        }
        output = predict.Runner().run(pdfs=pdfs, **{**inputs, **options})
        archive = zipfile.ZipFile(output.results)
        texts = {n: archive.read(n).decode() for n in archive.namelist()}
        documents = json.loads(open(output.manifest).read())["documents"]
        return texts, {d["name"]: d for d in documents}, model

    return run


def test_startup_failure_reaches_the_caller_and_is_retried(monkeypatch, tmp_path):
    attempts = []

    def download(*args, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError(f"no weights {len(attempts)}")
        return "weights"

    hub = SimpleNamespace(snapshot_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(predict, "VLLM_LOG", tmp_path / "vllm.log")
    monkeypatch.setattr(predict.Runner, "start_server", lambda self: None)
    monkeypatch.setattr(predict.Runner, "server_running", lambda self: True)
    runner = predict.Runner()
    runner.setup()  # must not raise, or Replicate disables the version and hides why
    with pytest.raises(RuntimeError, match="no weights 2(.|\n)*vLLM log"):
        runner.require_server()
    runner.require_server()
    runner.require_server()
    assert len(attempts) == 3


def test_pages_stay_in_order_across_pdfs(convert, tmp_path):
    texts, documents, _ = convert(
        [make_pdf(tmp_path / "a.pdf", 40), make_pdf(tmp_path / "b.pdf", 3)]
    )
    assert set(texts) == {"a.md", "b.md"}
    for name, count in (("a.md", 40), ("b.md", 3)):
        positions = [
            texts[name].index(f"<!-- PDF page {n} -->\n\nPage {n}.") for n in range(1, count + 1)
        ]
        assert positions == sorted(positions)
    assert texts["a.md"].startswith("> **Note: this file was made by OCR")
    assert all(p["status"] == "ok" and not p["warnings"] for p in documents["a.pdf"]["pages"])


def test_page_ranges_keep_pdf_page_numbers(convert, tmp_path):
    texts, documents, model = convert(
        [make_pdf(tmp_path / "a.pdf", 9)], page_ranges='{"a.pdf": "7-8, 2"}', page_markers=False
    )
    assert [p["number"] for p in documents["a.pdf"]["pages"]] == [2, 7, 8]
    assert sorted(c[0] for c in model.calls) == [2, 7, 8]
    assert "<!--" not in texts["a.md"]


@pytest.mark.parametrize(
    "ranges", ['{"other.pdf": "1"}', '{"a.pdf": "0"}', '{"a.pdf": "5-2"}', '{"a.pdf": ""}', "[1]"]
)
def test_bad_page_ranges_are_rejected(ranges):
    with pytest.raises(ValueError):
        predict.parse_page_ranges(ranges, ["a.pdf"])


def test_names():
    assert predict.resolve_names(["/t/x1", "/t/x2"], '["a.pdf", "b.pdf"]') == ["a.pdf", "b.pdf"]
    for bad in (
        '["a.pdf", "A.PDF"]',
        '["a.pdf"]',
        '["../a.pdf", "b.pdf"]',
        '["", "b.pdf"]',
        '"ab"',
    ):
        with pytest.raises(ValueError):
            predict.resolve_names(["/t/x1", "/t/x2"], bad)
    with pytest.raises(ValueError, match="Duplicate"):
        predict.resolve_names(["/1/a.pdf", "/2/a.pdf"], "")


def test_a_failed_page_is_marked_and_the_rest_finish(convert, tmp_path):
    texts, documents, model = convert([make_pdf(tmp_path / "a.pdf", 8)], {7: ["error"]})
    assert "**[OCR FAILED: page 7]**" in texts["a.md"]
    assert "Page 8." in texts["a.md"]
    pages = documents["a.pdf"]["pages"]
    assert [p["status"] for p in pages] == ["ok"] * 6 + ["failed", "ok"]
    assert pages[6]["retries"] == 2
    assert len([c for c in model.calls if c[0] == 7]) == 3


def test_a_looping_page_is_retried_on_chandras_schedule(convert, tmp_path):
    loop = html("start " + "again and " * 60)[: -len("</p></div>")]
    _, documents, model = convert([make_pdf(tmp_path / "a.pdf", 1)], {1: [loop, loop, None]})
    assert model.calls == [(1, 0.0, 0.1), (1, 0.2, 0.95), (1, 0.4, 0.95)]
    page = documents["a.pdf"]["pages"][0]
    assert (page["status"], page["retries"], page["warnings"]) == ("ok", 2, [])

    _, documents, _ = convert([tmp_path / "a.pdf"], {1: [loop]}, max_retries=1)
    assert "kept repeating itself" in documents["a.pdf"]["pages"][0]["warnings"]


def test_a_long_passage_that_repeats_is_retried_then_cut(convert, tmp_path):
    """A described diagram once repeated 320 characters 128 times, unnoticed."""
    passage = "The adder feeds the oscillator, whose output drives the next divider block. " * 4
    passage += "Its output is fed into the summing junction. "
    assert len(passage) > 250
    loop = html("Diagram. " + passage * 30)[: -len("</p></div>") - 7]
    _, documents, model = convert([make_pdf(tmp_path / "a.pdf", 2)], {1: [loop, None]})
    page = documents["a.pdf"]["pages"][0]
    assert (page["retries"], page["warnings"]) == (1, [])

    texts, documents, _ = convert([tmp_path / "a.pdf"], {1: [loop]}, max_retries=1)
    assert "kept repeating itself" in documents["a.pdf"]["pages"][0]["warnings"]
    first, second = texts["a.md"].split("<!-- PDF page 2 -->")
    assert 1 <= first.count("summing junction") <= 2
    assert "Diagram." in first and "[OCR repeated itself here: the rest of page 1" in first
    assert "Page 2." in second and "repeated itself" not in second


def test_a_finished_table_with_identical_rows_is_kept_whole(convert, tmp_path):
    row = "<tr><td>none</td><td>0</td><td>0</td></tr>"
    table = f'<div data-bbox="0 0 9 9" data-label="Table"><table>{row * 12}</table></div>'
    texts, documents, _ = convert([make_pdf(tmp_path / "a.pdf", 1)], {1: [table]}, max_retries=1)
    assert texts["a.md"].count("none") == 12
    assert "kept repeating itself" in documents["a.pdf"]["pages"][0]["warnings"]
    assert "repeated itself" not in texts["a.md"]


def test_a_loop_is_cut_wherever_it_stops():
    assert predict.cut_loop("." * 17) == "."  # short enough to leave nothing 50 from the end
    row = "<tr><td>Zero order</td>" + "<td></td>" * 8 + "</tr>"
    for stop in range(len(row)):
        cut = predict.cut_loop("Table 1. " + row * 200 + row[:stop])
        assert cut.startswith("Table 1. ") and len(cut) <= 9 + 3 * len(row), stop


def test_broken_and_encrypted_pdfs_dont_stop_the_batch(convert, tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7 not really")
    locked = make_pdf(tmp_path / "locked.pdf", 1, password="secret")
    texts, documents, _ = convert([broken, make_pdf(tmp_path / "good.pdf", 2), locked])
    assert set(texts) == {"good.md"}
    assert documents["broken.pdf"]["error"]
    assert "encrypted" in documents["locked.pdf"]["error"]
    assert documents["locked.pdf"]["output"] is None


def test_the_call_fails_only_if_every_page_fails(convert, tmp_path):
    with pytest.raises(RuntimeError, match="a.pdf page 1"):
        convert([make_pdf(tmp_path / "a.pdf", 1)], {1: ["error"]})


def test_too_many_pages(convert, tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "MAX_PAGES", 2)
    with pytest.raises(ValueError, match="3 pages"):
        convert([make_pdf(tmp_path / "a.pdf", 3)])


def test_page_warnings(convert, tmp_path):
    half = html(f"Page 2. {' '.join(TEXT.split()[:20])}")
    _, documents, _ = convert([make_pdf(tmp_path / "a.pdf", 3)], {2: [half], 3: [html("Hi")]})
    first, second, third = (p["warnings"] for p in documents["a.pdf"]["pages"])
    assert first == []
    assert [w for w in second if "built-in text" in w]
    assert [w for w in third if "far less text" in w]

    blank = '<div data-bbox="0 0 9 9" data-label="Blank-Page"></div>'
    _, documents, _ = convert([make_pdf(tmp_path / "b.pdf", 1, text="")], {1: [blank]})
    assert documents["b.pdf"]["pages"][0]["warnings"] == ["blank page"]
    _, documents, _ = convert([tmp_path / "a.pdf"], {1: [blank]}, page_ranges='{"a.pdf": "1"}')
    assert "no text found, but the page isn't blank" in documents["a.pdf"]["pages"][0]["warnings"]


def test_token_limit_warning(monkeypatch):
    answer = GenerationResult(raw="x y z", token_count=predict.settings.MAX_OUTPUT_TOKENS)
    monkeypatch.setattr(predict, "generate_vllm", lambda *a, **k: [answer])
    page = predict.Page(number=1)
    predict.generate(None, 0, lambda: True, page)
    assert "token limit" in page.warnings[0]


def test_an_answer_cut_off_at_the_token_limit_is_retried(monkeypatch):
    """A figure's description once used up the tokens, and the page's text was lost."""
    limit = predict.settings.MAX_OUTPUT_TOKENS
    answers = [GenerationResult(raw=f"long figure {n}", token_count=limit) for n in range(5)]
    monkeypatch.setattr(predict, "generate_vllm", lambda *a, **k: [answers.pop(0)])
    page = predict.Page(number=1)
    assert predict.generate(None, 6, lambda: True, page) == "long figure 0"
    assert (page.retries, len(answers)) == (2, 2)
    assert "token limit" in page.warnings[0]

    looped = GenerationResult(raw="The first " + "again and " * 60, token_count=limit)
    answers[:] = [GenerationResult(raw="first answer", token_count=limit)] + [looped] * 9
    page = predict.Page(number=1)
    assert predict.generate(None, 6, lambda: True, page) == "first answer"

    answers[:] = [answers[0], GenerationResult(raw="the text", token_count=9)]
    page = predict.Page(number=1)
    assert predict.generate(None, 6, lambda: True, page) == "the text"
    assert (page.retries, page.warnings) == (1, [])


def test_out_of_time_pages_fail_without_calling_the_model(convert, tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "RUN_BUDGET_S", -1)
    with pytest.raises(RuntimeError, match="Out of time"):
        convert([make_pdf(tmp_path / "a.pdf", 1)])


@pytest.mark.parametrize(
    "answer",
    [
        html("Page 1.") + f'<div data-bbox="0 0 9 9" data-label="Figure"><p>{TEXT}</p></div>',
        html("Page 1.") + TEXT,
    ],
)
def test_text_that_never_reaches_the_markdown_is_reported(convert, tmp_path, answer):
    _, documents, _ = convert([make_pdf(tmp_path / "a.pdf", 1)], {1: [answer]})
    assert "built-in text" in documents["a.pdf"]["pages"][0]["warnings"][0]


def test_a_failed_markdown_conversion_is_a_failed_page(convert, tmp_path):
    nested = html("<b>" * 3000 + "deep" + "</b>" * 3000)
    texts, documents, _ = convert([make_pdf(tmp_path / "a.pdf", 2)], {1: [nested]}, max_retries=0)
    assert documents["a.pdf"]["pages"][0]["status"] == "failed"
    assert "**[OCR FAILED: page 1]**" in texts["a.md"]
