"""Chandra 2 on Replicate: many PDFs in, one Markdown file per PDF out."""

import contextlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path as FilePath

import pypdfium2 as pdfium
from bs4 import BeautifulSoup
from chandra.input import load_pdf_images, parse_range_str
from chandra.model.schema import BatchInputItem, GenerationResult
from chandra.model.util import detect_repeat_token, scale_to_fit
from chandra.model.vllm import _normalize_api_base, image_to_base64
from chandra.output import parse_html, parse_markdown
from chandra.prompts import PROMPT_MAPPING
from chandra.settings import settings
from cog import BaseModel, BaseRunner, Input, Path
from openai import OpenAI

MODEL_ID = "datalab-to/chandra-ocr-2"
MODEL_REVISION = "f656dff3516a3ead1bb03bd8abc81ee76ad3170a"

MAX_PAGES = 300
CONCURRENT_PAGES = 32
# Replicate disables a version whose setup() fails or takes 10 minutes, and its API never
# says why. So setup() stops waiting before that, and run() reports what went wrong.
SETUP_WAIT_S = 8 * 60
STARTUP_TIMEOUT_S = 12 * 60
VLLM_LOG = FilePath("/tmp/vllm.log")
# Not plain `vllm`: Cog's image doesn't put installed commands on the PATH.
VLLM = [sys.executable, "-m", "vllm.entrypoints.cli.main"]
# Replicate kills a run at 30 minutes and its output is lost. No page or retry starts
# after this, which leaves room for the slowest page (12,384 tokens) to finish.
RUN_BUDGET_S = 22 * 60

# Chandra looks for repeated passages of up to 250 characters. A described diagram has
# looped over 320, so look for longer ones too.
LONGEST_LOOP = 2000
LOOP_MARK = "**[OCR repeated itself here: the rest of page {} may be missing]**"

# Stop a runaway loop while streaming, instead of waiting for all 12,384 tokens (~6 minutes).
# Much stricter than repeats(), so a legitimate table with a dozen identical rows is never cut.
STREAM_ABORT_MIN_TOKENS = 2000
STREAM_ABORT_CHECK_EVERY = 256
STREAM_ABORT_CHARS = 3000
STREAM_ABORT_MIN_REPEATS = 6
STREAM_ABORT_SHORT_REPEATS = 16

# A page can also use up its tokens without repeating itself exactly, by describing a
# diagram at length, and then its text is lost. Each try takes about 3 minutes, so stop early.
TOKEN_LIMIT_RETRIES = 2

MIN_TEXT_FOUND = 0.70
MIN_WORDS_TO_COMPARE = 30
FAR_LESS_TEXT = 0.25
BLANK_INK = 0.0005

OCR_WARNING = (
    "> **Note: this file was made by OCR (Chandra 2), so it may contain errors, "
    "particularly in the math.** Check any equation or number you rely on against "
    "the PDF."
)

# pdfium is not thread-safe, so every call into it holds this lock.
PDFIUM_LOCK = threading.Lock()
VLLM_CLIENT = threading.local()


class Output(BaseModel):
    results: Path
    manifest: Path


@dataclass
class Page:
    number: int  # as in the PDF, from 1
    status: str = "pending"  # then "ok" or "failed"
    retries: int = 0
    tokens: int = 0
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    markdown: str = ""
    words: int = 0
    looped: bool = False
    weight: int = 0  # built-in text length, used only to start heavy pages first


@dataclass
class Document:
    name: str
    path: str
    pages: list[Page] = field(default_factory=list)
    error: str | None = None


def resolve_names(paths, filenames: str) -> list[str]:
    """The original PDF names: `filenames` if given, else the uploaded files' names."""
    names = json.loads(filenames) if filenames.strip() else [FilePath(p).name for p in paths]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError('filenames must be a JSON list of names, such as ["a.pdf", "b.pdf"]')
    if len(names) != len(paths):
        raise ValueError(f"filenames has {len(names)} names for {len(paths)} PDFs")
    for name in names:
        if not name or name.startswith(".") or re.search(r"[/\\\x00-\x1f]", name):
            raise ValueError(f"Not a plain file name: {name!r}")
    stems = Counter(FilePath(n).stem.casefold() for n in names)
    duplicates = [n for n in names if stems[FilePath(n).stem.casefold()] > 1]
    if duplicates:
        raise ValueError(f"Duplicate PDF names: {duplicates}. Rename them, or set filenames.")
    return names


def parse_page_ranges(page_ranges: str, names: list[str]) -> dict[str, list[int]]:
    """{"a.pdf": "2-4,9"} to {"a.pdf": [1, 2, 3, 8]}."""
    ranges = json.loads(page_ranges) if page_ranges.strip() else {}
    if not isinstance(ranges, dict) or not all(isinstance(r, str) for r in ranges.values()):
        raise ValueError('page_ranges must be JSON, such as {"lindau.pdf": "197-219"}')
    unknown = sorted(set(ranges) - set(names))
    if unknown:
        raise ValueError(f"page_ranges names PDFs that were not sent: {unknown}")
    parsed = {name: parse_range_str(text) for name, text in ranges.items()}
    empty = [name for name, pages in parsed.items() if not pages]
    if empty:
        raise ValueError(f"page_ranges selects no pages for: {empty}")
    return parsed


def open_document(path: str, name: str, wanted: list[int] | None) -> Document:
    """Count and select pages. A PDF that can't be opened gets an error, not an exception."""
    document = Document(name=name, path=str(path))
    try:
        with PDFIUM_LOCK:
            pdf = pdfium.PdfDocument(path)
            try:
                count = len(pdf)
                if wanted and wanted[-1] >= count:
                    document.error = (
                        f"Page {wanted[-1] + 1} was requested, but the PDF has {count} pages"
                    )
                    return document
                if not count:
                    document.error = "The PDF has no pages"
                    return document
                indices = range(count) if wanted is None else wanted
                weights = [len(pdf[i].get_textpage().get_text_bounded()) for i in indices]
            finally:
                pdf.close()
    except pdfium.PdfiumError as e:
        reason = "it is encrypted" if "password" in str(e).lower() else str(e)
        document.error = f"Can't open this PDF: {reason}"
        return document
    document.pages = [Page(number=i + 1, weight=w) for i, w in zip(indices, weights, strict=True)]
    return document


def words(text: str) -> Counter:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[-\xad\x02\ufffe]\s*\r?\n\s*", "", text)  # rejoin hyphenated words
    return Counter(re.findall(r"[^\W\d_]{3,}", text.lower()))


def load_page(path: str, index: int):
    """The page image, exactly as Chandra's own CLI renders it, and the built-in text."""
    with PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(path)
        try:
            text = pdf[index].get_textpage().get_text_bounded()
        finally:
            pdf.close()
        return load_pdf_images(path, page_range=[index])[0], words(text)


def ink(image) -> float:
    """Share of dark pixels."""
    histogram = image.convert("L").histogram()
    return sum(histogram[:128]) / sum(histogram)


def repeats(raw: str) -> bool:
    """The repetition test inside chandra's generate_vllm, but for longer passages too."""
    window = 2 * LONGEST_LOOP
    return detect_repeat_token(raw, window_size=window) or (
        len(raw) > 50 and detect_repeat_token(raw, window_size=window, cut_from_end=50)
    )


def runaway_loop(raw: str) -> bool:
    """True when the growing end of an answer is stuck repeating a passage at length."""
    for text in (raw, raw[:-50]):
        length = len(text)
        if length < STREAM_ABORT_CHARS:
            continue
        max_size = min(LONGEST_LOOP, length // STREAM_ABORT_MIN_REPEATS)
        for size in range(1, max_size + 1):
            passage = text[length - size :]
            if text[length - 2 * size : length - size] != passage:
                continue
            needed = max(
                STREAM_ABORT_SHORT_REPEATS if size < 100 else STREAM_ABORT_MIN_REPEATS,
                (STREAM_ABORT_CHARS + size - 1) // size,
            )
            if length < size * needed:
                continue
            pos, count = length - 2 * size, 2
            while count < needed and text[pos - size : pos] == passage:
                pos -= size
                count += 1
            if count >= needed:
                return True
    return False


def vllm_client() -> OpenAI:
    client = getattr(VLLM_CLIENT, "client", None)
    if client is None:
        client = OpenAI(
            api_key=settings.VLLM_API_KEY,
            base_url=_normalize_api_base(settings.VLLM_API_BASE),
        )
        VLLM_CLIENT.client = client
    return client


def generate_vllm(
    batch: list[BatchInputItem],
    max_retries: int = 0,
    temperature: float = 0.0,
    top_p: float = 0.1,
    may_continue=None,
) -> list[GenerationResult]:
    """Stream from local vLLM with Chandra's exact prompt and image, aborting loops early."""
    del max_retries  # generate() owns the retry schedule
    client = vllm_client()
    results = []
    for item in batch:
        prompt = item.prompt or PROMPT_MAPPING[item.prompt_type or "ocr_layout"]
        image_b64 = image_to_base64(scale_to_fit(item.image))
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": prompt},
        ]
        try:
            parts, streamed_tokens, usage_tokens = [], 0, None
            with client.chat.completions.create(
                model=settings.VLLM_MODEL_NAME,
                messages=[{"role": "user", "content": content}],
                max_tokens=settings.MAX_OUTPUT_TOKENS,
                temperature=temperature,
                top_p=top_p,
                stream=True,
                stream_options={"include_usage": True},
            ) as stream:
                for chunk in stream:
                    if may_continue and not may_continue():
                        raise RuntimeError("Generation stopped before completion")
                    usage = getattr(chunk, "usage", None)
                    if usage is not None and getattr(usage, "completion_tokens", None) is not None:
                        usage_tokens = int(usage.completion_tokens)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content if chunk.choices[0].delta else None
                    if not delta:
                        continue
                    parts.append(delta)
                    streamed_tokens += 1
                    if (
                        streamed_tokens >= STREAM_ABORT_MIN_TOKENS
                        and streamed_tokens % STREAM_ABORT_CHECK_EVERY == 0
                        and runaway_loop("".join(parts))
                    ):
                        break
            raw = "".join(parts)
            tokens = usage_tokens if usage_tokens is not None else streamed_tokens
            results.append(GenerationResult(raw=raw, token_count=tokens, error=False))
        except Exception as e:
            print(f"Error during VLLM generation: {e}", flush=True)
            results.append(GenerationResult(raw="", token_count=0, error=True))
    return results


def cut_loop(raw: str) -> str:
    """Keep one copy of the passage that a cut-off answer repeats at its end.

    The end can also hold a shorter repeat, such as empty cells inside a repeated row, so
    try every length and keep the shortest result.
    """
    shortest = raw
    for text in (raw, raw[:-50]):
        for size in range(1, LONGEST_LOOP + 1):
            passage, end = text[-size:], len(text)
            if not passage or not text.endswith(passage * 5):
                continue
            while text.endswith(passage, 0, end):
                end -= size
            shortest = min(shortest, text[: end + size], key=len)
    return shortest


def generate(image, max_retries: int, may_retry, page: Page) -> str:
    """OCR one image with chandra's own retry schedule, recording what happened.

    generate_vllm has this loop inside, but doesn't say how often it retried, and accepts
    an answer that was cut off at the token limit.
    """
    raw, attempt, cut_off = None, 0, None
    while True:
        temperature = min(0.2 * attempt, 0.8)
        result = generate_vllm(
            [BatchInputItem(image=image)],
            max_retries=0,
            temperature=temperature,
            top_p=0.95 if attempt else 0.1,
            may_continue=may_retry,
        )[0]
        if not result.error:
            raw, page.tokens = result.raw, result.token_count
        looping = not result.error and repeats(result.raw)
        too_long = not result.error and result.token_count >= settings.MAX_OUTPUT_TOKENS
        if too_long and not looping and cut_off is None:
            cut_off = result.raw, result.token_count
        tries = max_retries if result.error or looping else min(max_retries, TOKEN_LIMIT_RETRIES)
        if not (result.error or looping or too_long) or attempt >= tries or not may_retry():
            break
        attempt += 1
        if result.error:
            time.sleep(2 * attempt)
    page.retries = attempt
    if raw is None:
        raise RuntimeError("vLLM returned an error on every try")
    if (page.tokens >= settings.MAX_OUTPUT_TOKENS or runaway_loop(raw)) and cut_off:
        raw, page.tokens = cut_off  # the first is the least random, and better than a loop
    if page.tokens >= settings.MAX_OUTPUT_TOKENS:
        page.warnings.append("hit the token limit, so the end of the page may be missing")
    if repeats(raw):
        page.warnings.append("kept repeating itself")
        # An answer that ended by itself may be a table whose rows really are the same.
        if page.tokens >= settings.MAX_OUTPUT_TOKENS or runaway_loop(raw):
            page.looped = True
            raw = cut_loop(raw)
    return raw


def to_markdown(raw: str, headers: bool) -> str:
    markdown = parse_markdown(raw, include_headers_footers=headers, include_images=False)
    if not markdown:
        # chandra returns "" both for a page with nothing to keep and when conversion fails.
        kept = parse_html(raw, include_headers_footers=headers, include_images=False)
        if BeautifulSoup(kept, "html.parser").get_text().strip():
            raise RuntimeError("The page was read, but converting it to Markdown failed")
    return markdown


def check_text(page: Page, raw: str, built_in: Counter, page_ink: float) -> None:
    """Compare the built-in text with what the user gets, not with the model's raw answer:
    figures are dropped on the way. Headers count as found, since dropping them is a choice."""
    page.words = words(page.markdown).total()
    if not page.markdown:
        blank = page_ink < BLANK_INK
        page.warnings.append("blank page" if blank else "no text found, but the page isn't blank")
    if built_in.total() >= MIN_WORDS_TO_COMPARE:
        found = words(to_markdown(raw, headers=True))
        share = (built_in & found).total() / built_in.total()
        if share < MIN_TEXT_FOUND:
            page.warnings.append(f"only {share:.0%} of the PDF's built-in text was found")


def check_length(document: Document) -> None:
    """Flag pages with far less text than is typical for the document."""
    done = [p for p in document.pages if p.status == "ok" and p.markdown]
    if len(done) < 3:
        return
    typical = statistics.median(p.words for p in done)
    for page in done:
        if page.words < FAR_LESS_TEXT * typical:
            page.warnings.append(
                f"far less text than expected: {page.words} words, typically {typical:.0f}"
            )


def render_markdown(document: Document, page_markers: bool, ocr_warning: bool) -> str:
    parts = [OCR_WARNING] if ocr_warning else []
    for page in document.pages:
        if page_markers:
            parts.append(f"<!-- PDF page {page.number} -->")
        if page.status == "ok":
            parts.append(page.markdown)
        else:
            parts.append(f"**[OCR FAILED: page {page.number}]**")
    return "\n\n".join(p for p in parts if p) + "\n"


def build_manifest(documents: list[Document], seconds: float) -> dict:
    code = FilePath(__file__).with_name("code_version.txt")
    return {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "code_version": code.read_text().strip() if code.exists() else "unknown",
        "chandra_ocr_version": version("chandra-ocr"),
        "vllm_version": version("vllm"),
        "seconds": round(seconds, 1),
        "documents": [
            {
                "name": d.name,
                "output": None if d.error else f"{FilePath(d.name).stem}.md",
                "error": d.error,
                "pages": [
                    {
                        k: v
                        for k, v in asdict(p).items()
                        if k not in ("markdown", "words", "looped", "weight")
                    }
                    for p in d.pages
                ],
            }
            for d in documents
        ],
    }


def describe_machine() -> str:
    """What to know about the machine when the model won't start."""
    try:
        query = "--query-gpu=name,driver_version,memory.used,memory.total"
        command = ["nvidia-smi", query, "--format=csv,noheader"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        gpu = (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        gpu = f"nvidia-smi failed: {e}"
    log = VLLM_LOG.read_text(errors="replace")[-6000:] if VLLM_LOG.exists() else "(none)"
    free = shutil.disk_usage("/tmp").free / 1e9
    return f"GPU: {gpu}\nFree disk: {free:.0f} GB\nvLLM log:\n{log}"


class Runner(BaseRunner):
    server: subprocess.Popen | None = None
    startup: threading.Thread | None = None
    startup_error: str | None = None

    def setup(self) -> None:
        self.begin_startup()
        self.startup.join(SETUP_WAIT_S)

    def begin_startup(self) -> None:
        self.startup_error = None
        VLLM_LOG.unlink(missing_ok=True)
        self.startup = threading.Thread(target=self.start_up, daemon=True)
        self.startup.start()

    def start_up(self) -> None:
        started = time.monotonic()
        try:
            from huggingface_hub import snapshot_download

            self.weights = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
            print(f"Weights ready after {time.monotonic() - started:.0f} s", flush=True)
            self.start_server()
            print(f"Model ready after {time.monotonic() - started:.0f} s", flush=True)
        except Exception as e:  # run() reports it
            seconds = time.monotonic() - started
            self.startup_error = f"{type(e).__name__} after {seconds:.0f} s: {e}"
            print(self.startup_error, flush=True)

    def require_server(self) -> None:
        """Wait for a startup still under way; restart a server that failed or died."""
        if not self.startup.is_alive() and (self.startup_error or not self.server_running()):
            print(f"Restarting the model. Before: {self.startup_error or 'vLLM stopped'}")
            self.begin_startup()
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while self.startup.is_alive() and time.monotonic() < deadline:
            self.startup.join(1)  # short, because a cancelled call can't interrupt a join
        if self.startup.is_alive() or self.startup_error:
            reason = self.startup_error or "Still starting"
            raise RuntimeError(f"The model didn't start. {reason}\n{describe_machine()}")

    def start_server(self) -> None:
        """Chandra's own vLLM settings for an L40S, except a larger --max-model-len:
        theirs (18,000) can't hold a page at the size limit plus 12,384 output tokens."""
        self.log = VLLM_LOG.open("wb")
        command = [*VLLM, "serve", self.weights]
        command += ["--served-model-name", settings.VLLM_MODEL_NAME]
        command += ["--host", "127.0.0.1", "--port", "8000"]
        command += ["--dtype", "bfloat16", "--max-model-len", "20000"]
        command += ["--max-num-seqs", str(CONCURRENT_PAGES), "--max-num-batched-tokens", "4096"]
        command += ["--gpu-memory-utilization", "0.85", "--enable-prefix-caching"]
        pixels = {"min_pixels": 3136, "max_pixels": 6291456}
        command += ["--mm-processor-kwargs", json.dumps(pixels)]
        self.server = subprocess.Popen(
            command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while True:
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).close()
                return
            except OSError:
                pass
            stopped = not self.server_running()
            if stopped or time.monotonic() > deadline:
                with contextlib.suppress(ProcessLookupError):  # its workers hold GPU memory
                    os.killpg(self.server.pid, signal.SIGKILL)
                self.server.wait()
                raise RuntimeError(f"vLLM {'stopped' if stopped else 'timed out'}")
            time.sleep(1)

    def server_running(self) -> bool:
        return self.server is not None and self.server.poll() is None

    def convert_page(
        self, document: Document, page: Page, max_retries: int, headers: bool, deadline: float
    ) -> None:
        started = time.monotonic()

        def may_continue() -> bool:
            return self.server_running() and time.monotonic() < deadline

        try:
            if not self.server_running():
                raise RuntimeError("vLLM stopped")
            if time.monotonic() >= deadline:
                raise RuntimeError("Out of time: send fewer pages per call")
            image, built_in = load_page(document.path, page.number - 1)
            raw = generate(image, max_retries, may_continue, page)
            page.markdown = to_markdown(raw, headers)
            check_text(page, raw, built_in, ink(image))
            if page.looped:
                page.markdown = f"{page.markdown}\n\n{LOOP_MARK.format(page.number)}".strip()
            page.status = "ok"
        except Exception as e:  # one bad page must not stop the batch
            page.status, page.error = "failed", f"{type(e).__name__}: {e}"
        page.seconds = round(time.monotonic() - started, 1)

    def run(
        self,
        pdfs: list[Path] = Input(description="PDFs to convert"),
        page_ranges: str = Input(
            description='Pages to convert, as JSON, such as {"lindau.pdf": "197-219"}. '
            "PDFs not listed are converted in full.",
            default="",
        ),
        page_markers: bool = Input(description="Add <!-- PDF page N -->", default=True),
        include_headers_footers: bool = Input(
            description="Keep running headers and footers", default=False
        ),
        ocr_warning: bool = Input(
            description="Start each file with a note that it was made by OCR", default=True
        ),
        max_retries: int = Input(
            description="Retries for a page that loops or fails (2 at most if it is only cut off)",
            default=6,
            ge=0,
            le=10,
        ),
        filenames: str = Input(
            description="The PDFs' original names, as a JSON list in the same order. "
            "Uploads can lose their names.",
            default="",
        ),
    ) -> Output:
        started = time.monotonic()
        names = resolve_names(pdfs, filenames)
        ranges = parse_page_ranges(page_ranges, names)
        documents = [open_document(p, n, ranges.get(n)) for p, n in zip(pdfs, names, strict=True)]
        jobs = [(d, p) for d in documents for p in d.pages]
        if len(jobs) > MAX_PAGES:
            raise ValueError(f"{len(jobs)} pages is over the limit of {MAX_PAGES} per call")
        for document in documents:
            if document.error:
                print(f"{document.name}: {document.error}")
        if jobs:
            self.require_server()

        deadline = started + RUN_BUDGET_S
        # Start the heaviest pages first so dense tables overlap with short pages instead
        # of straggling alone at the end of the batch. document.pages keeps original order.
        ordered = sorted(jobs, key=lambda item: item[1].weight, reverse=True)
        pool = ThreadPoolExecutor(CONCURRENT_PAGES)
        try:
            print(f"PROGRESS 0/{len(jobs)}", flush=True)
            futures = [
                pool.submit(self.convert_page, d, p, max_retries, include_headers_footers, deadline)
                for d, p in ordered
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                print(f"PROGRESS {done}/{len(jobs)}", flush=True)
        finally:
            pool.shutdown(cancel_futures=True)

        if not any(p.status == "ok" for _, p in jobs):
            reasons = [f"{d.name}: {d.error}" for d in documents if d.error]
            reasons += [f"{d.name} page {p.number}: {p.error}" for d, p in jobs]
            raise RuntimeError("No page could be converted. " + "; ".join(reasons[:10]))

        out = FilePath(tempfile.mkdtemp())
        with zipfile.ZipFile(out / "results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for document in documents:
                if document.error:
                    continue
                check_length(document)
                text = render_markdown(document, page_markers, ocr_warning)
                archive.writestr(f"{FilePath(document.name).stem}.md", text)
        manifest = build_manifest(documents, time.monotonic() - started)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        return Output(results=Path(out / "results.zip"), manifest=Path(out / "manifest.json"))
