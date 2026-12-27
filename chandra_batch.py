#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["chandra-ocr==0.3.0", "pypdfium2==5.15.2", "requests==2.32.5"]
# ///
"""Convert PDFs to Markdown with the private chandra2-batch model on Replicate.

    chandra_batch.py *.pdf --out markdown/

Needs REPLICATE_API_TOKEN in the environment. Exits 1 if anything failed.
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import pypdfium2 as pdfium
import requests
from chandra.input import parse_range_str

API = "https://api.replicate.com/v1"
MODEL = "turian/chandra2-batch"
MAX_PAGES = 300  # per call; the model's own limit
MAX_BYTES = 100_000_000  # Replicate's upload limit
USD_PER_SECOND = 0.000975  # L40S
POLL_S = 3
START_LIMIT_S = 25 * 60  # a call that waits longer than this to start never will


@dataclass
class Part:
    """Some pages (from 1) of one PDF. A long PDF is split into several parts."""

    pdf: Path
    pages: list[int]
    first: bool


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    texts: dict[Path, list[str]] = field(default_factory=dict)
    broken: set[Path] = field(default_factory=set)
    seconds: float = 0.0

    def fail(self, pdf: Path, reason: str) -> None:
        self.failures.append(f"{pdf.name}: {reason}")
        self.broken.add(pdf)


def select_pages(pdf: Path, wanted: str | None) -> list[int]:
    if pdf.name.startswith("."):
        raise ValueError("rename it: the model refuses names that start with a dot")
    if pdf.stat().st_size > MAX_BYTES:
        raise ValueError(f"over the {MAX_BYTES // 1_000_000} MB upload limit")
    try:
        document = pdfium.PdfDocument(pdf)
    except pdfium.PdfiumError as e:
        raise ValueError(f"can't open this PDF: {e}") from e
    count = len(document)
    document.close()
    pages = [i + 1 for i in parse_range_str(wanted)] if wanted else list(range(1, count + 1))
    if not pages or pages[-1] > count:
        raise ValueError(f"no such pages: {wanted!r} (the PDF has {count})")
    return pages


def plan_batches(selected: dict[Path, list[int]], sizes: dict[Path, int]) -> list[list[Part]]:
    """Pack PDFs, in order, into calls that stay within both limits."""
    batches: list[list[Part]] = []
    pages_used = bytes_used = 0
    for pdf, pages in selected.items():
        for start in range(0, len(pages), MAX_PAGES):
            part = Part(pdf, pages[start : start + MAX_PAGES], first=start == 0)
            pages_used += len(part.pages)
            bytes_used += sizes[pdf]
            if not batches or pages_used > MAX_PAGES or bytes_used > MAX_BYTES:
                batches.append([])
                pages_used, bytes_used = len(part.pages), sizes[pdf]
            batches[-1].append(part)
    return batches


class Replicate:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def call(self, method: str, url: str, tries: int = 1, **kwargs) -> requests.Response:
        for attempt in range(1, tries + 1):
            try:
                response = self.session.request(method, url, timeout=300, **kwargs)
                if response.status_code < 500 and response.status_code != 429:
                    break
            except requests.RequestException:
                if attempt == tries:
                    raise
            if attempt < tries:
                time.sleep(2**attempt)
        if not response.ok:
            raise RuntimeError(f"Replicate said {response.status_code}: {response.text[:500]}")
        return response

    def latest_version(self) -> str:
        model = self.call("GET", f"{API}/models/{MODEL}", tries=4).json()
        if not model.get("latest_version"):
            raise RuntimeError(f"{MODEL} has no published version yet")
        return model["latest_version"]["id"]

    def upload(self, pdf: Path) -> dict:
        with pdf.open("rb") as f:
            files = {"content": (pdf.name, f, "application/pdf")}
            return self.call("POST", f"{API}/files", files=files).json()

    def download(self, url: str) -> bytes:
        if url.startswith("data:"):  # Replicate puts these outputs in the reply itself
            return base64.b64decode(url.partition(",")[2])
        if urlparse(url).hostname == "api.replicate.com":
            return self.call("GET", url, tries=4).content
        for attempt in range(1, 6):  # another host: never send it the token
            try:
                response = requests.get(url, timeout=300)
                response.raise_for_status()
                return response.content
            except requests.RequestException as e:
                error = e
                time.sleep(2**attempt)
        raise RuntimeError(f"Download failed: {error}")

    def predict(self, version: str, inputs: dict, show) -> dict:
        """Start a prediction and wait for it. Cancels it if interrupted, to stop the bill."""
        body = {"version": version, "input": inputs}
        prediction = self.call("POST", f"{API}/predictions", json=body).json()
        url = f"{API}/predictions/{prediction['id']}"
        give_up = time.monotonic() + START_LIMIT_S
        try:
            while prediction["status"] in ("starting", "processing"):
                show(prediction)
                if prediction["status"] == "starting" and time.monotonic() > give_up:
                    raise RuntimeError(f"Not started after {START_LIMIT_S // 60} minutes: {url}")
                time.sleep(POLL_S)
                prediction = self.call("GET", url, tries=6).json()
        except BaseException:
            try:
                self.call("POST", f"{url}/cancel", tries=3)
            except (RuntimeError, requests.RequestException) as e:
                print(f"Couldn't cancel; do it at https://replicate.com/p/{prediction['id']}: {e}")
            raise
        return prediction


def progress_printer(label: str, total: int):
    started, last = time.monotonic(), None

    def show(prediction: dict) -> None:
        nonlocal last
        found = re.findall(r"PROGRESS (\d+)/\d+", prediction.get("logs") or "")
        state = (prediction["status"], found[-1] if found else "0")
        if state != last:
            last = state
            elapsed = time.monotonic() - started
            cost = f", about ${elapsed * USD_PER_SECOND:.2f} at most"
            print(f"{label}: {state[0]}, {state[1]}/{total} pages, {elapsed:.0f} s{cost}")

    return show


def run_batch(
    api: Replicate,
    version: str,
    batch: list[Part],
    options: dict,
    label: str,
    out: Path,
    report: Report,
) -> None:
    uploads, where = [], ""
    try:
        for part in batch:
            uploads.append(api.upload(part.pdf))
        ranges = {p.pdf.name: ",".join(map(str, p.pages)) for p in batch}
        inputs = {
            **options,
            "pdfs": [u["urls"]["get"] for u in uploads],
            "filenames": json.dumps([p.pdf.name for p in batch]),
            "page_ranges": json.dumps(ranges),
        }
        show = progress_printer(label, sum(len(p.pages) for p in batch))
        prediction = api.predict(version, inputs, show)
        where = f" (prediction https://replicate.com/p/{prediction['id']}, kept for an hour)"
        report.seconds += (prediction.get("metrics") or {}).get("predict_time") or 0
        if prediction["status"] != "succeeded":
            raise RuntimeError(f"{prediction['status']}: {prediction.get('error')}")
        # Replicate deletes outputs after an hour, so fetch them before the next batch.
        manifest = json.loads(api.download(prediction["output"]["manifest"]))
        archive = zipfile.ZipFile(io.BytesIO(api.download(prediction["output"]["results"])))
        (out / f"manifest-{prediction['id']}.json").write_text(json.dumps(manifest, indent=2))
        read_results(batch, manifest, archive, report)
    except (RuntimeError, requests.RequestException, zipfile.BadZipFile, KeyError, ValueError) as e:
        for part in batch:
            report.fail(part.pdf, f"{type(e).__name__}: {e}{where}")
    finally:
        for upload in uploads:
            try:
                api.call("DELETE", f"{API}/files/{upload['id']}", tries=2)
            except (RuntimeError, requests.RequestException) as e:
                print(f"Couldn't delete an upload; Replicate will expire it: {e}")


def read_results(batch: list[Part], manifest: dict, archive, report: Report) -> None:
    documents = {d["name"]: d for d in manifest["documents"]}
    for part in batch:
        document = documents[part.pdf.name]
        if document["error"]:
            report.fail(part.pdf, document["error"])
            continue
        text = archive.read(document["output"]).decode()
        if not part.first and text.startswith("> **Note:"):
            text = text.split("\n\n", 1)[1]
        report.texts.setdefault(part.pdf, []).append(text)
        for page in document["pages"]:
            where = f"{part.pdf.name} page {page['number']}"
            if page["status"] != "ok":
                report.failures.append(f"{where}: {page['error']}")
            report.warnings += [f"{where}: {w}" for w in page["warnings"]]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="folder for the .md files")
    parser.add_argument("--force", action="store_true", help="redo PDFs that have a .md")
    parser.add_argument("--pages", action="append", default=[], metavar="NAME.pdf=197-219")
    parser.add_argument("--no-page-markers", action="store_true")
    parser.add_argument("--headers-footers", action="store_true", help="keep running headers")
    parser.add_argument("--no-ocr-warning", action="store_true")
    parser.add_argument("--max-retries", type=int, default=6)
    args = parser.parse_args(argv)
    if any("=" not in p for p in args.pages):
        parser.error("--pages looks like NAME.pdf=197-219")
    args.pages = dict(p.rsplit("=", 1) for p in args.pages)
    unknown = set(args.pages) - {p.name for p in args.pdfs}
    if unknown:
        parser.error(f"--pages names PDFs that weren't given: {sorted(unknown)}")
    stems = [p.stem.casefold() for p in args.pdfs]
    if len(set(stems)) != len(stems):
        parser.error("two PDFs have the same name, so their .md files would collide")
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        print("Set REPLICATE_API_TOKEN first.", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)

    report, selected = Report(), {}
    for pdf in args.pdfs:
        if (args.out / f"{pdf.stem}.md").exists() and not args.force:
            print(f"{pdf.name}: already converted, skipping (--force redoes it)")
            continue
        try:
            selected[pdf] = select_pages(pdf, args.pages.get(pdf.name))
        except (OSError, ValueError) as e:
            report.fail(pdf, str(e))

    options = {
        "page_markers": not args.no_page_markers,
        "include_headers_footers": args.headers_footers,
        "ocr_warning": not args.no_ocr_warning,
        "max_retries": args.max_retries,
    }
    batches = plan_batches(selected, {p: p.stat().st_size for p in selected})
    if batches:
        api = Replicate(token)
        try:
            version = api.latest_version()
        except (RuntimeError, requests.RequestException) as e:
            print(f"Can't use {MODEL}: {e}", file=sys.stderr)
            return 1
        print(f"{sum(map(len, selected.values()))} pages in {len(batches)} call(s)")
    for number, batch in enumerate(batches, start=1):
        label = f"Call {number}/{len(batches)}"
        batch = [part for part in batch if part.pdf not in report.broken]
        if not batch:
            continue
        run_batch(api, version, batch, options, label, args.out, report)
        remaining = {part.pdf for later in batches[number:] for part in later}
        for pdf in {part.pdf for part in batch} - remaining - report.broken:
            target = args.out / f"{pdf.stem}.md"
            partial = target.with_suffix(".md.part")
            partial.write_text("\n".join(report.texts[pdf]), encoding="utf-8")
            partial.replace(target)
            print(f"Wrote {target}")

    if report.seconds:
        cost = report.seconds * USD_PER_SECOND
        print(f"GPU time {report.seconds:.0f} s, about ${cost:.2f}, plus startup and idle time")
    if report.warnings:
        print("\nPages to check:\n  " + "\n  ".join(report.warnings))
    if report.failures:
        print("\nFailed:\n  " + "\n  ".join(report.failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
