#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["chandra-ocr==0.3.0", "pypdfium2==5.15.2", "requests==2.32.5"]
# ///
"""Check the published model on real papers, through the real client.

Three papers come from arXiv. The other eight aren't free to download: point PAPERS_DIR at a
folder with them (names and hashes in papers.json), or that check is BLOCKED.
Exit codes: 0 PASS, 1 FAIL, 2 BLOCKED. --public skips the papers that need PAPERS_DIR.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import requests
from equations import display_equations, mismatches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chandra_batch as client  # noqa: E402

PAPERS = json.loads((ROOT / "tests" / "papers.json").read_text())
# Equations, by position in the authors' LaTeX, that the 2026-12-26 trial did not match.
# Magron 8 and 9 (eqs. 9 and 10) are real errors: lost magnitude bars. The other four are
# differences in layout, or equations the paper prints another way.
KNOWN_MISMATCHES = {"padp2026": set(), "magron2023": {8, 9, 18, 20, 21, 22}}
# Right on most runs, wrong on some: magron 19 (eq. 21) gained magnitude bars in 2 of 7 runs at
# these settings on an L40S on 2026-12-26. Both were the first call on a fresh server.
# Reported, but not a failure.
UNSTABLE = {"padp2026": set(), "magron2023": {19}}
# Pages that are mostly figures, which are left out. They may warn about missing or little text.
FIGURE_PAGES = {
    ("feiten1997.pdf", 1),
    ("feiten1997.pdf", 12),
    ("feiten1997.pdf", 17),
    ("laitinen2013.pdf", 14),
    ("laitinen2013.pdf", 15),
    ("moore1989.pdf", 12),
}
AGENT = {"User-Agent": "chandra2-replicate-verify/1.0"}

results: list[tuple[str, str, str]] = []


def record(check: str, ok: bool | None, detail: str) -> None:
    status = {True: "PASS", False: "FAIL", None: "BLOCKED"}[ok]
    results.append((check, status, detail))
    print(f"{status} {check}: {detail}", flush=True)


def arxiv(kind: str, paper: str) -> bytes:
    response = requests.get(f"https://arxiv.org/{kind}/{paper}", headers=AGENT, timeout=60)
    response.raise_for_status()
    time.sleep(3)  # arXiv asks for this gap
    return response.content


def fetch_papers(folder: Path) -> tuple[list[Path], list[str]]:
    local = os.environ.get("PAPERS_DIR")
    pdfs, missing = [], []
    for name, paper in PAPERS.items():
        source = Path(local) / f"{name}.pdf" if local else None
        if source and source.exists():
            data = source.read_bytes()
        elif "arxiv" in paper:
            data = arxiv("pdf", paper["arxiv"])
        else:
            missing.append(name)
            continue
        if hashlib.sha256(data).hexdigest() != paper["sha256"]:
            raise SystemExit(f"{name}.pdf is not the file these checks were written for")
        pdfs.append(folder / f"{name}.pdf")
        pdfs[-1].write_bytes(data)
    return pdfs, missing


def check_batch(pdfs: list[Path], out: Path) -> None:
    command = ["uv", "run", str(ROOT / "chandra_batch.py"), *map(str, pdfs), "--out", str(out)]
    code = subprocess.run(command).returncode
    manifests = [json.loads(f.read_text()) for f in out.glob("manifest-*.json")]
    documents = [d for m in manifests for d in m["documents"]]
    pages = {d["name"]: [(p["number"], p["status"]) for p in d["pages"]] for d in documents}
    suspect = [
        f"{d['name']} page {p['number']}: {w}"
        for d in documents
        for p in d["pages"]
        for w in p["warnings"]
        if (d["name"], p["number"]) not in FIGURE_PAGES
        or not ("built-in text" in w or "far less text" in w)
    ]
    expected = {p.name: [(n, "ok") for n in range(1, PAPERS[p.stem]["pages"] + 1)] for p in pdfs}
    unmarked = [
        f"{p.stem} page {n}"
        for p in pdfs
        for n in range(1, PAPERS[p.stem]["pages"] + 1)
        if not (out / f"{p.stem}.md").exists()
        or f"<!-- PDF page {n} -->" not in (out / f"{p.stem}.md").read_text()
    ]
    ok = code == 0 and pages == expected and not unmarked and not suspect
    total = sum(map(len, expected.values()))
    record(
        "batch",
        ok,
        f"{len(pdfs)} papers, {total} pages, client exit {code}, missing {unmarked}, "
        f"new warnings {suspect}",
    )


def check_equations(name: str, out: Path) -> None:
    source = tarfile.open(fileobj=io.BytesIO(arxiv("e-print", PAPERS[name]["arxiv"])))
    tex = source.extractfile(PAPERS[name]["tex"]).read().decode()
    markdown = out / f"{name}.md"
    if not markdown.exists():
        return record(name, False, "no Markdown to check")
    wrong = set(mismatches(tex, markdown.read_text()))
    new = sorted(wrong - KNOWN_MISMATCHES[name] - UNSTABLE[name])
    if wrong & UNSTABLE[name]:
        print(f"WARN {name}: known unstable equations {sorted(wrong & UNSTABLE[name])} are wrong")
    total = len(display_equations(tex))
    record(name, not new, f"{total - len(wrong)}/{total} equations match, new mismatches {new}")


def check_bad_input(good: Path, folder: Path) -> None:
    """Straight to the model: the client would refuse the broken PDF itself."""
    broken = folder / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7\nthis is not a PDF\n")
    api, uploads = client.Replicate(os.environ["REPLICATE_API_TOKEN"]), []
    try:
        uploads = [api.upload(p) for p in (broken, good)]
        inputs = {
            "pdfs": [u["urls"]["get"] for u in uploads],
            "filenames": json.dumps([broken.name, good.name]),
            "page_ranges": json.dumps({good.name: "1"}),
        }
        show = client.progress_printer("Broken PDF among good ones", 1)
        prediction = api.predict(api.latest_version(), inputs, show)
        if prediction["status"] != "succeeded":
            return record("bad-input", False, str(prediction.get("error")))
        manifest = json.loads(api.download(prediction["output"]["manifest"]))
        archive = zipfile.ZipFile(io.BytesIO(api.download(prediction["output"]["results"])))
        documents = {d["name"]: d for d in manifest["documents"]}
        ok = (
            bool(documents["broken.pdf"]["error"])
            and archive.namelist() == [f"{good.stem}.md"]
            and [p["status"] for p in documents[good.name]["pages"]] == ["ok"]
        )
        record("bad-input", ok, f"broken.pdf: {documents['broken.pdf']['error']}")
    finally:
        for upload in uploads:
            api.call("DELETE", f"{client.API}/files/{upload['id']}", tries=2)


def main() -> int:
    if not os.environ.get("REPLICATE_API_TOKEN"):
        record("setup", None, "REPLICATE_API_TOKEN is not set")
        return 2
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        try:
            pdfs, missing = fetch_papers(folder)
        except requests.RequestException as e:
            record("setup", None, f"arXiv is unavailable: {e}")
            return 2
        out = folder / "out"
        check_batch(pdfs, out)
        for name in KNOWN_MISMATCHES:
            check_equations(name, out)
        check_bad_input(folder / "padp2026.pdf", folder)
    if missing and "--public" not in sys.argv:
        record("all-papers", None, f"set PAPERS_DIR to include {missing}")
    statuses = {status for _, status, _ in results}
    return 1 if "FAIL" in statuses else 2 if "BLOCKED" in statuses else 0


if __name__ == "__main__":
    sys.exit(main())
