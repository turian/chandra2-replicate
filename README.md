# chandra2-replicate

<img src="chandra_batch.webp" width="480" alt="A stack of scanned pages with marked regions becoming one clean Markdown page, equation intact">

Convert many PDFs in one call. You get one Markdown file per PDF, with equations as LaTeX, plus a report of the pages to check. It runs [Chandra 2](https://huggingface.co/datalab-to/chandra-ocr-2), an OCR model by [Datalab](https://www.datalab.to/), and is made for scientific papers, including scans.

This is an independent project, not affiliated with or endorsed by Datalab. The Replicate model, `turian/chandra2-batch`, is private. To run your own copy, change `image` in `cog.yaml` and `MODEL` in `chandra_batch.py`.

## Use it from the command line

Needs [uv](https://docs.astral.sh/uv/) and a [Replicate API token](https://replicate.com/account/api-tokens).

```sh
export REPLICATE_API_TOKEN=...
./chandra_batch.py *.pdf --out markdown/
./chandra_batch.py thesis.pdf --pages thesis.pdf=197-219 --out markdown/
```

It skips PDFs that already have a `.md` (`--force` redoes them), splits big jobs into calls of up to 300 pages, runs up to 4 calls in parallel (`--parallel N`), optionally puts `manifest-*.json` in `--manifest-dir`, shows progress and cost, and lists the pages to check. If anything failed it says what and exits 1. A PDF with a failed page still gets a `.md`, so redo it with `--force`.

## Inputs

| Name | Default | Meaning |
|---|---|---|
| `pdfs` | required | PDFs to convert, up to 300 pages in total |
| `page_ranges` | all pages | JSON, such as `{"lindau.pdf": "197-219"}` |
| `page_markers` | yes | Add `<!-- PDF page N -->` |
| `include_headers_footers` | no | Keep running headers and footers |
| `ocr_warning` | yes | Start each file with a note that it was made by OCR |
| `max_retries` | 6 | Retries for a page that loops or fails (2 at most if it is only cut off) |
| `filenames` | upload names | The original names, as a JSON list, because uploads can lose them |

## Outputs

- `results.zip`: one `.md` per PDF.
- `manifest.json`: model and code versions, then each page's status, retries, tokens, seconds and warnings.

One bad PDF or page doesn't stop the batch. A failed page is marked `[OCR FAILED: page 7]` in the text, and a PDF that can't be opened is listed in the manifest. The call fails only if no page could be converted.

A page gets a warning when it:

- hit the token limit or kept repeating itself (if it did both, one copy of the repeated passage is kept, with a mark);
- contains less than 70% of the words in the PDF's built-in text (often because they are inside a figure);
- is blank, or has far less text than the rest of the document.

## Speed and cost

Measured on an L40S, the GPU this runs on:

| Job | Pages | GPU time | Cost | Per page |
|---|---:|---:|---:|---:|
| 11 papers | 115 | 4 min 42 s | $0.27 | 0.24 cents |
| 13 papers, many of them scans | 251 | 10 min 23 s | $0.61 | 0.24 cents |
| One 910-page book, split into 4 calls by the client | 910 | 27 min 53 s | $1.63 | 0.18 cents |

Calls run up to 4 in parallel by default (`--parallel 1` forces sequential calls to avoid extra cold starts on small 2-call jobs). Inside a call, heavier pages start first so dense tables overlap with short pages, and runaway repetition loops are aborted early while streaming rather than waiting for all 12,384 tokens. Two short papers (10 pages) took about a minute, or two on a freshly started model. The first call after a quiet period also waits a few minutes for the model to start. Replicate bills private models for startup and idle time too.

## Limitations

- **Check the equations you rely on.** Chandra can drop magnitude bars or conjugate stars, and can silently "correct" what is printed. The warnings don't catch these mistakes.
- **Two runs can differ.** The same page occasionally comes out with a different error, so far only in the first call on a freshly started model.
- Figures are left out.
- Built-in text in a scan is itself OCR, so a missing-text warning there may be the scan's fault.

## Development

`make help` lists the targets. GitHub Actions builds and pushes the image; nothing builds on your machine. `make verify` checks the published model against papers whose LaTeX source is public.

## License

The code here is under [Apache 2.0](LICENSE).

**The model has its own license, and using it means accepting it:** Datalab's modified [OpenRAIL-M license](MODEL_LICENSE), including the use restrictions in its Attachment A. In short:

- Personal use and research are allowed.
- Other uses are not, if you or your employer had over $2 million in revenue in the past year or have raised over $2 million.
- It may not be used if you offer a product that competes with Datalab's.
- Its terms also cover the output, including attribution and share-alike.

The full text decides, not this summary. Datalab sells [commercial licenses](https://www.datalab.to/). The weights are used unmodified, at revision `f656dff3516a3ead1bb03bd8abc81ee76ad3170a`.
