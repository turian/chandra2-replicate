# Agent notes

Chandra 2 (Datalab's OCR model) as a private Replicate model, `turian/chandra2-batch`: many PDFs in, one Markdown file per PDF out.

- `predict.py` is the model. `chandra_batch.py` is the command-line client. They share no code, so each works on its own; `tests/test_client.py` holds their page limits equal.
- **DO: Keep results identical to Chandra's own CLI.** Take prompts, image sizes, the repetition test and Markdown conversion from the `chandra-ocr` package. Exceptions, for pages where Chandra describes a diagram until it runs out of tokens: the repetition test looks for longer passages, local vLLM output is streamed so runaway loops are stopped early instead of waiting for all 12,384 tokens, an answer cut off at the token limit is retried up to twice, and a loop that ran out of tokens or was aborted early is cut to one copy and marked. Pages are scheduled heaviest-first within a batch to overlap dense tables with short pages, without changing output order. The retry loop in `generate()` copies the schedule inside `generate_vllm`, mainly to record the number of retries: recheck it when upgrading `chandra-ocr`.
- **DO: Change the model revision, `chandra-ocr` and vLLM one at a time,** and run `make verify` after each. vLLM 0.17.0 is the version Chandra is tested with.
- **DO: Hold `PDFIUM_LOCK` around every pdfium call.** pdfium is not thread-safe.
- **DO: Keep one bad page or PDF from stopping a batch,** and keep it visible: a marker in the Markdown, an error in the manifest and exit code 1 from the client.
- **DO: Build only on GitHub Actions** (`make deploy`). `make test` and `make lint` run in CI.
- **DO: Keep the Replicate model private.** Datalab's license bars anyone who offers a product that competes with theirs, and a public OCR endpoint might count. The deploy workflow refuses to push to a model that isn't private. Joseph, 2026-12-26, verbatim: "Okay don't make it public."
- **DO: Pass on Chandra's license.** `MODEL_LICENSE` and the README's license section must stay: Datalab's terms require them of anyone hosting the model.
- **DO: Keep papers out of the repo.** `make verify` downloads the three on arXiv; the rest come from `PAPERS_DIR`.
- To remove or weaken a check in `tests/verify.py`, say so in the PR: `Removed check: <name> because <reason>; covered by <check or none>`.
