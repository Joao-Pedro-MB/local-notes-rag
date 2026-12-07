# local-notes-rag

A fully local RAG system over the user's Notes (`~/Documents/Notes` by default, read-only). Retrieval is FAISS vector search; `--retrieval hybrid` adds bm25s keyword search, fused by reciprocal rank fusion. Prefer a well-maintained library to hand-written code where one fits, but keep the pipeline's steps visible (`--show-context` prints the Context, the exact prompt and the timings).

## Constraints

- **Local, CPU-only.** No provider APIs, no GPU: there is no provider API access and no discrete GPU, so every model runs on the CPU, which is why the answering model is small and few Chunks go in the prompt. torch comes from the CPU index; llama-cpp-python compiles from source (see the comments in `pyproject.toml`).
- **Libraries where they fit, plain code where none does.** BM25 is bm25s (with the project's own tokenizer) and vector storage and search are FAISS (`IndexFlatIP`, saved as `vectors.faiss`). Chunking, Markdown/HTML/front-matter parsing and rank fusion are plain code, because no library gives their exact behaviour.

## Vocabulary

Read `GLOSSARY.md` before naming anything. Use its terms (Chunk, Context, Citation, Question vs Query, ...) in code, tests and messages, never the synonyms it lists under _Avoid_.

## Layout

- `src/rag/pipeline/`: `build_index` and `ask`, the two operations the CLI and tests share, and prompt construction. Models arrive through ports (Embedder, chunk tokenizer, Generator); pipeline never loads one itself.
- `src/rag/adapters/`: concrete model adapters (Embedder, Generator, ImageDescriber).
- `src/rag/documents/`: corpus loader, image document synthesis, and chunking strategies.
- `src/rag/indexing/`: Index storage, incremental diffing/updating, FAISS vector search, and BM25 search.
- `tests/fakes.py`: test adapters for those ports.
- `.scratch/`: git-ignored working notes.

## Commands

- `uv run pytest`: fast suite, models faked. `uv run pytest -m slow` loads real models (`tests/test_real_models.py`).
- `uv run rag index` / `uv run rag ask "..." --show-context`. The Index lands in `.index/`.

## Conventions

- Tests first for deterministic parts; exercise the Pipeline through fakes, so no test downloads a model.
- Chunk size is always counted with bge-small's tokenizer, whichever embedding model is active.
- The Index records its embedding model id and refuses queries from a different one.
- Commit only when the user asks.
