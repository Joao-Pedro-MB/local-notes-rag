# local-notes-rag

A command-line program that answers questions from a folder of Markdown notes, entirely on your own machine. It runs on the CPU, uses no provider API, and its only network use is downloading model weights from Hugging Face.

You build an Index of the folder once with `rag index`, then ask with `rag ask "..."`. The answer cites the notes it was drawn from.

## What it is

- **Hybrid retrieval.** Each Question is matched against the Chunks of your notes in two ways: keyword search with BM25 ([bm25s](https://github.com/xhluca/bm25s)) and vector search with an exact inner-product index ([FAISS](https://github.com/facebookresearch/faiss), `faiss-cpu`). The two rankings are fused with reciprocal rank fusion. Hybrid retrieval is opt-in (`--retrieval hybrid`); the default is vector search alone.
- **Answers with citations.** The best Chunks are put in a prompt and a local language model writes the answer from them. The answer is followed by a list of citations, one for each note section whose Chunks the model was given. The list is built by the program from those Chunks, not read from the answer.
- **Images.** Images in the notes become searchable too. Their text comes from captions and from the notes that reference them, or, with `rag index --describe-images`, from a description written by a local vision model.
- **Visible steps.** `--show-context` prints the retrieved Chunks with their scores, the exact prompt the model reads and the generation speed.

### Models

| Model | Used for | Notes |
| --- | --- | --- |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Embeddings (default): 384-dimension vectors. It also measures Chunk size, whichever embedding model is active. | Run with `transformers` and `torch` |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Embeddings (`--embedding-model qwen3`): 1024-dimension vectors. | Run with `transformers` and `torch` |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) (instruction-tuned, Q4_0 quantization-aware-trained GGUF) | Writes the answers. With its vision projector, describes images when `--describe-images` is given. | Run by llama.cpp through `llama-cpp-python`, on the CPU |

An Index records the embedding model that built it, and `rag ask` uses that same model for the Question. An Index cannot be searched with a different one.

## Requirements

- Linux with a C/C++ compiler and `cmake`. `llama-cpp-python` is published as source only, so installing it compiles llama.cpp. It is built with `GGML_NATIVE` (see `pyproject.toml`), which compiles for the CPU of the machine that builds it. A build is not portable to a different CPU.
- [`uv`](https://docs.astral.sh/uv/). It installs Python 3.13, which the project requires, and the dependencies.
- Disk space for the model weights, which the first run downloads (roughly 130 MB for bge-small, 1.2 GB for Qwen3, 3.2 GB for Gemma and 0.9 GB more for its vision projector; these sizes are those of the files in a Hugging Face cache, not figures from the code). The repository does not state how much memory a run needs; it was developed on a machine with 14 GB of RAM and no discrete GPU.
- PyTorch comes from the CPU-only package index (`pytorch-cpu` in `pyproject.toml`), so no CUDA libraries are downloaded.

It has been developed and run on Linux (x86-64). The lock file also resolves macOS (Apple silicon) and Windows wheels, but those have not been tried, and the tests do not run there: `tests/test_real_models.py` reads `/proc/cpuinfo` when pytest imports it.

## Install

```sh
git clone https://github.com/Joao-Pedro-MB/local-notes-rag.git
cd local-notes-rag
uv sync
```

The first `uv sync` compiles llama.cpp, which takes a while. The command-line program is then available as `uv run rag`, or as `.venv/bin/rag`.

## Usage

### Build the Index

```sh
uv run rag index
```

This reads the Notes folder, cuts every Document into Chunks, embeds them and saves the Index. By default the Notes folder is `~/Documents/Notes`, and the Index is saved in `.index/` at the root of this repository (git-ignored). Running it again re-embeds only the Documents that changed. The program refuses to save the Index inside the Notes folder, which it only reads.

| Option | Meaning |
| --- | --- |
| `--notes PATH` | The Notes folder (default `~/Documents/Notes`). |
| `--index-dir PATH` | Where to save the Index (default `.index/` in the repository). |
| `--embedding-model {bge-small,qwen3}` | The embedding model (default `bge-small`). |
| `--chunking {fixed,headings,heading-aware}` | `fixed` (default) cuts windows of 350 tokens that overlap by 50. `headings` and `heading-aware` are the same strategy: it cuts at headings, falls back to windows for a section longer than 350 tokens and merges a section shorter than 100 tokens into a neighbour. |
| `--describe-images` | Describe each image with the Gemma vision model. This is slow. |
| `--force` | Rebuild everything, even if no Document changed. |

Changing the embedding model or the chunking strategy rebuilds the whole Index.

```sh
uv run rag index --notes ~/my-notes --index-dir ~/my-notes-index
```

### Ask a Question

```sh
uv run rag ask "What did I write about attention?" --show-context
```

| Option | Meaning |
| --- | --- |
| `-k N` | How many Chunks to retrieve (default 5). |
| `--retrieval {embeddings,hybrid}` | `embeddings` (default) is vector search alone. `hybrid` fuses it with BM25 keyword search. |
| `--temperature T` | `0` (default) always picks the likeliest next token, so the same prompt gives the same answer. Higher values sample more freely. |
| `--show-context` | Also print the Context, the exact prompt, its size and the generation speed. |
| `--index-dir PATH` | Where the Index is (default `.index/` in the repository). |

An Index saved by a version of this program from before FAISS was used (it has `vectors.npy`, not `vectors.faiss`) is rebuilt by `rag index`. `rag ask` refuses it with a message that says so.

### The Notes folder

The Notes folder holds Markdown (`.md`), plain text (`.txt`), HTML (`.html`, `.htm`) and image files (`.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.svg`, `.bmp`). Markdown front matter is read as YAML, and Chunks are labelled with the title and the heading they sit under. Everything under a top-level `raw/` folder is labelled a Raw source and everything else a Wiki page. The folders `.git`, `.claude` and `_archive` and the top-level files `index.md` and `log.md` are skipped.

### First run

The first `rag index` downloads the embedding model and the first `rag ask` downloads Gemma. Weights go into the Hugging Face cache (`~/.cache/huggingface` unless you set `HF_HOME`), outside the repository. Qwen3 and the vision projector are downloaded only when you ask for them.

## How it works

```
Notes folder -> Documents -> Chunks -> vectors -> Index (saved to disk)

Question -> Query vector -> vector search (FAISS)  --+
                         -> BM25 keyword search   ---+--> fused ranking -> Context
                            (hybrid mode only)

Context + Question -> prompt -> Gemma -> answer + Citations
```

1. `rag index` loads the Documents, cuts each into Chunks, embeds every Chunk and saves the Index: `vectors.faiss`, `chunks.jsonl`, `documents.json`, `hashes.json` and `metadata.json` (and `vision_descriptions.json` when images were described).
2. `rag ask` embeds the Question and takes the Chunks whose vectors are closest. In hybrid mode it also ranks the Chunks with BM25 and fuses the two rankings by reciprocal rank fusion.
3. The best Chunks that fit the model's context window go into a prompt, which tells the model to answer only from them. The model answers, and each Chunk it was given is listed as a Citation.

Chunking, parsing the notes, the tokenizer for BM25 and rank fusion are plain code in this repository, where no library fitted. Embedding, BM25 and vector search use libraries.

```
src/rag/pipeline/   build_index and ask, the two operations the CLI and the tests share, and prompt construction
src/rag/adapters/   the model adapters: embedders, the generator, the image describer
src/rag/documents/  the corpus loader, image Document synthesis and the chunking strategies
src/rag/indexing/   Index storage, incremental update, vector search and BM25 search
src/rag/cli.py      the `rag` command
tests/              the tests; tests/fakes.py holds the fake models
```

Models reach the pipeline through ports (an embedder, a chunk tokenizer, a generator), so the pipeline never loads one itself, and the tests run it with fakes. [`GLOSSARY.md`](GLOSSARY.md) defines the vocabulary used in the code (Document, Chunk, Index, Question, Query, Context, Citation).

## Tests

```sh
uv run pytest            # the fast suite: models are faked, nothing is downloaded
uv run pytest -m slow    # loads the real models
```

The slow tests (`tests/test_real_models.py`) download and run the real models. Some of them run against the author's own Notes folder (`~/Documents/Notes`) or need an Index built beforehand in `.index/bge` and `.index/qwen3`, and they are skipped when those are not there. One is skipped on a CPU without AVX-VNNI.

## License

The code is MIT licensed; see [`LICENSE`](LICENSE). The model weights are not part of this repository and have their own licenses, which you accept when you download them.
