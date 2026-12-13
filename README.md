# programmersRAG

Ask questions about a code base and preview edits to it with language models
that run on your own machine. The C++20 engine combines local embeddings,
probabilistic retrieval, context pruning, and an optional idle-time tuning
pipeline. A dependency-free web interface exposes the same engine as the CLI.

[Paper TL;DR](#paper-tldr) · [Installation](#installation) ·
[Development](#development-and-tests) · [Repository guide](#repository-guide)

## Paper TL;DR

**How much code should a small local model see, and how can that decision be
measured?** The [draft paper, *Density, Probability and Order in Local Code
Retrieval*](draft.pdf) studies this question over one source repository. It
connects four decisions: which functions belong together, when retrieval should
stop, which context to remove, and how to execute the work reproducibly.
[Paper source and proofs](main.tex).

### From repository to answer

1. **Group related code.** Parse files into functions, types, macros, and other
   units; embed them locally; centre and reduce the embeddings; then find groups
   with directional kernel density estimation and mean shift. A neighbourhood
   limit on concentration prevents the groups from collapsing into singletons.
2. **Retrieve with an explicit threshold.** Convert similarity scores into
   estimated relevance probabilities and trace through call-graph and density
   neighbours. The default threshold is `tau = 0.25`. When no seed qualifies,
   the [implementation](src/retrieve/trace.cpp) can retain the best unit and flag the result as low
   confidence; this is not a guaranteed precision floor.
3. **Prune context before generation.** Recursive context quality discounts
   irrelevant and redundant code and accounts for prompt overhead. The engine
   prunes whole units, adds dependency skeletons, and respects a token budget.
4. **Control execution and edits.** Parallel work uses cache-sized blocks with
   ordered admission and commit. Proposed edits must resolve uniquely, pass
   syntax checks, and be explicitly applied after preview.

These mechanisms are described in the [design](docs/DESIGN.md) and implemented
under [src/](src/).

```mermaid
flowchart TD
    Code[Source files] --> Units[Parse code units]
    Units --> Groups[Local embeddings and density groups]
    Units --> Graph[Call graph]
    Question[Question] --> Scores[Score and calibrate relevance]
    Groups --> Scores
    Scores --> Trace[Trace qualifying neighbours]
    Groups --> Trace
    Graph --> Trace
    Trace --> Context[Prune context to the token budget]
    Context --> Model[Local language model]
    Model --> Answer[Answer with code context]
    Model --> Preview[Edit preview for approval]
```

### What the recorded experiments show

The evaluation uses a mimalloc fork: **45 C files and 2,326 code units**, on one
CPU-only laptop. It uses Qwen3-Embedding-0.6B and Qwen2.5-Coder-0.5B-Instruct.
The main retrieval comparison has 57 test questions; the context-rot experiment
has only six. These are preliminary results from the checked-in
[experiment snapshots](results/), not a broad benchmark claim.

| Question | Observed result | Evidence |
|---|---|---|
| Do density groups capture code structure? | **35.8%** of call edges stay within a group, versus **4.9%** after random assignment with the same group sizes. | [E3: groups](results/e3_groups.json) |
| Does a probability threshold improve the retrieval tradeoff? | At `tau = 0.25`, the trace uses about **225 tokens** with **0.25 recall / 0.24 precision**. Top-10 reaches **0.72 recall** using about **2,056 tokens**. Graph edges did not measurably help at this threshold. | [E1: retrieval](results/e1_retrieval.json) |
| Does pruning help? | Mean trace context shrinks from **647 to 393 tokens**. The rot index correlates with increased answer loss (`rho = 0.36`), but pruning does **not** demonstrate a loss improvement in this six-question sample. | [E4: context rot](results/e4_context_rot.json) |
| Is parallel execution reproducible? | **Zero admission or commit order violations in 6,168 checked runs.** Results are deterministic across thread counts for fixed blocking. Scan means and standard deviations can differ across block sizes; scores and several other outputs remain identical across sizes. | [E5: execution](results/e5_execution.json) |
| Should the fine-tuned model replace the original? | The candidate improves domain loss but substantially worsens general-text loss, so the promotion gate **rejects it**. | [E6: tuning](results/e6_tuning.json) |
| Are model-generated edits ready? | The corrected matcher refuses ambiguous unit names, but the evaluated 0.5B model produces **no edits equal to the intended target**. Matcher reliability and model editing ability are separate limits. | [E7a: corrected matcher](results/e7a_matching.json), [E7: model edits](results/e7_edits.json) |

### Local adaptation has a promotion gate

Fine-tuning is optional and off by default. While the machine is idle and on
mains power, it trains selected model blocks on repository examples, then
quantises the candidate. Promotion requires an improvement on held-out domain
examples, bounded degradation on general text, and acceptable quantisation
error. Activity interrupts tuning; a promoted model retains a rollback copy.
[Design](docs/DESIGN.md) · [Recorded rejection](results/e6_tuning.json).

```mermaid
flowchart TD
    Eligible{"Tuning enabled, idle and on mains power?"} -->|Yes| Train[Train candidate on repository examples]
    Eligible -->|No| Keep[Keep serving current model]
    Train --> Candidate[Quantise candidate]
    Train -->|User activity| Keep
    Candidate --> Domain[Evaluate held-out domain loss]
    Candidate --> General[Check general text and quantisation loss]
    Domain --> Gate{"All promotion checks pass?"}
    General --> Gate
    Gate -->|Yes| Promote[Promote and retain rollback copy]
    Gate -->|No| Keep
```

The current evidence supports useful grouping, controlled context sizes,
reproducible execution, and rejection of a harmful fine-tune. Retrieval recall,
the small evaluation sets, and the small model's editing ability remain the
main limitations. See the [paper](main.tex) for assumptions, proofs, negative
results, and planned work.

## Requirements

| | Windows | Linux / macOS |
|---|---|---|
| Compiler | Visual Studio 2022 or newer with the "Desktop development with C++" workload | GCC 11+ or Clang 15+ |
| Build tools | CMake 3.24+, Ninja; the wrapper can use Visual Studio's Ninja | CMake 3.24+, Ninja |
| Other | Git, curl | Git, curl |
| Disk for model-backed use | About 10 GB, including models and build output | Same |
| Memory | 8 GB minimum, 16 GB recommended | Same |

The default x86-64 build uses AVX2. No GPU is required. Development and frontend
tests additionally need **Node.js 22+**. The `core` preset builds without
llama.cpp and requires no model downloads; it is the quickest way to work on
the code.

## Installation

Clone the consolidated `main` branch:

```sh
git clone --branch main https://github.com/mokshshah18/programmersRAG.git
cd programmersRAG
```

### 1. Download models and build

Linux / macOS:

```sh
./scripts/download-models.sh
./scripts/build.sh
cp prag.example.json prag.json
```

Windows, from Command Prompt:

```bat
powershell -ExecutionPolicy Bypass -File scripts\download-models.ps1
scripts\build.bat
copy prag.example.json prag.json
```

The model scripts download about 3.5 GB into `models/`. Add `--large` on
Linux/macOS or `-Large` on Windows to also fetch the 1.5B chat model, then set
`models.chat` in `prag.json` to its path to use it. The first build fetches
pinned dependencies and compiles llama.cpp.

### 2. Choose your code base

The example settings index this checkout's **`src/` directory**, so the paths
exist immediately after cloning. Change `corpus.roots` in `prag.json` to index
your own project. Paths are relative to the settings file or absolute. Local
settings, downloaded models, and runtime indexes are ignored by Git.

The executable is `build/release/src/cli/prag` (`prag.exe` on Windows). The
commands below assume it is on your `PATH`, or that you substitute its full
path. Run them from the repository root so the default `prag.json` is found.

## Running

Check the installation, build the index, and start the web interface:

```sh
prag doctor
prag index
prag serve
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The first index embeds every
unit; later runs reuse unchanged embeddings. You can also ask from the CLI:

```sh
prag ask "How does the engine decide which code belongs in a query's context?"
prag ask --edit "Add a comment explaining how corpus_roots resolves relative paths"
```

Edit answers are previews. Apply them from the web interface or with
`prag edit <file-with-edit-blocks> --yes`.

| Command | Purpose |
|---|---|
| `prag find-files` | List files selected by the corpus settings |
| `prag groups` | Inspect groups of similar code units |
| `prag calibrate` | Re-estimate relevance calibration |
| `prag tune status\|on\|off\|run` | Inspect or control local fine-tuning |
| `prag models` | List configured model paths |

All commands accept `--settings <file>`; the default is `prag.json` in the
current directory.

## Development and tests

Run the C++ and frontend suites together, without downloading models:

```sh
./scripts/test.sh core
```

On Windows:

```bat
scripts\test.bat core
```

The test wrappers configure and build the selected preset, run CTest, then run
the frontend suite. Their default is `core`. Build wrappers default to
`release`; both accept `core`, `release`, or `debug`.

| Task | Command from the repository root |
|---|---|
| Build only | `./scripts/build.sh core --parallel 2` or `scripts\build.bat core --parallel 2` |
| Rerun configured C++ tests | `ctest --preset core` |
| Run frontend tests only | `node frontend/dev/test.js` |
| Develop the UI against a mock API | `npm --prefix frontend run mock` |
| Run tests with llama.cpp enabled | `./scripts/test.sh release` or `scripts\test.bat release` |

The frontend needs no `npm install` or bundling step. Tests that require model
files or the separate mimalloc demo corpus skip when those inputs are absent;
a core suite pass does not validate real-model inference or the paper's
experiments. See [the design guide](docs/DESIGN.md#3-building-and-testing) for
module builds and [the experiment guide](docs/EXPERIMENTS.md) for corpus setup.

## Repository guide

| Path | Contents |
|---|---|
| [src/](src/) | C++ engine, CLI, HTTP server, and module tests |
| [frontend/](frontend/) | Web UI, mock API, and dependency-free Node tests |
| [bench/](bench/) | Experiment drivers |
| [docs/DESIGN.md](docs/DESIGN.md) | Architecture and module contracts |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Experiment protocols and reproduction setup |
| [main.tex](main.tex), [refs.bib](refs.bib), [draft.pdf](draft.pdf) | Paper source, bibliography, and draft |
| [notes/](notes/) | Research notes and source records |
| [results/](results/) | Recorded experiment snapshots used by the draft |

Fresh benchmark runs write to the ignored `paper/results/` directory by
default. The tracked `results/` snapshots are preserved separately so rerunning
an experiment does not overwrite the paper's recorded evidence.

## Troubleshooting

- **Windows path-length errors:** clone into a short directory such as
  `C:\src\programmersRAG`.
- **`prag doctor` reports that llama.cpp is unavailable:** use the `release`
  preset for model-backed inference; `core` intentionally builds without it.
- **No source files found:** check `corpus.roots` and run `prag find-files`.
  The mimalloc demo is optional and is not included in the checkout.
- **Downloads fail with a certificate revocation error:** the Windows download
  script passes `--ssl-revoke-best-effort`; also check your proxy settings.
- **Port 8000 is in use:** change `server.port` in `prag.json`.
