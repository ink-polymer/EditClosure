# EditClosure

Reproduction code for *EditClosure: Closed Incremental Updates under Fixed Read Budgets*. The method retains the historical identities of snapshot copies, selects a historical read for expected terminal exact match, and resolves shared addresses through a feasible joint plan.

The DMR-FastFood evaluation uses supplied reference graphs, frozen MPNet, and one paid read per frame. On the test split, terminal gain improves joint COPY-state accuracy over recency by **2.52 percentage points** (adjusted 95% interval **[0.45, 4.98]**), and closed decoding improves exact source address accuracy over independent slots by **2.63 points** (**[0.60, 5.53]**). The locked plan ties on the three test metrics. The EC² comparison for read selection remains unresolved. On the structured DAG suite, the closed queue makes **247,367** gate calls versus **477,127** for descendant recomputation at equal output. A matching certificate gives an equal-output **3.10×** solver speedup on the controlled version-conflict workload.

The predicted-reference DMR replay uses 2,872 scored frames from three dialogue-disjoint folds of the original training split. At identical fixed double-read paths under 25% replacement, name-preserving writeback gains **5.43 pp [4.07, 6.93]** in joint COPY-state accuracy over the frozen decoder. The source type and exact-address intervals include zero. The released score fixture also supports the scope, paired-report, and ordered-name ablations.

## Run locally

Python 3.11–3.13 is supported by the dependency pins. The CPU release was checked with Python 3.13 and PyTorch 2.7.1 on macOS ARM64. On Linux, a CPU-only PyTorch wheel can be installed first from the [PyTorch CPU index](https://download.pytorch.org/whl/cpu).

```sh
git clone https://github.com/ink-polymer/EditClosure.git
cd EditClosure
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python -m pytest -q benchmarks/tests
python reproduce.py offline --output runs/offline
python reproduce.py rescore-dmr --output runs/paired-dmr
python reproduce.py rescore-dmr-writeback --output runs/dmr-writeback
python reproduce.py controlled --output runs/controlled
```

Commands write to a new output directory. The offline commands need no data downloads or GPU after dependency installation.

| Command | What it checks |
| --- | --- |
| `offline` | Exact-rational proof checks, all 82,560 DAG states from synthetic input text, gate work, and terminal/register scores on all 500 archived StateBench predictions |
| `rescore-dmr` | Both official DMR panels and both matched GNNCoref comparisons from de-identified paired scores with the original dialogue clusters, bootstrap draws, adjustment families, and statistical tail guards |
| `rescore-dmr-writeback` | The predicted-reference writer, budget, and component comparisons. Recomputes all 1,872 paired estimates, dialogue-cluster interval enclosures, and verdicts from anonymized scores. The training-fold and calibration panels have 2,872 and 933 frames. |
| `controlled` | Regenerates all controlled overwrite and COPY programs, reruns matching with its certificate, and reruns the fixed-vs-adaptive budget study. Accuracy and interval checks use the frozen results. Live timings depend on the host |

## DMR from official inputs

```sh
python reproduce.py fetch-dmr --data .inputs/dmr
MPNET=.inputs/dmr/e8c3b32edf5434bc2275fc9bab85f82640a19130
python reproduce.py dmr --data .inputs/dmr --weights "$MPNET" --output runs/dmr --extended
```

The downloader pins the upstream DMR-FastFood revision and validates the three SHA-256 digests. It also fetches and verifies the frozen MPNet files. The DMR runner fits the original heads on the official training split, locks and evaluates both held-out panels, and computes the original paired intervals. The `--extended` run also executes the read-signal controls, equal-output timing, and the train-only linear and bilinear GNNCoref adaptations. Omit `--extended` for the core one-read experiment. Use `--cache-dir .inputs/dmr/features` to reuse verified MPNet features across runs.

For dependencies, paper table coverage, and historical hardware requirements, see [Reproducibility notes](docs/reproducibility.md). The [results](results/) directory includes original numbers with uncertainty and the [asset manifest](assets/manifest.json) records provenance and SHA-256 digests. The `benchmarks/` tree includes the original runners and their dependency code.

The MIT license covers the project code. Upstream datasets and weights retain their own terms. The repository contains synthetic DAG programs, derived score fixtures, and aggregate results. See [upstream sources](docs/reproducibility.md#upstream-sources).
