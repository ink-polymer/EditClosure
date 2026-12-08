# Reproducibility notes

## Evidence map

The scope of each command matters for comparing the output with the manuscript. An archive rescore checks metrics from saved predictions. A raw-input rerun reconstructs predictions from upstream inputs. Wall-clock measurements refer to the stages stated in each report.

| Paper evidence | Entry point and reference |
| --- | --- |
| DMR shared-read main results and rules × closure factorial | `reproduce.py dmr` rebuilds the MPNet features and heads, then predicts and scores. `rescore-dmr` recomputes the frozen comparisons, including the same-start INFORM/REFER arm. [Test report](../results/dmr-test.json) |
| DMR acquisition, zero read, random address and random value | `reproduce.py dmr --extended` uses the common frozen decoder. [Read-signal report](../results/dmr-information-controls.json) |
| DMR linear and bilinear GNNCoref | `dmr --extended` trains each head on the same official split. `rescore-dmr` checks all original intervals for both heads. The adaptation shares the masked graph, selected address, response, solver, and value materializer. [Linear](../results/gnncoref-linear.json) · [Bilinear](../results/gnncoref-bilinear.json) |
| Matching, feasibility, and version conflicts | `controlled` regenerates 1,536 programs and all 9,216 response branches. `dmr --extended` measures the DMR post-read stage at matching outputs. [Version contrasts](../results/version-conflicts.json) · [Certificate](../results/matching-certificate.json) · [DMR timing](../results/dmr-post-read-time.json) |
| Independent StateBench | `offline` rescores 500 saved terminal predictions and verifies exact equality with the routed reference. Raw-text routing, projection, and Qwen/NFSM runners are in `benchmarks/`; the GPU replay additionally needs the original routed inputs and model checkpoints. [StateBench cells](../results/statebench.json) · [Raw CPU costs](../results/statebench-raw-cpu-time.json) |
| Independent Boolean DAGs | `offline` reexecutes the synthetic programs with the fitted local gate table. The saved neural contrasts and CPU timing cover the original environment. The original neural runner needs the corresponding frozen encoder and updater checkpoints. [Neural contrasts](../results/dag-neural-controls.json) · [CPU timing](../results/dag-cpu-time.json) |
| Archived English, SGD, locked BiToD and Frames | [Paper table snapshots](../results/paper-tables.json) preserve their evidence status. The SGD noise runner accepts the official dataset as shown below. Original replay code for legacy conditions is provided where available and their frozen resources are required for end-to-end repetition. [BiToD diagnostic](../results/bitod-locked-diagnostics.json) · [Frames development](../results/frames-development.json) |
| Controlled acquisition and COPY attribution | `controlled` reruns both experiments at the original budgets, with the original statistical corrections. [Acquisition](../results/budget-stress.json) · [COPY attribution](../results/copy-controlled.json) |
| Theory and calibration | `offline` runs the exact-arithmetic verification suite. The empirical calibration report applies to the original held-out SGD audit. [Theory checks](../results/theory-exact.json) · [Calibration](../results/calibration.json) |

## Hardware and input boundaries

The standalone DMR workflow runs on CPU with two held-out panels and the original one-read budget. The archived GNNCoref adaptation conditions on an annotated reference graph. Its results are scoped to the matched masked-graph protocol. Frozen score fixtures preserve frame membership, comparison order, and within-dialogue pairing while using ordinal cluster labels. The fixtures contain no conversational text or original history addresses.

The StateBench GPU controls and the DAG neural controls originally used an NVIDIA A100 40 GB. The public package provides CPU replay and archived comparisons. Recreating those specific GPU measurements needs the frozen experiment bundles and checkpoints, which are outside this release. The archived English cohorts also require the original score rosters and reader artifacts. The snapshot of the paper tables supports checking the reported results for each condition.

For the original SGD noise experiment, check out the published dataset at `e852981ae34990f4358979625854259302feaa78`. Then run the following from the repository root.

```sh
python -m benchmarks.edit_closure_noisy_dialogue \
  --data .inputs/schema-guided-dialogue \
  --presence-aware --output runs/sgd-noise.json
```

The runner uses the public train, development, and test directories and the original one-read protocol. An extra dependency set is available as `requirements-structured.txt` for the historical StateBench tooling.

## Upstream sources

- [DMR-FastFood and GNNCoref](https://github.com/amazon-science/dialogue-meaning-representation/tree/f3d4247b175b89dfec304f189f9397bbe28626a4)
- [Pinned all-mpnet-base-v2 snapshot](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130)
- [Pinned StateBench dataset](https://huggingface.co/datasets/allenai/state-bench/tree/ceb0bbf5e992d2012432a82ef28a76c44ce908ef)
- [Pinned Schema-Guided Dialogue release](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78)
- [Microsoft Frames](https://github.com/Maluuba/Frames), [BiToD](https://github.com/HLTCHKUST/BiToD), [CrossWOZ](https://github.com/thu-coai/CrossWOZ), and [TripPy](https://aclanthology.org/2020.sigdial-1.4/)

Dataset and pretrained-model terms are maintained by their original publishers. The published Git tree uses an allowlist of experiment sources, derived research artifacts and synthetic fixtures.
