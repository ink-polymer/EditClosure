# Experiment commands and inputs

| Workflow | Entry point |
| --- | --- |
| Finite-channel read valuation and exact-arithmetic checks | `python reproduce.py theory --output runs/theory` |
| Synthetic overwrite, COPY, matching, and read-budget experiments | `python reproduce.py controlled --output runs/controlled` |
| DMR acquisition and public-rules × closure factorial | `python reproduce.py dmr --data .inputs/dmr --weights "$MPNET" --output runs/dmr` |
| DMR read-signal controls, post-read timing, and matched GNNCoref | Add `--extended` to the DMR command |
| Structured StateBench and Boolean DAG implementation | See the modules under `benchmarks/` and their `--help` options |

## Inputs

Run `python reproduce.py fetch-dmr --data .inputs/dmr` for the official DMR splits and frozen MPNet snapshot. Set `MPNET` to the snapshot directory shown in the [setup instructions](../README.md#dmr-fastfood). The DMR interface uses the query's public reference structure, earlier address metadata, and one paid response per eligible frame.

For the SGD noise experiment, check out the [pinned public dataset release](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) under `.inputs/schema-guided-dialogue` and run the following from the repository root.

~~~sh
mkdir -p runs
python -m benchmarks.edit_closure_noisy_dialogue \
  --data .inputs/schema-guided-dialogue \
  --presence-aware --output runs/sgd-noise.json
~~~

The historical replay sources are in `benchmarks/replays/`. Their local artifact paths remain under the ignored `benchmarks/results/` directory. Use the original archived checkout for replays that verify frozen source digests. Structured GPU tooling has an additional dependency set in `requirements-structured.txt`. Place fresh run outputs under `runs/` or a separate local directory.

## Upstream sources

- [DMR-FastFood and GNNCoref](https://github.com/amazon-science/dialogue-meaning-representation/tree/f3d4247b175b89dfec304f189f9397bbe28626a4)
- [Pinned all-mpnet-base-v2 snapshot](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130)
- [Pinned StateBench dataset](https://huggingface.co/datasets/allenai/state-bench/tree/ceb0bbf5e992d2012432a82ef28a76c44ce908ef)
- [Microsoft Frames](https://github.com/Maluuba/Frames), [BiToD](https://github.com/HLTCHKUST/BiToD), [CrossWOZ](https://github.com/thu-coai/CrossWOZ), and [TripPy](https://aclanthology.org/2020.sigdial-1.4/)
