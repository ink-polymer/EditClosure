# EditClosure

EditClosure tracks the write identities of snapshot copies, selects historical reads by their expected terminal value, and resolves shared addresses through a feasible joint plan.

## Setup

Use Python 3.11–3.13. On Linux, a CPU-only PyTorch wheel is available from the [PyTorch CPU index](https://download.pytorch.org/whl/cpu).

~~~sh
git clone https://github.com/ink-polymer/EditClosure.git
cd EditClosure
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## Run from source

~~~sh
python -m pytest -q benchmarks/tests
python reproduce.py theory --output runs/theory
python reproduce.py controlled --output runs/controlled
~~~

The theory command checks finite cases using exact arithmetic. The controlled runner generates synthetic overwrite and COPY inputs, then runs the decoding, matching, and read-budget comparisons. Both commands require a fresh output directory.

## DMR-FastFood

~~~sh
python reproduce.py fetch-dmr --data .inputs/dmr
MPNET=.inputs/dmr/e8c3b32edf5434bc2275fc9bab85f82640a19130
python reproduce.py dmr --data .inputs/dmr --weights "$MPNET" --output runs/dmr --extended
~~~

The downloader verifies the pinned official data and MPNet snapshot. The runner fits on the training split and evaluates the development and test splits with a fixed historical-read budget. The optional extended mode adds read-signal controls, decoder timing, and matched GNNCoref baselines. Pass `--cache-dir .inputs/dmr/features` to reuse the verified feature cache.

The implementation and experiment runners are under `benchmarks/` and `experiments/`. The finite-channel read-value routines are under `theory_editclosure/`. See the [input and dependency notes](docs/reproducibility.md) to run the individual benchmark modules.

The MIT license covers this project's code. Datasets and model weights retain their upstream terms.
