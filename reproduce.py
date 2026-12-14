"""Run EditClosure checks and experiments from source."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
DMR_REVISION = "f3d4247b175b89dfec304f189f9397bbe28626a4"
DMR_SHA256 = {
    "train": "8191e1a714dceadffffee1f766f475bcd040438fe83c24ce90f4563d1395ebe9",
    "dev": "e4664a656caf1d45079e89c2d3e8419dc5f609c5b8461da09d88d5e6f9e575b2",
    "test": "e23989fa03db7bfab4281a1cdd1caad824ffa44c63f4d513d231a4e885ef3aba",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def theory(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        [sys.executable, str(ROOT / "theory_editclosure/verify.py"),
         "--output", str(out / "theory.json")],
        cwd=ROOT,
        check=True,
    )


def run(module, *args):
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, env=env, check=True)


def controlled(args):
    from benchmarks import benchmark_edit_closure_budget_stress as budget

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run("benchmarks.benchmark_edit_closure_version_conflicts", "--output", out/"versions")
    run("benchmarks.audit_edit_closure_matching_certificate", "--archive", out/"versions",
        "--output", out/"certificate")
    run("benchmarks.benchmark_edit_closure_copy_attribution", "--output", out/"copy")
    (out/"budget").mkdir()
    with patch.object(budget, "ROOT", out/"budget"):
        budget.main()
    print(f"Controlled experiment outputs: {out}", flush=True)


def fetch_dmr(args):
    from huggingface_hub import snapshot_download
    from benchmarks.edit_closure_mpnet_snapshot import FILES, MODEL_REVISION, verified_snapshot

    data = args.data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    prefix = ("https://raw.githubusercontent.com/amazon-science/"
              f"dialogue-meaning-representation/{DMR_REVISION}/dataset/dmr-fastfood")
    for split, expected in DMR_SHA256.items():
        target = data/f"{split}.json"
        if not target.exists():
            with NamedTemporaryFile(dir=data, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    with urlopen(f"{prefix}/{split}.json", timeout=90) as response:
                        shutil.copyfileobj(response, stream)
                    stream.flush()
                    if digest(temp) != expected:
                        raise ValueError(f"Downloaded DMR {split} fails its SHA-256 check")
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        if digest(target) != expected:
            raise ValueError(f"Incorrect DMR {split} file at {target}")
        print(f"Verified {target.name}", flush=True)
    saved = snapshot_download(repo_id="sentence-transformers/all-mpnet-base-v2",
                              revision=MODEL_REVISION, allow_patterns=list(FILES),
                              local_dir=data/MODEL_REVISION)
    with verified_snapshot(saved):
        print(f"Verified original MPNet snapshot at {saved}", flush=True)


def raw_dmr(args):
    data, out = args.data.resolve(), args.output.resolve()
    weights = args.weights.resolve()
    for split, expected in DMR_SHA256.items():
        if digest(data/f"{split}.json") != expected:
            raise ValueError(f"Incorrect DMR {split}.json in {data}")
    out.mkdir(parents=True, exist_ok=False)
    heads, fit = out/"heads.joblib", out/"fit.json"
    dev, test = out/"dmr", out/"dmr/test-replication"
    cache = args.cache_dir.resolve() if args.cache_dir else out
    dev_cache, test_cache = cache/"mpnet-dev.npz", cache/"mpnet-test.npz"
    shared = ("--train", data/"train.json", "--heads", heads, "--fit", fit, "--weights", weights)
    splits = ("--dev", data/"dev.json", "--test", data/"test.json")
    base = "benchmarks.benchmark_edit_closure_dmr"
    replica = "benchmarks.replay_edit_closure_dmr_test"
    run(base, "fit-model", *shared, *splits, "--cache", dev_cache, "--output", dev)
    for stage in ("lock", "predict", "score"):
        run(base, stage, *shared, *splits, "--cache", dev_cache, "--output", dev)
    run("benchmarks.edit_closure_dmr_native", "--train", data/"train.json", "--dev", data/"test.json",
        "--weights", weights, "--cache", test_cache)
    for stage in ("lock", "predict", "score"):
        run(replica, stage, *shared, "--dev", data/"test.json", "--test", data/"dev.json",
            "--cache", test_cache, "--output", test, "--primary", dev)
    run(replica, "primary-adjusted", "--output", test, "--primary", dev)
    if args.extended:
        matched = (*shared, *splits, "--dev-cache", dev_cache, "--test-cache", test_cache, "--archive", dev)
        run("benchmarks.audit_edit_closure_dmr_read_signal", *matched, "--output", out/"read-signal")
        run("benchmarks.benchmark_edit_closure_dmr_decode_cost", *matched, "--output", out/"post-read-cost")
        for phase in ("fit", "score"):
            run("benchmarks.benchmark_edit_closure_dmr_gnncoref", phase, *matched, "--output", out/"gnn-linear")
        for phase in ("fit", "score"):
            run("benchmarks.benchmark_edit_closure_dmr_gnncoref_interaction", phase, *matched,
                "--linear-archive", out/"gnn-linear", "--output", out/"gnn-bilinear")


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    tasks = {
        "theory": theory,
        "controlled": controlled,
        "fetch-dmr": fetch_dmr,
        "dmr": raw_dmr,
    }
    for name, task in tasks.items():
        mode = modes.add_parser(name)
        mode.set_defaults(task=task)
        if name != "fetch-dmr":
            mode.add_argument("--output", type=Path, required=True)
        if name in ("fetch-dmr", "dmr"):
            mode.add_argument("--data", type=Path, required=True)
        if name == "dmr":
            mode.add_argument("--weights", type=Path, required=True)
            mode.add_argument("--cache-dir", type=Path, help="Optional reusable, digest-checked MPNet feature cache")
            mode.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    args.task(args)


if __name__ == "__main__":
    main()
