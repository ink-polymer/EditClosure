"""Run the EditClosure paper's portable reproductions from the repository root."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import file_digest
import json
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


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def check_assets():
    manifest = load(ROOT/"assets/manifest.json")
    for name, item in manifest.items():
        if digest(ROOT/name) != item["sha256"]:
            raise ValueError(f"Artifact checksum failed for {name}")
    print(f"Checked {len(manifest)} artifact digests", flush=True)


def offline(args):
    from benchmarks.edit_closure_dag_text import execute

    check_assets()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, str(ROOT/"theory_editclosure/verify.py"),
                    "--output", str(out/"theory.json")], cwd=ROOT, check=True)
    if load(out/"theory.json") != load(ROOT/"results/theory-exact.json"):
        raise ValueError("The finite exact-arithmetic checks changed")

    fixture = load(ROOT/"assets/dag.json.gz")
    calls, states = 0, 0
    for case in fixture["cases"]:
        trace, work = execute(case["context"], case["edits"], fixture["gates"])
        if ["".join(map(str, row)) for row in trace] != case["states"]:
            raise ValueError(f'DAG trace mismatch in {case["template"]}')
        calls += sum(work)
        states += len(trace)
    if (len(fixture["cases"]), states, calls) != (640, 82560, 247367):
        raise ValueError("Unexpected DAG roster size, trace length or gate count")
    summary = {"dag": {"trajectories": 640, "states": states, "gate_calls": calls}}

    rows = load(ROOT/"assets/statebench-paired.json.gz")
    exact = Counter()
    registers = Counter()
    for row in rows:
        gold = row["label"]
        for name, state in row["states"].items():
            exact[name] += int(state == gold)
            registers[name] += sum(a == b for a, b in zip(state, gold, strict=True))
        if row["states"]["projected"] != row["states"]["routed_nfsm"]:
            raise ValueError("The two routed states must agree on every example")
    expected_registers = {"projected": 8500, "routed_nfsm": 8500, "qwen_full": 2888,
                          "qwen_lora": 3048, "official_nfsm": 3318}
    if (len(rows) != 500 or len({r["source"] for r in rows}) != 151
            or dict(registers) != expected_registers
            or dict(exact) != {name: 500 if count == 8500 else 0
                              for name, count in expected_registers.items()}):
        raise ValueError("StateBench archived states did not reproduce the main table")
    summary["statebench_archived"] = {"programs": len(rows), "exact_states": dict(exact),
                                      "correct_registers": dict(registers)}
    write(out/"summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def run(module, *args):
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, env=env, check=True)


def compare(expected, observed, location=""):
    if isinstance(expected, dict):
        if expected.keys() != observed.keys():
            raise ValueError(f"Missing report keys at {location}")
        for key, value in expected.items():
            compare(value, observed[key], f"{location}/{key}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(expected, observed, strict=True)):
            compare(a, b, f"{location}/{i}")
    elif isinstance(expected, (int, float)):
        if abs(expected-observed) > 1e-8:
            raise ValueError(f"{location}: expected {expected}, saw {observed}")
    elif expected != observed:
        raise ValueError(f"Mismatch at {location}")


def rescore_dmr(args):
    from benchmarks import benchmark_edit_closure_dmr as bench
    from benchmarks import benchmark_edit_closure_dmr_gnncoref as linear
    from benchmarks import benchmark_edit_closure_dmr_gnncoref_interaction as interaction

    check_assets()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    paired = load(ROOT/"assets/dmr-paired.json.gz")
    for split, frames in paired["dmr"].items():
        reference = load(ROOT/f"results/dmr-{split}.json")
        with patch.object(bench, "FAMILY", reference["family"]):
            scored = {name: bench.paired([row for row in frames if name in row["slices"]])
                      for name in bench.SLICES}
        compare(reference["subgroups"], scored, split)
        write(out/f"dmr-{split}.json", scored)
        print(f"Reproduced DMR {split} paired contrasts", flush=True)

    for model in ("linear", "bilinear"):
        reference = load(ROOT/f"results/gnncoref-{model}.json")
        scored = {}
        if model == "linear":
            methods = linear.METHODS
            contrasts = {"gnncoref": {"candidate": 1, "gnncoref": -1}}
            panels = {name: [{**row, "scores": {"candidate": row["scores"]["editclosure"],
                                                "gnncoref": row["scores"]["gnncoref_linear"]}}
                             for row in rows] for name, rows in paired["gnn"].items()}
        else:
            methods, contrasts, panels = interaction.METHODS, interaction.CONTRASTS, paired["gnn"]
        with (patch.object(bench, "FAMILY", reference["family"]),
              patch.object(bench, "METHODS", methods),
              patch.object(bench, "CONTRASTS", contrasts)):
            for name, rows in panels.items():
                scored[name] = bench.paired(rows)
        compare(reference["panels"], scored, f"GNNCoref/{model}")
        write(out/f"gnncoref-{model}.json", scored)
        print(f"Reproduced GNNCoref {model} paired contrasts", flush=True)


def rescore_dmr_writeback(args):
    from benchmarks.edit_closure_dmr_writeback_replay import verify_table

    check_assets()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    fixture = load(ROOT / "assets/dmr-writeback-paired.json.gz")
    for name, data in fixture.items():
        filename = f"dmr-writeback-{name}.csv"
        count = verify_table(data["panels"], ROOT / "results" / filename, out / filename, data["split_column"])
        print(f"Reproduced {count} DMR writeback contrasts for {name}", flush=True)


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
    for relative, report, key in (
        ("versions/scores.json", "version-conflicts.json", "groups"),
        ("certificate/scores.json", "matching-certificate.json", "groups"),
        ("copy/copy-controlled-scores.json", "copy-controlled.json", "groups"),
        ("budget/scores.json", "budget-stress.json", "tables"),
    ):
        compare(load(ROOT/"results"/report)[key], load(out/relative)[key], relative)
    print("Reproduced the controlled experiment results. Timing varies by device.", flush=True)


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
    tasks = {"offline": offline, "rescore-dmr": rescore_dmr, "rescore-dmr-writeback": rescore_dmr_writeback,
             "controlled": controlled,
             "fetch-dmr": fetch_dmr, "dmr": raw_dmr}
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
