#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MODEL_NAME="${MODEL_NAME:-Qwen3-8B}"
EVAL_RUN_DIR="${OUTPUT_DIR:-$root/outputs/spider-agent-lite_sqlite_react_thinking${ENABLE_THINKING:-true}_${MODEL_NAME//\//_}_temp${TEMPERATURE:-0.6}_${RUN_ID:-run01}}"

if [[ $# -gt 1 || ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [RUN_DIR]"
    echo "RUN_DIR contains config.json, summary.json and predictions/."
    if [[ $# -gt 1 ]]; then exit 2; fi
    exit 0
fi

run_dir=$(cd "${1:-$EVAL_RUN_DIR}" && pwd)
suite="$root/spider2-lite/evaluation_suite"
python_bin="${PYTHON_BIN:-$root/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python; fi

if [[ ! -f "$run_dir/summary.json" || ! -d "$run_dir/predictions" ]]; then
    echo "Expected a completed SQLite run with summary.json and predictions/ in $run_dir" >&2
    exit 1
fi

# evaluate.py writes log.txt in its working directory.
mkdir -p "$run_dir/evaluation"
cd "$run_dir/evaluation"
"$python_bin" - "$run_dir" "$suite" <<'PY'
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

run, suite = map(Path, sys.argv[1:])
summary = json.loads((run / "summary.json").read_text())
selected = summary["selected"]
ids = set(json.loads((run / "config.json").read_text())["ids"])
failed = set(summary["failed_ids"])
if len(ids) != selected or not failed <= ids:
    raise ValueError("Inconsistent task IDs in config.json and summary.json")
submitted = set()
passed = set()
# Evaluate only this batch's successful submissions, including for older runs
# that accidentally published failed tasks or have stale prediction files.
with tempfile.TemporaryDirectory(dir=run / "evaluation") as tmp:
    clean = Path(tmp) / "predictions"
    clean.mkdir()
    for path in (run / "predictions").glob("*.csv"):
        if path.stem in ids - failed and not path.is_symlink() and path.is_file():
            shutil.copyfile(path, clean / path.name)
            submitted.add(path.stem)
    correct_ids = run / "predictions-ids.csv"
    if submitted:
        subprocess.run([sys.executable, suite / "evaluate.py", "--mode", "exec_result",
                        "--result_dir", clean, "--gold_dir", suite / "gold"], check=True)
        (clean.parent / "predictions-ids.csv").replace(correct_ids)
        with correct_ids.open(newline="") as stream:
            passed = {row["instance_id"].removeprefix("sf_")
                      for row in csv.DictReader(stream)} & submitted
    else:
        correct_ids.write_text("instance_id\n")
correct = len(passed)
report = {
    "run": run.name,
    "selected": selected,
    "predicted": len(submitted),
    "missing": selected - len(submitted),
    "correct": correct,
    "prediction_coverage": len(submitted) / selected if selected else None,
    "accuracy_all_selected": correct / selected if selected else None,
    "accuracy_submitted": correct / len(submitted) if submitted else None,
}
report_path = run / "evaluation" / "metrics.json"
# Keep labels out of inference artifacts. Older runs may lack task metrics.
if "termination_counts" in summary:
    details = run / "analysis" / "tasks.csv"
    with details.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != selected or {row["instance_id"] for row in rows} != ids:
        raise ValueError("Task metrics and evaluation IDs differ")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                     dir=report_path.parent, delete=False) as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=[*rows[0], "submitted", "correct"])
            writer.writeheader()
            for row in rows:
                ident = row["instance_id"]
                writer.writerow(dict(row, submitted=int(ident in submitted), correct=int(ident in passed)))
    Path(stream.name).replace(report_path.with_name("tasks.csv"))
with tempfile.NamedTemporaryFile(mode="w", dir=report_path.parent, delete=False) as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
Path(stream.name).replace(report_path)
print(f"Saved evaluation report: {report_path}")
print(f"SQLite predictions: {len(submitted)}/{selected}")
if selected:
    print(f"SQLite accuracy (all selected tasks): {correct}/{selected} = {correct / selected:.2%}")
PY
