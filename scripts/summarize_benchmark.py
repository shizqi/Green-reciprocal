"""Recompute manuscript quality means from the bundled archived per-model records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("pco", "v2_CD_over_D", "HD_K_over_D")
METHODS = ("G3R", "GR")
DATASETS = ("ABC", "FAMOUS", "Thingi10K", "ALL_MODEL_WEIGHTED")


def summarize(folder):
    provenance = json.loads((folder/"provenance.json").read_text())
    for name, expected in provenance["artifacts"].items():
        actual = hashlib.sha256((folder/name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("Archived data hash mismatch: " + name)
    with (folder/"main_per_model.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 748 or len({r["job_id"] for r in rows}) != 748:
        raise ValueError("Expected 748 distinct archived observations")
    if {r["method"] for r in rows} != set(METHODS):
        raise ValueError("Expected G3R and GR observations")
    if any(int(r["samples_per_direction"]) != 200000 for r in rows):
        raise ValueError("Unexpected surface sample count")
    with (folder/"input_manifest.csv").open(newline="") as stream:
        inputs = list(csv.DictReader(stream))
    if len(inputs) != 374 or {r["case_id"] for r in inputs} != {r["case_id"] for r in rows}:
        raise ValueError("Input identities do not match the 374 compared clouds")
    model_sets = [{r["model_key"] for r in rows if r["method"] == method and r["condition"] == condition}
                  for method in METHODS for condition in ("clean", "noisy")]
    if any(s != model_sets[0] or len(s) != 187 for s in model_sets):
        raise ValueError("Methods/conditions must use the same 187 models")
    result = []
    for dataset in DATASETS:
        for condition in ("clean", "noisy"):
            for method in METHODS:
                selected = [r for r in rows if r["method"] == method and r["condition"] == condition
                            and (dataset == "ALL_MODEL_WEIGHTED" or r["dataset"] == dataset)]
                if len(selected) != len({r["model_key"] for r in selected}):
                    raise ValueError("Duplicate model observation")
                if len(selected) != dict(ABC=86, FAMOUS=10, Thingi10K=91, ALL_MODEL_WEIGHTED=187)[dataset]:
                    raise ValueError("Unexpected dataset size")
                if any(r["orientation_status"] != "ok" or r["v2_status"] != "ok" for r in selected):
                    raise ValueError("Incomplete archived primary observation")
                record = dict(dataset=dataset, condition=condition, method=method, models=len(selected))
                for metric in METRICS:
                    values = [float(r[metric]) for r in selected]
                    if not all(math.isfinite(x) for x in values):
                        raise ValueError("Nonfinite metric: " + metric)
                    record[metric + "_mean"] = statistics.mean(values)
                record["strict_status_failed"] = sum(r["strict_status"] != "ok" for r in selected)
                result.append(record)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Compare every mean/count with the archived summary")
    p.add_argument("--output", type=Path, help="Optional summary CSV path")
    a = p.parse_args()
    folder = ROOT/"benchmarks"
    records = summarize(folder)
    if a.check:
        key = lambda r: (r["dataset"], r["condition"], r["method"])
        with (folder/"archived_summary.csv").open(newline="") as stream:
            expected = {key(r): r for r in csv.DictReader(stream)}
        if set(expected) != {key(r) for r in records}:
            raise ValueError("Archived group keys do not match")
        for record in records:
            target = expected[key(record)]
            for metric in METRICS:
                name = metric + "_mean"
                if not math.isclose(record[name], float(target[name]), rel_tol=1e-12, abs_tol=1e-14):
                    raise ValueError(f"Summary mismatch: {key(record)}, {name}")
            for count in ("models", "strict_status_failed"):
                if record[count] != int(target[count]):
                    raise ValueError(f"Count mismatch: {key(record)}, {count}")
        print("Verified 16 groups, 48 quality means and all model/rejection counts.")
    for condition in ("clean", "noisy"):
        print(f"\n{condition}: model-weighted over 187 models")
        print("method      PCO (%)       CD / D       HD_K / D")
        for r in records:
            if r["dataset"] == "ALL_MODEL_WEIGHTED" and r["condition"] == condition:
                print(f"{r['method']:6s} {r['pco_mean']:12.4f} {r['v2_CD_over_D_mean']:12.8f} "
                      f"{r['HD_K_over_D_mean']:14.8f}")
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
