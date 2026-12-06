"""Read frozen reference scalars from SwanLab; never train, sample, or upload.

Run from the bundle root with SWANLAB_API_KEY injected into the process:
    python export_curves.py
Only numeric points, public run identities, and export provenance are retained.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path


TRAIN_KEYS = [
    "train/loss", "train/supervised_tokens", "train/input_tokens", "train/update",
    "time/step_seconds", "forward/loss_sum", "forward/loss_mean",
    "forward/token_count", "optimizer/grad_norm", "optimizer/clip_scale",
    "optimizer/learning_rate",
]
DEV_KEYS = [
    "dev/base_body", "dev/base_strict", "dev/input_tokens", "dev/lora_body",
    "dev/lora_strict", "dev/sampled_tokens",
]
BLIND_KEYS = [
    "blind/base_body", "blind/base_strict", "blind/lora_body", "blind/lora_strict",
]
AUTUMN_KEYS = ["base/net_active", "lora/net_active", "script/net_active"]
REL_TOL = 1e-9
ABS_TOL = 1e-12
UNITS = {
    "train/loss": "nats per supervised target token",
    "train/supervised_tokens": "tokens per update",
    "train/input_tokens": "tokens per update",
    "train/update": "optimizer updates (count)",
    "time/step_seconds": "seconds per update",
    "forward/loss_sum": "nats (summed target negative log likelihood)",
    "forward/loss_mean": "nats per supervised target token",
    "forward/token_count": "tokens per update",
    "optimizer/grad_norm": "L2 gradient norm (model-dependent units)",
    "optimizer/clip_scale": "dimensionless multiplier",
    "optimizer/learning_rate": "learning-rate coefficient",
    **{key: "fraction of items (0 to 1)" for key in DEV_KEYS + BLIND_KEYS
       if key.endswith(("_body", "_strict"))},
    "dev/input_tokens": "tokens (aggregate development evaluation)",
    "dev/sampled_tokens": "tokens (aggregate development evaluation)",
    **{key: "fractional net return difference (strategy minus benchmark); multiply by 100 for percentage points"
       for key in AUTUMN_KEYS},
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fetch(api, archive, keys, expected_steps):
    """Keep only original numeric points; discard server metadata and URLs."""
    identity = load_json(archive)
    path = identity["path"]
    run_id = path.rsplit("/", 1)[-1]
    started = utc_now()
    response = api.run(path).metrics(
        keys=keys, all=True, ignore_timestamp=False, x_axis="step",
    )
    finished = utc_now()
    points = []
    series_seen = set()
    for series in response["list"]:
        key = series["key"]
        if key not in keys or key in series_seen:
            raise ValueError(f"Unexpected or duplicate cloud series: {key}")
        series_seen.add(key)
        seen_steps = set()
        for point in series["metrics"]:
            step, value, timestamp = point["step"], point["value"], point["timestamp"]
            if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or int(step) != step:
                raise ValueError(f"Nonintegral step in {key}")
            step = int(step)
            if step in seen_steps:
                raise ValueError(f"Duplicate step {step} in {key}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Nonfinite or nonnumeric value in {key} at {step}")
            if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp <= 0:
                raise ValueError(f"Missing Unix-millisecond timestamp in {key} at {step}")
            seen_steps.add(step)
            points.append(dict(run_id=run_id, metric_key=key, step=step,
                               value=value, timestamp_ms=timestamp))
        if seen_steps != set(expected_steps):
            raise ValueError(f"Unexpected cloud steps for {key}: {sorted(seen_steps)}")
    if series_seen != set(keys):
        raise ValueError(f"Missing cloud series: {sorted(set(keys) - series_seen)}")
    points.sort(key=lambda point: (point["step"], keys.index(point["metric_key"])))
    return points, {
        "provider": "SwanLab cloud API",
        "run_id": run_id,
        "run_path": path,
        "run_url": identity["url"],
        "retrieval_started_utc": started,
        "retrieval_finished_utc": finished,
        "method": "swanlab.Api.run(path).metrics",
        "query": {"keys": keys, "all": True, "ignore_timestamp": False,
                  "x_axis": "step", "range_query": None},
        "filter": {"metric_type": "SCALAR", "metric_keys": keys,
                   "expected_steps": list(expected_steps)},
        "sampling": "none; full-resolution cloud CSV retrieved by the SDK",
        "timestamp_source": "original cloud point timestamp, Unix milliseconds; no local timestamps substituted",
        "point_count": len(points),
        "points_per_metric": {key: sum(point["metric_key"] == key for point in points) for key in keys},
        "units": {key: UNITS[key] for key in keys},
    }


def compare(points, expected):
    actual = {(point["step"], point["metric_key"]): point["value"] for point in points}
    if actual.keys() != expected.keys():
        raise ValueError("Cloud and local reference point identities differ")
    max_abs_error = 0.0
    for identity, value in expected.items():
        error = abs(actual[identity] - value)
        max_abs_error = max(max_abs_error, error)
        if not math.isclose(actual[identity], value, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            raise ValueError(f"Cloud/reference mismatch at {identity}: {actual[identity]} != {value}")
    return {"status": "passed", "compared_points": len(expected),
            "relative_tolerance": REL_TOL, "absolute_tolerance": ABS_TOL,
            "maximum_absolute_error": max_abs_error,
            "local_reference_role": "validation only; exported values and point timestamps are from the cloud"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("curves"))
    args = parser.parse_args()
    if not os.environ.get("SWANLAB_API_KEY"):
        parser.error("Inject SWANLAB_API_KEY into the environment; keys are never read from bundle files")
    from swanlab import Api

    api = Api(api_key=os.environ["SWANLAB_API_KEY"])
    training_dir = Path("examples/alpha-sft-27b-e1-run")
    blind_dir = Path("examples/blind-27b-base-e1")
    autumn_dir = Path("examples/alpha-active-autumn")
    steps_path = training_dir / "steps.jsonl"
    local_steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["step"] for row in local_steps] != list(range(1, 19)):
        raise ValueError("Expected the original 18 local optimizer updates")
    if any(set(row["metrics"]) != set(TRAIN_KEYS) for row in local_steps):
        raise ValueError("Expected all 11 original training metric keys at each update")
    training_expected = {(row["step"], key): row["metrics"][key] for row in local_steps for key in TRAIN_KEYS}
    dev_path = training_dir / "dev_report.json"
    dev = load_json(dev_path)
    dev_expected = {
        (18, f"dev/{model}_{kind}"): dev[model][kind] / dev["items"]
        for model in ("base", "lora") for kind in ("strict", "body")
    }
    dev_expected.update({(18, f"dev/{key}"): dev[key] for key in ("input_tokens", "sampled_tokens")})
    blind_path = blind_dir / "swanlab.json"
    blind_expected = {(0, key): value for key, value in load_json(blind_path)["verified_metrics"].items()}
    autumn_path = autumn_dir / "comparison.json"
    autumn = load_json(autumn_path)
    years = ["2022", "2023", "2024"]
    autumn_expected = {
        (step, key): autumn["years"][year][key.split("/")[0]]["net_active"]
        for step, year in enumerate(years) for key in AUTUMN_KEYS
    }
    specs = [
        ("training", training_dir / "swanlab.json", TRAIN_KEYS, range(1, 19), training_expected, steps_path),
        ("dev", training_dir / "swanlab.json", DEV_KEYS, [18], dev_expected, dev_path),
        ("blind", blind_path, BLIND_KEYS, [0], blind_expected, blind_path),
        ("autumn", autumn_dir / "swanlab.json", AUTUMN_KEYS, range(3), autumn_expected, autumn_path),
    ]
    datasets = []
    for name, archive, keys, expected_steps, expected, reference in specs:
        points, provenance = fetch(api, archive, keys, expected_steps)
        provenance["validation"] = {
            **compare(points, expected), "reference_file": reference.as_posix(),
            "reference_sha256": sha256(reference),
        }
        if name == "autumn":
            provenance["step_semantics"] = {str(step): year for step, year in enumerate(years)}
            provenance["interpretation"] = "Three independent autumn windows, not a cumulative portfolio or training curve"
        elif name == "dev":
            provenance["interpretation"] = "One aggregate development evaluation at optimizer update 18"
        elif name == "blind":
            provenance["interpretation"] = "One frozen aggregate blind evaluation; step 0 is an upload index, not a training update"
        else:
            provenance["interpretation"] = "Different minibatches per update; training loss is not a generalization score"
        datasets.append((name, keys, points, provenance))

    args.output.mkdir(parents=True, exist_ok=True)
    source = {
        "schema_version": 1,
        "exported_at_utc": utc_now(),
        "exporter": "export_curves.py",
        "exporter_sha256": sha256(Path(__file__)),
        "sdk": {"package": "swanlab", "version": version("swanlab")},
        "authentication": "SWANLAB_API_KEY supplied only through the process environment; credential not retained",
        "operations": "Read-only run lookup and full-resolution numeric scalar retrieval; no model calls, training, or cloud writes",
        "raw_point_schema": {"run_id": "public SwanLab run identifier", "metric_key": "original scalar key",
                             "step": "original integer cloud step", "value": "original finite numeric cloud value",
                             "timestamp_ms": "original Unix timestamp in milliseconds (UTC)"},
        "csv_schema": "Wide format: step, then original metric keys; autumn additionally has year. No smoothing, interpolation, rounding, or normalization.",
        "hash_algorithm": "SHA-256 over exact UTF-8 file bytes; source.json excludes itself to avoid a circular hash",
        "datasets": {},
    }
    for name, keys, points, provenance in datasets:
        raw_path = args.output / f"{name}.jsonl"
        raw_path.write_text("".join(json.dumps(point, ensure_ascii=False, allow_nan=False) + "\n" for point in points), encoding="utf-8")
        csv_path = args.output / f"{name}.csv"
        rows = {}
        for point in points:
            rows.setdefault(point["step"], {"step": point["step"]})[point["metric_key"]] = point["value"]
        fieldnames = ["step"] + (["year"] if name == "autumn" else []) + keys
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for step in sorted(rows):
                if name == "autumn":
                    rows[step]["year"] = years[step]
                writer.writerow(rows[step])
        provenance["files"] = {
            raw_path.name: {"sha256": sha256(raw_path), "rows": len(points), "schema": "raw_point_schema"},
            csv_path.name: {"sha256": sha256(csv_path), "rows": len(rows), "columns": fieldnames},
        }
        source["datasets"][name] = provenance
        print(f"{name}: {len(points)} cloud points, {len(rows)} CSV rows; reference validation passed")
    (args.output / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote sanitized cloud scalars and provenance to {args.output}")


if __name__ == "__main__":
    main()
