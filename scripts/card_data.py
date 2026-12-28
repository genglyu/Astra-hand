"""Shared SI units and explicit, monotonic exposure / sensor timestamps."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "outputs/v3/magic/friction"
G = 9.81
COLORS = {
    "rail": "#b637d6",
    "a": "#e43538",
    "b": "#1474dc",
    "pad_a": "#f5b212",
    "pad_b": "#16b775",
}
LENGTHS = {"rail": 50.0, "a": 16.0, "b": 16.0, "pad_a": 16.0, "pad_b": 16.0}


class Invalid(ValueError):
    """Abort one measurement without changing its source data."""


def require(ok, why):
    if not ok:
        raise Invalid(why)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def write(path, cols):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(cols)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(zip(*(cols[k] for k in fields), strict=True))


def read(path):
    path = Path(path)
    require(path.is_file(), f"Missing {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        keys = next(rows, [])
        require(
            "time_s" in keys and len(keys) == len(set(keys)),
            f"{path.name}: expected unique columns and time_s",
        )
        try:
            data = np.array(list(rows), dtype=float)
        except ValueError as error:
            raise Invalid(f"{path.name}: incomplete or nonnumeric row") from error
    require(
        data.ndim == 2 and data.shape[1] == len(keys) and len(data) > 2,
        f"{path.name}: bad row count or width",
    )
    require(np.isfinite(data).all(), f"{path.name}: missing or nonfinite sample")
    result = dict(zip(keys, data.T, strict=True))
    require(
        (np.diff(result["time_s"]) > 0).all(), f"{path.name}: timestamps must increase"
    )
    return result


def needed(data, names):
    for name in names:
        require(name in data, f"Missing column {name}")
    return np.stack([data[name] for name in names], axis=-1)


def one(config, name, *, positive=False):
    require(name in config and config[name] is not None, f"Missing parameter {name}")
    value = float(config[name])
    require(
        np.isfinite(value) and (not positive or value > 0), f"Invalid parameter {name}"
    )
    return value
