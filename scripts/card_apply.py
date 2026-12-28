"""Dry-run the rise with selected, provenance-labelled friction measurements.

Reads one kinetic estimate or a condition-matched group per contact pair.
No motor connection. No changes to the standard demos.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from card_data import Invalid, require, save
from magic_record import physical
from magic_rise import perform


def input_value(path, interface, default):
    if path is None:
        return {"origin": "assumption", "mu": default, "interface": interface}
    r = json.loads(path.read_text())
    if "groups" in r:
        groups = [g for g in r["groups"] if g["condition"]["interface"] == interface]
        require(len(groups) == 1, "Select a single condition for " + interface)
        item = groups[0]
        cfg = item["condition"]
        require("mu_kinetic" in item, "No valid constant-speed measurement in group")
        mu = item["mu_kinetic"]["median"]
        source = {"summary": item["mu_kinetic"]}
    else:
        cfg = r.get("config", {})
        require(
            cfg.get("interface") == interface and r.get("status") == "ok",
            f"{interface}: need an accepted kinetic measurement for this pair",
        )
        mu = r["mu_kinetic"]
        source = {
            k: r[k]
            for k in ("speed_mm_s", "steady_ms", "normal_n", "mu_static")
            if k in r
        }
    require(np.isfinite(mu) and mu > 0, "Friction must be positive and finite")
    require(
        cfg.get("origin") in ("measured", "synthetic", "simulation"),
        "Unknown data provenance",
    )
    return {
        "origin": cfg["origin"],
        "mu": mu,
        "interface": interface,
        "file": path.name,
        **source,
        "condition": cfg,
    }


def apply(cards, out, case=None, pad=None, compare=False):
    inputs = [
        input_value(cards, "card_card", 0.2),
        input_value(case, "case_card", 0.2),
        input_value(pad, "pad_card", 0.91),
    ]
    origins = {i["origin"] for i in inputs if i["origin"] != "assumption"}
    require(
        len(origins) == 1, "Keep hardware, simulation and generated examples separate"
    )
    report = {"output": "simulation", "inputs": inputs, "jobs": {}}
    for adaptive in [False, True] if compare else [False]:
        key = "rgb_correction" if adaptive else "fixed"
        try:
            m, d, result, _ = perform(
                friction=inputs[0]["mu"],
                case_slide=inputs[1]["mu"],
                pad_card=inputs[2]["mu"],
                guard=adaptive,
                adaptive=adaptive,
            )
        except ValueError as err:
            if not adaptive:
                raise
            if "Return" not in str(err):
                raise
            result = {"passed": False, "interlock": str(err)}
        else:
            extra = physical(m, d)
            result.update(
                {
                    k: extra[k]
                    for k in (
                        "actuator_checks",
                        "peak_overlap_mm",
                        "control_sha256",
                        "state_sha256",
                    )
                }
            )
            result["passed"] &= result["actuator_checks"]
        report["jobs"][key] = result
        print(
            key, result["passed"], result.get("end_exposed_mm", result.get("interlock"))
        )
    save(out, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cards", type=Path)
    p.add_argument("--case", type=Path)
    p.add_argument("--pad", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--compare", action="store_true", help="Also run camera-guided return"
    )
    try:
        apply(**vars(p.parse_args()))
    except Invalid as error:
        p.error(str(error))
