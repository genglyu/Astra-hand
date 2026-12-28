"""Compare constant elastic profiles at the same load and original pen-pair seeds."""

import json

import numpy as np
from spring_bench import OUT, profile, run, unpowered
from spring_hand import read
from spring_spin import run as spin


def load(stem):
    return json.loads((OUT / (stem + ".json")).read_text())


def write(stem, value):
    (OUT / (stem + ".json")).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )


def demand(base, assisted):
    def level(record, name):
        return record[name]["sum_mean_tau2_Nm2"]

    idle = level(assisted, "open_idle") - level(base, "open_idle")
    saving = level(base, "steady") - level(assisted, "steady")
    delta = assisted["cycle_tau2_Nm2s"] - base["cycle_tau2_Nm2s"]
    return {
        "holding_savings_pct": 100 * saving / level(base, "steady"),
        "open_extra_Nm2": idle,
        "steady_saved_Nm2": saving,
        "break_even_fraction_ignoring_transitions": idle / (idle + saving)
        if saving > 0
        else None,
        "cycle_saved_Nm2s": -delta,
        "extrapolated_extra_idle_s_for_break_even": -delta / idle
        if delta < 0 and idle > 0
        else None,
    }


def study():
    # A fixed hardware split, no changes to the spring settings while loaded.
    weights = read(OUT / "right_split.urdf")
    assert profile("split").keys() == weights.keys()
    for name, v in weights.items():
        assert all(np.isclose(profile("split")[name][k], c) for k, c in v.items())
    ref = load("bench")
    outcomes = {}
    for cut in [False, True]:
        name = "split_off" if cut else "split"
        row, trace = run(gain="split", fraction=1.0, cut=cut, seconds=30.0)
        outcomes[name] = row
        np.savez_compressed(OUT / (name + ".npz"), **trace)
        print(
            name,
            row["held"],
            row["exit_10mm_s"],
            row["mean_normal_N"],
            row["steady"]["sum_mean_tau2_Nm2"],
            flush=True,
        )
    outcomes["power_down"], _ = unpowered("split")
    outcomes["proxy"] = {
        name: demand(ref["original"], record)
        for name, record in [
            ("weak", ref["weak"]),
            ("default", ref["assisted"]),
            ("split", outcomes["split"]),
        ]
    }
    records = []
    for mass in [0.10, 0.18, 0.30, 0.42]:
        for mu in [0.42, 0.68, 0.86]:
            row, _ = run(
                gain="split", fraction=1.0, mass=mass, mu=mu, cut=True, seconds=12.0
            )
            records.append(row)
    outcomes["loads"] = records
    print("held", sum(v["held"] for v in records), len(records), flush=True)
    write("split", outcomes)
    spin(
        16,
        2466942,
        configs={"split_feedforward": ("split", 1.0), "strong_feedforward": (1.5, 1.0)},
        path=OUT / "split_spin.json",
    )


if __name__ == "__main__":
    study()
