"""Train on synthetic wrist rollouts, with disjoint scene folds for selection and calibration.

This entry point never opens outputs/v5. The fixed actor and the previous observer
are not updated. Deployment uses observer.py and the exported NumPy arrays.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from observer import (
    LEADS,
    OFFSET,
    PROP_MEAN,
    PROP_SCALE,
    SCALE,
    STEP,
    STEPS,
    TIME,
    features,
    permission,
    replay,
)
from pen_protocol import checksum
from torch import nn
from turn_train import template

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / ".cache/vision/wrist.npz"
STARTS = ROOT / "models/training/desk_starts_v2.npz"
REPORT = ROOT / "reports/vision"
BASE = Path(__file__).resolve().parent
TARGET = TIME[:, None] + np.asarray(LEADS) // STEP - 1
BINS = np.minimum(TARGET, STEPS - 1)
MOTION = (TIME * STEP >= 240) & (TIME * STEP < 2640)


def subsets():
    with np.load(BANK) as raw, np.load(STARTS) as starts:
        data = dict(raw)
        source = {k: i for i, k in enumerate(starts["id"])}
        index = np.array([source[s] for s in data["source"]])
        np.testing.assert_array_equal(data["scene"], starts["scene"][index])
        data["prop"] = starts["z"][index][:, [1, 0, 2]]
    fold = data["scene"] % 5
    groups = {"train": fold >= 2, "selection": fold == 1, "calibration": fold == 0}
    assert np.all(groups["calibration"] == data["validation"])
    assert len(set(data["scene"])) == sum(
        len(set(data["scene"][v])) for v in groups.values()
    )
    return {k: {key: arr[m] for key, arr in data.items()} for k, m in groups.items()}


def sensors(d):
    return [d[k] for k in ("q", "u", "px", "repeat")]


def tensors(model, d):
    x, _, _ = features(model, *sensors(d))
    target = (d["pose"][:, BINS] - model["baseline"][BINS, :6]) / SCALE
    radius = (d["low"] - model["baseline"][:, 6]) / 0.11
    flags = np.stack(
        [d["support"] > 0.90, d["low"] > 0.08, d["success"], d["depth"] > 1.0], 2
    )
    props = (d["prop"] - PROP_MEAN) / PROP_SCALE
    ok = d["near"][:, BINS] & (TARGET[None] < STEPS)
    fields = [x, target.clip(-6, 6), radius.clip(-6, 6), flags, props, ok]
    return tuple(torch.as_tensor(a, dtype=torch.float32) for a in fields)


def augment(x, rng):
    """Mask camera exposures only; recompute age from the surviving packets."""
    n = len(x)
    hide = rng.random((n, STEPS)) < rng.uniform(0, 0.42, (n, 1))
    t = TIME - rng.integers(-20, STEPS, (n, 1))
    hide |= (t >= 0) & (t < rng.integers(2, 36, (n, 1)))
    hide |= rng.random((n, 1)) < 0.08
    x[..., 27:32].masked_fill_(torch.from_numpy(hide[..., None]), 0)
    stamp = np.where(x[..., 31].numpy() > 0, TIME * STEP - 20, -10000)
    age = TIME * STEP - np.maximum.accumulate(stamp, 1)
    x[..., -1] = torch.from_numpy(np.minimum(age, 420) / 200)
    return x


def masked(loss, mask):
    return (loss * mask).sum() / (mask.sum() + 1)


class Objective:
    def __init__(self, model):
        self.scale = torch.from_numpy(SCALE)
        self.axis = torch.from_numpy(model["baseline"][BINS, 3:6])
        self.weights = torch.tensor([1.0, 0.65, 0.40])

    def __call__(self, out, target, radius, flags, props, ok):
        z = out[..., :OFFSET].reshape(-1, STEPS, len(LEADS), 6)
        reg = F.smooth_l1_loss(z, target, beta=0.24, reduction="none").mean(-1)
        pose = masked(reg, ok * self.weights)
        # Estimate order of magnitude of pose error without letting the
        # quality head increase the actual error in order to fit its target.
        with torch.no_grad():
            pos = torch.linalg.vector_norm(
                (z[..., :3] - target[..., :3]) * self.scale[:3], dim=-1
            )
            a = F.normalize(self.axis + z[..., 3:] * self.scale[3:], dim=-1)
            b = F.normalize(self.axis + target[..., 3:] * self.scale[3:], dim=-1)
            angle = torch.rad2deg(torch.linalg.vector_norm(a - b, dim=-1))
            widths = torch.stack([pos, angle], dim=-1).clamp(0.20, 60).log()
        pred = out[..., OFFSET : OFFSET + 6].reshape_as(widths)
        uncertainty = masked(
            F.smooth_l1_loss(pred, widths, reduction="none").mean(-1), ok
        )
        rest = out[..., OFFSET + 6 :]
        arc = F.smooth_l1_loss(rest[..., 0], radius, beta=0.22, reduction="none")
        binary = F.binary_cross_entropy_with_logits(
            rest[..., 1:5], flags, reduction="none"
        )
        physical = F.smooth_l1_loss(
            rest[..., 5:],
            props[:, None].expand_as(rest[..., 5:]),
            beta=0.22,
            reduction="none",
        )
        offset = physical[..., 0] + 0.20 * physical[..., 1:].mean(-1)
        return (
            pose
            + 0.13 * uncertainty
            + 0.28 * masked(arc, ok[..., 0])
            + 0.26 * binary.mean()
            + 0.23 * binary[..., 2].mean()
            + 0.18 * binary[:, -1, 2].mean()
            + 0.24 * masked(offset, ok[..., 0])
        )


class Net(nn.Module):
    def __init__(self, n, h):
        super().__init__()
        self.cell = nn.GRU(n, h, batch_first=True)
        self.head = nn.Linear(h, OFFSET + 14)

    def forward(self, x):
        return self.head(self.cell(x)[0])

    def export(self, model):
        c = self.cell
        values = {
            "wi": c.weight_ih_l0.T,
            "wh": c.weight_hh_l0.T,
            "bi": c.bias_ih_l0,
            "bh": c.bias_hh_l0,
            "wo": self.head.weight.T,
            "bo": self.head.bias,
        }
        return dict(
            model, **{k: v.detach().cpu().numpy().copy() for k, v in values.items()}
        )


def errors(guess, true):
    distance = np.linalg.norm(guess[..., :3] - true[..., :3], axis=-1)
    angle = np.rad2deg(
        np.arccos(np.clip((guess[..., 3:] * true[..., 3:]).sum(-1), -1, 1))
    )
    return np.stack([distance, angle], axis=-1)


def calibrate(model, d):
    """Empirical widths and stop threshold from the calibration fold only."""
    y = replay(model, *sensors(d))
    error = errors(y["pose"], d["pose"][:, BINS])
    scenes, reverse, sizes = np.unique(
        d["scene"], return_inverse=True, return_counts=True
    )
    widths = []
    for j in range(len(LEADS)):
        use = d["near"][:, BINS[:, j]] & MOTION[None] & (TARGET[:, j] < STEPS)
        ratio = (error[..., j, :] / y["width"][..., j, :])[use]
        weight = np.broadcast_to(1.0 / sizes[reverse, None], use.shape)[use]
        widths.append(
            np.quantile(ratio, 0.9, axis=0, method="inverted_cdf", weights=weight)
        )
    model["quantile"] = np.asarray(widths, dtype="f")
    pred = permission(model, y, d["q"], d["u"])
    ok = d["success"][:, -1].astype(bool)
    best, choice = -np.inf, None
    # Conservative selection costs 24 correct local approvals for a false one.
    for threshold in np.arange(0.50, 1.00001, 0.002):
        approve = pred["eligible"] & (pred["score"] >= threshold)
        tp = int(np.sum(ok & approve))
        fp = int(np.sum(~ok & approve))
        score = np.sum(approve * np.where(ok, 1.0, -24.0) / sizes[reverse])
        if score >= best:
            best = score
            choice = {"threshold": round(float(threshold), 3), "tp": tp, "fp": fp}
    model["accept"] = choice["threshold"]
    return {
        **choice,
        "trials": len(ok),
        "scenes": len(scenes),
        "width_factor": model["quantile"].tolist(),
    }


def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    data = subsets()
    model = template(data["train"])
    model.pop("floor")
    model.pop("require_frames")
    model["quantile"] = np.ones((len(LEADS), 2), dtype="f")
    train = tensors(model, data["train"])
    val = tensors(model, data["selection"])
    net = Net(train[0].shape[-1], args.hidden)
    cost = Objective(model)
    adam = torch.optim.AdamW(net.parameters(), lr=0.0028, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam, args.epochs, eta_min=0.00023
    )
    groups = {
        k: {"scenes": len(set(d["scene"])), "rollouts": len(d["q"])}
        for k, d in data.items()
    }
    print(groups, flush=True)
    best = np.inf
    start = monotonic()
    for epoch in range(1, args.epochs + 1):
        scores = []
        order = rng.permutation(len(train[0]))
        for n in range(0, len(order), args.batch):
            ix = order[n : n + args.batch]
            x = augment(train[0][ix], rng)
            loss = cost(net(x), *(a[ix] for a in train[1:]))
            adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.25)
            adam.step()
            scores.append(loss.item())
        schedule.step()
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            with torch.no_grad():
                v = cost(net(val[0]), *val[1:]).item()
            if v < best:
                best = v
                saved = net.export(model)
                saved["epoch"] = epoch
            print(
                epoch,
                round(monotonic() - start, 1),
                round(np.mean(scores), 5),
                round(v, 5),
                flush=True,
            )
    calibration = calibrate(saved, data["calibration"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **saved)
    report = {
        "seed": args.seed,
        "epochs": args.epochs,
        "hidden": args.hidden,
        "batch": args.batch,
        "parameters": sum(p.numel() for p in net.parameters()),
        "selected_epoch": saved["epoch"],
        "scene_groups": groups,
        "calibration": calibration,
        "loss": best,
        "source_sha256": checksum(STARTS),
        "actor_sha256": checksum(ROOT / "models/desk_spin.npz"),
        "bank_sha256": checksum(BANK),
        "observer_sha256": checksum(args.out),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    args.info.parent.mkdir(parents=True, exist_ok=True)
    args.info.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=622901)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=96)
    parser.add_argument("--batch", type=int, default=112)
    parser.add_argument("--out", type=Path, default=BASE / "horizons.npz")
    parser.add_argument("--info", type=Path, default=REPORT / "training.json")
    main(parser.parse_args())
