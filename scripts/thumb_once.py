"""Single-view decision rule. No simulator states are inputs to the controller."""

import json
from pathlib import Path

import numpy as np

POLICY = Path(__file__).resolve().parents[1] / "controls/thumb_once.json"


def features(rgb):
    """Orange silhouette centroid, undirected major axis and apparent scale."""
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    y, x = np.where((r - g > 70) & (g - b > 12))
    if len(x) < 4500:
        return None
    values, vectors = np.linalg.eigh(np.cov([x, y]))
    if values[1] < 10 * values[0] or values[1] < 4800:
        return None
    # Resolve the 180 degree ambiguity with the expected spin interval at 350 ms.
    theta = np.degrees(np.arctan2(*vectors[::-1, -1])) % 180 + 180
    return np.array([x.mean(), y.mean(), theta, np.sqrt(values[1])])


def choose(rule, obs):
    if obs is None:
        return 0
    while isinstance(rule, dict):
        rule = rule["left"] if obs[rule["axis"]] <= rule["threshold"] else rule["right"]
    return rule


def load(path=POLICY, *, pilot=False):
    obj = json.loads(path.read_text())
    return np.array(obj["actions"]), obj["rules" if pilot else "full_rules"]


def decide(rgb, actions, rule):
    return actions[choose(rule, features(rgb))]
