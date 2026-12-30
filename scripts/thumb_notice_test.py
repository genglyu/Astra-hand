"""Check a last-tick offer using a single clock and no opportunity to rewind."""

import unittest

import numpy as np
from thumb_defer_sim import bundle, data
from thumb_defer_source import DEST
from thumb_interrupt import LAGS, cohort
from thumb_interrupt import branch as full
from thumb_interrupt_evidence import kept
from thumb_notice import NAMES, limit, online, predict, sensory, split, train
from thumb_notice_evidence import assess, branch, paired, valid, validate


def training():
    rng = np.random.default_rng(1970)
    first = rng.normal(size=(140, 95))
    pressure = rng.uniform(0.25, 0.45, (140, 1)) - np.arange(11)[None, :] * 0.021
    floor = np.minimum.accumulate(pressure, axis=1)
    y = pressure > 0.2
    fit = np.arange(140) < 90
    m = train(first, pressure, floor, y, fit, ~fit)
    return m, first, pressure, floor, y


class Forecast(unittest.TestCase):
    def test_lags_do_not_multiply_the_independent_samples(self):
        seeds = np.tile(np.arange(6320000, 6320611), 3)
        subs = np.repeat([1, 2, 4], 611)
        use, cal = split(seeds, subs)
        self.assertFalse(set(seeds[use]) & set(seeds[cal]))
        self.assertEqual(len(set(seeds[use])), 400)
        self.assertFalse(np.any((use | cal) & (subs == 4)))
        z = paired([1, 2, 3], [0, 1, 2], 902)
        self.assertEqual((z["difference"], z["lower"], z["upper"]), (1.0, 1.0, 1.0))

    def test_strict_score_and_monotone_promise(self):
        m, x, p, f, y = training()
        z = predict(m, x, p, f)
        self.assertEqual(tuple(z), NAMES)
        for name in NAMES:
            self.assertFalse((np.diff(z[name].astype(int), axis=1) > 0).any())
            if name != "monitor":
                self.assertFalse((z[name][90:] & ~y[90:]).any())
        trial = np.array([[1.0, 0.7], [0.1, 0.5]])
        self.assertEqual(
            limit(trial, np.array([[True, False], [True, False]])), [-1.0, 0.7]
        )
        m["limits"]["pressure"][0] = p[0, 0]
        self.assertFalse(predict(m, x, p, f)["pressure"][0].any())
        with self.assertRaises(ValueError):
            train(x, p, f, y, np.ones(140, bool), np.ones(140, bool))

    def test_no_readings_after_notification(self):
        m, x, p, f, _ = training()
        all_at_once = predict(m, x, p, f)
        for k in LAGS:
            index = k + 3
            one = online(
                m, x[index], p[index, : k + 1].tolist(), f[index, : k + 1].tolist()
            )
            for name in NAMES:
                np.testing.assert_array_equal(
                    one[name], all_at_once[name][index, : k + 1]
                )
        with self.assertRaises(ValueError):
            sensory(p, f + 0.01)
        with self.assertRaises(ValueError):
            sensory(p - 1, f - 1)
        with self.assertRaises(ValueError):
            online(m, x[0], [np.nan], [0.0])

    def test_future_losses_count_even_if_a_veto_prevents_motion(self):
        m, x, p, f, _ = training()
        predicted = predict(m, x, p, f)
        reported = np.zeros((140, 11, 5))
        reported[..., 0] = -1
        reported[..., 4] = 1
        reported[0, 0, 0] = 1
        reported[1, 0, 4] = 0
        z = {
            "seed": np.arange(140),
            "sub": np.ones(140, int),
            "history": np.ones(140, int),
            "observed": reported,
            "floor": f,
        }
        facts, _, records = assess(1, z, predicted)
        self.assertEqual(facts["methods"]["fixed"]["starts_with_overclaim"], 2)
        self.assertEqual(records[0]["last_through"], -1)
        self.assertEqual(facts["opportunity_returns"], 2)

    def test_short_simulation_matches_the_prompt_and_complete_branch(self):
        item = cohort(DEST)[0]
        short = bundle([branch(item)])
        complete = bundle([full(item)])
        np.testing.assert_array_equal(kept(complete), valid(short))
        np.testing.assert_array_equal(complete["first_pad"], short["observed"][..., 0])
        np.testing.assert_array_equal(complete["arrival"][..., 0], short["floor"])
        np.testing.assert_array_equal(complete["arrival"][..., 4], short["now"])
        np.testing.assert_array_equal(
            complete["end_support"], short["observed"][..., 2:]
        )
        d = data(DEST / "test.npz")
        d["preview"] = d["signal"][:, :2]
        i = np.flatnonzero((d["seed"] == item[0][0]) & (d["sub"] == item[0][3]))
        validate(short, [item], d, i)


if __name__ == "__main__":
    unittest.main()
