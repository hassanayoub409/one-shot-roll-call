import numpy as np

from rollcall import calibration


def test_rates_and_accuracy():
    dist = np.array([0.2, 0.4, 0.9, 1.2])
    same = np.array([True, True, False, False])
    assert calibration.rates(dist, same, 0.5) == (0.0, 0.0)
    assert calibration.accuracy(dist, same, 1.0) == 0.75
    assert 0.4 < calibration.best_threshold(dist, same) <= 0.9


def test_summary_on_separable_data():
    rng = np.random.default_rng(0)
    dist = np.concatenate([rng.normal(0.6, 0.1, 500), rng.normal(1.3, 0.1, 500)])
    same = np.arange(1000) < 500
    s = calibration.summarize(dist, same, np.arange(1000) % 10)
    assert s["accuracy"] > 0.99
    assert s["operating_points"]["strict"]["far"] <= 0.001
    assert s["operating_points"]["strict"]["threshold"] <= s["operating_points"]["lenient"]["threshold"]
