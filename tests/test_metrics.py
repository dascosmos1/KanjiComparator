import numpy as np

from kanji_comparator.metrics import summarize, threshold_at_fpr, youden_threshold


def test_thresholds_on_separable_data():
    labels = np.array([1] * 50 + [0] * 50)
    dists = np.concatenate([np.linspace(0.1, 0.4, 50), np.linspace(0.8, 1.5, 50)])
    t = youden_threshold(labels, dists)
    assert 0.4 <= t < 0.8
    s = summarize(dists, labels, t)
    assert s['auc'] == 1.0 and s['fpr'] == 0.0
    # The threshold is the distance of the farthest positive and acceptance is `distance < threshold`,
    # so that one boundary sample is rejected.
    assert s['tpr'] >= 0.98
    assert threshold_at_fpr(labels, dists, 0.0) >= 0.4
