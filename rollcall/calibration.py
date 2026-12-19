"""Choosing and judging the distance threshold from labelled pairs (same person / different people)."""
import numpy as np


def rates(dist, same, threshold):
    """False accept rate (strangers let in) and false reject rate (genuine people refused) at a threshold."""
    dist, same = np.asarray(dist), np.asarray(same, bool)
    accept = dist < threshold
    far = float(accept[~same].mean()) if (~same).any() else 0.0
    frr = float((~accept[same]).mean()) if same.any() else 0.0
    return far, frr


def accuracy(dist, same, threshold):
    return float(np.mean((np.asarray(dist) < threshold) == np.asarray(same, bool)))


def best_threshold(dist, same, grid=None):
    grid = np.arange(0.3, 1.6, 0.005) if grid is None else grid
    accs = [accuracy(dist, same, t) for t in grid]
    return float(grid[int(np.argmax(accs))])


def kfold_accuracy(dist, same, folds):
    """Standard LFW protocol: pick the threshold on 9 folds, measure accuracy on the 10th, repeat."""
    dist, same, folds = np.asarray(dist), np.asarray(same, bool), np.asarray(folds)
    accs, thresholds = [], []
    for k in np.unique(folds):
        train, test = folds != k, folds == k
        t = best_threshold(dist[train], same[train])
        thresholds.append(t)
        accs.append(accuracy(dist[test], same[test], t))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(thresholds))


def threshold_at_far(dist, same, target_far):
    """Largest threshold whose false accept rate does not exceed target_far."""
    impostor = np.sort(np.asarray(dist)[~np.asarray(same, bool)])
    k = int(np.floor(target_far * len(impostor)))
    return float(impostor[k]) if k < len(impostor) else float(impostor[-1])


def roc(dist, same, grid=None):
    grid = np.arange(0.0, 2.0, 0.01) if grid is None else grid
    pts = [rates(dist, same, t) for t in grid]
    return grid, np.array([p[0] for p in pts]), 1 - np.array([p[1] for p in pts])


def summarize(dist, same, folds):
    """Everything the app needs about one pipeline variant, as plain JSON-friendly values."""
    dist, same = np.asarray(dist, float), np.asarray(same, bool)
    acc, acc_std, t_cv = kfold_accuracy(dist, same, folds)
    t = best_threshold(dist, same)
    far, frr = rates(dist, same, t)
    out = {"accuracy": acc, "accuracy_std": acc_std, "threshold": round(t, 3), "far": far, "frr": frr,
           "threshold_cv_mean": round(t_cv, 3), "operating_points": {}}
    for name, target in (("strict", 0.001), ("balanced", 0.01), ("lenient", 0.05)):
        tt = threshold_at_far(dist, same, target)
        f, r = rates(dist, same, tt)
        out["operating_points"][name] = {"target_far": target, "threshold": round(tt, 3), "far": f, "frr": r}
    return out
