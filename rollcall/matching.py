"""Comparing encodings: verification (1:1), recognition (1:K) and attendance from a group photo.

`verify` and `who_is_it` are the two functions from the course lab, kept in the same shape but extended:
a person can have several enrolment photos (the lab's own suggestion for better accuracy) and the threshold
is a parameter, calibrated on LFW instead of being fixed at 0.7.
"""
import io
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_THRESHOLD = 0.7  # the lab's value; replaced by models/calibration.json when available


def distance(encoding, db_enc):
    """L2 distance between one encoding (128,) and one or more stored encodings (k, 128); the closest one counts."""
    return float(np.min(np.linalg.norm(np.atleast_2d(db_enc) - encoding, axis=-1)))


def verify(encoding, identity, database, threshold=DEFAULT_THRESHOLD):
    """Is the person with this encoding really `identity`? Returns (dist, accepted)."""
    dist = distance(encoding, database[identity])
    return dist, dist < threshold


def who_is_it(encoding, database, threshold=DEFAULT_THRESHOLD):
    """Who in the database is this? Returns (min_dist, identity), identity None when nobody is close enough."""
    min_dist, identity = 100.0, None
    for name, db_enc in database.items():
        dist = distance(encoding, db_enc)
        if dist < min_dist:
            min_dist, identity = dist, name
    return min_dist, (identity if min_dist < threshold else None)


def distance_matrix(encodings, database):
    """(n faces, K people) matrix of distances; each person's closest enrolment photo counts."""
    names = list(database)
    D = np.full((len(encodings), len(names)), np.inf, np.float32)
    for j, name in enumerate(names):
        stored = np.atleast_2d(database[name])
        D[:, j] = np.linalg.norm(encodings[:, None, :] - stored[None, :, :], axis=-1).min(axis=1)
    return D, names


@dataclass
class FaceMatch:
    name: str | None   # matched person, None = not on the roster
    dist: float        # distance to the matched person (or to the closest person if unmatched)
    closest: str | None  # closest person, whether or not they were accepted
    runner_up: float   # distance to the second closest person (how clear the decision was)
    status: str        # "match", "check" (close to the threshold) or "unknown"


def match_group(encodings, database, threshold=DEFAULT_THRESHOLD, check_band=0.05):
    """Assigns faces in one photo to roster members, each person at most once.

    The lab's `who_is_it` labels every face independently, so two people who look alike can both be
    called the same student. Here the whole photo is solved at once with the Hungarian algorithm:
    the assignment with the smallest total distance wins, and pairs further apart than the threshold are refused.
    """
    n = len(encodings)
    if n == 0 or not database:
        return [FaceMatch(None, float("inf"), None, float("inf"), "unknown") for _ in range(n)]
    D, names = distance_matrix(np.asarray(encodings), database)
    big = 1e3
    cost = np.where(D < threshold, D, big)
    rows, cols = linear_sum_assignment(cost)
    assigned = {r: c for r, c in zip(rows, cols) if cost[r, c] < big}

    results = []
    for i in range(n):
        order = np.argsort(D[i])
        closest = names[order[0]]
        runner = float(D[i, order[1]]) if len(order) > 1 else float("inf")
        if i in assigned:
            j = assigned[i]
            d = float(D[i, j])
            status = "check" if d > threshold - check_band else "match"
            results.append(FaceMatch(names[j], d, closest, runner, status))
        else:
            results.append(FaceMatch(None, float(D[i, order[0]]), closest, runner, "unknown"))
    return results


@dataclass
class Roster:
    """The enrolled people: one or more encodings and small face thumbnails per person."""
    encodings: dict = field(default_factory=dict)   # name -> (k, 128)
    thumbnails: dict = field(default_factory=dict)  # name -> list of (96, 96, 3) uint8

    def add(self, name, encoding, thumbnail):
        enc = np.atleast_2d(encoding).astype(np.float32)
        self.encodings[name] = np.vstack([self.encodings[name], enc]) if name in self.encodings else enc
        self.thumbnails.setdefault(name, []).append(np.asarray(thumbnail, np.uint8))

    def remove(self, name):
        self.encodings.pop(name, None)
        self.thumbnails.pop(name, None)

    def __len__(self):
        return len(self.encodings)

    def __contains__(self, name):
        return name in self.encodings

    @property
    def names(self):
        return sorted(self.encodings, key=str.lower)

    def to_bytes(self):
        """A compact .npz file: names, encodings and thumbnails. No full photos are stored."""
        owners, encs, thumbs, names = [], [], [], list(self.encodings)
        for i, name in enumerate(names):
            for enc, th in zip(self.encodings[name], self.thumbnails[name]):
                owners.append(i)
                encs.append(enc)
                thumbs.append(th)
        buf = io.BytesIO()
        np.savez_compressed(buf, names=np.array(names, dtype=str), owners=np.array(owners, np.int32),
                            encodings=np.array(encs, np.float32), thumbnails=np.array(thumbs, np.uint8))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data):
        f = np.load(io.BytesIO(data), allow_pickle=False)
        roster = cls()
        names = [str(n) for n in f["names"]]
        for owner, enc, th in zip(f["owners"], f["encodings"], f["thumbnails"]):
            roster.add(names[int(owner)], enc, th)
        return roster
