import numpy as np

from rollcall.facenet import l2_normalize
from rollcall.matching import Roster, distance, match_group, verify, who_is_it


def unit(*v):
    return l2_normalize(np.array(v, np.float32))


def test_verify_and_who_is_it_use_the_threshold():
    db = {"ana": unit(1, 0, 0)[None], "ben": unit(0, 1, 0)[None]}
    probe = unit(1, 0.2, 0)
    dist, ok = verify(probe, "ana", db, threshold=0.7)
    assert ok and np.isclose(dist, np.linalg.norm(probe - db["ana"][0]))
    assert not verify(probe, "ben", db, threshold=0.7)[1]
    assert who_is_it(probe, db, threshold=0.7)[1] == "ana"
    assert who_is_it(unit(0, 0, 1), db, threshold=0.7)[1] is None  # nobody close enough


def test_closest_enrolment_photo_counts():
    db = {"ana": np.stack([unit(0, 0, 1), unit(1, 0, 0)])}
    assert np.isclose(distance(unit(1, 0, 0), db["ana"]), 0.0)


def test_group_matching_is_one_to_one():
    db = {"ana": unit(1, 0, 0)[None], "ben": unit(0, 1, 0)[None]}
    faces = np.stack([unit(1, 0.1, 0), unit(1, 0.3, 0), unit(0, 0, 1)])  # two faces near ana, one stranger
    res = match_group(faces, db, threshold=0.7)
    assert [r.name for r in res] == ["ana", None, None]  # ana is used once; the closer face wins
    assert res[1].closest == "ana" and res[2].status == "unknown"


def test_group_matching_handles_empty_inputs():
    assert match_group(np.zeros((0, 3)), {"a": unit(1, 0, 0)[None]}) == []
    assert match_group(unit(1, 0, 0)[None], {})[0].name is None


def test_roster_round_trip():
    r = Roster()
    r.add("Ana", unit(1, 0, 0), np.zeros((96, 96, 3), np.uint8))
    r.add("Ana", unit(0, 1, 0), np.ones((96, 96, 3), np.uint8))
    r.add("Ben", unit(0, 0, 1), np.zeros((96, 96, 3), np.uint8))
    back = Roster.from_bytes(r.to_bytes())
    assert back.names == ["Ana", "Ben"]
    assert back.encodings["Ana"].shape == (2, 3)
    assert np.array_equal(back.thumbnails["Ana"][1], r.thumbnails["Ana"][1])
