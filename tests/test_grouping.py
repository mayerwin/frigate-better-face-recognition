import numpy as np

from app import grouping
from app.classifier import resort
from app.db import EMB_DIM, Store


def near(base, amount, rng):
    """A unit vector whose cosine similarity to `base` is `amount`."""
    r = rng.standard_normal(base.size)
    r -= (r @ base) * base
    r /= np.linalg.norm(r)
    return (amount * base + np.sqrt(1 - amount ** 2) * r).astype(np.float32)


def person(rng):
    v = rng.standard_normal(EMB_DIM)
    return v / np.linalg.norm(v)


def crowd(sizes, amount=0.8, seed=1):
    rng = np.random.default_rng(seed)
    who, rows = [], []
    for k, n in enumerate(sizes):
        b = person(rng)
        rows += [near(b, amount, rng) for _ in range(n)]
        who += [k] * n
    mix = rng.permutation(len(rows))
    return np.array(rows, np.float32)[mix], np.array(who)[mix]


def test_people_puts_every_person_in_one_group_largest_first():
    emb, who = crowd([40, 25, 7, 3])
    groups = grouping.people(emb, [None] * len(emb))
    assert [len(g["rows"]) for g in groups] == [40, 25, 7, 3]
    assert all(len({who[i] for i in g["rows"]}) == 1 for g in groups)
    assert sorted(i for g in groups for i in g["rows"]) == list(range(len(emb)))


def test_people_grows_beyond_the_first_64_groups():
    emb, _ = crowd([2] * 90)
    assert len(grouping.people(emb, [None] * len(emb))) == 90


def test_people_shows_the_least_alike_first():
    rng = np.random.default_rng(3)
    b = person(rng)
    emb = np.array([near(b, 0.95, rng) for _ in range(9)] + [near(b, 0.55, rng)], np.float32)
    g = grouping.people(emb, [60] * 9 + [10])[0]
    assert g["rows"][0] == 9 and g["near"] == sorted(g["near"])


def test_people_joins_two_ways_of_seeing_one_person():
    rng = np.random.default_rng(4)
    a = person(rng)
    b = near(a, 0.45, rng)            # the first profile crop is too different from the front view
    emb = np.array([a, b] + [near(a, 0.99, rng)] * 3 + [near(b / np.linalg.norm(b), 0.99, rng)] * 3, np.float32)
    apart = grouping.people(emb, [None] * len(emb))
    assert len(apart) == 2            # 0.45 stays apart: two people may look that much alike
    c = near(a, 0.8, rng)
    emb = np.array([a, c, a, c], np.float32)
    assert len(grouping.people(emb, [None] * 4)) == 1


def test_people_with_nobody():
    assert grouping.people(np.zeros((0, EMB_DIM), np.float32), []) == []


def test_visits_one_card_per_event_and_face_best_first():
    rng = np.random.default_rng(5)
    a, b = person(rng), person(rng)
    emb = [near(a, 0.9, rng), near(a, 0.9, rng), near(b, 0.9, rng), near(a, 0.9, rng), None]
    cards = grouping.visits(["e1", "e1", "e1", "e2", ""], emb, [20, 60, 50, 50, None])
    assert cards == [[1, 0], [2], [3], [4]]


def test_visits_without_event_id_are_not_lumped_together():
    rng = np.random.default_rng(6)
    a = person(rng).astype(np.float32)
    assert len(grouping.visits(["", ""], [a, a], [None, None])) == 2


def test_training_choice_is_varied_clear_and_leaves_out_what_frigate_knows():
    rng = np.random.default_rng(7)
    b = person(rng)
    twin = near(b, 0.8, rng)
    emb = [twin, twin, near(b, 0.8, rng), near(b, 0.8, rng), near(b, 0.8, rng)]
    # row 1 is a duplicate of row 0, row 3 is known to Frigate already, row 4 is unusable
    assert grouping.training_choice(emb, [80, 79, 70, 90, 12], [0, 0, 0.5, 0.95, 0], 20) == [0, 2]
    assert grouping.training_choice(emb, [80, 79, 70, 90, 12], [0] * 5, 1) == [3]
    # nothing but poor crops: one is better than none
    assert grouping.training_choice(emb[2:4], [10, 12], [0, 0], 20) == [1]
    assert grouping.training_choice(emb, [80] * 5, [0.95] * 5, 20) == []


# ------------------------------------------------------------ sorting again
S = {"match_threshold": 0.45, "reject_threshold": 0.5, "blur_threshold": 0.0, "auto_reject": True}


def add(s, i, emb, status="review", reason="unknown", blur=50.0, **kw):
    return s.add_crop(frigate_id=f"{i}.webp", camera="", event_ts=1.0, det_score=0.9, has_face=emb is not None,
                      embedding=emb, thumb=b"x", status=status, reason=reason, blur_score=blur, **kw)


def test_a_new_name_counts_for_crops_already_waiting(tmp_path):
    s, rng = Store(str(tmp_path / "t.db")), np.random.default_rng(8)
    b = person(rng)
    first, second, other = add(s, 1, near(b, 0.9, rng)), add(s, 2, near(b, 0.9, rng)), add(s, 3, person(rng).astype(np.float32))
    assert resort(s, S) == 0 or s.get_crop(second)["suggested_person_id"] is None
    pid = s.create_person("Alex")
    s.set_decision(first, "labeled", person_id=pid)
    resort(s, S)
    assert s.get_crop(second)["suggested_person_id"] == pid and s.get_crop(second)["reason"] == "suggested"
    assert s.get_crop(other)["suggested_person_id"] is None
    assert resort(s, S) == 0          # nothing left to change


def test_junk_and_quality_count_for_waiting_crops_and_can_be_turned_back(tmp_path):
    s, rng = Store(str(tmp_path / "t.db")), np.random.default_rng(9)
    wheel = person(rng)
    seen, again, blurry = add(s, 1, near(wheel, 0.95, rng)), add(s, 2, near(wheel, 0.95, rng)), add(s, 3, person(rng).astype(np.float32), blur=12.0)
    s.set_decision(seen, "rejected", reason="not_a_face")
    resort(s, {**S, "blur_threshold": 30})
    assert (s.get_crop(again)["status"], s.get_crop(again)["reason"]) == ("auto_rejected", "matches_reject")
    assert (s.get_crop(blurry)["status"], s.get_crop(blurry)["reason"]) == ("auto_rejected", "too_blurry")
    resort(s, {**S, "auto_reject": False})
    assert s.get_crop(again)["status"] == s.get_crop(blurry)["status"] == "review"


def test_sorting_respects_human_decisions(tmp_path):
    s, rng = Store(str(tmp_path / "t.db")), np.random.default_rng(10)
    wheel, b = person(rng), person(rng)
    pid = s.create_person("Alex")
    junk = add(s, 1, near(wheel, 0.95, rng), "rejected", "not_a_face")
    back = add(s, 2, near(wheel, 0.95, rng), "review", "undo")
    mine = add(s, 3, near(b, 0.95, rng), "labeled", "manual", person_id=pid)
    none = add(s, 4, None, "auto_rejected", "no_face")
    resort(s, {**S, "auto_label": True, "blur_threshold": 99})
    assert s.get_crop(junk)["status"] == "rejected" and s.get_crop(mine)["status"] == "labeled"
    assert (s.get_crop(back)["status"], s.get_crop(back)["reason"]) == ("review", "undo")
    assert s.get_crop(none)["reason"] == "no_face"
    assert s.counts().get("auto_labeled") is None    # sorting never names anybody by itself
