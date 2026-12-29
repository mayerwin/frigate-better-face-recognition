import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Config
from app.db import Store
from app.main import create_app
from scripts.demo import DemoFrigate
from tests.test_grouping import near, person


class Down(DemoFrigate):
    async def assign(self, fn, name):
        raise RuntimeError("Frigate is away")


@pytest.fixture
def world(tmp_path):
    def make(frigate=None, n=30, train=20, limit=5):
        rng = np.random.default_rng(11)
        cfg = Config(data_dir=str(tmp_path), auth="none", train_per_batch=limit)
        store, frig = Store(cfg.db_path), frigate or DemoFrigate()
        ids, b = [], person(rng)
        for i in range(n):
            fn = f"17000{i // 3:05d}.5-ev{i // 3}-17000{i:05d}.9-unknown-0.4.webp"
            ids.append(store.add_crop(frigate_id=fn, camera="", event_ts=1.7e9 + i, det_score=0.9, blur_score=60.0, has_face=True,
                                      embedding=near(b, 0.8, rng), thumb=b"x", status="review"))
            if i >= n - train:          # Frigate keeps only its newest crops
                frig.faces["train"].append(fn)
        return store, frig, ids, TestClient(create_app(cfg, store, object(), frig, run_ingest=False))
    return make


def test_one_name_for_a_whole_person(world):
    store, frig, ids, client = world()
    with client as c:
        d = c.get("/api/review/people").json()
        assert d["faces"] == 30 and [len(g["faces"]) for g in d["groups"]] == [30]
        assert d["groups"][0]["visits"] == 10 and d["groups"][0]["suggested"] is None
        r = c.post("/api/crops/batch", json={"ids": ids, "action": "assign", "name": "Alex"}).json()
        assert (r["count"], r["frigate_trained"], r["frigate_failed"]) == (30, 5, 0)
        assert len(frig.faces["Alex"]) == 5 and len(frig.faces["train"]) == 15
        assert store.counts() == {"labeled": 30}
        # all 30 are remembered here, though Frigate learnt 5
        assert len(next(iter(store.positive_gallery().values()))) == 30
        # ... and Undo takes the 5 out of Frigate again
        u = c.post("/api/crops/batch", json={"ids": ids, "action": "undo"}).json()
        assert u["frigate_desynced"] == 0 and frig.faces["Alex"] == [] and store.counts() == {"review": 30}
        assert store.positive_gallery() == {}
        assert [len(g["faces"]) for g in c.get("/api/review/people").json()["groups"]] == [30]


def test_a_name_reaches_waiting_crops_at_once(world):
    store, frig, ids, client = world()
    with client as c:
        c.post("/api/crops/batch", json={"ids": ids[:10], "action": "assign", "name": "Alex"})
        g = c.get("/api/review/people").json()["groups"]
        assert len(g) == 1 and g[0]["suggested"] == "Alex"
        assert all(r["suggested"] == "Alex" for r in c.get("/api/review").json())


def test_visits_are_cards(world):
    _, _, _, client = world()
    with client as c:
        d = c.get("/api/review/visits").json()
        assert d["total"] == 10 and [len(x) for x in d["cards"]] == [3] * 10
        assert len(c.get("/api/review/visits?limit=4").json()["cards"]) == 4


def test_reject_and_delete_many(world):
    store, frig, ids, client = world()
    with client as c:
        r = c.post("/api/crops/batch", json={"ids": ids[-4:], "action": "reject"}).json()
        assert r["count"] == 4 and len(frig.faces["train"]) == 16 and store.negative_gallery().shape[0] == 4
        assert c.post("/api/crops/batch", json={"ids": ids[-4:], "action": "undo"}).json()["frigate_desynced"] == 4
        c.post("/api/crops/batch", json={"ids": ids[:3] + ids[:3], "action": "delete"})
        assert store.counts()["deleted"] == 3
        assert c.post("/api/crops/batch", json={"ids": ids[:3], "action": "delete"}).status_code == 404


def test_frigate_away_keeps_the_names_here_and_says_so(world):
    store, _, ids, client = world(Down())
    with client as c:
        r = c.post("/api/crops/batch", json={"ids": ids, "action": "assign", "name": "Alex"}).json()
        assert r["frigate_trained"] == 0 and r["frigate_failed"] == 5 and store.counts() == {"labeled": 30}


def test_existing_person_keeps_their_spelling(world):
    _, frig, ids, client = world()
    frig.faces["Jan-Peter"] = []
    with client as c:
        assert c.post("/api/crops/batch", json={"ids": ids[-1:], "action": "assign", "name": "jan_peter"}).json()["name"] == "Jan-Peter"
    assert len(frig.faces["Jan-Peter"]) == 1 and "jan_peter" not in frig.faces


@pytest.mark.parametrize("body,code", [
    ({"ids": [], "action": "assign", "name": "A"}, 404), ({"ids": [999], "action": "reject"}, 404),
    ({"ids": [1], "action": "assign", "name": "  "}, 400), ({"ids": [1], "action": "sell"}, 422)])
def test_nonsense_is_refused(world, body, code):
    _, _, _, client = world()
    with client as c:
        assert c.post("/api/crops/batch", json=body).status_code == code


def test_single_assign_can_be_undone_in_frigate(world):
    store, frig, ids, client = world()
    with client as c:
        assert c.post(f"/api/crops/{ids[-1]}/assign", json={"name": "Alex"}).json()["frigate_trained"] is True
        assert len(frig.faces["Alex"]) == 1
        assert c.post(f"/api/crops/{ids[-1]}/undo").json()["frigate_desynced"] is False
        assert frig.faces["Alex"] == []
