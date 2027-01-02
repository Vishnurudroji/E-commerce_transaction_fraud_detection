import csv

import pytest
import torch

from sage_inference import BUNDLE, evaluate, predict

URL = "/project-6/fraudshield/admin/ieee/pretrained"


def test_checkpoint_matches_recorded_evaluation():
    torch.set_num_threads(2)
    with (BUNDLE / "metrics.csv").open() as stream:
        expected = next(csv.DictReader(stream))
    for name, value in evaluate().items():
        assert value == pytest.approx(float(expected[name]), abs=1e-6)
    assert predict(3488959)["flag"] is False
    assert predict(3489068)["flag"] is True
    assert predict(-1) is None


def test_pretrained_admin(admin_client):
    assert b"No alert" in admin_client.get(URL).data
    assert b"Flag for review" in admin_client.get(URL + "?transaction=3489068").data
    assert (
        b"outside the saved test graph" in admin_client.get(URL + "?transaction=0").data
    )


def test_pretrained_restricted(user_client):
    assert user_client.get(URL).status_code == 403
