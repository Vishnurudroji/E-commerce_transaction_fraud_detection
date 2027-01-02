from pathlib import Path
import pytest
import ieee_live
from models import Prediction, User
from app.ieee_import import import_results

URL = "/project-6/fraudshield/user/predict"


@pytest.mark.parametrize("amount", ["nan", "-1", "inf", ""])
def test_reject_bad_amount(amount):
    with pytest.raises(ValueError):
        ieee_live.parse_purchase(dict(TransactionAmt=amount, ProductCD="W", seconds="10"))


def test_new_purchase(app, user_client):
    if not Path("ieee_results/encoder.pt").is_file():
        pytest.skip("Requires trained IEEE models")
    with app.app_context():
        ids, _ = import_results(Path.cwd(), User.query.filter_by(role="admin").first())
        uid = User.query.filter_by(email="user@fraudshield.demo").first().id
    data = dict(batch=ids[0], TransactionAmt="150", ProductCD="W", seconds="60",
                card1="15066", addr1="299", P_emaildomain="gmail.com")
    response = user_client.post(URL, data=data)
    assert b"earlier graph connections" in response.data
    with app.app_context():
        rows = Prediction.query.filter_by(user_id=uid, source="ieee").all()
        assert len(rows) == 3 and {r.experiment_id for r in rows} == set(ids)
        assert len({r.transaction_id for r in rows}) == 1
        for row in rows:
            assert 0 <= row.probability <= 1
            assert (row.predicted_label == "Fraud") == (row.probability >= row.threshold)
            assert user_client.get(f"/project-6/fraudshield/user/predictions/{row.id}").status_code == 200
