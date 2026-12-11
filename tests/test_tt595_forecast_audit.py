import gzip
import json
from hashlib import sha256

import pytest

from scripts.experimental.tt595_forecast_audit import audit


def test_forecast_is_scored_before_feedback_and_only_on_draws(tmp_path):
    prior = b'{"arms": {"2": {}, "1": {}}}'
    pins = {"artifacts/tt595_every_receive/prior.json": sha256(prior).hexdigest()}
    plan = json.dumps({"chronology": [{"deck": "learning"}], "pins": pins}).encode()
    (tmp_path / "protocol.json").write_bytes(plan)
    (tmp_path / "prior.json").write_bytes(prior)

    def visit(explore, legal):
        return dict(arm="2", legal=legal, observed=[1, 2],
                    choice=dict(explore=explore, used="2", predictions=[[0.1], [0.8], [0.3]]))

    game = dict(i=0, role="carry", complete=True, protocol=sha256(plan).hexdigest(),
                points=[dict(visits=[visit(False, False), visit(True, True), visit(True, False)])])
    path = tmp_path / "live-000-carry.json.gz"
    path.write_bytes(gzip.compress(json.dumps(game).encode()))
    result = audit(tmp_path)
    assert result["faults_by_exit_frame_count"] == {2: 2}
    assert result["randomized"]["n"] == 2
    assert result["randomized"]["brier"]["tt595"] == 0.34
    expected = ((1 - 0.69) ** 2 + (1.69 / 2) ** 2) / 2
    assert result["randomized"]["brier"]["pooled"] == round(expected, 5)
    assert result["by_action"]["2"] == result["randomized"]
    (tmp_path / "protocol.json").write_bytes(plan + b" ")
    with pytest.raises(ValueError, match="Unverified game"):
        audit(tmp_path)
    (tmp_path / "prior.json").write_bytes(prior + b" ")
    with pytest.raises(ValueError, match="Unverified action order"):
        audit(tmp_path)
