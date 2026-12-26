import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import lead_credit as credit


def test_delayed_cap_and_expiry():
    sent = np.tile([7., 7., 3., 0.], (3, 1)).T
    raw = credit.transport(sent, np.zeros(3), 1, [7, 7, 4, 4], False)
    delivered = credit.transport(sent, np.zeros(3), 1, [7, 7, 4, 4])
    np.testing.assert_array_equal(raw[:, 0], [0, 7, 7, 3])
    np.testing.assert_array_equal(delivered[:, 0], [0, 7, 10, 9])
    with pytest.raises(ValueError):
        credit.transport(sent, np.zeros(3), -1, [7, 7, 4, 4])


def test_stored_associations():
    u = np.zeros((8, 5))
    u[:, 1] = [0, 2, 5, 8, 6, 5, 6, 8]
    x, y = credit.Memory(), credit.Memory()
    credit.add_completed(x, u, 1, 8)
    credit.add_completed(y, u, 1, 8, shift=True)
    assert x.used == y.used == 36
    np.testing.assert_array_equal(x.x[:x.used], y.x[:y.used])
    np.testing.assert_array_equal(x.y[:x.used:6], [3, 3, -2, -1, 1, 2])
    np.testing.assert_array_equal(y.y[:y.used:6], [2, 3, 3, -2, -1, 1])


def test_bank_lifetime_and_no_leak():
    bank = credit.Memory()
    sessions = credit.audit.banks(bank)
    u = np.zeros((14, 5))
    u[1:, 1:4] = np.array([2, 5, 7, 9, 8, 5, 3, 1, 2, 5, 7, 8, 8])[:, None]
    a = credit.issue(sessions, bank, [], u, 1, 14, [4]*13)
    assert bank.used == 0 and sessions["carry"].used == 72
    np.testing.assert_array_equal(a["between"], a["frozen"])
    for r in ("previous", "within", "first", "shifted"):
        np.testing.assert_array_equal(a["carry"], a[r])
    b = credit.issue(sessions, bank, [(u, 1, 14)], u, 1, 14, [4]*13)
    assert sessions["carry"].used == 144
    for r in ("previous", "first"):
        np.testing.assert_array_equal(b["carry"], b[r])


def test_reissue():
    path = credit.ROOT/"results.json.gz"
    if not path.exists():
        pytest.skip("No saved scores yet")
    data = json.loads(gzip.decompress(path.read_bytes()))
    for file, pin in data["pins"].items():
        assert sha256(Path(file).read_bytes()).hexdigest() == pin
    assert [len(data["rows"][p]) for p in credit.PANELS] == [24, 20, 12]
    for panel, records in data["rows"].items():
        for delay in range(3):
            assert data["summary"][panel][str(delay)] == credit.summarize(records, delay)
        for r in records:
            for role in credit.ROLES:
                assert not r["delay"]["0"][role]["capped"]
                for active in r["delay"].values():
                    n = 0
                    for contact in active[role]["contacts"][1:]:
                        if contact[0] <= .05 or contact[1] < .045:
                            break
                        n += 1
                    assert n == active[role]["hits"]
                if r["offer"] == 0:
                    assert r["sent"]["frozen"] == r["sent"]["between"]
                if r["offer"] <= 1:
                    assert r["sent"]["carry"] == r["sent"]["previous"]
    assert data["checks"] == credit.criteria(data["summary"])
