from collections import Counter, deque
from types import SimpleNamespace

import pytest

from scripts.experimental import tt166_stable_rally_learning as study


def test_accepts_late_rewards_while_search_remembers_first_three(monkeypatch):
    parent = study.course.learner.season.Player

    def init(actor):
        bank = deque(maxlen=4)
        actor.priors = SimpleNamespace(online=bank)

        def keep(archive, tag):
            actor.priors.online.append(tag[-1])
            return 1

        actor.priors.keep = keep

    monkeypatch.setattr(parent, "__init__", init)
    monkeypatch.setattr(parent, "begin", lambda actor: setattr(actor, "diag", Counter()))
    monkeypatch.setattr(parent, "search", lambda actor: tuple(actor.priors.online))
    player = study.Player()
    player.begin()
    for i in range(1, 6):
        player.priors.keep(None, ("live", 1, i))
    assert player.search() == (1, 2, 3)
    assert tuple(player.priors.online) == (2, 3, 4, 5)
    assert player.diag["consolidation_started"] == 1

    def fail(actor):
        raise RuntimeError("native search failed")

    monkeypatch.setattr(parent, "search", fail)
    with pytest.raises(RuntimeError):
        player.search()
    assert tuple(player.priors.online) == (2, 3, 4, 5)
    monkeypatch.setattr(parent, "search", lambda actor: tuple(actor.priors.online))
    player.begin()
    assert player.search() == (2, 3, 4, 5)
