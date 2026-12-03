import numpy as np

from scripts.experimental import tt450_live_control as study


def test_outcome_is_available_at_the_right_time_and_survives_next_point():
    for mode, immediate in (("live", True), ("between", False)):
        player = study.Player()
        example = dict(player.probes[0], release=-1)
        before = len(player.probes)
        player.begin(mode, "practice", 0)
        player.update(example)
        assert len(player.probes) == before + int(immediate)
        assert bool(player.recent) == immediate
        player.finish()
        player.begin(mode, "practice", 1)
        assert len(player.probes) == before + 1
        assert player.probes[-1] == example
        assert not player.recent


def test_held_player_uses_the_original_acquired_policy_with_no_new_observations():
    player = study.Player()
    original = study.t.recall("cold", "held")
    active = np.ones(len(study.t.b.NAMES), dtype=bool)
    player.begin("previous", "held", 0)
    for row in original.probes:
        key = np.asarray(row["key"])
        assert player.choose(key,active,None,False)[0] == original.choose(key,active,None,False)[0]
