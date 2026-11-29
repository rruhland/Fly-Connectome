import numpy as np
import pytest

from scripts.experimental.tt116_validate_memory import Archive, BLOCK, choose_challenger


def test_starting_memory_test_depends_on_assigned_order_and_all_played_games():
    schedule = [0, 1, 1, 0] * 6
    success = [1 if arm == 0 else 8 for arm in schedule]
    assert choose_challenger(success, schedule)
    assert not choose_challenger(success, [1 - x for x in schedule])
    with pytest.raises(ValueError):
        choose_challenger(success, [1] * BLOCK)


def test_whole_point_promotions_preserve_actual_rewards_from_both_memories():
    archive = Archive(["old"], ["candidate"])
    schedule = np.tile([0, 1], BLOCK // 2)
    for i, choice in enumerate(schedule):
        change = archive.finish(10 * choice, [i], schedule)
        if i + 1 < BLOCK:
            assert change is None
            assert archive.banks == [["old"], ["candidate"]]
    assert change
    assert archive.banks[0] == ["candidate"]
    assert archive.banks[1] == ["old", *range(BLOCK)]
    assert archive.index == BLOCK
    assert archive.scores == []
