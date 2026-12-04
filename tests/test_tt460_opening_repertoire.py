import numpy as np

from scripts.experimental.tt460_opening_repertoire import Player, ranked, same_feed


def key(x):
    return ([x] * 6) + ([0.] * 15)


def trial(option, reward):
    return {"option": option, "first": {"reward": reward}}


def test_supported_motor_memory_protects_paid_and_uses_action_specific_failures():
    r = Player([{"key": key(-.65)}],
               [{"key": key(.45), "chosen": 2, "trials": [trial(2, 1), trial(3, 0)]},
                {"key": key(.50), "chosen": 2, "trials": [trial(2, 1)]},
                {"key": key(.91), "chosen": None, "trials": [trial(2, 0)]}])
    assert r.pick(key(-.65)) is None
    assert r.pick(key(.45)) == 2
    assert r.pick(key(.61)) == 2
    assert r.pick(key(.90)) is None
    assert r.pick(key(-.54)) is None


def test_archive_can_rank_existing_action_but_not_deploy_untested_action():
    library = np.zeros((5, 5))
    prior = [{"key": key(.4), "option": 3}]
    assert ranked(key(.4), prior, [], library, "warm", 0)[0] == 3
    assert np.array_equal(ranked(key(.4), prior, [], library, "cold", 0),
                          ranked(key(.4), [], [], library, "cold", 0))
    assert Player([], []).pick(key(.4)) is None


def test_early_physical_feeds_match_only_at_native_resolution():
    def record(x):
        strike = {"time": .7, "ball": [0, -.63, .78], "velocity": [0, -2.7, 0]}
        bounce = {"time": 1.0, "ball": [x, -1.4, .79], "velocity": [0, -2.7, -1.]}
        return {"placements": {"delivered": [{"far_contact": strike, "near_bounce": bounce}]}}
    assert same_feed(record(0), record(1.e-9))
    assert not same_feed(record(0), record(1.e-6))
