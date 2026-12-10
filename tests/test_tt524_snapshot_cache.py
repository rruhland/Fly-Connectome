"""Portable reference and opponent lifecycle checks without launching native play."""
from types import SimpleNamespace

import pytest

from scripts.experimental import tt524_snapshot_cache as cache


def test_far_runtime_remaps_partner_and_launch_serial():
    old = SimpleNamespace(partner=object(), launches=15)
    old_id = id(old.partner)
    saved = cache.collect_runtime(old, [{(old_id, 15, 7): 'prep'},
                                       {(old_id, 15, 6): 2},
                                       {(old_id, 5, 15): True}], [[1], [2], [3]])
    new = SimpleNamespace(partner=object(), launches=3)
    maps = [{}, {}, {}]
    logs = [[], [], []]
    cache.install_runtime(new, maps, logs, saved)
    i = id(new.partner)
    assert maps == [{(i, 3, 7): 'prep'}, {(i, 3, 6): 2}, {(i, 5, 3): True}]
    assert logs == [[1], [2], [3]]
    with pytest.raises(ValueError, match='outside this physical point'):
        cache.collect_runtime(old, maps, logs)


def test_pickle_reference_reuses_recreated_rig():
    old = object()
    new = object()
    blob = cache.serialize({"far": [old], "near": old}, old)
    got = cache.deserialize(blob, new)
    assert got["far"][0] is got["near"] is new


def test_snapshot_files_must_be_local_private_regular_files(tmp_path):
    local = tmp_path / 'valid'
    local.write_bytes(b'receipt')
    local.chmod(0o600)
    assert cache.read_private(local) == b'receipt'
    local.chmod(0o644)
    with pytest.raises(ValueError, match='privately owned regular files'):
        cache.read_private(local)
    alias = tmp_path / 'alias'
    alias.symlink_to(local)
    with pytest.raises(OSError):
        cache.read_private(alias)


def test_private_signing_key_is_stable(tmp_path):
    a = cache.signing_key(tmp_path)
    assert len(a) == 32
    assert a == cache.signing_key(tmp_path) == cache.read_private(tmp_path / '.key')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['.key']


def test_native_model_identity_includes_geometry():
    m = cache.mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="sphere" size=".03"/></worldbody></mujoco>')
    exact = cache.model_hash(m)
    assert exact == cache.model_hash(cache.copy(m))
    m.geom_size[0, 0] += .01
    assert exact != cache.model_hash(m)
