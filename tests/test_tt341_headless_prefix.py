import pytest

from scripts.experimental import tt341_headless_prefix as t


def test_nonheadless_worker_is_refused(monkeypatch):
    monkeypatch.setenv('MUJOCO_GL','egl')
    with pytest.raises(RuntimeError,match='Disable rendering'):
        t.check_worker()


def test_archive_parity_ignores_only_cpu_timer():
    ref={'cpu_s':10.,'moves':[[-0.0,.1]]}
    assert t.verified(ref,{'moves':[[-0.0,.1]]})
    assert not t.verified(ref,{'moves':[[0.0,.1]]})
    assert not t.verified(ref,{'moves':[[-0.0,.1]],'additional':True})


def test_original_five_roles_and_inclusive_cpu_receipts():
    r=t._read(t.ROOT/'results.json')
    assert r['accepted'] and r['protocol_sha256']==t._hash(t.PLAN)
    for i in t.CASES:
        raw=t._read(t.ROOT/f'{i}.json')
        assert raw['exact']
        assert r['cases'][str(i)]['absolute_parity']==raw['absolute_parity']
        assert set(raw['shared_role_receipts'])==set(t.ROLES)
        for key,values in raw['shared_role_receipts'].items():
            assert values['metrics']['role']==key
            assert len(values['metrics']['steps'])==len(values['resulting_native_sha256'])==raw['horizon']
            assert t.digest_json(values)==raw['absolute_parity'][key]
        old,new=(raw['timing'][k] for k in ('replay','fork'))
        assert old['prefix_replays']==5 and new['prefix_replays']==1
        assert set(new['children'])==set(t.ROLES)
        assert new['total_cpu_s']==pytest.approx(new['parent_cpu_s']+new['child_cpu_s'])
        assert new['total_cpu_s']<old['total_cpu_s']
