import gzip
import json

import numpy as np

from scripts.continual import ready_texture as job


def test_wall_is_static_and_does_not_overwrite_original():
    a = np.full((480,640,3),165,dtype=np.uint8)
    b = job.textured(a)
    assert np.all(a==165) and not np.array_equal(a,b)
    np.testing.assert_array_equal(job.textured(a),b)
    np.testing.assert_array_equal(a[271:],b[271:])
    np.testing.assert_array_equal(a[:,424:],b[:,424:])


def load_room(g):
    return json.loads(gzip.decompress((job.ROOT/f'room-{g}.json.gz').read_bytes()))['panels']


def test_shared_exposure_schedule_and_history():
    for g in range(4):
        clocks = json.loads((job.study.ROOT/f'active-{g}.json').read_bytes())['receipts']
        for p in load_room(g):
            ref = json.loads(gzip.decompress(job.study.path(g,p['clock']).read_bytes()))
            for old,new,a,b,r in zip(clocks[p['clock']],p['receipts'],ref,p['records'],p['rows'],strict=True):
                shared = min(len(old),len(new))
                assert shared>0 and old[:shared]==new[:shared]
                assert a['seed']==b['seed']==r['seed']
                changes = [j for j,(x,y) in enumerate(zip(a['trace'],b['trace'],strict=True))
                           if x['issued']!=y['issued']]
                assert changes==r['changed_writes']
                assert (a['contacts']==b['contacts'])==r['same_contacts']
                assert all(stamp<=now for t in r['history'] for now in [t['read']]
                           for stamp in [m['stamp'] for m in t['marks']])


def test_inactive_may_have_release_cue_but_never_moves():
    for g in range(4):
        for p in load_room(g):
            for r,b in zip(p['rows'],p['records'],strict=True):
                if b['level'] is None:
                    assert r['start'] is None
                if r['start'] is None:
                    assert all(t['issued']==b['prefix']['origin'] and not t['started'] for t in b['trace'])
                else:
                    job.grade.check(b,r)
                cue = next((t['read'] for t in r['history'] if 'release' in t),None)
                assert r['release']==cue
                if r['base_start'] is not None and r['by_baseline']:
                    assert cue<=r['base_start']
