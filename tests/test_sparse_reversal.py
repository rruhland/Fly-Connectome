import gzip
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import sparse_motion_score as motion, sparse_review_bundle as bundle

score = motion.score
tool = motion.tool
fit = score.fit


@pytest.fixture
def example():
    with ZipFile(bundle.PACKAGE) as z:
        return json.loads(z.read('example.json'))


def test_finite_exposure_and_rotation():
    t = [-.18,-.12,-.06,0.,.06,.12,.18,.24]
    theta = radians(8)
    vertical = [1900*q+4905*q*q-3160*fit.hinge(q) for q in t]
    lateral = [15*q+75*fit.hinge(q) for q in t]
    x = [u*cos(theta)-v*sin(theta) for u,v in zip(lateral,vertical)]
    y = [u*sin(theta)+v*cos(theta) for u,v in zip(lateral,vertical)]
    p = fit.solution(t,x,y,0.)
    assert p.speed(p.mixing) == pytest.approx(90.)
    assert p.horizontal < 1.e-12
    assert not fit.models(t[:5],x[:5],y[:5])
    assert fit.hinge(0)==pytest.approx(.002)


def test_mirror_no_wrist_no_registered_outline(example):
    pred = tool.screen(example)
    assert pred['drift_mm_s']==pytest.approx(-85.99924549)
    assert pred['flag']==-1
    del example['onset'],example['table_outlines']
    assert tool.screen(example)==pred
    reflected = tool.screen(score.mirror(dict(example,table_outlines=[])))
    assert reflected['flag']==1
    assert reflected['drift_mm_s']==pytest.approx(-pred['drift_mm_s'])
    for m in example['marks']:
        m[0] = None
    assert tool.screen(example)['drift_mm_s'] is None


def test_chord_fallback_and_conflicting_records():
    assert tool.reader.combine({'reason':'missing'},-81.)['flag']==-1
    assert tool.reader.combine({'reason':'missing'},None)['flag']==0
    assert tool.reader.combine({'drift':81.,'drift_flag':1},-81.)['flag']==0
    assert tool.reader.combine({'drift':38.,'drift_flag':0},77.)['flag']==0


def test_record_rejection(example):
    for change in ({'active':None},{'version':2},{'summary':{'demo':True}},{'samples':[]}):
        with pytest.raises(ValueError):
            tool.screen(dict(example,**change))
    example['samples'][3]['stamp'] = example['samples'][2]['stamp']
    with pytest.raises(ValueError):
        tool.screen(example)


def test_camera_translation_changes_review():
    path = motion.ROOT.parent/'cl1680_shared_opening/fixed-0.json.gz'
    r = json.loads(gzip.decompress(path.read_bytes()))[2]
    assert r['seed']==167803
    d = score.cadence.thin(score.convert.convert(r),2,(0,))
    moved = tool.translate(d,-40,0.)
    assert tool.reader.review(d)['drift']>0
    assert tool.reader.review(moved)['flag']==-1
    assert tool.screen(moved)['flag']==0


def test_bundle_folder_private_fields_never_reprinted(tmp_path,example):
    with ZipFile(bundle.PACKAGE) as z:
        assert {k:z.read(k) for k in z.namelist()}==bundle.contents()
        (tmp_path/'sparse.pyz').write_bytes(z.read('sparse.pyz'))
    (tmp_path/'a-secret.json').write_text(json.dumps(example))
    (tmp_path/'b-secret.json').write_text('{"secret": -1}')
    before = {p.name:p.read_bytes() for p in tmp_path.iterdir()}
    run = subprocess.run([sys.executable,'-I','-B','sparse.pyz','.', '--json'],
                         cwd=tmp_path,capture_output=True,text=True)
    assert run.returncode==1 and not run.stderr
    assert 'secret' not in run.stdout and str(tmp_path) not in run.stdout
    a,b = json.loads(run.stdout)['drops']
    assert a==tool.screen(example) and 'error' in b
    assert before == {p.name:p.read_bytes() for p in tmp_path.iterdir()}


def test_records_are_pinned_and_include_failure():
    for path in (score.OUT,motion.previous.OUT,motion.OUT):
        data = json.loads(gzip.decompress(path.read_bytes()))
        assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in data['pins'].items())
    assert data['stats']['extra']['after']['hits']==26
    assert data['stats']['motion_0.18_60']['after']['wrong']==3


@pytest.mark.parametrize("sparse,speed",[(True,37.),(False,40.)])
def test_irrelevant_early_clutter_cannot_change_motion_flag(example,sparse,speed):
    if not sparse:
        with ZipFile(score.convert.PACKAGE) as z:
            example = json.loads(z.read("example.json"))
    q = tool.translate(example,speed,0.)
    before = tool.screen(q)
    assert before['drift_mm_s']< -40 and before['flag']==0
    t = min(q['active']-1.05,q['samples'][0]['stamp']-.1)
    q['samples'][:0] = [dict(stamp=t-i*.05,sampled=t-i*.05) for i in (2,1,0)]
    q['marks'][:0] = [[None,[50.,50.,10.],None] for _ in range(3)]
    q['onset']['wrist'][:0] = [None]*3
    assert tool.screen(q)==before
