"""CL1488. Identify the facing side and collect recent table experience on the same tool."""
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import impact_frame as frame, shaft_impulse as pitch, intercept_games as game

ROOT = Path('artifacts/cl1488_ready_normal')
ANGLES = (-1.5,4.25,2.25,-3.75)
POSE = ROOT.parent/'cl372_lesson_drop/case-0.json.gz'


def facing(q,model):
    z = frame.components(np.array([q]),np.array([[0.,0.,1.]]),model['signs'])
    cosine = float((z*np.exp(-1j*model['phase'])).real[0])
    if abs(cosine)<.9:
        raise ValueError('Ambiguous upward face at Ready')
    return np.sign(cosine),cosine


def cards(files,slot):
    deck = game.game.deck_for(files)
    return [(card,deck['shots'][str(card['id'])],(-1,1)[i%2])
            for i,card in enumerate(deck['assessment'][4*slot:4*slot+4])]


def play(slot):
    from . import tool_frame_capture as rig
    cap = rig.capture
    def design(files):
        files.update(Path(m.__file__) for m in (rig,cap,game,game.train,game.motor,game.live,game.base))
        files.add(Path(__file__))
        return cards(files,slot)
    def build(arm,role):
        return game.game.player(arm,'carry')
    def save(path,data):
        # Include the acquired motor's demonstration and optical sources.
        files = set()
        game.train.training(files)
        game.base.fit.load(files)
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = frame.digest(f)
        rig._write(path,data)
    with (game.context(),rig.fixture((0.,np.deg2rad(ANGLES[slot]))),
          patch.multiple(cap,ROOT=ROOT,ANGLES=[0.]*4,design=design,_write=save),
          patch.object(cap.actor,'player',build)):
        cap.run(slot)


def moments(readings):
    if not readings:
        return 0.
    return float(np.median(readings[-3:]))


def score():
    from . import tool_frame_capture as rig
    from scripts.experimental import tt549_signed_onset as env
    start = process_time()
    plan = env.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',plan,POSE}
    mpath,bpath = frame.ROOT/'results.json',pitch.ROOT/'results.json'
    files.update((mpath,bpath,Path(pitch.__file__),Path(frame.__file__),Path(rig.__file__)))
    fitted,source = [json.loads(x.read_text()) for x in (mpath,bpath)]
    assert all(frame.digest(k)==v for d in (fitted,source) for k,v in d['pins'].items())
    model = fitted['model']
    first = json.loads(gzip.decompress(POSE.read_bytes()))['rows'][0]['trials'][0]['history'][0]
    assert first[0] is None and first[1]==first[2]
    sign,cosine = facing(first[1],model)
    baseline = json.loads(plan.read_text())['ready']
    changed = []
    for group in source['groups']:
        s = group['summary']
        changed.append([s['mount'][1],s['three'],sign*s['three']])
    groups = []
    cpu = 0.
    with game.context():
        for i,target in enumerate(ANGLES):
            d = frame.read(ROOT/f'live-{i}.json.gz',files)
            cpu += d['cpu']
            actor = game.game.player(None,'carry')
            motion = actor.player.bank.limits
            stride,lo,hi = motion[:,:5]
            rows,readings = [],[]
            with np.load(ROOT/f'cuts-{i}.npz') as cuts:
                assert list(cuts['index'])==list(range(4))
                for j,(r,(card,_,direction)) in enumerate(zip(d['rows'],cards(files,i),strict=True)):
                    assert r['id']==card['id'] and r['id'] not in fitted['ids']
                    actor.begin(direction)
                    actor.point()
                    ref = np.array(baseline[:5])
                    credited = [e for e in r['events'] if e['kind']=='legal_return' and e['side']==1]
                    assert len(credited)==1+int(bool(r['side']))
                    for k,((receipt,x,q,issued),sent) in enumerate(zip(r['obs'],r['actions'],strict=True)):
                        assert receipt==(k in {e['step'] for e in credited})
                        np.testing.assert_array_equal(ref,issued)
                        u = actor.step(receipt,x,np.array(q),ref)
                        np.testing.assert_array_equal(sent,np.r_[u,0.])
                        if k==r['req']['tick']:
                            np.testing.assert_array_equal(q,cuts['q'][j,:5])
                            np.testing.assert_allclose(ref,cuts['ref'][j,:5],atol=1e-10,rtol=0)
                        ref = np.clip(ref+stride*u,lo,hi)
                    assert actor.requests==[r['req']]
                    k = r['req']['tick']
                    obs = frame.encounter([(x,q) for _,x,q,_ in r['obs'][k:k+60]])
                    value = None
                    if obs:
                        value = float(np.degrees(sign*(pitch.tilt([obs],model)[0]-source['bias'])))
                        readings.append(value)
                    rows.append(dict(id=r['id'],paid=bool(r['side']),cue=k,obs=obs,reading=value,
                                     carry=moments(readings)))
            y = moments(readings)
            record = dict(target=target,n=len(readings),final=y,first=rows[0]['carry'],
                          last=readings[-1] if readings else 0.,fixed=float(3*np.sign(y)))
            print(i,record,[r['reading'] for r in rows])
            groups.append(dict(**record,rows=rows))
    errors = {k:float(np.mean([abs(r[k]-r['target']) for r in groups])) for k in ('first','last','fixed','final')}
    passed = bool(errors['final']<1.5 and all(r['target']*r['final']>0 and r['n']>=2 and
                  abs(r['target']-r['final'])<=3 for r in groups))
    doc = dict(passed=passed,errors=errors,cosine=cosine,q=first[1],retrospective=changed,groups=groups,
               pins={str(k.resolve().relative_to(Path.cwd())):frame.digest(k) for k in sorted(files)},
               cpu=cpu+process_time()-start)
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')
    print(passed,errors,doc['cpu'])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    play(int(sys.argv[1])) if len(sys.argv)>1 else score()
