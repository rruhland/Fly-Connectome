"""CL1790. Fresh games. Carry each player's own observations across launches."""
import gzip
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from . import rally_reuse_native as job, rally_reuse_score as audit
from .rally_reuse_native import cpu, digest, read, pins, policy, screen

ROOT = Path('artifacts/cl1790_fresh_effort')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2433_cl1790_roster'
DECK = RESERVE/'allocation.json'
ROLES = ('update','original','fixed')
LOCK = ROOT/'lock.json'


def path(role,i):
    assert role in ROLES and 0<=i<24
    return ROOT/f'{role}-{i}.json.gz'


def allocate():
    from . import fresh_revision as fresh, intercept_games as study
    assert not LOCK.exists() and not DECK.exists()
    files = {Path(__file__),PLAN,screen.PRACTICE,Path(job.__file__),Path(policy.__file__),
             Path(screen.__file__),Path(audit.__file__),Path(fresh.__file__),Path(study.__file__),
             Path(study.train.__file__),*screen.TRAIN}
    files.update(resolve())
    assert len(screen.TRAIN)==4
    lock = pins(files)
    with LOCK.open('x') as f:
        json.dump(lock,f,sort_keys=True)
        f.write('\n')
    with patch.multiple(fresh,ROOT=ROOT,RESERVE=RESERVE,ALLOCATION=DECK,SEED=32179000):
        fresh.allocate()


def resolve():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as study, pace_games as pace, forecast_competition as replay
    stock = study.game.game.cap.opening
    assert digest(feed.motor.G.FEEDS)=='300f4bf19556dd8eb69663f46de7f642008048b746321cc98754150a4e0e1237'
    files = {Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp'),env.S.C.NEAR.source.PLAN,
             Path(feed.motor.__file__)}
    files.update(Path(m.__file__) for m in (study,pace,pace.pace,pace.pace.vision,study.game,study.game.game,
        study.motor,study.revise,study.train,study.live,w,w.W,w.N,far,env,env.S.C,stock.live.base.stand,
        stock,roi,roi.ROI,feed,replay,study.live.prior,study.revise.cam))
    return files


def roster():
    from . import intercept_games as study
    resolve()
    lock = json.loads(LOCK.read_bytes())
    assert all(digest(p)==v for p,v in lock.items())
    files = {LOCK,DECK,ROOT/'sources.json.gz',*map(Path,lock)}
    data = study.train.load(DECK,files)
    assert all(digest(k)==v for k,v in read(ROOT/'sources.json.gz').items())
    deck = data['deck']
    ids = set(map(int,deck['fingerprints']))
    assert len(ids)==40 and len(deck['assessment'])==24
    assert ids.isdisjoint(study.train.training(files)[1])
    old = study.train.load(screen.PRACTICE,files)['games']
    assert ids.isdisjoint(p['card']['id'] for g in old for p in g['points'])
    return deck,old,pins(files)


def player(role,old):
    from . import intercept_games as study, pace_games as pace
    base = study.game.player(None,'carry')
    assert base.player.gain.read()==0. and base.player.memory.n==0
    if role=='original':
        return base
    assert role in ('fixed','update')
    bank = base.player.acquired
    motion,labels = pace.practice(old,bank),policy.practice(old,bank)
    assert len(motion)==len(labels)==159
    timing = policy.Timing(labels,role)
    assert timing.limit==.0508065547412553
    return job.make(base,[],0,timing,motion,pace,SimpleNamespace(restore=lambda *_:None))


def state(a,role):
    p = a.player
    return dict(gain=vars(p.gain).copy(),n=p.memory.n,
                lessons=0 if role=='original' else len(p.timing.pairs))


def resume(a,role,i,ready,locked):
    from . import forecast_competition as replay
    d = read(path(role,i))
    assert d['pins']==locked and d['i']==i and d['role']==role
    assert d['before']==state(a,role)
    g = d['game']
    assert replay.reissue(a,g,ready) is None
    assert d['after']==state(a,role) and a.requests==g['requests']


def run(role):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study
    deck,old,locked = roster()
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    core, = os.sched_getaffinity(0)
    stock = study.game.game.cap.opening
    with study.context(),stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena,res = env.S.M.WORLD[0]
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        a = player(role,old)
        with patch.object(w.N,'S',far),w.N.course(arena),env.S.C.NEAR.local.partner.enabled([]):
            for i,card0 in enumerate(deck['assessment']):
                file = path(role,i)
                a.begin((-1,1)[i%2])
                if file.exists():
                    resume(a,role,i,ready,locked)
                    continue
                before = state(a,role)
                points,count = [],0
                while True:
                    card,shot = feed.serve(deck,i,len(points))
                    assert points or card==card0
                    p = study.game.game.point(arena,res,env,roi,a,shot,card,ready,count,len(points),w.W)
                    points.append(p)
                    count = p['closing_count']
                    if p['reason']=='arm_fault':
                        break
                g = dict(points=points,returns=count,complete=True,requests=a.requests,history=a.player.memory.n)
                audit.judge(g)
                after = state(a,role)
                record = dict(i=i,role=role,deck=str(DECK),ready=ready,game=g,before=before,after=after,
                              pins=locked,cpu=cpu())
                buffer = json.dumps(record,allow_nan=False,separators=(',',':')).encode()
                temp = file.with_suffix('.partial')
                temp.write_bytes(gzip.compress(buffer,compresslevel=4,mtime=0))
                assert not file.exists()
                temp.replace(file)
                print(role,i,count,after['n'],after['lessons'],round(cpu(),2),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    if sys.argv[1]=='allocate':
        allocate()
    else:
        run(sys.argv[1])
