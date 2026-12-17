"""CL428. Share one stereo exposure between ball and body during active play."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import sync_limits as prior,shared_frames_deck as deck,sync_openings as matched
from .sync_limits import play,game,replay,skill,audit,digest,_read,_write
from .shared_frames_deck import ROOT

SCHEDULE = (8,4,0,8)
original = play.point


class Delay(skill.Delay):
    def reset(self):
        super().reset()
        self.age = 4


def shared(a,res,env,roi,*args,**kwargs):
    create = roi.observer
    wide = res[0]
    class Reuse:
        def capture(self):
            camera = sensor.camera
            assert not camera.last_cropped and camera.last_frame is not None
            assert len(camera.rows)==2*self.count+1
            self.count += 1
            return camera.last_frame
    shared_camera = Reuse()
    shared_camera.count = 0
    sensor = None
    def observer(rig,dt,dense,proxy):
        nonlocal sensor
        assert not dense and proxy is shared_camera
        sensor = create(rig,dt,dense,wide)
        regions = sensor.camera.regions
        def field():
            return regions() if len(sensor.camera.rows)%2 else (None,'shared')
        sensor.camera.regions = field
        return sensor
    with patch.object(roi,'observer',observer):
        data = original(a,(shared_camera,*res[1:]),env,roi,*args,**kwargs)
    counts = dict(sensor.camera.count)
    assert counts['shared']==shared_camera.count==(len(data['obs'])+3)//4
    assert counts['scheduled_stereo']==(len(data['obs'])+1)//2
    return dict(data,frames=counts)


@contextmanager
def context():
    source = prior.ROOT/'results.json'
    assert _read(source)['within']
    files = {Path(__file__),Path(prior.__file__),Path(deck.__file__),source,prior.ROOT/'openings.json',
             prior.ROOT/'verified.json',deck.ALLOCATION}
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(skill,Movement=prior.Movement,Delay=Delay),
          patch.multiple(play,ROOT=ROOT,point=shared,_write=save,Rally=prior.Rally,SCHEDULE=SCHEDULE),
          patch.multiple(audit,ROOT=ROOT,SCHEDULE=SCHEDULE),patch.object(matched,'SCHEDULE',SCHEDULE),
          patch.object(play.allocation,'ALLOCATION',deck.ALLOCATION),play.context()):
        yield


def score():
    d = audit.report()
    files = {Path(__file__),Path(matched.__file__)}
    games = {}
    for i,k in enumerate(play.ROLES):
        p = ROOT/k/f'live-{i}.json.gz'
        files.add(p)
        games[k] = _read(p)['games']
        frames = [z['frames'] for g in games[k] for z in g['points']]
        d['stats'][k]['frames'] = {m:sum(r.get(m,0) for r in frames) for m in
            ('scheduled_stereo','shared','roi_used','direct_full','reacquired_full')}
    d['openings'] = {k:matched.openings(v) for k,v in games.items()}
    d['matched'] = {k:matched.match(games['carry'],games[k]) for k in play.ROLES[1:]}
    d['accurate'] = all(d['openings'][k]['scores']['all']['correct'][-1]>=12 for k in ('carry','reset'))
    for p in files:
        d['pins'][str(p.resolve().relative_to(Path.cwd()))] = digest(p)
    _write(ROOT/'results.json',d)
    print(d['carry'],d['within'],d['accurate'],d['cpu'])
    for k,v in d['stats'].items():
        print(k,v['scores'],v['total'],v['zeros'],v['median'],v['blocks'],v['age0'],v['age16'])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    s = int(sys.argv[1])
    with context():
        if s<8:
            (game.run if s<4 else replay.run)(s%4)
        else:
            score()
