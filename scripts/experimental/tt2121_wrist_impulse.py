"""Adapt the bounce response directly from wrist reversals and measured arm motion."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2120_wrist_response as R
from .tt4_transfer_trial import _hash,_read,_write

E,M,T = R.E,R.M,R.T
ROOT = Path('artifacts/tt2121_wrist_impulse')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(R.__file__),Path(E.__file__),Path(T.__file__),Path(M.__file__),
        R.ROOT/'summary.json',E.PLAN,R.A.ROOT/'summary.json']
    paths.extend(E.ROOT/f'{k}-{role}.json.gz' for _,k in E.JOBS for role in E.ROLES)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method='Historical V W X Y wrist-only sequence from table calibration. '
        'Keep drift, survey and limits. Update from public optical velocity '
        'reversal after subtracting local paddle speed estimated from encoders. '
        'Use bounded innovations to limit the influence of single outliers. '
        'Keep the response estimate across releases. No intermediate table '
        'games. Compare to archived reset, static and height-based carry.',
        gate='Reach ten on X and preserve ten on each of V W Y. Require native '
        'proof and command reissue. Check first-flight awards versus all arms.'))


def install(model):
    step = model.step
    def update(x,q,ref):
        n = len(model.hits)
        u = step(x,q,ref)
        if len(model.hits)==n:
            return u
        _,vin,speed,out,e = model.hits[-1]
        if speed-vin>.65 and .15<e<1.5:
            model.e = float(np.clip(model.e+.25*np.clip(e-model.e,-.16,.16),.45,1.1))
            model.trials += 1
        return u
    model.step = update


def run(slot):
    design()
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(int(slot)) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',E.PROFILES)):
        assert hw==_read(E.H.pilot.ROOT/'summary.json')['hardware']
        venue[0].max_steps = 1000000
        guard = E.J.audit.drops.audit_cad()
        for i,(seed,key) in enumerate(E.JOBS):
            w = E.D.make_world(key,view='wrist')
            try:
                E.A.X.U.configure(w,venue)
                if not i:
                    player,actor = E.create(w,venue,'static')
                    install(actor.bounce)
                    limits = np.asarray(w.limits)
                np.testing.assert_array_equal(limits,w.limits)
                before = player.checkpoint()
                trial,rgb = E.A.drop(w,player,seed,270)
                proof = E.D.check_drop(trial,guard)
                after = player.checkpoint()
                assert before['table']==after['table']
                _write(ROOT/f'{key}.json.gz',dict(plan=_hash(PLAN),trial=trial,rgb=rgb,
                    history=actor.history,proof=proof,before=before,after=after,limits=limits.tolist()))
                print(key,trial['score'],trial['reason'],after['bounce'],flush=True)
            finally:
                w.close()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['passed'])


def report():
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    lens = T.F.calibrate()['checkpoint']
    rows,files = [],[PLAN]
    for i,(seed,key) in enumerate(E.JOBS):
        path = ROOT/f'{key}.json.gz'
        files.append(path)
        d = _read(path)
        assert d['plan']==_hash(PLAN)
        t = d['trial']
        assert t['seed']==seed and t['physics']==_read(E.PLAN)['physics'][key] and t['view']=='wrist'
        assert t['ticks']==270 or t['reason']
        if not i:
            actor = M.player(nominal,np.asarray(d['limits']),lens,'static')
            install(actor.bounce)
            assert not actor.bounce.trials
        assert actor.bounce.state()==d['before']['bounce']
        actor.begin('bounce')
        for (obs,q,ref,x),u in zip(d['history'],t['actions'],strict=True):
            sight = None if obs is None else SimpleNamespace(center=np.asarray(obs[:2]),radius=obs[2])
            assert actor.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()==u
            assert actor.history[-1][-1]==x
        assert actor.bounce.state()==d['after']['bounce']
        assert d['proof']['gap']>0 and d['proof']['trace']==t['motor']['goals_and_force_sha256']
        awards = [e for e in t['events'] if e['kind']=='bounce']
        assert [e['index'] for e in awards]==[k for k,v in d['proof']['verified']]
        count = next((j for j,e in enumerate(awards) if e['index']!=j+1),len(awards))
        original = _read(E.ROOT/f'{key}-static.json.gz')['trial']
        if i==0:
            first = next(e['step'] for e in t['events'] if e['kind']=='contact')
            assert t['actions'][:first]==original['actions'][:first]
        rows.append(dict(key=key,count=count,ticks=t['ticks'],reason=t['reason'],state=actor.bounce.state(),
            first=awards[0]['rise'] if count else None,awards=len(awards)))
    return dict(pins={str(f):_hash(f) for f in files},rows=rows,passed=all(r['count']>=10 for r in rows))


if __name__=='__main__':
    run(sys.argv[1])
