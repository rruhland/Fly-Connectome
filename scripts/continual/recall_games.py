"""CL242. Run the verified CL225 harness with the CL241 direct readout."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
from . import arrival_games as run,arrival_batch as batch,arrival_audit as verify,recall_motor as motor
from .arrival_games import digest,_read,_write
from .recall_motor import ROOT,BANK

PLAN = ROOT/'PROTOCOL.md'
base_protocol = run.protocol


def export():
    from . import pose_recall_score as pilot
    files = {Path(__file__),PLAN,motor.prior.BANK,pilot.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (motor,motor.prior,motor.path,motor.cam,run,verify,batch,
                                             pilot,pilot.job,pilot.native.practice))
    assert _read(pilot.ROOT/'results.json')['advance']
    b,d,memory,_,_ = pilot.load(files)
    with np.load(motor.prior.BANK) as z:
        for k in ('coef','observer_cov','count'):
            memory[k] = z[k]
    np.savez_compressed(BANK,**memory)
    files.add(BANK)
    player = motor.Motor(False)
    seen = 0
    for j,(_,k,pt) in enumerate(pilot.native.trial.test.points(files)):
        i = d['index'][j]
        assert pt['card']['id']==b['launch'][i] and k==b['leg'][i]
        w = pt['windows'][k]
        cue = w['pre'][14-b['lead'][i]]
        tape,source,f = player.choose(cue['x'],cue['q'],cue['ref'])
        assert source==d['ids'][j,motor.path.ROLES.index('metric')]
        begin = 14-b['lead'][i]
        expected = d['u'][j,1+motor.path.ROLES.index('metric'),begin:]
        np.testing.assert_allclose(tape[:46-begin],expected,rtol=0.,atol=1.e-10)
        seen += 1
    assert seen==52
    _write(ROOT/'export.json',dict(cues=seen,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def protocol(slot,role):
    p = base_protocol(slot,role)
    p['gate'] = 'CL242 constrained practice recall on CL225 development launches'
    for f in (Path(__file__),Path(motor.prior.__file__),Path(batch.__file__)):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    return p


@contextmanager
def context():
    with patch.multiple(run,ROOT=ROOT,PLAN=PLAN,motor=motor,worker=batch.dedicated,protocol=protocol), \
         patch.multiple(verify,ROOT=ROOT,motor=motor):
        yield


def report(panel):
    with context():
        r = verify.report(panel)
    old = motor.prior.ROOT/f'panel-{panel}'
    meta = old/'results.json'
    previous = _read(meta)
    assert all(digest(k)==v for k,v in previous['pins'].items())
    for k in ('frozen','online'):
        former = sorted(old.glob(f'case-*/{k}/direct/fixed-*.json.gz'))
        current = sorted((ROOT/f'panel-{panel}').glob(f'case-*/{k}/direct/fixed-*.json.gz'))
        assert len(current)==len(former)==16
        assert all(previous['pins'][str(f)]==digest(f) for f in former)
        r['diff']['previous_'+k] = verify.compare([_read(f) for f in former],[_read(f) for f in current])
        r['players']['previous_'+k] = previous['players'][k]
    a,b = r['players']['online'],r['players']['previous_online']
    r['vs_previous'] = (a['median']>=b['median'] and a['zeros']<=b['zeros']
                        and r['diff']['previous_online']['margin']>0)
    for f in (Path(__file__),Path(motor.prior.__file__),Path(batch.__file__),meta,ROOT/'export.json'):
        r['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    return r


if __name__=='__main__':
    if sys.argv[1]=='export':
        export()
    else:
        panel = int(sys.argv[1])
        with context():
            run.batch(panel)
        result = report(panel)
        _write(ROOT/f'panel-{panel}/results.json',result)
        for k,v in result['players'].items():
            print(k,v['scores'],v['total'],v['median'],v['zeros'],v['replies'])
        print('repeat',result['repeat'],'vs_previous',result['vs_previous'],'online',result['online_gain'])
