"""Verify the first direct rise at every wrist and hybrid opening."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2332_wrist_choice as M
from .tt4_transfer_trial import _read,_write,_hash

T,R = M.T,M.T.R
ROOT = M.ROOT


def path(i):
    return ROOT/f'first-{i}.json.gz'


def replay(a,p,r,bank,limits):
    j = r['onset']
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    # The prefix is unchanged. The old public camera packet is valid at the
    # intervention. No subsequent packet or prior teacher choice is consumed.
    x = p['trace'][j]['estimates'][r['role']]
    stride,lo,hi = limits
    ref = np.array(_read(R.C.S.C.NEAR.source.PLAN)['ready'])
    for step in range(240):
        if step==j:
            q = a.joints.copy()
            np.testing.assert_array_equal(q,r['q'])
            np.testing.assert_array_equal(ref,r['ref'])
            t = dict(x=x,q=q,ref=ref)
            tape = M.F.gesture(t,limits,bank,1)
            assert np.max(np.abs(tape))<=.8
            choice = M.options(x,q,bank)
        u = (np.array(p['actions'][step]) if step<j else
             np.r_[tape[step-j],0.] if step<j+32 else np.zeros(6))
        end,cap,info = R.C.O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        award = T.first_reply(a.events)
        if award or end:
            assert step>=j
            assert bool(award)==bool(r['curves']['earlier'][0][0])
            return dict(role=r['role'],award=award,commands=step+1,
                events=list(a.events),control=tape.tolist(),choice=choice)
    raise AssertionError('Unresolved direct stroke')


def run(slot):
    slot = int(slot)
    with np.load(M.F.BANK) as f:
        bank = dict(f)
    with R.setup(slot,'common134') as (env,_),R.C.S.C.NEAR.local.partner.enabled([]):
        a,limits = env[0],np.array(env[-1])
        hardware = R.hardware(a)
        for i in range(slot,8,3):
            proofs = []
            for r in _read(T.path(i))['rows']:
                g = _read(T.source(i,r['role']))
                assert hardware==g['hardware']
                proofs.append(replay(a,g['points'][0],r,bank,limits))
            _write(path(i),dict(source=_hash(T.path(i)),proofs=proofs))
            print(i,[bool(x['award']) for x in proofs],flush=True)


def report():
    s = M.report()
    assert s==_read(ROOT/'summary.json')
    paths = [Path(__file__),M.PLAN,ROOT/'summary.json',T.Y.SUMMARY]
    exact = [i for i,v in enumerate(_read(T.Y.SUMMARY)['games']) if v['exact']]
    paired = {role:{k:0 for k in g} for role,g in s['stats'].items()}
    count = 0
    with np.load(M.F.BANK) as f:
        bank = dict(f)
    for i in range(8):
        d = _read(path(i))
        paths.append(path(i))
        assert d['source']==_hash(T.path(i))
        limits = np.array(_read(T.source(i,T.ROLES[0]))['limits'])
        for j,(r,p) in enumerate(zip(_read(T.path(i))['rows'],d['proofs'],strict=True)):
            info = s['rows'][2*i+j]
            assert p['role']==r['role']==info['role']
            t = dict(x=r['public'],q=r['q'],ref=r['ref'])
            np.testing.assert_allclose(p['control'],M.F.gesture(t,limits,bank,1),atol=1.e-12)
            assert p['award']==T.first_reply(p['events'])
            assert bool(p['award'])==info['paid'][1]
            assert p['commands']==p['events'][-1]['step']
            count += p['commands']
            for k,v in p['choice'].items():
                assert v==info[k]
            if i in exact:
                for mode,action in info['actions'].items():
                    paired[r['role']][mode] += int(info['paid'][action])
    return dict(pins=T.S.W.T.G.B.A.pins(paths),exact=exact,paired=paired,commands=count,
                verified=16,passed=s['provisional'])


if __name__=='__main__':
    if sys.argv[1]=='report':
        result = report()
        _write(ROOT/'verified.json',result)
        print(result['paired'],result['commands'])
    else:
        run(sys.argv[1])
