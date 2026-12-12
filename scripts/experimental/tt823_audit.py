"""Audit public feedback, complete practice points and first changed commands."""
from pathlib import Path
from statistics import median
from . import tt823_competence as M
from .tt4_transfer_trial import _read,_write,_hash

P,W,J = M.P,M.W,M.J


def baseline(i):
    return W.source(i)


def audit(role,p,m):
    base = role=='base'
    mem = None if base else M.initial(p,role)
    points,files = [],[]
    count = won = wing = wing_paid = cpu = 0
    for i,c in enumerate(p['cases']):
        f = baseline(i) if base else M.path(role,i)
        z = _read(f)
        q = z['point']
        assert q['card']==c['card'] and q['shot']==c['shot'] and q['reason']!='timeout'
        if base:
            assert z['protocol']==_hash(M.L.PLAN)
        else:
            assert z['protocol']==_hash(M.PLAN) and z['start']==mem.state()
            assert z['i']==i and z['role']==role
            mem,trace = J.verify(dict(points=[q]),m,mem,True)
            assert trace==z['trace'] and mem.state()==z['end']
        cpu += z['cpu_s' if base else 'cpu']
        hits = list(P.native_rows(q,pilot=True))
        assert sum(v['legal'] for v in hits)==q['closing_count']
        for h,w,b in zip(hits,q['windows'],q['credit'],strict=True):
            if W.cue(w['ticks'][0]['x']):
                count += 1
                won += h['legal']
                if not base:
                    r = b['eligibility']['route']
                    assert r['key']==W.key(w['ticks'][0]['x']).tolist()
                    wing += r['use']
                    wing_paid += r['use'] and h['legal']
        files.append(_hash(f))
        points.append(q)
    scores = [q['closing_count'] for q in points]
    coverage = P.summarize([(i,q,True) for i,q in enumerate(points)],P.coverage.calibration())
    return dict(scores=scores,total=sum(scores),median=median(scores),first=sum(scores[:9]),
        left=count,left_paid=won,wing=wing,wing_paid=wing_paid,coverage=coverage,files=files,
        end=mem.state()['n'] if mem else None,cpu=cpu),points


def compare(a,b):
    changes = []
    for i,(p,q) in enumerate(zip(a,b,strict=True)):
        assert p['card']==q['card'] and p['shot']==q['shot']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(j for j,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = max(j for j,w in enumerate(p['windows']) if w['t']<=t)
        v,w = p['windows'][k],q['windows'][k]
        assert v['t']==w['t'] and v['pre']==w['pre']
        n = t-v['t']+1
        assert v['ticks'][:n]==w['ticks'][:n]
        def receipt(pt):
            return W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
        assert receipt(p)==receipt(q)
        changes.append(dict(i=i,leg=k,t=t,paid=[x['credit'][k]['legal'] for x in (p,q)],
                            scores=[x['closing_count'] for x in (p,q)]))
    return dict(changes=changes,gain=sum(v['paid']==[True,False] for v in changes),
          loss=sum(v['paid']==[False,True] for v in changes),
          opening_loss=sum(v['paid']==[False,True] and not v['leg'] for v in changes))


def run():
    p = M.check()
    m = J.D.Motor()
    m.wing = W.Wing(m)
    s,g = {},{}
    with M.context(),M.patch.object(P,'family',M.L.family):
        for k in ('base',*M.ROLES):
            s[k],g[k] = audit(k,p,m)
    base = s['base']
    paired = {k:compare(g[k],g['base']) for k in M.ROLES}
    transfer = {}
    for k in M.ROLES:
        a,b = s[k],paired[k]
        transfer[k] = (a['total']>base['total'] and a['median']>base['median']
            and a['left_paid']>base['left_paid'] and not b['opening_loss'] and a['coverage']['reply_rate']>=.98)
        print(k,a['scores'],a['total'],a['median'],a['left_paid'],a['left'],a['wing_paid'],a['wing'],
              a['coverage']['answered'],b['gain'],b['loss'],transfer[k],flush=True)
    a = s['carry']
    learned = (transfer['carry'] and a['total']>max(s[k]['total'] for k in ('cold','locked'))
               and a['total']>=s['imitate']['total'] and a['first']>s['cold']['first'])
    contrasts = {k:compare(g['carry'],g[k]) for k in M.ROLES[1:]}
    print('learning',learned)
    _write(M.ROOT/'summary.json',dict(protocol=_hash(M.PLAN),audit=_hash(Path(__file__)),results=s,
                                    paired=paired,contrasts=contrasts,transfer=transfer,learned=learned))


if __name__=='__main__':
    run()
