"""CL452. Compare real rally initial states with actual simulated opponent contacts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np

ROOT = Path('artifacts/cl452_rally_distribution')
SOURCE = '300f4bf19556dd8eb69663f46de7f642008048b746321cc98754150a4e0e1237'
PLAYERS = ('cl405_experience_attention/fixed/live-1',
           'cl431_phase_preview/reset/live-1','cl431_phase_preview/carry/live-0')
KEYS = ('width','depth','height','lateral','toward','vertical','spin')
TURN = np.array([-1.,-1.,1.]*3)


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def vector(row):
    return np.array([row[f'{part}_{k}'] for part in ('pos','vel','w_vel') for k in 'xyz'])


def stats(v):
    a = v if v[4]<0 else v*TURN
    return np.r_[a[:4],-a[4],a[5],np.linalg.norm(a[6:])]


def quantile(values,limits):
    if not len(values):
        return dict(n=0)
    a = np.asarray(values)
    return dict(n=len(a),percentiles=np.percentile(a,[5,50,95],axis=0).round(4).tolist(),
                below=(a<limits[0]).sum(0).tolist(),above=(a>limits[1]).sum(0).tolist())


def analyze(games,source,limits,scale):
    early,later,switches,launches = [],[],[],[]
    reasons = {}
    restarts = earned = replies = consecutive = 0
    for g in games:
        assert g['complete']
        streak = 0
        for i,p in enumerate(g['points']):
            assert p['opening_count']==streak
            reasons[p['reason']] = reasons.get(p['reason'],0)+1
            if i:
                restarts += 1
            shot = p['shot']
            v = source[shot['id']]
            assert np.array_equal(vector(shot),v*TURN) or np.array_equal(vector(shot),v)
            launches.append(shot['id'])
            touched = [e for e in p['events'] if e['kind']=='contact' and e['side']==-1]
            exits = [e for e in p['events'] if e['kind']=='separation' and e['collider']=='rival_racket']
            assert len(touched)==len(exits)
            assert all(a['time']<=b['time'] for a,b in zip(touched,exits))
            paid = [e for e in p['events'] if e['kind']=='legal_return']
            opponent = sum(e['side']==-1 for e in paid)
            wins = p['closing_count']-p['opening_count']
            assert wins>=0 and sum(e['side']==1 for e in paid) in (wins,wins+1)
            assert 0<=max(0,opponent-1)<=wins
            earned += wins
            replies += max(0,opponent-1)
            streak += wins
            last = None
            changed = False
            for j,e in enumerate(exits):
                v = np.r_[e['ball'],e['velocity'],e['spin']]
                v[2] -= .76
                row = stats(v)
                (early if j==0 else later).append(row)
                if last is not None:
                    diff = abs(row-last)
                    switches.append(diff)
                    big = int(sum(diff[3:]>=scale[3:]))>=2
                    consecutive += int(big and changed)
                    changed = big
                last = row
        assert streak==g['returns']
    s = np.asarray(switches)
    return dict(games=len(games),reasons=reasons,restarts=restarts,earned=earned,replies=replies,
                matched_launches=len(launches),distinct_launches=len(set(launches)),
                opening=quantile(early,limits),later=quantile(later,limits),
                transitions=len(s),median_change=np.median(s,axis=0).round(4).tolist(),
                multiple=int(((s[:,3:]>=scale[3:]).sum(1)>=2).sum()),consecutive=consecutive)


def main(path):
    start = process_time()
    assert digest(path)==SOURCE
    source = {r['id']:vector(r) for r in json.loads(path.read_text())}
    assert len(source)==13088
    corpus = np.stack([stats(v) for v in source.values()])
    limits = np.percentile(corpus,[5,95],axis=0)
    # A descriptive change scale per coordinate, with no temporal order assumed.
    scale = np.subtract(*np.percentile(corpus,[75,25],axis=0))*.5
    report = dict(keys=KEYS,source=SOURCE,reference=quantile(corpus,limits),
                  change_threshold=scale.tolist(),players={})
    files = [Path(__file__),ROOT/'PROTOCOL.md']
    for k in PLAYERS:
        f = Path('artifacts')/(k+'.json.gz')
        files.append(f)
        with gzip.open(f) as fp:
            games = json.load(fp)['games']
        report['players'][k] = analyze(games,source,limits,scale)
    report['pins'] = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    report['cpu'] = process_time()-start
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['reference'])
    for k,r in report['players'].items():
        print(k,r['earned'],r['replies'],r['later'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
