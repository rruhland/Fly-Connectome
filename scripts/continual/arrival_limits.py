"""CL225. Separate early and later ball failures under the different rally histories."""
from pathlib import Path
from collections import Counter
from time import process_time
import numpy as np
from .arrival_games import ROOT,Deck,digest,_read,_write
from . import delivery_audit as check


def reason(p,d,won):
    if won:
        return 'legal'
    if not d['near_contact']:
        return 'miss'
    sep = check.separation(p,'learner_racket',d['near_contact'])
    if sep['velocity'][1]<=0:
        return 'nonforward'
    return 'forward_fault'


def collect(panel,k,data):
    rows = []
    root = Deck(panel).root if k=='stock' else ROOT/f'panel-{panel}'
    for game,f in enumerate(sorted(root.glob(f'case-*/{k}/direct/fixed-*.json.gz'))):
        assert data['pins'][str(f)]==digest(f)
        g = _read(f)
        for p in g['points']:
            for j,w in enumerate(p['windows'][1:],1):
                d = p['placements']['delivered'][j]
                line = d.get('receive_line')
                h = line['xyz'][2] if line else None
                won = p['credit'][j]['legal']
                row = dict(panel=panel,game=game,launch=p['card']['id'],leg=j,won=won,height=h,result=reason(p,d,won))
                if k!='stock':
                    rec = data['checks'][k]['records'][len(rows)]
                    assert rec['launch']==row['launch'] and rec['game']==game and rec['leg']==j and won==rec['paid']
                    margin = None
                    if rec['label'] is not None and d['near_contact']:
                        margin = 1000*(d['near_contact']['time']-rec['label']/60)
                        assert margin>0
                    row.update(lead=rec['lead'],source=rec['source'],label_margin_ms=margin)
                rows.append(row)
    assert len(rows)==data['players'][k]['replies'][0]
    return rows


def summarize(rows):
    out = {}
    for sub,name in (([r for r in rows if r['leg']==1],'first'),([r for r in rows if r['leg']>1],'later')):
        h = [r['height'] for r in sub if r['height'] is not None]
        margin = [r['label_margin_ms'] for r in sub if r.get('label_margin_ms') is not None]
        out[name] = dict(n=len(sub),counts=dict(Counter(r['result'] for r in sub)),heights=[min(h),max(h)] if h else [],
                        margin_ms=min(margin,default=None),
                        lead=float(np.median([r['lead'] for r in sub])) if sub and 'lead' in sub[0] else None)
    return out


def report():
    start = process_time()
    files = [Path(__file__),Path(check.__file__)]
    all_rows = {'stock':[],'frozen':[],'online':[]}
    scores = {k:[] for k in all_rows}
    for panel in (0,1):
        path = ROOT/f'panel-{panel}/results.json'
        files.append(path)
        data = _read(path)
        assert all(digest(f)==v for f,v in data['pins'].items())
        for k in all_rows:
            all_rows[k].extend(collect(panel,k,data))
            scores[k].extend(data['players'][k]['scores'])
    players = {}
    for k,rows in all_rows.items():
        v = scores[k]
        players[k] = dict(total=sum(v),median=float(np.median(v)),longest=max(v),zeros=v.count(0),**summarize(rows))
    return dict(players=players,rows=all_rows,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'limits.json',result)
    for k,v in result['players'].items():
        print(k,v)
