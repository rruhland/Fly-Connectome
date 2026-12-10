"""Recover optically observed outcomes on unchanged natural TT503 practice."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt525_optical_margin as optical
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=optical.ROOT;T=optical.T;C=T.C
PLAN=ROOT/'baseline-protocol.json';DATA=ROOT/'natural-optical.json.gz'

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed selected natural data')
        return p
    all_pairs=_read(optical.PAIRS)['rows']
    exclude=sorted({r['case']['id'] for r in all_pairs if r['case']['role']!='practice'})
    P=[x for x in _read(C.CORPUS)['rows'] if x['source']!='family' and x['id'] not in exclude]
    deck=[]
    for w in ('compact','lateral'):
        q=sorted((r for r in P if r['card']['exposure']==w),key=lambda r:digest_json([525,r['id']]))[:12]
        deck.extend(dict(id=r['id'],key=r['key'],width=w) for r in q)
    paths=[Path(__file__),Path(optical.__file__),optical.PAIRS,C.CORPUS]
    p=dict(pins={str(f):_hash(f) for f in paths},excluded_paired_hold_parents=exclude,assigned=deck,
           stage='Select up to twelve natural unchanged complete first points per width by immutable hash, independent of their score. All received shots retained including missing optics and actual faults. Exclude every old held parent.')
    _write(PLAN,p);return p

def recapture(job):
    w=T.WORK_STOCK[job['key']];start=process_time()
    with patch.object(C.NEAR.source,'far',C.NEAR.local.partner):
        g=C.NEAR.local.court.native(w['card'],w['shot'],'phased',forced=w['actions'])['record']
    if digest_json([g[k] for k in ('actions','events','placements')])!=w['physical_hash']:raise ValueError('Actual physical natural practice diverged')
    out=[]
    for r in w['receipt']:
        k=r['cut']
        if k is None:
            out.append(dict(leg=r['leg'],actual_legal=r['paid'],cause_observed=r['kind'],no_cue=True));continue
        cue=g['public_demonstration'][k['t']]
        if any(not np.array_equal(cue[s],k[s]) for s in ('x','q','ref')):raise ValueError('Original causal stock cue diverged')
        z=optical.measure(g['public_demonstration'],k['t'],g['events'],r['leg'])
        if (z['grade']=='legal')!=r['paid']:raise ValueError('Actual optical receipt color grade diverged')
        out.append(dict(leg=r['leg'],cue=k['key'],optics=k['x'],actual_legal=r['paid'],cause_observed=r['kind'],**z))
    return C.servo.util.normalize(dict(id=w['id'],key=w['key'],width=w['card']['exposure'],receipts=out,
        controls=len(w['actions']),physical_hash=w['physical_hash'],no_feed=w['no_feed'],cpu_s=process_time()-start))

def run(cores):
    p=seal()
    d=_read(DATA) if DATA.exists() else dict(protocol=_hash(PLAN),rows=[])
    if d['protocol']!=_hash(PLAN):raise ValueError('Changed stock source on resume')
    existing={r['id']:r for r in d['rows']};jobs=[r for r in p['assigned'] if r['id'] not in existing]
    if jobs:
        with get_context('spawn').Pool(len(cores),initializer=T.init,initargs=(tuple(cores),)) as w:
            for v in w.imap_unordered(recapture,jobs,chunksize=1):
                existing[v['id']]=v;d['rows']=[existing[a['id']] for a in p['assigned'] if a['id'] in existing]
                _write(DATA,d);print('TT525 natural',v['id'],v['width'],len(v['receipts']),
                    sum(r.get('signed_landing_slack') is not None for r in v['receipts']),flush=True)
    return d

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=p.parse_args();run(a.cores)
