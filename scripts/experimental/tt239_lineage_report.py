"""Join exact issued old/new roots to actually earned examples, offline only."""
from pathlib import Path

import numpy as np

from . import tt239_streaming_coreset as bank
from . import tt239_memory_replay as replay
from .tt4_transfer_trial import _hash, _read, _write
from .tt150_paid_center import project


def report():
    trace=_read(replay.TRACE)
    if not trace['complete'] or trace['protocol']!=_hash(replay.PLAN):
        raise ValueError('Need exact historical decision prefix evidence first')
    stream,ages,serial=bank.read_motion(bank.STREAM)
    attached={bank.signature(r):i for i,r in enumerate(stream)}
    meta=_read(bank.ROOT/'built.json')
    a,b=map(_read,(bank.START,bank.END))
    old,fifo=map(_read,(bank.OLD,bank.FINAL))
    x=np.asarray([bank.descriptor(v) for v in stream])
    q=np.asarray([v[0] for v in stream])
    montage=[]
    for f in trace['rows']:
        row=dict(release=f['id'],whole_returns=f['control_own'],arms={})
        for name,v in f['arms'].items():
            i=f['index']; source=old if name=='old' else fifo
            ex=source['rows'][i]['placements']['delivered']
            note=v['plans'][-1]; k=note['tick']
            out=dict(issued_at=k,kind=note.get('issued_kind'),root_core=note.get('chosen_path',[])[-1]['kind'],
                     signed=note['signed_issued_control'],context=note['public_query'],
                     first_returned=ex[0]['near_landed'],
                     next_arrival_projected=list(project(ex[1]['receive_line'])[:2])
                        if len(ex)>1 and ex[1]['receive_line'] else None,origins=[])
            for origin in note['direct_roots']:
                j=attached[origin['exact_bank_member']]
                piece=stream[j];tag=piece[2]
                n=tag[1]-serial
                h=a if n<=0 else b
                index=(31+n) if n<=0 else n-1
                if not 0<=index<len(h['rows']) or tag[0]!='live':
                    raise ValueError('Not an actually earned chronological reward')
                case=h['cards'][index]
                evidence=dict(tag=tag,age=32+n,release=case['id'],actual_own=h['rows'][index]['score']['learner'],
                              return_number=tag[2],retrieval_distance=origin['distance'],banks={})
                for kind, stats in meta['stats'].items():
                    ids=np.asarray(stats['allowed_indices'],dtype=int)
                    dist=np.linalg.norm(x[ids]-x[j],axis=1)
                    neighbor=int(ids[np.argmin(dist)])
                    evidence['banks'][kind]=dict(retained=bool(j in ids),nearest_archive_motion=float(dist.min()),
                         nearest_motion_age=int(32+ages[neighbor]),
                         nearest_context_distance=float(np.linalg.norm(q[ids]-q[j],axis=1).min()))
                out['origins'].append(evidence)
            row['arms'][name]=out
        montage.append(row)
    _write(bank.ROOT/'identified-motions.json',dict(source=_hash(replay.TRACE),rows=montage,
           interpretation='Source cases selected by archival whole-game score spread, not a denominator. '
           'Crossplay inputs and issued controls were reproduced exactly, but no motion-removal necessity test.'))


if __name__=='__main__':
    report()
