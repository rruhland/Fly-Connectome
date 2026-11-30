"""Independent action-only checks and the earliest raw public takeover on the donor."""

import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt228_public_registration as p
from .tt4_transfer_trial import _hash, _read, _write
from .tt37_opponent_audit import CourtClearance

PLAN,OUT=(p.t.ROOT/f for f in ('camera-verification.protocol.json','camera-verification.json.gz'))
REPLAYS={12968:('ordinary','public-warp','late-only'),3395:('ordinary','cue-independent','public-warp'),
         11127:('ordinary','cue-independent','public-warp')}


class RawDirectionJoin(p.Borrow):
    """Same learned position program, gated on the earliest live stereo direction."""

    def command(self,tick,q,ref,cue,standard):
        if cue.early is None:return standard
        if cue.forecast is not None:return super().command(tick,q,ref,cue,standard)
        if cue.feed is None:raise ValueError('An incoming declaration lacks the public coaching trigger')
        start=max(cue.feed['at'],int(round(cue.feed['phase']+self.d['ledger']['startup_delay_ticks'])))
        self.start=start; j=tick-start
        if not 0<=j<len(self.d['next_ref']):return standard
        if self.first is None:self.first=dict(tick=tick,read_q=q.tolist(),read_ref=ref.tolist())
        self.issued+=1
        return np.clip((self.d['next_ref'][j]-ref)/self.stride,-.8,.8)


def seal():
    d=_read(p.OUT)
    if not d['complete'] or d['protocol']!=_hash(p.PLAN):raise ValueError('Need completed fixed camera screen')
    x=dict(artifacts={str(f):_hash(f) for f in (p.OUT,p.MODEL,p.PLAN,Path(__file__).resolve().relative_to(Path.cwd()))},
           replay={str(k):list(v) for k,v in REPLAYS.items()},
           boundary='Apart from action-only checks of selected old signed commands, one new diagnostic on the already trained source will allow catch-up to the same learned joint trajectory as soon as the pair of RGB views visibly shows raw far return direction. It issues no learned preparation before that actual raw cue. After the first coherent forecast it uses the unchanged late-only registration. Does not test intermediate feed-only delays, invent an upper bound, or re-open held releases. No training, real first offer and already designated continuation only.')
    if PLAN.exists() and _read(PLAN)!=x:raise ValueError('Changed verification')
    _write(PLAN,x)


def run():
    p.STATION.nice_required();d=_read(p.OUT);m=_read(p.MODEL);plan=_read(PLAN);start=process_time()
    if any(_hash(Path(f))!=sha for f,sha in plan['artifacts'].items()):raise ValueError('Changed verified artifacts')
    replay=[]
    with p.STATION.station(_read(p.STATION.PLAN),'center',cameras=False):
        a=p.t.MP.arena(width=64,height=48); cad=p.t.MP.arena(width=64,height=48,detail='cad')
        guard=CourtClearance(cad.model,articulated=True)
        try:
            for r in d['rows']:
                spec=r['spec'];c=spec['card'];i=c['id']
                for k in REPLAYS.get(i,()):
                    src=p.recording(spec);same=p.t.prefix(a,src,c,0)
                    actual=r['arms'][k]
                    x=p.t.replay(a,same,c,src,np.asarray(actual['actions']),guard)
                    if (x['event_sha256']!=actual['event_sha256'] or x['landed']!=actual['actual_paid']
                        or x['near_shot_netted']!=actual['referee_net_help'] or not x['same_receive_line']):
                        raise ValueError('Independent stock exact action replay diverged')
                    replay.append(dict(release=i,arm=k,event_sha256=x['event_sha256'],controls=len(x['controls']),
                                       clarity=x['clearance'],physical_contact=x['actual'],powered_answer=x['score']['opponent']>=2))
        finally:a.close();cad.close()
    m['u']=np.asarray(m['u']);m['next_ref']=np.asarray(m['next_ref']);s=_read(p.STATION.PLAN)
    spec=d['rows'][0]['spec'];r=p.recording(spec)
    with p.STATION.actor_resources(s,'center') as box:
        cad=p.t.MP.arena(width=64,height=48,detail='cad')
        try:
            with patch.object(p,'Borrow',RawDirectionJoin):
                raw=p.execute(box,spec,r,'late-only',m,clearance=CourtClearance(cad.model,articulated=True))
        finally:cad.close()
    if raw['native_incoming_sha256']!=d['rows'][0]['arms']['ordinary']['native_incoming_sha256']:
        raise ValueError('Changed actual donor incoming in raw-direction timing probe')
    _write(OUT,dict(protocol=_hash(PLAN),action_only_replays=replay,earliest_direction_diagnostic=raw,cpu_s=process_time()-start))
    print('verified',len(replay),'earliest cue trial',raw['actual_paid'],raw['powered_answer'],raw['first_touch'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','run'));globals()[a.parse_args().stage]()
