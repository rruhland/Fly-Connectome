"""Independently replay the paired-horizon physical game and render its actual point."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt286_expanded_flight_audit as movies
from . import tt381_joint_height_opponent as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal(); src=t.ROOT/'mixed.json.gz';doc=t.h.finished(src,t.N);output=t.ROOT/'media';output.mkdir(exist_ok=True)
    tally=[]
    known={11913,4361};record={}
    for c,r in zip(doc['cards'],doc['rows'],strict=True):
        i=c['id']
        if i not in known:continue
        f=output/f'{i}-native.json'
        exp=next(x for x in p['full_active']['assessment'] if x['id']==i)
        if c!=exp:raise ValueError('Wrong genuine held game')
        if not f.exists():
            with (t.coach(t.draw,Counter()),t.h.old.base.native.driver.enabled(),t.low.base.native.centered(doc['ready']),
                  closing(t.OP.arena()) as a):
                a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);trace=t.Trace(a)
                with patch.object(a,'_contacts',trace.capture):
                    for u in r['actions']:a.exchange(u,np.zeros(5))
                actual=a.point_placements(); measured=trace.result(actual,a.events)
                compare=lambda v:digest_json(v)
                if compare([a.events,actual,measured])!=compare([r['events'],r['placements'],r['tt278']]):
                    raise ValueError('Independent playback did not reproduce actual contacts or timed paths')
                scores=t.h.old.base.native.audit(a.events,opening_side=1)
                if compare(scores)!=compare(r['score']):raise ValueError('Official own and far stroke scores diverged')
                card=dict(id=i,protocol=_hash(t.PLAN),input_tape=_hash(src),actual_native_s=a.data.time,
                          scored=[scores['learner'],scores['opponent']],same_full_event_sha256=compare(a.events),
                          same_native_trace_sha256=compare(measured),real_commands=len(r['actions']),
                          invites=r['tt381']['invitations'],replay_observations=measured)
            _write(f,card)
        data=_read(f)
        if data['input_tape']!=_hash(src) or data['protocol']!=_hash(t.PLAN):raise ValueError('Archived trace changed')
        tally.append(dict(id=i,native_file=str(f),sha256=_hash(f)));record[i]=data
    if set(record)!=known:raise ValueError('Missing either of the two fully played alternate level examples')
    film=output/'11913-upper-and-lower'; movie=film.with_suffix('.mp4'); receipt=film.with_suffix('.json')
    if not movie.exists() or not receipt.exists():
        with t.coach(t.draw,Counter()),t.h.old.base.native.driver.enabled():
            movies.movie(src,film,'Real mixed-height opponent  |  Full uncut point',shot=11913)
    info=_read(receipt)
    if (info['source_sha256']!=_hash(src) or info['video_sha256']!=_hash(movie) or
        info['clearance']['penetration_samples'] or info['summary']['legal']!=record[11913]['scored'][0]):
        raise ValueError('The real-time full-point film or clearance audit did not verify')
    _write(output/'verification.json',dict(plan=_hash(t.PLAN),command_replay=tally,film=str(movie),film_sha256=_hash(movie),
                                           clearance_and_frames_sha256=_hash(receipt)))
    print('TT381 independently verified both mixed points and movie',record[11913]['scored'],info['clearance'],flush=True)


if __name__=='__main__':run()
