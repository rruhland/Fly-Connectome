"""Plot the two actual rebound flights on the identical held second ball."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import tt405_physical_batch as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

SHOT=15581
LEG=1
OUT=study.ROOT/'media'


def physical(role):
    src=study.ROOT/f'{role}.json.gz'
    tape=_read(src)
    card,row=next((c,r) for c,r in zip(tape['cards'],tape['rows'],strict=True) if c['id']==SHOT)
    law=study.LAW
    with (law.coach(law.draw,Counter()),law.h.old.base.native.driver.enabled(),
          law.low.base.native.centered(tape['ready']),closing(law.OP.arena()) as arena):
        arena.launch(row['shot'],card=card)
        arena.partner.reset(seed=card['seed'])
        trace=[]; native=arena._contacts
        def capture(incoming):
            native(incoming)
            trace.append([float(arena.data.time),*arena.ball])
        with patch.object(arena,'_contacts',capture):
            for u in row['actions']:
                arena.exchange(u,np.zeros(5))
        placements=arena.point_placements()
        if digest_json([arena.events,placements])!=digest_json([row['events'],row['placements']]):
            raise ValueError('Original native ball changed')
        offer=placements['delivered'][LEG]
        start=offer['far_contact']['time']
        contact=offer['near_contact']['time']
        release=next(e for e in arena.events if e.get('collider')=='learner_racket' and
                     e['kind']=='separation' and e['time']>=contact)
        landing=next(e for e in arena.events if e['time']>release['time'] and e['kind']=='bounce')
        info=dict(tape_sha256=_hash(src),native_sha256=digest_json(arena.events),
                  incoming=law.h.arrival(arena.events,offer),contact_s=contact,incoming_start_s=start,
                  outgoing_velocity_mps=release['velocity'],first_bounce=landing,score=[row['score']['learner'],row['score']['opponent']],
                  eligible_reply=LEG+1<len(placements['delivered']),paid=offer['near_landed'])
    return info,np.array(trace)


def run():
    OUT.mkdir(exist_ok=True)
    ordinary,left=physical('blank')
    trained,right=physical('learned')
    if ordinary['incoming']!=trained['incoming'] or ordinary['paid'] or not trained['paid'] or not trained['eligible_reply']:
        raise ValueError('Expected the exact matched second ball and genuine powered answer')
    fig,ax=plt.subplots(figsize=(8.6,4.3),layout='constrained')
    shared=left[(left[:,0]>=ordinary['incoming_start_s']) & (left[:,0]<=min(ordinary['contact_s'],trained['contact_s']))]
    ax.plot(shared[:,2],shared[:,3],color='#8396a3',ls='--',lw=1.5,label='Same incoming ball')
    colors=('#aa4739','#087665')
    for (proc,pts,label,color) in [(ordinary,left,'Before reward learning',colors[0]),(trained,right,'After reward learning',colors[1])]:
        end=proc['first_bounce']
        outbound=pts[(pts[:,0]>=proc['contact_s']-1e-8)&(pts[:,0]<=end['time']+1e-8)]
        ax.plot(outbound[:,2],outbound[:,3],color=color,lw=2.7,label=label)
        ax.scatter(end['ball'][1],end['ball'][2],color=color,s=45)
    ax.plot([-1.37,1.37],[.76,.76],lw=3,color='#435d67',solid_capstyle='butt')
    ax.plot([0,0],[.76,.9125],lw=3.5,color='#435d67')
    ax.text(.12,.917,'Net',fontsize=9,color='#435d67')
    ax.text(-.63,.71,'Arm’s half',fontsize=10,color='#435d67')
    ax.text(.42,.71,'Opponent’s half',fontsize=10,color='#435d67')
    ax.set(xlabel='Distance along table from net (m)',ylabel='Ball-center height (m)',ylim=(.67,None))
    ax.set_title('The same second shot landed on opposite sides of the net',loc='left',fontweight='bold')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper right',fontsize=9,frameon=False)
    fig.savefig(OUT/'15581-flight.png',dpi=160)
    plt.close(fig)
    _write(OUT/'15581-flight.json',dict(release=SHOT,delivery=LEG+1,blank=ordinary,learned=trained))


if __name__=='__main__':
    run()
