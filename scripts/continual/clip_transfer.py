"""CL1250. Transfer a previously observed stationary bounce to an active forecast."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import optical_recall_kernel as kernel

ROOT = Path('artifacts/cl1250_clip_transfer')
CLIPS = ROOT.parent/'cl1225_passive_view/results.json'
MODEL = ROOT.parent/'cl666_motion_frame/results.json'
PANELS = {'cl1227_middle_play':'carry','cl1238_compact_transfer':'reference'}
PRIOR = .6591383105664117
KEYS = ('population','clip','mismatch','online','both')


def forecast(cue,gravity,ratio):
    t = cue['time']-2*cue['incoming']*ratio/gravity
    return 1000*(t-.5)


def evaluate(records,gravity,clip,mismatch):
    online = kernel.Recall(PRIOR,.02)
    both = kernel.Recall(clip,.02)
    for i,r in enumerate(records):
        assert r['offer']==i
        t = next((t for t in r['trace'] if t['opening']),None)
        row = dict(seed=r['seed'],offer=i)
        ratios = dict(population=PRIOR,clip=clip,mismatch=mismatch,online=online.predict(),both=both.predict())
        if t:
            cue = t['effect']['request']
            assert cue and t['opening']['ratio']==PRIOR
            pred = {k:forecast(cue,gravity,v) for k,v in ratios.items()}
            assert abs(pred['population']-1000*(t['opening']['time']-.5))<1.e-7
            row.update(at=1000*t['obs']['now'],pred=pred,ratios=ratios)
        lesson = next((x['effect']['ratio'] for x in r['trace'] if x['effect']['ratio'] is not None),None)
        if lesson is not None:
            online.observe(lesson)
            both.observe(lesson)
        row.update(lesson=lesson)
        if len(r['contacts'])>=2:
            row['truth'] = 1000*r['contacts'][1]['time']
        yield row


def score(rows):
    usable = [r for r in rows if 'pred' in r and 'truth' in r]
    if not usable:
        return dict(n=0)
    def error(r,k):
        return abs(r['pred'][k]-r['truth'])
    contrasts = {}
    for k,reference in [('clip','population'),('both','online'),('clip','mismatch')]:
        gains = [sum(error(r,reference)-error(r,k) for r in usable if r['room']==g) for g in range(4)]
        contrasts[k+'_'+reference] = dict(by_room=gains,outside=sum(gains)-max(gains))
    return dict(n=len(usable),offered=len(rows),late=sum(r['at']>=r['truth'] for r in usable),
                errors={k:mean(error(r,k) for r in usable) for k in KEYS},contrasts=contrasts)


def main():
    start = process_time()
    source = json.loads(CLIPS.read_text())
    gravity = -json.loads(MODEL.read_text())['symmetric'][0][3]
    donor = [next(r for r in source['rows'] if r['g']==g and not r['j']) for g in (1,2,4,5)]
    clips = [r['result']['ratio'] for r in donor]
    files = {Path(__file__),Path(kernel.__file__),ROOT/'PROTOCOL.md',CLIPS,MODEL,
             Path(__file__).with_name('one_setup.cjs')}
    panels = {}
    for panel,role in PANELS.items():
        samples = []
        for g in range(4):
            path = ROOT.parent/panel/f'part-{g}.json.gz'
            files.add(path)
            records = [r for r in json.load(gzip.open(path)) if r['role']==role and r['offer']<8]
            assert len(records)==8
            samples.extend(dict(t,room=g) for t in evaluate(records,gravity,clips[g],clips[g^1]))
        stats = {k:score([r for r in samples if r['offer'] in indices]) for k,indices in
                 dict(first=[0],second=[1],start=[0,1],changed=[2,3,4],restored=[5,6,7],all=range(8)).items()}
        for k,s in stats.items():
            print(panel,k,s['n'],*[round(v,2) for v in s['errors'].values()],round(s['contrasts']['clip_population']['outside'],1))
        panels[panel] = dict(samples=samples,stats=stats)
    result = dict(clips=clips,panels=panels,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
