"""Score locked off-device CL2108 evidence. Never pass hidden fields to measurement."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

from . import drop_curve108_depth as second
from .drop_curve108_depth import panel, guard, reader, sim, ROOT

PUBLIC = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91'
WITNESS = Path('artifacts/cl1549_impact_law/witness.json')
UP = "higher retention at lower speed"
DOWN = "lower retention at lower speed"


def records():
    folder = 'artifacts/real_bouncing'
    pins = {}

    def read(path):
        key = PUBLIC+':'+folder+'/'+path
        b = subprocess.check_output(['git','show',key])
        pins[key] = sha256(b).hexdigest()
        return b.decode()

    def table(name):
        return list(csv.DictReader(read('desk65/'+name+'.csv').splitlines()))

    files = subprocess.check_output(['git','ls-tree','-r','--name-only',PUBLIC,folder])
    media = [p for p in files.decode().splitlines()
             if Path(p).suffix.lower() in ('.mp4','.mov','.mkv','.avi','.gif','.webm','.m4v','.mjpg')]
    assert media==[folder+'/desk58/CL694-bouncing.mp4']
    assert "5.17 simulated seconds" in read("desk58/README.md")
    assert "no matched passive release" in read("desk65/README.md")
    readings,optical,attempts = map(table,('readings','optical','attempts'))
    rows = {}
    for r in attempts:
        a = r['id']
        if a not in {v['id'] for v in optical}:
            continue
        arm = [v for v in readings if v['id']==a]
        stamps = {float(v['frame_ms']) for v in optical if v['id']==a and v['frame_ms']}
        rows[a] = dict(preactivation_frames=sum(t<0 for t in stamps),
                       writes=sum(int(v['wrote']) for v in arm),
                       max_lift_mm=max(float(v['lift_mm']) for v in arm),
                       peak_mm_s=int(r['peak_up_mm_s']),
                       near_mm_s=int(r['speed_mm_s']) if r["speed_mm_s"] else None,
                       near_high_mm_s=int(r['high_mm_s']) if r["high_mm_s"] else None)
    assert len(rows)==8 and min(r['writes'] for r in rows.values())>0
    witness = json.loads(WITNESS.read_bytes())["rows"]["51"]["stamp"]
    assert witness["constant"]==witness["speed"]
    levels = {k:max(r[k] for r in rows.values() if r[k]) for k in ('peak_mm_s','near_mm_s','near_high_mm_s')}
    v = 1000*reader.TARGET
    minimum = {k:(v-u)/(v+u) for k,u in levels.items()}
    return dict(pins=pins,movies=media,active_rows=rows,maximum=levels,
                ideal_8_read_ratio_at_maximum=minimum,cl1549_shared_fit=witness["constant"])


def name(spec):
    if spec['test'] in ('nominal','adverse'):
        return spec['test']+('_speed' if spec['name'] in ('both','speed') else '_constant')
    return spec['test']


def stats(rows):
    if not rows:
        return None
    return dict(n=len(rows),median=median(rows),lo=min(rows),hi=max(rows))


def report(values):
    all_summary = [s for g,s in values]
    calls = Counter(s["status"] for s in all_summary)
    contrast = [s for s in all_summary if 'sensitivity' in s]
    demand = [(g['target'],s["ideal_8_read_mm_s"]) for g,s in values
              if s.get("ideal_8_read_mm_s",{}).get("estimate") is not None]
    bands = [(t,x["optical_sensitivity"]) for t,x in demand if x["optical_sensitivity"]]
    return dict(sets=len(values),offered=sum(s['offered'] for s in all_summary),
                accepted=sum(s['accepted'] for s in all_summary),calls=dict(calls),
                positive=calls[UP],negative=calls[DOWN],compared=len(contrast),
                positive_with_motion=sum(s['extra_motion_sensitivity'][0]>.015 for s in contrast),
                negative_with_motion=sum(s['extra_motion_sensitivity'][1]<-.015 for s in contrast),
                delta=stats([s['slow_minus_fast'] for s in contrast]),
                ideal=stats([d['estimate'] for _,d in demand]),
                ideal_abs_error=stats([abs(d['estimate']-v) for v,d in demand]),
                ideal_width=stats([b-a for _,(a,b) in bands]),
                ideal_covers=sum(a<=t<=b for t,(a,b) in bands),
                ideal_over_206=sum(a>206 for _,(a,b) in bands),
                shape_width=stats([d["monotone_knots_only"][1]-d["monotone_knots_only"][0]
                                   for _,d in demand if d["monotone_knots_only"]]))


def collapse(all_values):
    return {k:report(v) for k,v in all_values.items()}


def score(groups,depth):
    original,guarded,retention,error = [defaultdict(list) for _ in range(4)]
    reduced = {i:defaultdict(list) for i in (3,4)}
    answered = []
    for group in groups:
        spec = group['spec']
        key = name(spec)
        assert abs(group['target']-panel.target(spec))<1e-6
        if depth:
            assert len(group['hits'])==15
            before,after = group['original'],group['guarded']
        else:
            records = [r['record'] for r in group['rows']]
            assert len(records)==15
            before = reader.review(records)['summary']
            review = guard.review(records)
            after = review['summary']
            for row,seen in zip(group['rows'],review['rows'],strict=True):
                if seen['status']=='review':
                    assert row['hit'] is not None
                    error[key].append(abs(seen['ratio']-row['hit'][-1]))
                    retention[key].append(abs(seen['u']-row['hit'][-2]))
            if spec['test']=='nominal':
                for i,v in reduced.items():
                    v[key].append((group,guard.review(records[:3*i])['summary']))
        original[key].append((group,before))
        guarded[key].append((group,after))
        answered.append(dict(spec=spec,target=group["target"],original=before,guarded=after))
    result = dict(original=collapse(original),guarded=collapse(guarded))
    if not depth:
        result.update(subsets={str(i):collapse(v) for i,v in reduced.items()},
            ratio_abs_error={k:stats(v) for k,v in error.items()},
            closing_abs_error={k:stats(v) for k,v in retention.items()})
    return result,answered


def perturbed(record,room,j,jitter):
    if not record:
        return record
    rng = random.Random(210807+room*16+j)
    rows = []
    for r in record["rows"]:
        dt = .040+jitter*rng.uniform(-1.,1.)
        sample = max(rows[-1]["sampled"] if rows else -1.,r["sampled"]+dt)
        rows.append(dict(r,stamp=r["stamp"]+dt,sampled=sample))
    return dict(record,rows=rows)


def clocks(groups):
    out = {}
    for ms in (0,5,10):
        values = defaultdict(list)
        for group in groups:
            spec = group["spec"]
            if spec["test"]!="nominal":
                continue
            shift = [perturbed(r["record"],spec["i"],j,ms*.001) for j,r in enumerate(group["rows"])]
            values[name(spec)].append((group,guard.review(shift)["summary"]))
        out[str(ms)] = collapse(values)
    return out


def gates(data):
    screens = {}
    for key in ('proxy','mjpg'):
        base = data[key]['original']
        a,b = base['nominal_speed'],base['nominal_constant']
        primary = (4*a['positive']>=3*a['sets'] and b['positive']+b['negative']==0
                   and all(g['ideal_abs_error'] and g['ideal_abs_error']['median']<20 for g in (a,b)))
        newer = data['depth_'+key]['guarded']
        c,d = newer['both'],newer['disk']
        second = (4*c['positive']>=3*c['sets'] and d['positive']+d['negative']==0
                  and not any(newer[k]['positive']+newer[k]['negative'] for k in ('v21','v-21')))
        screens[key] = dict(initial_geometry=primary,independent_depth=second)
    return screens


def main():
    start = process_time()
    paths = {Path(__file__),WITNESS,ROOT/"CLOCK.md",ROOT/"depth_proxy.json.gz",ROOT/"lift_demo.json",ROOT/"lift_windows.json"}
    panel_design = json.loads(panel.LOCK.read_bytes())['roster']
    depth_design = second.locked()['roster']
    assert panel_design==list(panel.roster()) and depth_design==list(second.roster())
    cpu = dict(initial_depth_proxy=sim.read(ROOT/'depth_proxy.json.gz')['cpu'])
    cpu["lift"] = json.loads((ROOT/"lift_windows.json").read_bytes())["cpu"]
    results,answer = {},{}
    for key in ('pilot','avi','proxy','mjpg','depth_proxy','depth_mjpg'):
        path = ROOT/(('json_' if key.startswith('depth_') else '')+key+'.json.gz')
        paths.add(path)
        data = sim.read(path)
        cpu[key] = data['cpu']
        if key=='pilot':
            results[key] = {}
            for kind in ('proxy','mjpg'):
                rows = [r['record'] for r in data['rows'] if r['kind']==kind]
                results[key][kind] = dict(n=len(rows),
                     kept=sum(reader.assess(v)['status']=='review' for v in rows))
        elif key=='avi':
            results[key] = {k:v['summary'] for k,v in data['results'].items()}
        else:
            depth = key.startswith('depth')
            test = depth_design if depth else panel_design
            assert [g['spec'] for g in data['groups']]==[s for s in test if s['render'] or key.endswith('proxy')]
            results[key],answer[key] = score(data['groups'],depth)
            if key=="mjpg":
                results["timestamp_shift"] = clocks(data['groups'])
    out = dict(pins=sim.pin(paths),public=records(),results=results,gates=gates(results),cpu=cpu)
    sim.store(ROOT/'comparisons.json.gz',dict(answers=answer,pins=out['pins']))
    cpu['score'] = process_time()-start
    out['parent_cpu'] = sum(cpu.values())
    with (ROOT/'summary.json').open('x') as f:
        json.dump(out,f,indent=1,allow_nan=False)
        f.write('\n')
    print(out['gates'],cpu)


if __name__=='__main__':
    main()
