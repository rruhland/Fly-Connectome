"""Paired first-shot outcomes of timed corrections."""
from .midcourse import ROOT,Path,_read,_write,digest,np


def report():
    files = {Path(__file__)}
    rows = []
    cpu = 0.
    for i in range(4):
        src = ROOT/f'case-{i}.json.gz'
        files.add(src)
        data = _read(src)
        assert all(digest(f)==h for f,h in data['pins'].items())
        cpu += data['cpu']
        for r in data['rows']:
            for v in r['trials'].values():
                assert np.max(np.abs(v['sent']))<=.8
                assert v['won']==any(e['kind']=='legal_return' and e['side']==1 for e in v['events'])
            baseline = r['trials']['factual']['won']
            for s in r['records']:
                t = s['t']
                if t:
                    assert s['keys']['public']==('original','stored')[np.argmin(s['errors'])]
                wins = {k:r['trials'][v+str(t)]['won'] for k,v in s['keys'].items()}
                assert wins==s['wins']
                assert wins['recall']==wins['original' if r['normal'] else 'stored']
                rows.append(dict(panel=i%2,launch=r['launch'],normal=r['normal'],t=t,
                                 baseline=baseline,wins=wins,selected=s['keys'].get('public')))
    assert len({r['launch'] for r in rows})==16
    scores = {}
    for region,normal in [('ordinary',True),('recurrent',False)]:
        group = scores[region] = {}
        for t in (0,6,12):
            a = [r for r in rows if r['t']==t and r['normal']==normal]
            assert len(a)==8
            entry = group[str(t)] = dict(factual=sum(r['baseline'] for r in a))
            for role in a[0]['wins']:
                saved = [r['launch'] for r in a if r['wins'][role] and not r['baseline']]
                lost = [r['launch'] for r in a if not r['wins'][role] and r['baseline']]
                entry[role] = dict(n=sum(r['wins'][role] for r in a),saved=saved,lost=lost,
                                   net=len(saved)-len(lost))
            if t:
                entry['recognized'] = sum(r['selected']==('original' if normal else 'stored') for r in a)
    a,b = (v['6'] for v in scores.values())
    return dict(authority=a['recall']['net']>=3,recognition=a['public']['net']>=2 and b['public']['net']>=0,
                cpu=cpu,scores=scores,rows=rows,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['cpu'],result['authority'],result['recognition'])
    for label,group in result['scores'].items():
        for t,entry in group.items():
            print(label,t,{k:v['n'] if isinstance(v,dict) else v for k,v in entry.items()})
