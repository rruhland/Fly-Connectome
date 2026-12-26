"""Verify the local report against prior predictors and native plant replay."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import arm_match as match,response_spread_score as plant,error_transfer as old

ROOT = Path('artifacts/cl1208_arm_match')


def main():
    start = process_time()
    source = plant.ROOT/'results.json'
    report = json.loads(source.read_text())
    earlier = ROOT.parent/'cl1202_error_transfer/results.json'
    fresh = json.loads(earlier.read_text())['results']['none']['scores']['current']
    data = match.tool.tool.logs.recorded()
    assert sha256(data.encode()).hexdigest()==report['digest']
    result = match.report(StringIO(data),10)
    records = list(match.tool.tool.logs.read(StringIO(data)))
    ref = list(plant.replay(records))
    for key,tape,u,q,sim in ref:
        np.testing.assert_array_equal(match.simulated(u),np.round(plant.quantize(sim['quiet']),2))
    samples = [(q,np.array([t[1] for t in tape])) for _,tape,u,q,_ in ref[:10]]
    past,m = old.library(samples,198)
    bank = old.Lookup(past)
    for row,(_,tape,_,q,_) in zip(result['rows'],ref[10:],strict=True):
        u = np.array([t[1] for t in tape])
        expected = [abs(y-m.predict(x)-bank.read(key,m,'frozen')) for key,x,y in old.intervals(q,u)]
        np.testing.assert_allclose(row['errors']['frozen'],expected,rtol=0.,atol=1.e-12)
    previous = report['all']['results']['real']
    for name,s in [('all',result['mae']),('held',result['held'])]:
        assert abs(s['carry']-previous[name]['mae'])<1e-12
        assert abs(s['linear']-previous[name]['linear'])<1e-12
        assert abs(s['fresh']-fresh[name]['mae'])<1e-12
    assert result['turns']==previous['all']['reversals']
    assert result['forecast']==previous['all']['correct'] and result['false']==previous['all']['false']
    assert result['coincident']==report['all']['scores']['quiet']['shared']
    assert abs(result['position']-report['all']['scores']['quiet']['travel'])<1e-12
    page = ROOT/'desk65.html'
    page.write_text(match.page(result).replace('Includes recorded motion data. Keep local.',
                    'Source · Published Desk 65 activations 41–58. Development replay.'),encoding='utf-8')
    figures = []
    for row in result['rows']:
        if not row['turns']:
            continue
        p = ROOT/f"shoulder-{row['id']}.svg"
        body = match.chart(row,0).split('>',1)[1]
        p.write_text('''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 870 211" width="870" height="211">
<rect width="870" height="211" fill="white"/>
<style>text{font:14px sans-serif;fill:#526868}polyline{fill:none;stroke-width:2.7}
.grid{stroke:#dfe7e6}.actual{stroke:#006e65}.command{stroke:#68767c;stroke-width:1.6;stroke-dasharray:5 4}
.sim{stroke:#93551c}.turn{stroke:#c93d47;fill:none;stroke-width:2}.predicted{fill:#5f50bc}</style>
<text x="18" y="22">Shoulder · '''+str(row['id'])+'''</text>
<g font-size="14"><text x="217" y="22" style="fill:#006e65">Measured</text>
<text x="333" y="22" style="fill:#93551c">Simulated</text><text x="448" y="22">Target (dashed)</text>
<text x="600" y="22" style="fill:#5f50bc">Forecast</text>
<text x="712" y="22" style="fill:#c93d47">Abrupt turn</text></g>
<g transform="translate(0,30)">'''+body.replace('</svg>','</g></svg>')+'\n')
        figures.append(p)
    result['rows'] = [dict(id=r['id'],turns=r['turns'],sim_turns=r['sim_turns'],false=r['false'],
                      mae={k:float(np.mean(v)) for k,v in r['errors'].items()}) for r in result['rows']]
    files = {Path(__file__),Path(match.__file__),Path(plant.__file__),Path(old.__file__),
             ROOT/'PROTOCOL.md',earlier,source,page,*figures,*map(Path,report['pins'])}
    result.update(digest=report['digest'],cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['mae'],result['cpu'])


if __name__=='__main__':
    main()
