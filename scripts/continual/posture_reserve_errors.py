"""Post hoc check of joint recovery on displaced and retained ordinary wins."""
import json
import numpy as np

from .posture_reserve_score import panel, ROOT, get, grade, read, digest


def compare(rows, retained):
    records = []
    for row in rows:
        if not grade(row, 'base')[0][0] or grade(row, 'learned')[0][0] != retained:
            continue
        m = row['meta']
        a, b = [get(row, k) for k in ('base', 'learned')]
        change = np.subtract(b['q'][:11], a['q'][:11])
        x, y = [r['grades'][0]['approach'][4:7] for r in (a, b)]
        records.append([m['cue']-m['credit'], 60*m['f'][2], np.linalg.norm(change[0]),
                        np.linalg.norm(change[10]), 1000*np.linalg.norm(np.subtract(x, y))])
    return dict(n=len(records), median=np.median(records, axis=0).tolist())


if __name__ == '__main__':
    rows = read(panel.OUT)['rows']
    result = dict(source=digest(panel.OUT), retained=compare(rows, True), displaced=compare(rows, False),
                  fields=['credit_to_cue', 'forecast_ticks', 'cue_rad', 'ten_later_rad', 'approach_mm'])
    (ROOT/'errors.json').write_text(json.dumps(result, indent=2)+'\n')
