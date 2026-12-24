import json
from scripts.continual import complete_offer as study


def test_all_open_records_closed_and_gaps_split_runs():
    rows=study.open_rows()
    data=json.loads((study.ROOT/'results.json').read_text())
    assert len(rows)==len(data['extensions'])==3
    for i,row in enumerate(rows):
        tail=study.study.play.read(study.ROOT/f'part-{i}.json.gz')
        combined=study.base.join(row,tail)
        assert study.compare(row,combined)==tail
        m=study.base.metrics(combined)
        assert m['longest']==data['extensions'][i]['after']
        assert m['end']=='edge'
        if row['seed']==74906 and row['role']=='center':
            assert m['active'][4] is False and m['longest']==24 and sum(m['active'])==27
    assert data['scores']['center']['best']==25
