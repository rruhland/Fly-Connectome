from scripts.continual import long_offer as study, long_offer_score as audit


def test_regrade_original_and_extended_command_histories():
    originals=study.source(3)
    tails=study.play.read(study.ROOT/'part-3.json.gz')
    with study.play.engine('face_policy') as engine:
        for j in (0,7):
            original=originals[j]
            r=audit.join(original,tails[j])
            memory=originals[j-5]['memory'] if j>=5 else None
            step=study.study.exchange(engine,r,memory)
            audit.verify(r,step,original)
            if j==7:
                assert r['seed']==74520 and audit.metrics(r)['longest']==7
                assert len(r['contacts'])>len(original['contacts'])
            assert r['trace'][-1]['stopped']


def test_no_formerly_active_hit_can_disappear():
    for i in range(4):
        tails=study.play.read(study.ROOT/f'part-{i}.json.gz')
        for original,tail in zip(study.source(i),tails,strict=True):
            for before,after in zip(original['contacts'],tail['contacts']):
                assert before['time']==after['time'] and before['speed']==after['speed']
                assert before['rise']<=after['rise']
            if original['trace'][-1]['stopped']:
                assert all(t['issued']==original['trace'][-1]['issued'] for t in tail['trace'])
