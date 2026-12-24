"""CL856. Test sensitivity directions on the CL854 play starts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from . import response_recall_score as source

run=source.run
sim=run.sim
ROOT=Path('artifacts/cl856_contact_sensitivity')
SCRIPT='contact_sensitivity'
EXTRA=('flat','phase','fall','constant')
ROLES=('play',*EXTRA)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def jobs(g):
    return [(case,delivery) for group,case,delivery in run.tasks(g//3) if g==group]


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    batch=jobs(g)
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with run.view(g),run.study.control.calibrated_engine(SCRIPT,(d for c,d in batch for k in EXTRA)) as engine:
        for case,d in batch:
            with run.exposure_cache.shared():
                for role in EXTRA:
                    begin=run.bind(engine,g,role,[])
                    row=run.base.issue(run.arguments(case,role),begin,engine,model,59)
                    rows.append(row)
            print(g,case[0]['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    start=process_time()
    source.inputs()
    with ProcessPoolExecutor(3) as pool:
        print('CPU',sum(pool.map(generate,range(6)))+process_time()-start)
