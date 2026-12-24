"""CL754. Re-render identical flexible starts with either settling schedule."""
import json
from . import finish_flex as study, shaft_movie

ROOT=study.ROOT


def main():
    import cv2
    cv2.setNumThreads(1)
    old=study.study
    data=json.loads((old.ROOT/'results.json').read_text())
    row=study.old.base.join(next(study.pending(data)),old.motor.play.read(ROOT/'75121-flex.json.gz'))
    other,=[r for r in old.motor.play.read(old.ROOT/'part-0.json.gz')
            if r['seed']==row['seed'] and r['flex'] and r['kind']=='repeat']
    label='SIMULATION   •   Flexible paddle   •   75121   •   '
    shaft_movie.render_record(other,ROOT/'repeated-5.mp4','repeat_settling',5,label+'Repeated settling')
    shaft_movie.render_record(row,ROOT/'single-63.mp4','shaft_control',63,label+'Single disturbance')


if __name__=='__main__':
    main()
