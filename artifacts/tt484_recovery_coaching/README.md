# Does watching the teacher recover improve autonomous direct control?

On twelve separate starts the learner with recovery examples made seven legal returns. An otherwise identical learner given ordinary teaching examples made nine. The incoming checkpoint made thirteen. Keep the incumbent direct controller, which scored 22. Each evaluation played a complete ordinary point against the qualified TT478 opponent with the near planner absent.

| Frozen direct arm on the same 12 starts | Legal returns | Median | Zero returns |
|---|---:|---:|---:|
| Incumbent TT458 | 22 | 1 | 3 |
| TT483 before further coaching | 13 | 1 | 4 |
| After clean practice | 9 | 0.5 | 6 |
| After disturbed practice | 7 | 0 | 7 |

The two courses shared twelve physical starts. During practice the second teacher received a four-clock signed joint perturbation shortly after detecting each incoming ball; it had to recover with its own actual movements. We allowed up to nine seconds of physical practice per point. The clean and perturbed fits used the same 5,881 ordinary control-clock observations from each course, cutting each paired lesson at the shorter duration and excluding the perturbation windows from both fits. Both pupils retained all 45,497 earlier observations. All twelve practice command streams diverged. Runtime uses only the current camera/body history, continuously recomputing a joint command. Available data remained the same size across comparisons.

On the separate twelve previously assessed TT483 starts, clean coaching scored 12 and disturbed coaching six, compared with the entrance's 13. The disturbed policy shortened three of those points and improved none. On the new assignments it shortened two and improved one relative to clean coaching. Acquiring local examples of corrective action did not supply a stable enough response at contact in this controller. Increasing the perturbation schedule is a low priority.

Noise injection is a known way to generate recovery demonstrations. Here the perturbation amplitude and duration were fixed, and only unforced commands were used as motor labels. [Laskey et al., CoRL 2017](https://proceedings.mlr.press/v78/laskey17a.html)

[Protocol](protocol.json) · [Practice lengths and matched training samples](practice.json) · [Native scores, physical displacements and retention](results.json) · [Earlier learner](../tt483_local_servo/README.md)
