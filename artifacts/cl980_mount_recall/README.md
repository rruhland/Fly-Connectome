# CL980 · Remember the wrist camera when the grip changes

[Protocol](PROTOCOL.md) · [Learning and replay](../../scripts/continual/mount_recall.py) · [Model](model.json) · [Results](results.json)

**Recognizing earlier wrist views reduced mean absolute tilt error on 16 repeat visits to .62° vs .96° with the fixed CL974 estimate.** It reached 12 within 1° vs eight. On the first encounter with either camera only two of eight were within 1°. Retain the cold-start problem.

The camera sees a dark ellipse. Use five empty frames to measure axis ratio, center displacement along the short axis, two center coordinates, long radius and orientation. Learn two things from within-mount variation. First, the same change in apparent axis ratio typically corresponds to a predictable change in the earlier public optical tilt lesson. Second, the grip change itself also moves the apparent center and changes other image features. Subtract the accompanying image changes before judging whether the lens has moved. Weight earlier lessons by similarity and use the fixed prior when no experience matches. No backpropagation or task label.

| Reference | Error on 16 repeats | Within 1° | Error on first four returns to A |
|---|---:|---:|---:|
| Corrected similarity | .62° | 12 | .36° |
| Similarity without removing grip motion | .71° | 11 | .33° |
| Average of previous corrections | 2.07° | 5 | 3.34° |
| Latest correction | 1.84° | 8 | 5.30° |
| First usable correction | 1.57° | 9 | .47° |
| CL974 fixed | .96° | 8 | .54° |
| Zero | 1.88° | 0 | 1.88° |

Drop one history at a time and corrected error ranges from .50° to .68°, always below fixed and pooled. Missing shapes mean a zero estimate and count toward every score. There were two missing overall, one on repeats. Some uses hurt. For 97213 the fixed estimate missed by 1.29° and recall by 1.64°. The raw comparison won on the first four restorations.

Fit on the 120 CL974 training views derived from 24 CL968 starts with 22 usable optical labels. Training groups identify which repeated images keep a mounting. Test four independent histories with a second lens and a return, each with changes in grip angle, lens pitch, depth and height. No mounting identifiers or simulator labels at test. Reuse the public feedback from the 24 CL972 reset starts while changing the stationary wrist input only. This measures visual inference. [CL981](../cl981_mount_play/README.md) tests actual actions. [CL982](../cl982_grip_pivot/README.md) examines a different pivot.

Run `python -m scripts.continual.mount_recall` with CL972 dependencies. 17.60 Python CPU seconds.
