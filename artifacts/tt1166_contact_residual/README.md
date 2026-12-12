# Does a recent motor command predict signed contact error across tasks?

The learned correction missed the transfer gate. On the broad TT817 table tennis course, mean absolute error along the paddle shaft rose from 13.38 to 14.24 mm. On wrist-only bouncing it rose from 7.74 to 15.33 mm. On both, the geometry forecast used the same camera estimate, encoder-derived paddle motion and current reference as the learned model. [Results](summary.json)

| Historical tapes | Measurable / inspected | Geometry | Constant residual | Shuffled residual | Learned residual |
|---|---:|---:|---:|---:|---:|
| TT905 source | 91/341 | 46.97 mm | 44.65 mm | 55.65 mm | 44.78 mm |
| TT817 broad table | 16/56 | 13.38 mm | 18.79 mm | 21.98 mm | 14.24 mm |
| TT1125 aim and TT1135 center, wrist only | 310/317 | 7.74 mm | 18.83 mm | 18.49 mm | 15.33 mm |

The forecast uses the first incoming optical estimate that places a face crossing three to five controls ahead. A [learned paddle frame](../tt1065_rotary_transfer/summary.json) converts encoders to shaft and lateral coordinates. [TT653](../tt653_body_feedback/README.md) supplies the estimated difference between holding the current and previous references from the same observed joint state. The regression uses only estimated tangential motion before the encounter, current reference lag and the preceding issued reference change. A fit to earlier TT905 play freezes all three slopes per coordinate before either evaluation. The reference change contributes only as a difference in the TT653 model. An initial dry run mistakenly supplied absolute angles to that differential model and was discarded. [Script](../../scripts/experimental/tt1165_contact_residual.py) · [Pinned protocol](protocol.json)

The target comes from independent short optical flight fits before and after the observed reversal, with retrospective encoders interpolated at their closest meeting. The table camera can leave a gap of several controls around contact. Only 16 of 56 broad offers provided both a forecast and a usable optical target. In the bouncing set the correction classified one optically estimated out-of-face contact as safe that geometry flagged. Missing targets and repeated bounces limit what these historical estimates establish. [TT817 records](../tt817_mixed_practice/README.md) · [TT1114 geometry](../tt1114_usable_face/README.md)

All eight aim-versus-center releases produced measurable first contacts. Their optical margin differences were at most 3.24 mm, below the registered 5 mm resolution threshold. In only one pair had a different command already been issued before both forecast ticks. The action-effect comparison therefore had zero eligible pairs. Later bounces and streak totals reflect different evolving flights. The pilot read historical tapes in 2.71 process CPU seconds. It issued no new command. [Aim tapes](../tt1125_face_transfer/wrist/) · [Center tapes](../tt1135_face_controls/center/)
