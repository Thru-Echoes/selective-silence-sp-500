# Two further checks of placement on the presidential reference map

Built by `scripts/get_chapter2_placement_checks.py`, at the chapter's 12 clusters. The earlier
held-out check placed reference units of the same register as the units the rule learned from;
these two checks target the case's actual use, placing text of another register.

## `shift.json`: a held-out test under a change of register

Each rule is built from one kind of presidential text and places the other kind; a placement is
right when it gives a unit its own cluster on the full map. Clusters the training kind holds fewer
than 10 times are left out of the score (listed in the file): a rule cannot learn a cluster it has
not seen. Beside each score: the same units under the same-register check (five folds by
document). Rules: the neighbour vote as the case places with it; REAP's projection head as set
beside it in the case (`reap_1024_256_d0.1`); and positions found from the nearest units in the
encoder's space.

How to read it: the drop from the same-register score to the shifted score is the cost of the
change of register; the gap between rules is the cost of the rule. Units in the written direction
are mostly executive orders and proclamations, so speech to written is a large jump in form.

## `calibration.json`: does a rule's confidence predict a person's judgement?

On the 200 company passages of the human placement check (all on which the two rules disagree;
the first reading, fit to subject), whether each rule's confidence ranks the placements a person
judged to fit (exact or broader subject) above those they did not. Two confidences per rule: its
vote share among the nearest units, and its closeness to the nearest reference unit. Area under
the ROC curve with a 95% interval from 2,000 resamples of items (seed position 74 of the analysis
seed manifest), and the share judged to fit in the more and the less confident half.

Limits: one reader; only passages on which the rules disagree; 200 items.
