# RF1-SRA follow-up COPEs

{summary}

Each row of images.csv identifies one participant, visit, task and fitted contrast in images/.
Use participant_id, task and cope_index to match visits. The first archive supplies session 01
Doors outcomes. Eligibility is independent across visits and tasks. Everyone ever reserved for
validation (62 people) and current source exclusions were removed before image selection.

## Contrasts

Social Doors (socialdoors) and monetary Doors (doors) each use run 1, with COPE 1 for win and
COPE 2 for loss. The Ultimatum Game responder task (ugr) uses the model-3 activation design.
On responded trials the decision epoch extends from partner cue through choice feedback.
High and low refer to endowment. A constant estimates the condition response at its mean
offer. A pmod estimates the response to increasing offer amount, centered within condition
and run. COPEs 9–17 combine the condition effects using the fitted contrast weights.

| UGR COPE | Fitted contrast name |
| ---: | --- |
{contrasts}

## Selection and CSV

For each UGR contrast, two qualifying runs use their fitted fixed-effects L2. One qualifying
run contributes its fitted L1. If the L2 is unavailable or the contrast is inestimable in
one run, a single available and estimable L1 can contribute. A contrast with two usable L1s
and no fitted L2 is omitted. complete_task_conditions refers to the same visit and task.
Missing maps have no row.

age is baseline age in years at both visits. tsnr, fd_mean (mm), and brain_coverage_pct
refer to the contributing runs at the stated visit. Two-run values are unweighted means,
with individual values in the run1 and run2 columns. A blank run field means the run did
not contribute. A blank age means the baseline age was unavailable. outcome is win/loss
for Doors and blank for UGR. Use contrast_name to identify the UGR effect. partner is blank.

Each run requires measured coverage of at least 95% of the reference QC target, passing
high-motion and low-tSNR flags, and known QC values. The target excludes cerebellum and
brainstem. The original per-paradigm 1.5-IQR flags and measurements come from rf1-sra-linux2
commit {qc_commit}. For newly measured runs the same numeric fences apply to measurements
from commit {new_qc}. The Doors games share fences. in_paper_partner_pair and
in_paper_three_paradigm refer to the original baseline development cohorts.

The signed FEAT effect estimates retain their fitted values and MNI152NLin6Asym grids.
Free-text NIfTI fields and extensions have been removed. source_zstat_available records
whether a companion Z statistic exists. source_sha256 fingerprints the input COPE and
sha256 verifies the distributed NIfTI.
