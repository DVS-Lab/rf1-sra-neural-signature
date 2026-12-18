# Two visit feasibility and development pilot

Both commands run from the neural-signature checkout on Linux2. They have separate entry points, read the original locks, and leave the paper, holdout assignments and COPE releases unchanged. Neither command runs FEAT or creates an export.

## Private metadata audit

```bash
cd /ZPOOL/data/projects/rf1-sra-neural-signature
git pull --ff-only && git -C ../rf1-sra-linux2 fetch origin main && python3 -u code/audit_longitudinal_metadata.py
```

To count how many protected people with at least one same-task pair belong to the final Wave 1 paper holdout, run `python3 -u code/audit_longitudinal_metadata.py --paper-overlap`. This checks the frozen primary QC-qualified Shared Reward and Trust roster (38 retained original participants plus 12 supplemental participants). Each person counts once across tasks. This mode skips age summaries, reports only aggregate overlap and keeps all 62 protected.

The terminal shows aggregate counts for all 62 protected people and, separately, the development partition. Keep the tables internal. The audit checks both split fingerprints, including original and supplemental reservations. Eligibility removes current source exclusions across visits. The roster age summaries cover the entire locked groups, including any subsequent exclusions. BIDS follow-up counts use eligible visit folders. A BIDS visit outside the AFNI registry is pending and contributes no fitted maps.

A task is provisionally usable when the export QC rules pass and there is a matching AFNI target-6 success receipt with all requested COPEs at the recorded sizes and modification times. Motion and tSNR use the original per-paradigm fences, coverage must reach 95% and missing QC is ineligible. Each Doors game requires its own run 1 win and loss. UGR requires all 17 decision contrasts, using one qualifying L1 or both qualifying L1s and their within-visit L2. The audit relies on the upstream fit's estimability check. It opens no NIfTI, design matrix, confound trace or behavioral file, and cannot establish current voxel integrity. Counts can differ from a subsequent full image check.

The paired column requires the same task at both visits. The two joint rows are intersections. The any-matched-task age row counts each person once. Ages come from baseline BIDS participants.tsv. Missing ages remain in sample counts. Age bands include all known ages. The audit withholds continuous summaries below five known ages.

The default uses the December 14 staged QC snapshot. If the upstream AFNI registry expands, pass `--staged-qc` with the actual path to the completed replacement `work/wave2-finish-.../qc/run_qc.tsv` under rf1-sra-linux2. Missing coverage of registered follow-up runs stops the audit. A new QC table alone cannot add new fits.

## Independent pilot on an existing development release

Use the directory ID from a verified development archive under `work/colleague_exports/coverage95/afni6/`. To build another development archive, run `python3 -u code/export_colleague_followup.py` without `--colleague`. The separate `afni6_colleague/` packages can include participants outside the development partition and are ineligible for the pilot. The first command prints training and evaluation counts only. The second reads development images. Replace the example ID when using a later release.

```bash
python3 -u code/longitudinal_pilot.py --release c68e84a9c2b467fe
python3 -u code/longitudinal_pilot.py --release c68e84a9c2b467fe --analyze
```

The pilot checks the release manifest against its archived copy and the current development allowlist before any image access. It rejects redirected files and verifies each selected image's SHA-256. No protected person can enter training or evaluation. The pilot has no dependency on the protected audit results. It uses only the existing development release, the independent TemplateFlow MNI152NLin6Asym 2 mm brain mask, and roster and visit metadata.

| Comparison | Oriented difference at each visit |
| --- | --- |
| Doors context | Mean of social win and loss minus mean of monetary win and loss |
| UGR context | Model 3 COPE 10, social minus nonsocial constant across endowments |
| Social Doors control | Social win minus social loss |
| Monetary Doors control | Monetary win minus monetary loss |

Each comparison uses its own complete pairs with known baseline ages. Training uses session 1 only and excludes every person with a second visit in the release or current BIDS inventory. The same development returnees are evaluated twice. A later release can change the split. Compare both models within a single run.

The pilot spatially centers each difference and scales it to unit length. Static ridge uses these vectors. First-order age-varying ridge adds their interaction with age standardized in training. Both use a fixed unit penalty and symmetric positive and negative examples, with no intercept. No tuning or outcome-based mask selection occurs. Each positive margin indicates correct two-alternative ordering, with ties worth half a point. Magnitudes are pattern-expression scores on normalized inputs.

## Reading the outputs

Results stay in Git-ignored `work/longitudinal_pilot/<release>/<fingerprint>/`. Each run prints the location.

- `stability.png` compares session-specific paired-choice accuracy with absolute agreement of continuous margins across sessions.
- `models.tsv` reports ICC(A,1), Pearson correlation, correlation after removing a linear baseline-age trend separately at each visit, mean follow-up minus baseline margin, and descriptive associations with age and changes in FD and tSNR. QC for a composite averages the contributing maps' covariates.
- `paired.tsv` compares age-varying minus static ICC and gives mean within-person and between-person cross-visit spatial correlations. Bootstrap intervals resample the same participant pairs across both models 5,000 times, conditional on the fitted training models. Intervals are omitted with fewer than five pairs or less than 95% finite bootstrap estimates.
- `methods.json` records contrasts, input and script hashes, seed and settings. No participant scores or weight maps are saved.

Baseline age is fixed at both visits. This shared predictor can itself induce stability. Read the age-adjusted correlations alongside ICC. Differences in scan protocol, motion, practice, selection into follow-up and run count may also affect these estimates. The pilot can assess transfer and repeatability with uncertainty. Estimating aging trajectories requires verified elapsed intervals and a design that addresses practice, scanner drift and short-term retest variability. The present tasks do not repeat a friend versus stranger Shared Reward contrast.
