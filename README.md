# RF1-SRA social reward, context, and closeness — current v4 launch

## Combined private five-task AFNI target-6 export

From the neural-signature checkout on Linux2, set `VISIT` to the reviewed December 17 BIDS participant ID (including `sub-`) and run

```bash
git pull --ff-only && git -C ../rf1-sra-linux2 fetch origin main
python3 -u code/export_colleague_followup.py --all-tasks --additional-visit "${VISIT:?Set the reviewed BIDS ID}"
```

Append `--dry-run` for selection checks without a write. A full run performs the same checks before packaging. Look for zero overlap with the 62 protected participants and a final `Verified` line giving the path and size. Share only the verified `work/colleague_exports/coverage95/afni6_all/<release>/subject_copes.zip` over the approved private channel. It contains images, one CSV and one README.

This release uses the original `all/subject_copes.zip` CSV to match the exact baseline partner participants, runs and conditions. It reads fresh AFNI target-6, fMRIPrep-only FEAT fits for these maps and checks the original QC decisions, estimability and fixed-effects inputs. Missing replacements stop the release. The [Shared Reward recovery](https://github.com/DVS-Lab/rf1-sra-linux2/blob/main/docs/afni6-stats.md) verified all 309 upstream L2 fits. The single unestimable Trust visit did not contribute to the original partner archive. The other three tasks use the two-visit procedure below. No model fitting or MRIQC job is launched here.

## Private subject-level COPE package

To prepare the outcome maps, image-level CSV and group mask comparison on Linux2, use the existing analysis environment.

```bash
cd /ZPOOL/data/projects/rf1-sra-neural-signature
git pull --ff-only && python3 code/review_colleague_masks.py --tasks all
```

The exporter starts from everyone assigned to development in the frozen sample manifest. It checks the original and revised split records, removes all 62 people ever reserved for validation and applies current source exclusions before opening images. It then evaluates each task independently. For example, someone with a qualifying Social Doors run can contribute it even when their monetary Doors run failed QC.

| Task | Condition COPEs | Subject estimate |
| --- | --- | --- |
| Shared Reward | 1–6, computer/friend/stranger × punishment/reward | Phase-resolved outcome model, using the verified run inventory |
| Trust | 4–9, computer/friend/stranger × defection/reciprocation | Outcome model |
| Social Doors | 1 win, 2 loss | Run 1 L1 |
| Monetary Doors | 1 win, 2 loss | Run 1 L1 |

Each Shared Reward or Trust condition uses the existing fixed-effects L2 when two runs qualify, or the fitted L1 when only one run has a usable estimate. Other available conditions can still be shared when one condition is missing. When two L1s are usable for a condition but its fitted L2 is missing, the exporter reports that omission.

Each contributing run must cover **at least 95%** of the fixed MNI QC target, measured by `brain_coverage_pct`. The target excludes cerebellum and brainstem. The original one-sided 1.5-IQR flags still determine excessive motion (high mean FD) and low tSNR. Social and monetary Doors qualify independently. The archived N=192 and N=178 analyses used a stricter, paradigm-specific coverage outlier flag. Their 95% group mask specified the fraction of development participants covering each voxel.

The launch first compares both coverage rules for the development participants remaining after protected and source exclusions, before checking fitted images. It then prints participant and COPE counts for each task, the number with all four Doors maps, and the number with every requested contrast. Use `--tasks doors` or `--tasks partners` to restrict the handoff.

The verified ZIP is `work/colleague_exports/coverage95/all/subject_copes.zip` (the last directory matches `--tasks`). It contains a flat `images/` folder of signed COPEs, `images.csv` and a README with sample counts. The CSV records baseline age in years, tSNR, mean FD in mm and coverage in percent. Two-run summaries are the unweighted means of the contributing runs. It also records each run’s values, contrast name, source level, checksums and companion zstat availability. Flags identify the archived matched development samples. All participant-level outputs stay under Git-ignored `work/`. A repeat launch verifies an existing package against its sources.

### Two-visit AFNI target-6 package for Social Doors, monetary Doors and UGR

Run in the analysis checkout on Linux2. Fetching the Linux2 history makes both pinned QC snapshots available without updating the production checkout.

```bash
cd /ZPOOL/data/projects/rf1-sra-neural-signature
git pull --ff-only && git -C ../rf1-sra-linux2 fetch origin main && python3 -u code/export_colleague_followup.py --dry-run
```

Review the visit and paired counts, omissions, contributing-run smoothness, TR and aCompCor counts. The dry run reads development COPE headers and hashes the selected source files. To create and verify the ZIP, run

```bash
python3 -u code/export_colleague_followup.py
```

The final `Verified` line gives the size and absolute path under `work/colleague_exports/coverage95/afni6/<release>/subject_copes.zip`. The release ID depends on the manifest and documentation. Repeating an unchanged export checks the existing package. A changed release gets a separate folder. Keep these private files out of Git.

- Use this ZIP for **both visits**. It replaces the baseline Doors images from the earlier archive for these analyses. Each game contributes separate win and loss COPEs from its own L1. The combined Doors mean would erase the distinction between the games.
- UGR contributes up to 17 signed model-3 decision COPEs per visit. Each contrast uses the fitted within-visit fixed-effects mean when both runs pass QC and can estimate it. A sole usable run contributes its L1. Two usable runs without a fitted L2 are omitted for that contrast.
- The exporter checks the development allowlist, all 62 protected people across both visits and current source exclusions before selecting images. Visits and tasks qualify independently. Join on `participant_id`, `task` and `cope_index` for retest pairs. The original CSV schema retains baseline age on both visits and visit-specific run metrics.
- The original motion and tSNR fences and minimum 95% coverage apply to each contributing run. Older QC decisions take precedence. Newly measured follow-up runs use the original fences with staged measurements. Unknown QC is ineligible.
- The Linux2 registry `derivatives/afni6-v1/inputs.tsv` identifies each target-6 input as historical or Wave 2. The exporter verifies AFNI and FEAT receipts, timing against BIDS, fMRIPrep-only nuisance columns, zero additional FEAT smoothing, contrast names and weights, estimability and one common grid. It never searches legacy fits. The printed achieved FWHM range is descriptive.

For the separately verified December 17 visit, append `--additional-visit sub-<ID>` to both commands. Keep the original staged QC snapshot. Only the four new rows use the December 17 table. The same 62 exclusions and original QC fences apply.

For a later Wave 2 intake, `python3 -u code/scan_colleague_followup.py` previews source and BIDS folders, registry gaps and potential pairs without opening images. A scan can join only after conversion, QC, upstream AFNI registration and successful FEAT fitting. The default staged QC table is `work/wave2-finish-20261214-213232-927626/qc/run_qc.tsv` in rf1-sra-linux2. For a new batch pass `--staged-qc` with the path to its complete `work/.../qc/run_qc.tsv` to the scanner, dry run and export. The exporter stops if this table misses a registered development follow-up run. No conversion, fitting, paper analysis or validation scoring is launched here.

For an internal metadata-only audit of the protected and development groups or a separate pilot on a verified development release, see [Two visit feasibility and development pilot](docs/LONGITUDINAL_FEASIBILITY.md).

### Reviewing group coverage before sharing

Open `reports/revised/coverage95_masks/all/REPORT.md` after the combined launch. The report contains both masks, anatomical overlays and signed change maps for each task, the two partner tasks together, the two Doors games together and all four tasks together. The table gives participant Ns, coverage of the full 2-mm MNI brain template, voxels lost and gained, the percentage of the historical mask retained, and Dice overlap. The regional table measures coverage in the historical cerebellum and brainstem region when its verified reference is available. Only the aggregate review directory belongs in Git for this handoff.

Both arms start from the same locked development pool and fitted handoff sources. The historical arm uses the recorded coverage outlier flag. The revised arm requires ≥95% coverage per contributing run. Both use the same 95% **group** threshold, counting each person once from the FEAT masks of their selected COPEs. Single-task masks include everyone contributing at least one outcome. Cross-task masks require all requested outcome conditions and intersect support within each participant. The comparison uses the full archived analysis grid and independent TemplateFlow whole-brain mask. It uses existing fits and requires no classifier training or permutation runs.

For the ZIP alone, or for the `--qc-only` and `--dry-run` inventory modes, use `python3 code/export_colleague_copes.py --tasks all`.

## Development analyses

For the development-only paired Social Doors win, loss, and win–loss interaction,
see [voxelwise launch instructions](docs/DOORS_VOXELWISE.md). This uses the fixed
N=178 roster and does not access validation images.

The final development stress-test package is ready for Linux2:
[phase specificity, construct specificity, UGR and norm violation](docs/FINAL_STRESS_TESTS.md).
Run `bash code/run_final_stress_tests.sh --dry-run`, then
`bash code/run_final_stress_tests.sh --fairness-preview` and inspect its design report/figure.
Launch with `bash code/run_final_stress_tests.sh --workers 96`.
Phase-resolved SR outcome ↔ Trust outcome transfer is primary. Occipital exclusion is
descriptive only, with no model-selection or persistence requirement. Frozen candidates
and the N=50 validation sample remain untouched.

Cross-valence results completed in `6b1a2fd`:
[results](reports/revised/cross_valence/REPORT.md) · [candidate definitions](reports/revised/cross_valence/FREEZE_CANDIDATES.md).

Characterization completed in `2343681`. Start with the
[figure review and scientific interpretation](reports/revised/characterization/SCIENTIFIC_REVIEW.md)
and the [generated results report](reports/revised/characterization/REPORT.md).
All 50 primary validation participants remain unscored.

The completed v4 results can now be characterized without changing the analysis:
see [characterization instructions](docs/CHARACTERIZATION.md). On Linux2, run
`bash code/run_characterization.sh --dry-run`, then
`bash code/run_characterization.sh`. The private membership audit and OOF
reconstruction must pass first; the 50-person validation sample stays locked.
Use `--plots-only` to retry plotting after the checkpointed computations finish.

The current analysis reconstructs QC-qualified samples for **Shared Reward–Trust**
and **Shared Reward–Trust–Social/monetary Doors**, preserving distinct partner maps.
UGR and decision-phase maps are not inputs or eligibility requirements. See the
[revised analysis plan](docs/REVISED_ANALYSIS_PLAN.md) for exact contrasts and tests.

Primary QC uses tSNR, coverage, and mean FD; the historical four-metric rule is a
sensitivity analysis. The primary partner-pair validation roster targets exactly
**50 QC-qualified participants**, supplementing surviving original holdouts only
with new participants before any of their voxel data is read. All original holdouts,
including QC failures, remain barred from training. Other analyses use the eligible
subset of that same roster. No holdout-scoring command is implemented.

On Linux2, from this repository with the existing analysis Python environment:

```bash
git pull --ff-only
bash code/run_revised.sh --dry-run
bash code/run_revised.sh
```

The second command checks the fresh inventory and proposed reconstruction without
saving membership or reading voxel values. The third locks samples and reruns all
revised development models. It requires the original private split and fold files;
never delete them or move development participants into validation. You can use
`--sample-only` to lock/review counts before the full run. Set `PYTHON` if necessary.

Read `results/revised/samples/cohort_summary.tsv`, then
`reports/revised/<policy>/<cohort>/REPORT.md`. Commit public `results/`, `reports/`,
and `provenance/` after successful completion; keep all `work/` outputs private.
The revised command does not overwrite the completed v3 results.

The prior N>=250 / N>=200 development gate belongs to v3 and was superseded by the
approved QC-qualified reconstruction. The approximate primary sample from the posted
QC review is 184 development + 50 validation; only the fresh Linux2 inventory can
establish final counts. Validation remains unscored during development.

---

# Archived v3 pilot documentation

The instructions below describe the completed historical pilot. Use the v4 launcher
above for the revised question; `run_pilot.sh` intentionally retains v3 behavior.

# RF1-SRA trans-task social-reward neural signature

Estimate common and task-specific social-versus-nonsocial reward information across
**Shared Reward, Trust, and Social/monetary Doors** in the same participants.
Shared Reward is not the privileged derivation task. UGR is a social-valuation and
broader decision/context **boundary probe**, never a fourth reward training task.
Shared Reward now uses the verified **RF1 full-trial activation outputs in
`sharedreward-aging`**, including approved one-run L1 passthrough. Its estimates
span decision onset through outcome offset. A separate **Trust/Doors-only 2×2**
decision/context signature family is secondary; Shared Reward decision-phase and
unverified neutral probes are explicitly unavailable.

Exactly **50 multitask-complete participants** form a locked internal multitask
validation set. No holdout voxel loading, pattern expression, or scoring is
implemented. No real Linux2 analysis was run during implementation.

## Linux2 launch

Work is committed directly to `main` in this repository. After pulling:

```bash
cd /ZPOOL/data/projects/rf1-sra-neural-signature
git switch main
git pull --ff-only
python3 -m pip install -r requirements.txt
python3 -m pytest -q
bash code/run_pilot.sh --dry-run
bash code/run_pilot.sh
```

Use Python 3.10+; set `PYTHON=/path/to/python` for the launcher if needed. Tests
use synthetic data and require neither `/ZPOOL` nor FSL. The full integration
fixture explicitly lowers the cohort gate in its temporary config; the production
minimum remains **250 complete participants**, leaving at least **200 development**
after reserving 50. This minimum was explicitly chosen before real data analysis.

Dry run prints exact counts for all 31 nonempty task intersections and stops if
the complete cohort is below 250. A real launch also saves these aggregate counts
before stopping. There is no fallback to Shared Reward or another partial cohort.
Missing or ambiguous core maps cannot silently reduce an individual matrix cell's
sample after the split; development voxel failures stop the run for mechanical review.

If a task has zero complete participants, the inventory prints the unavailable-input
reasons and expected FEAT layouts with directory counts. Real launches save
`results/aggregate/feat_path_summary.tsv`; dry runs print diagnostics without writing.
Shared Reward diagnosis also checks the canonical Linux2 `derivatives/fsl` tree for
alternate activation layouts. These counts establish directory existence only;
alternate layouts are never selected automatically. See
[the missing-input investigation](docs/MISSING_SHAREDREWARD_INPUTS.md).

## What the one command runs

1. Verify paths, current activation templates, saved FEAT designs, specific MNI-space
   evidence, and seven-repository provenance; inventory all five task implementations.
2. Establish the ses-01 multitask-complete cohort and enforce its minimum size.
3. Create or hash-check the locked N=50 split, then deterministic participant folds.
4. Build one development-only mask from common reward-paradigm coverage.
5. Fit three task-specific reward classifiers and produce the full 3×3 cross-decoding
   matrix. All tested participants are absent from training in every paradigm.
6. Train on two reward paradigms and test the unseen third in unseen participants,
   repeated for all three held-out paradigms: the primary task-general test.
7. Fit common out-of-fold reward models for UGR, cross-family,
   Trust decomposition, and run-reliability probes.
8. Run the secondary Trust/Doors decision/context task models, 2×2 matrix, common models,
   bidirectional reward/context cross-application, and spatial similarities.
9. After all CV predictions are saved, fit final development-only common and
   task-specific models; generate aggregate tables, maps, figures, and reports.

No preprocessing, TEDANA, FEAT, first-/second-level modeling, or single-trial
estimation is run. Fixed LinearSVC settings and per-map spatial mean centering
are preserved. There is no tuning or algorithm selection.

## Sources and overrides

Default sibling root: `/ZPOOL/data/projects`. All six source repositories are read-only.

| Repository | Inputs |
| --- | --- |
| `rf1-sra-linux2` | Canonical BIDS, baseline participants.tsv, JSON metadata, source-exclusion policy and descriptive QC |
| `rf1-sra-sharedreward` | Existing harmonized RF1 BOLD/grid resources and provenance only |
| `sharedreward-aging` | Verified RF1-only full-trial activation COPEs 1–6: retained-run L2 or one-run L1 passthrough |
| `rf1-sra-trust` | Model 1, sm-5, L2 outcome and choice contrasts |
| `rf1-sra-socdoors` | Separate socialdoors/doors L1 run 1, cope4 outcome and cope3 decision; never their combined L2 |
| `rf1-sra-ugr` | Model 3, sm-5, L2 offer modulation and condition activity |

Configure `config/paths.yaml` or `--config-dir`. Environment overrides:
`PROJECTS_ROOT`, `RF1_LINUX2_ROOT`, `RF1_SHAREDREWARD_ROOT`, `RF1_TRUST_ROOT`,
`RF1_SOCDOORS_ROOT`, `RF1_UGR_ROOT`, `RF1_AGING_ROOT`, `BIDS_ROOT`, `FMRIPREP_ROOT`,
`SOURCEDATA_EXCLUSIONS_ROOT`, `TEMPLATEFLOW_HOME`. All derived outputs remain in
this checkout, disjoint from protected source paths; output symlinks and hard links
are guarded. Upstream code is never executed and sibling repositories are not pulled.

The exclusion root must be readable; absence is not zero exclusions. Only
`Smith-SRA-<ID>` directory existence is inspected, never private contents/reasons.
QC flags are described without inventing new motion or behavioral thresholds.
The retained Shared Reward runs come from the verified frozen aging audit; its
ratings-eligibility flags are not used to filter this neural-signature cohort.

`config/paths.yaml: aging_audit` explicitly pins
`logs/records/full-analysis-20260930-203949-441196`. The adapter checks its final
computational gate, manifest/contrast hashes, RF1 activation candidate identities,
saved model designs, input fingerprints, and headers. No latest-directory guessing,
PPI inputs, ds003745 participants, or unretained runs are allowed. An updated audit
requires an explicit path change to the complete matching record.

Run reliability uses only development participants with two retained runs. The
primary models use all multitask-complete participants, including verified one-run
Shared Reward outputs. See `results/aggregate/analysis_availability.tsv` and
`provenance/sharedreward_source.json` for availability and source provenance.

## Restart and holdout migration

Rerun the same launcher after resolving a failure. The split and matching folds
are reused and checked; modeling outputs are recomputed. A complete
`provenance/run_status.json` certifies successful completion. Interrupted outputs
may be partial/stale and must not be published. Writes are atomic per file; a
process lock prevents concurrent launchers.

Securely back up `work/splits/subject_split_v1.tsv` with its JSON hash. Missing
membership, hash mismatch, or cohort drift stops processing. A legacy split without
`cohort_definition: multitask_complete_v3_aging_fulltrial` is **not** accepted as multitask validation,
even if its IDs happen to match. The dangerous `--regenerate-split` override archives
old membership and metadata locally and warns; it cannot undo previous exposure.
No existing split is silently replaced.

## Outputs and privacy

| Location | Contents / sharing policy |
| --- | --- |
| `work/inventory/`, `work/splits/` | Private inventory and membership; ignored |
| `work/predictions/`, `work/diagnostics/` | Private OOF scores, model membership, norms, resampling records; ignored |
| `results/aggregate/task_overlap.tsv` | Exact task-intersection Ns |
| `results/aggregate/*cross_decoding.tsv` | Reward 3×3 and secondary decision 2×2 cells, exact CIs, margins |
| `results/aggregate/reward_leave_one_paradigm_out.tsv` | Three primary unseen-paradigm tests |
| `results/aggregate/cross_family_decoding.tsv` | Reward → decision and decision → reward, OOF |
| `results/aggregate/common_signature_probes.tsv` | UGR and Trust decomposition probes |
| `results/aggregate/signature_spatial_similarity.tsv` | Task/common reward/context map correlations, by fold and final DEV |
| `results/maps/common_reward_signature_DEV_weights.nii.gz` | Final pooled development reward signature |
| `results/maps/common_decision_signature_DEV_weights.nii.gz` | Secondary pooled development context signature |
| `results/maps/*fold-*_weights.nii.gz` | All task, LOPO and common CV coefficients |
| `results/figures/cross_decoding_heatmap.png` | Central reward cross-decoding figure |
| `provenance/`, `reports/` | Aggregate descriptions, model settings/intercepts/SHAs, concise review and full report |

Only aggregate results/maps/figures/provenance are shareable. Public NIfTI headers
have participant-bearing free text/extensions removed. Never force-add participant
products or individual source-exclusion information to Git.

See [analysis plan](docs/ANALYSIS_PLAN.md), [holdout policy](docs/HOLDOUT_POLICY.md),
[upstream audit](docs/UPSTREAM_CONTRACT_AUDIT.md), and
[implementation validation](docs/IMPLEMENTATION_VALIDATION.md). The plan documents
future external adapters; no external dataset or holdout scoring is implemented.
