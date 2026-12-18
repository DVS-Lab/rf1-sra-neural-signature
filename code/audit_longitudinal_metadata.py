"""Internal counts only. No images, nuisance traces, design matrices, scoring or export."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256 as digest
from io import BytesIO, StringIO
import math
from pathlib import Path
import re
import sys

import pandas as pd

import doors_voxelwise as locks
from characterization_audit import PRIMARY
from revised_design import revised_config
from export_colleague_copes import baseline_ages, run_qc_reason
from scan_colleague_followup import (REGISTRY, STAGED_QC, TASKS, fit_folder, fit_record, present,
                                     registered_qc, registered_runs)
from utils import PipelineError, load_config, sha256


VISITS = ('ses-01', 'ses-02')


def source_exclusions(base):
    if not base.exclusions.is_dir():
        raise PipelineError('Current source exclusions are unavailable')
    return {'sub-' + m[1] for p in base.exclusions.iterdir()
            if (m := re.match(r'Smith-SRA-([A-Za-z0-9]+)(?:-|$)', p.name, re.I)) and p.is_dir()}


def receipt_ok(folder, subject, visit, task, run=None, row=None, parents=()):
    """Rely on the upstream estimability check. Stat every requested COPE, never open it."""
    if folder.resolve() != folder or list(folder.parent.glob(folder.stem + '+*' + folder.suffix)):
        raise PipelineError('Redirected or competing AFNI fit')
    if not folder.exists():
        return False
    rec = fit_record(folder, task, parents)
    if rec is None:
        raise PipelineError('Partial or stale AFNI fit found. Finish or verify upstream processing.')
    job = rec['job']
    if (job['subject'], job['session']) != (subject[4:], visit[-2:]) or job.get('diagnostic_only'):
        raise PipelineError('Unexpected AFNI job identity')
    if parents:
        for parent in parents:
            path = parent / 'no_tedana_success.json'
            deps = [entry for entry in rec['dependencies'] if entry['path'] == str(path)]
            if len(deps) != 1 or not present(path) or deps[0]['sha256'] != sha256(path):
                raise PipelineError('Stale UGR fixed-effects dependencies')
    else:
        stem = f'{subject}_{visit}_task-{task}_run-{run}'
        if (job['key'] != stem or int(job['run']) != run or job['bold'] != row['bold']
                or job['model'] != (3 if task == 'ugr' else 1)
                or Path(job['bold']).name != f'{stem}_space-MNI152NLin6Asym_desc-smoothToFWHM6_bold.nii.gz'):
            raise PipelineError('AFNI registry and job disagree')
    return True


def task_level(base, qc, runs, subject, visit, task):
    """A single usable L1 or, for two usable UGR runs, their verified same-visit L2."""
    passing = []
    for number in ((1, 2) if task == 'ugr' else (1,)):
        row = runs.get((subject, visit, task, number))
        key = subject, task, number
        if row is None or key not in qc.index or run_qc_reason(qc.loc[key]):
            continue
        folder = fit_folder(base, subject, visit, task, row['source'], number)
        if receipt_ok(folder, subject, visit, task, number, row):
            passing.append(folder)
    if len(passing) < 2:
        return 'L1' if passing else None
    if passing[0].parent != passing[1].parent:
        raise PipelineError('UGR runs use different AFNI trees')
    output = fit_folder(base, subject, visit, task, runs[subject, visit, task, 1]['source'], None)
    return 'L2' if receipt_ok(output, subject, visit, task, parents=passing) else None


def age_summary(people, ages):
    a = ages.reindex(sorted(people)).dropna()
    stats = dict(n=len(people), age_missing=len(people)-len(a))
    for label, mask in [('<=40', a <= 40), ('41-54', (a > 40) & (a < 55)),
                        ('55-59', (a >= 55) & (a < 60)), ('60-69', (a >= 60) & (a < 70)),
                        ('70+', a >= 70)]:
        stats[label] = int(mask.sum())
    # Keep exact ages out of very small cells, even on the private terminal.
    numbers = [a.mean(), a.std(), a.min(), *a.quantile([.25, .5, .75]), a.max()] if len(a) >= 5 else [None]*7
    for k, v in zip(('mean', 'SD', 'min', 'Q1', 'median', 'Q3', 'max'), numbers):
        stats[k] = '-' if v is None else f'{v:.1f}'
    return stats


def visit_inventory(base, everyone, staged_qc):
    """Apply the same visit and task criteria to either or both frozen partitions."""
    eligible = everyone - source_exclusions(base)
    root = base.repos['linux2']
    registry, staged = root / REGISTRY, root / staged_qc
    if (not staged.is_relative_to(root / 'work') or staged.parts[-2:] != ('qc', 'run_qc.tsv')
            or not present(staged) or not present(registry)):
        raise PipelineError('Expected AFNI registry and complete Linux2 work/.../qc/run_qc.tsv')
    snapshots = sha256(registry), sha256(staged)
    runs = registered_runs(root, eligible)
    registered = {s for s, visit, _, _ in runs if visit == 'ses-02'}
    bids = set()
    for subject in eligible:
        path = base.bids / subject / 'ses-02'
        if path.resolve() != path:
            raise PipelineError('Redirected BIDS visit')
        if path.is_dir():
            bids.add(subject)
    if not registered or registered - bids:
        raise PipelineError('Missing follow-up registry or corresponding BIDS folders')
    # No protected roster ever enters the development guard or an export function.
    with redirect_stdout(StringIO()):
        quality = {v: registered_qc(base, eligible, v, runs, staged) for v in VISITS}
    levels = {}
    for subject, visit, task in sorted({k[:3] for k in runs}):
        level = task_level(base, quality[visit], runs, subject, visit, task)
        if level:
            levels[subject, visit, task] = level
    if snapshots != (sha256(registry), sha256(staged)) or eligible != everyone - source_exclusions(base):
        raise PipelineError('Inputs changed during audit. Retry after processing finishes.')

    return eligible, bids, registered, levels


def visit_sets(members, levels):
    sets = {}
    for v in VISITS:
        selected = {t: {s for s in members if (s, v, t) in levels} for t in TASKS}
        selected['both_doors'] = selected['socialdoors'] & selected['doors']
        selected['all_three'] = selected['both_doors'] & selected['ugr']
        sets[v] = selected
    return sets


def paper_overlap(base, staged_qc=STAGED_QC):
    """Count unique protected pairs in the final QC-qualified primary validation sample."""
    _, protected = locks.frozen_development_rows(base, eligible_only=False)
    # Both locks are verified above. Bind this second read to the same frozen bytes.
    raw = revised_config(base, 'samples').output('work/manifest.tsv').read_bytes()
    if digest(raw).hexdigest() != locks.MANIFEST_HASH:
        raise PipelineError('Frozen sample manifest changed during overlap audit')
    frame = pd.read_csv(BytesIO(raw), sep='\t', keep_default_na=False)
    selected = (frame.policy.eq(PRIMARY) & frame.cohort.eq('partner_pair')
                & frame.partition.eq('holdout') & frame.eligible.eq(True))
    paper = set(frame.loc[selected, 'subject'])
    if len(protected) != 62 or len(paper) != 50 or not paper <= protected:
        raise PipelineError('Invalid frozen primary holdout membership')
    _, _, _, levels = visit_inventory(base, protected, staged_qc)
    sets = visit_sets(protected, levels)
    matched = set().union(*(sets['ses-01'][t] & sets['ses-02'][t] for t in TASKS))
    return len(matched), len(matched & paper), len(matched - paper)


def audit(base, staged_qc=STAGED_QC):
    dev, protected = locks.frozen_development_rows(base, eligible_only=False)
    groups = {'protected': set(protected), 'development': set(dev.subject)}
    if len(protected) != 62 or protected.intersection(groups['development']):
        raise PipelineError('Protected roster failed validation')
    everyone = groups['protected'] | groups['development']
    eligible, bids, registered, levels = visit_inventory(base, everyone, staged_qc)
    ages = baseline_ages(base, everyone)
    if any(not math.isfinite(x) or x <= 0 for x in ages.dropna()):
        raise PipelineError('Invalid baseline age')
    counts, distributions, intake = [], [], []
    for group, members in groups.items():
        intake.append(dict(group=group, roster=len(members), excluded=len(members-eligible),
                           bids02=len(members & bids), registered02=len(members & registered),
                           pending02=len(members & (bids-registered))))
        for label, subset in [('roster', members), ('BIDS_ses02', members & bids)]:
            distributions.append(dict(group=group, subset=label, **age_summary(subset, ages)))
        sets = visit_sets(members, levels)
        any_paired = set()
        for task in sets['ses-01']:
            one, two = (sets[v][task] for v in VISITS)
            paired = one & two
            any_paired.update(paired)
            counts.append(dict(group=group, task=task, ses01=len(one), ses02=len(two), paired=len(paired)))
            distributions.append(dict(group=group, subset='paired_' + task, **age_summary(paired, ages)))
        distributions.append(dict(group=group, subset='any_matched_task', **age_summary(any_paired, ages)))
    return tuple(pd.DataFrame(rows) for rows in (intake, counts, distributions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged-qc', default=STAGED_QC, help='Complete QC snapshot under Linux2 work/')
    parser.add_argument('--paper-overlap', action='store_true',
                        help='Only count protected matched pairs inside and outside the final paper N=50')
    args = parser.parse_args()
    try:
        if args.paper_overlap:
            total, inside, outside = paper_overlap(load_config(), args.staged_qc)
            print(f'Of {total} protected people with a same-task pair, {inside} are in the '
                  f'final paper holdout (N=50) and {outside} are in the other protected 12.')
            print('Metadata only. All 62 remain protected.')
            return
        intake, counts, ages = audit(load_config(), args.staged_qc)
    except (PipelineError, OSError, ValueError, KeyError, TypeError) as exc:
        # Avoid dumping identifiers, paths or malformed individual values on errors.
        reason = str(exc) if isinstance(exc, PipelineError) and 'sub-' not in str(exc) else type(exc).__name__
        sys.exit(f'Metadata audit stopped. {reason}')
    print('PRIVATE aggregate feasibility audit. No image files opened, scores computed or exports written.')
    print('pending02 counts BIDS visits outside the AFNI registry. Staged QC:', args.staged_qc)
    print(intake.to_string(index=False))
    print('\nComplete AFNI6 receipts and passing run QC. Paired requires the same task at both visits.')
    print(counts.to_string(index=False))
    print('\nBaseline age (years). Bands include all known ages. Continuous summaries require five known ages.')
    print(ages.to_string(index=False))
    print('These counts do not verify voxel integrity. All 62 remain reserved across both visits.')


if __name__ == '__main__':
    main()
