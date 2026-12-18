"""Read-only Linux2 inventory of follow-up sources, AFNI6 fits and potential retest pairs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys

from colleague_roster import ColleagueGuard, final_paper_holdout, source_exclusions
from colleague_visit_qc import extend_qc, followup_run_qc
from export_colleague_copes import COPE_INDICES, export_scope, run_qc_reason, visit_run_qc
from utils import PipelineError, load_config


TASKS = ('socialdoors', 'doors', 'ugr')
STAGED_QC = 'work/wave2-finish-20261214-213232-927626/qc/run_qc.tsv'
REGISTRY = 'derivatives/afni6-v1/inputs.tsv'
VARIANTS = {'historical': 'fsl-no-tedana-afni6-v1', 'wave2': 'fsl-wave2-no-tedana-afni6-v1'}


def present(path):
    if path.resolve() != path:
        raise PipelineError('Redirected input in follow-up inventory')
    return path.is_file() and path.stat().st_size > 0


def registered_runs(root, people):
    """The upstream AFNI registry distinguishes the December and historical trees."""
    runs = {}
    if not present(root / REGISTRY):
        raise PipelineError('Missing AFNI target-6 input registry')
    with (root / REGISTRY).open(newline='') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            subject = 'sub-' + row['subject'].removeprefix('sub-')
            task = row['task']
            if subject not in people or task not in TASKS:
                continue
            session = 'ses-' + row['session'].removeprefix('ses-').zfill(2)
            run = int(row['run'])
            key = subject, session, task, run
            if (key in runs or session not in ('ses-01', 'ses-02')
                    or run not in ((1, 2) if task == 'ugr' else (1,))
                    or row['source'] not in VARIANTS or float(row['afni_target_mm']) != 6
                    or float(row['feat_smoothing_mm']) != 0):
                raise PipelineError('Ambiguous or unexpected AFNI registry entry')
            runs[key] = row
    return runs


def fit_folder(base, subject, session, task, source, run):
    spec = base.contrasts[task]
    parent = base.repos[spec['repository']] / 'derivatives' / VARIANTS[source] / subject / session
    stem = f'task-{task}_{session}_model-{spec["model"]}_type-act'
    if run is None:
        return parent / f'L2_{stem}_sm-0.gfeat'
    return parent / f'L1_{stem}_run-{run}_sm-0.feat'


def fit_record(folder, task, parents=()):
    """Check receipt identity and COPE file metadata without opening images."""
    receipt = folder / ('no_tedana_l2_success.json' if parents else 'no_tedana_success.json')
    if not present(receipt):
        return None
    record = json.loads(receipt.read_text())
    job = record['job']
    if job['output'] != str(folder) or job['task'] != task:
        raise PipelineError('FEAT receipt belongs to another output or task')
    if parents and job['inputs'] != [str(p) for p in parents]:
        raise PipelineError('UGR L2 receipt references unexpected runs or visits')
    products = {entry['path']: entry for entry in record['outputs']}
    for k in COPE_INDICES[task]:
        path = folder / (f'cope{k}.feat/stats/cope1.nii.gz' if parents else f'stats/cope{k}.nii.gz')
        saved = products.get(str(path))
        if not saved or not present(path):
            return None
        stat = path.stat()
        if stat.st_size != saved['size'] or stat.st_mtime_ns != saved['mtime_ns']:
            return None
    return record


def recorded_fit(folder, task, parents=()):
    return fit_record(folder, task, parents) is not None


def visit_counts(base, scope, session, qc, runs, people):
    scope['guard'].check(people, scope['subjects'])
    candidates = defaultdict(set)
    for task in TASKS:
        counts = Counter()
        for subject in people:
            passing = []
            available = []
            for run in ((1, 2) if task == 'ugr' else (1,)):
                row = runs.get((subject, session, task, run))
                if row is None:
                    continue
                key = (subject, task, run)
                counts['registered'] += 1
                folder = fit_folder(base, subject, session, task, row['source'], run)
                if not recorded_fit(folder, task):
                    counts['no_verified_l1'] += 1
                    continue
                available.append(folder)
                if key not in qc.index or run_qc_reason(qc.loc[key]):
                    counts['qc_failed_or_unknown'] += 1
                    continue
                passing.append(folder)
            if available:
                counts['people_with_l1'] += 1
            if len(passing) == 2:
                if passing[0].parent != passing[1].parent:
                    raise PipelineError('UGR runs point to different processing variants')
                l2 = fit_folder(base, subject, session, task, runs[subject, session, task, 1]['source'], None)
                if not recorded_fit(l2, task, passing):
                    counts['missing_l2'] += 1
                    continue
            if passing:
                candidates[task].add(subject)
                counts['L2' if len(passing) == 2 else 'L1'] += 1
        print(f'{session} {task}: {counts["people_with_l1"]} people with fits, '
              f'{len(candidates[task])} QC candidates ({counts["L1"]} L1, {counts["L2"]} L2). '
              f'Runs: {counts["registered"]} registered, {counts["no_verified_l1"]} missing/partial L1, '
              f'{counts["qc_failed_or_unknown"]} failed/unknown QC among fitted runs. '
              f'Missing required L2: {counts["missing_l2"]}.')
    return candidates


def followup_inputs(base, staged_qc, *, colleague=False):
    """Filter by both locks and current exclusions before inspecting individual paths."""
    if colleague:
        print('Checking the paper partition first. The separate colleague release excludes the final 50.')
    scope = export_scope(base)
    blocked = source_exclusions(base)
    people = frozenset(scope['subjects']) - blocked
    scope['guard'].check(people, scope['subjects'])
    if colleague:
        protected = scope['guard'].holdout
        paper = final_paper_holdout(base, protected)
        # Expand this export only. Keep paper membership flags and both locked partitions intact.
        extra = protected - paper
        people = people | (extra - blocked)
        scope = dict(scope, guard=ColleagueGuard(people, paper), extra=extra)
        print(f'Colleague release: {len(people)} candidates after source exclusions. '
              f'Final {len(paper)} excluded from both visits. Paper protections unchanged.')
    scope['subjects'] = sorted(people)
    scope['guard'].check(people, scope['subjects'])
    root = base.repos['linux2']
    if not base.bids.is_dir():
        raise PipelineError('BIDS root unavailable')
    runs = registered_runs(root, people)
    followups = {s for s, session, _, _ in runs if session == 'ses-02'}
    recent = {s for (s, session, _, _), row in runs.items()
              if session == 'ses-02' and row['source'] == 'wave2'}
    bids = set()
    for subject in people:
        visit = base.bids / subject / 'ses-02'
        if visit.resolve() != visit:
            raise PipelineError('Redirected BIDS visit')
        if visit.is_dir():
            bids.add(subject)
    raw = Path(os.environ.get('SOURCEDATA_ROOT', base.exclusions.parent / 'rf1-sra'))
    if raw.is_dir():
        landed = {'sub-' + m[1] for path in raw.iterdir()
                  if (m := re.fullmatch(r'Smith-SRA-(\w+)-2', path.name, re.I))
                  and 'sub-' + m[1] in people and not path.is_symlink() and path.is_dir()}
        print(f'Session 2 source folder names: {len(landed)}. Without a BIDS folder: {len(landed - bids)}.')
    else:
        print('Raw source root unavailable. Download check skipped.')
    print(f'Session 2 BIDS folders: {len(bids)}. Outside AFNI registry: {len(bids - followups)}. '
          f'AFNI visits: {len(followups)}, including {len(recent)} wave2 additions.')
    if followups - bids or not followups:
        raise PipelineError('Session 2 AFNI inventory is empty or lacks corresponding BIDS visits')
    staged = root / staged_qc
    if (not staged.is_relative_to(root / 'work') or staged.parts[-2:] != ('qc', 'run_qc.tsv')
            or not present(staged)):
        raise PipelineError(f'Expected a complete Linux2 work/.../qc/run_qc.tsv snapshot at {staged}')
    print(f'Using staged QC measures from {staged}', flush=True)
    return scope, runs, staged, followups, recent


def registered_qc(base, people, session, runs, staged):
    qc = followup_run_qc(base, people, session, TASKS)
    if session == 'ses-02':
        measured = visit_run_qc(staged.read_bytes(), people, session, TASKS)
        registered = {(s, task, run) for s, ses, task, run in runs if ses == session and s in people}
        if not registered <= set(measured.index):
            raise PipelineError('Staged QC does not cover the registered session 2 runs. '
                                'Use --staged-qc with the complete updated snapshot.')
        qc = extend_qc(base.repos['linux2'], qc, measured, session)
    return qc


def scan(base, staged_qc=STAGED_QC):
    scope, runs, staged, followups, recent = followup_inputs(base, staged_qc)
    print('Eligibility preview for the AFNI follow-up cohort only. Counts exclude the entire protected pool.')
    visits = {}
    for session in ('ses-01', 'ses-02'):
        qc = registered_qc(base, followups, session, runs, staged)
        visits[session] = visit_counts(base, scope, session, qc, runs, followups)
    paired = {task: visits['ses-01'][task] & visits['ses-02'][task] for task in TASKS}
    doors = paired['socialdoors'] & paired['doors']
    print('Matched candidates at both visits: ' + ', '.join(f'{t}={len(paired[t])}' for t in TASKS)
          + f', both Doors games={len(doors)}, both Doors games and UGR={len(doors & paired["ugr"])}.')
    print('wave2 additions with a matched baseline: '
          + ', '.join(f'{t}={len(paired[t] & recent)}' for t in TASKS) + '.')
    print('Metadata scan complete. No images opened or archive written. Final map validation is separate.')


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--staged-qc', default=STAGED_QC, help='Complete run QC snapshot under Linux2 work/')
        scan(load_config(), parser.parse_args().staged_qc)
    except (PipelineError, OSError, ValueError, KeyError) as exc:
        sys.exit(f'Follow-up inventory stopped: {exc}')
