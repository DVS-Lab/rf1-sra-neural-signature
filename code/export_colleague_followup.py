"""Export matched AFNI target-6 COPEs for both visits and optional baseline partner tasks."""
import argparse
import csv
from io import StringIO
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import pandas as pd
from threadpoolctl import threadpool_limits

from colleague_afni6 import AfniMaps, SMOOTHED
from colleague_roster import source_exclusions
from colleague_visit_qc import MEASUREMENTS_COMMIT, extend_qc
from doors_voxelwise import QC_COMMIT
from export_colleague_copes import (COPE_INDICES, PARTNERS, baseline_ages, frozen_run_qc, image_plan,
                                    task_counts, visit_run_qc, write_package)
from scan_colleague_followup import REGISTRY, STAGED_QC, TASKS, followup_inputs, present, registered_qc, registered_runs
from utils import PipelineError, load_config, sha256


VISITS = ('ses-01', 'ses-02')
DESTINATION = Path('work/colleague_exports/coverage95/afni6')


PARTNER_NOTES = """Shared Reward and Trust contribute session 01 outcome maps only. Use these updated
maps to rerun earlier analyses. The original participants and retained runs were matched
using the first archive's CSV. Each two-run estimate uses a within-person fixed-effects
mean. Single runs use L1. Shared Reward COPEs 1–6 are punishment and reward for computer,
friend and stranger, in that order. Trust COPEs 4–9 are defection and reciprocation
for the same three partners. See partner, outcome and contrast_name in images.csv.

"""


def original_partners(base, scope):
    """Use only the original CSV to reproduce the partner participants and run choices."""
    path = base.output('work/colleague_exports/coverage95/all/subject_copes.zip')
    if not present(path):
        raise PipelineError('Missing original all/subject_copes.zip. Need its images.csv for matching.')
    with ZipFile(path) as archive:
        raw = archive.read('images.csv')
    people, conditions = {}, set()
    for row in csv.DictReader(StringIO(raw.decode())):
        task = row['task']
        if task not in PARTNERS:
            continue
        subject = row['participant_id']
        key = subject, task
        runs = tuple(map(int, row['retained_runs'].split(',')))
        index = int(row['cope_index'])
        if (row['session'] != 'ses-01' or runs not in ((1,), (2,), (1, 2))
                or people.setdefault(key, runs) != runs or (subject, task, index) in conditions):
            raise PipelineError('Inconsistent original partner runs or duplicate contrast')
        conditions.add((subject, task, index))
    scope['guard'].check({s for s, t in people}, scope['subjects'])
    expected = {(s, t, i) for s, t in people for i in COPE_INDICES[t]}
    if conditions != expected or {t for s, t in people} != set(PARTNERS):
        raise PipelineError('Incomplete original partner conditions')
    return people, hashlib.sha256(raw).hexdigest()


def release_summary(rows, *, all_tasks=False):
    people = {r['participant_id'] for r in rows}
    lines = [f'{len(rows):,} signed COPEs from {len(people)} development participants.',
             '', '| Visit | Task | People | People with all contrasts | L1 COPEs | L2 COPEs |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    complete = {}
    missing = []
    for session in VISITS:
        visit = [r for r in rows if r['session'] == session]
        tasks = PARTNERS + TASKS if all_tasks and session == 'ses-01' else TASKS
        for task in tasks:
            available, complete[session, task], levels = task_counts(visit, task)
            lines.append(f'| {session} | {task} | {len(available)} | {len(complete[session, task])} | '
                         f'{levels["L1"]} | {levels["L2"]} |')
            if not available:
                missing.append(f'{session} {task}')
    if missing:
        raise PipelineError('No QC-qualified fitted COPEs for ' + ', '.join(missing)
                            + '. See task-specific QC and FEAT omission counts above.')
    ugr_keys = {s: {(r['participant_id'], r['cope_index']) for r in rows
                    if r['session'] == s and r['task'] == 'ugr'} for s in VISITS}
    paired = {s for s, _ in ugr_keys['ses-01'] & ugr_keys['ses-02']}
    both = {task: complete['ses-01', task] & complete['ses-02', task] for task in TASKS}
    doors_full = both['socialdoors'] & both['doors']
    lines.extend(['', f'{len(paired)} people have at least one matching UGR contrast at both visits. '
                  f'{len(both["ugr"])} have all 17 at both visits. '
                  f'{len(both["socialdoors"])} have both Social Doors outcomes at both visits and '
                  f'{len(both["doors"])} have both monetary Doors outcomes at both visits. '
                  f'{len(doors_full)} have all four Doors outcomes at both visits. '
                  f'{len(doors_full & both["ugr"])} have all 21 contrasts at both visits.'])
    return '\n'.join(lines)


def add_verified_visit(root, scope, runs, qc, subject):
    """Append only the four separately processed December follow-up runs in memory."""
    scope['guard'].check([subject], scope['subjects'])
    session = 'ses-02'
    expected = {(subject, task, r) for task, r in [('doors', 1), ('socialdoors', 1), ('ugr', 1), ('ugr', 2)]}
    if any(k[:2] == (subject, session) for k in runs):
        raise PipelineError('Additional visit already in registry. Check for an updated cohort snapshot.')
    tree = root / 'derivatives' / SMOOTHED['wave2']
    plan = tree.parent / f'{subject}_{session}' / 'plan.json'
    table = root / 'work/wave2-finish-20261217-171747-192311/qc/run_qc.tsv'
    if not present(plan) or not present(table):
        raise PipelineError('Missing December visit plan or staged QC')
    fingerprints = {path: sha256(path) for path in (plan, table)}
    measured = visit_run_qc(table.read_bytes(), [subject], session, TASKS)
    if (set(measured.index) != expected or not measured.qc_complete.str.upper().eq('TRUE').all()
            or not measured.missing_metrics.eq('').all() or expected.intersection(qc[session].index)):
        raise PipelineError('Expected four new, complete December QC rows without overlap')
    jobs = json.loads(plan.read_text())['runs']
    if len(jobs) != 4 or {(subject, j['task'], int(j['run'])) for j in jobs} != expected:
        raise PipelineError('Unexpected December visit plan')
    for job in jobs:
        task, run = job['task'], int(job['run'])
        stem = f'{subject}_{session}_task-{task}_run-{run}'
        receipt = tree / 'runs' / stem / 'receipt.json'
        if job['key'] != stem or not present(receipt):
            raise PipelineError('Missing or mismatched December AFNI receipt')
        saved = json.loads(receipt.read_text())
        if saved['target_mm'] != 6:
            raise PipelineError('Unexpected December AFNI target')
        runs[subject, session, task, run] = dict(source='wave2', original=job['original'],
            bold=job['bold'], sha256=saved['output_sha256'], after_mm=job['after_mm'])
    qc[session] = extend_qc(root, qc[session], measured, session)
    print('Supplemented baseline registry in memory with four separately verified December runs.')
    return fingerprints


def export_followup(base, dry_run=False, staged_qc=STAGED_QC, *, additional_visit=None, all_tasks=False):
    registry = base.repos['linux2'] / REGISTRY
    if not present(registry):
        raise PipelineError('Missing AFNI target-6 input registry')
    registry_hash = sha256(registry)
    scope, runs, staged, _, recent = followup_inputs(base, staged_qc)
    snapshots = registry_hash, sha256(staged)
    ages = baseline_ages(base, scope['subjects'])
    qc = {s: registered_qc(base, scope['subjects'], s, runs, staged) for s in VISITS}
    fingerprints = {}
    if additional_visit:
        fingerprints = add_verified_visit(base.repos['linux2'], scope, runs, qc, additional_visit)
        recent.add(additional_visit)
    if all_tasks:
        partners, original_hash = original_partners(base, scope)
        scope['partner_runs'] = partners
        partner_qc = frozen_run_qc(base, scope['subjects'], tasks=PARTNERS)
        qc['ses-01'] = pd.concat([qc['ses-01'], partner_qc], verify_integrity=True)
        registry_rows = registered_runs(base.repos['linux2'], set(scope['subjects']), PARTNERS)
        for (subject, task), retained in partners.items():
            for run in retained:
                key = subject, 'ses-01', task, run
                if key not in registry_rows or registry_rows[key]['source'] != 'historical':
                    raise PipelineError('Original partner run missing from historical AFNI registry')
                runs[key] = registry_rows[key]
        print('Replacing partner outcomes on the original run sets with AFNI6 fits.', flush=True)
    select = AfniMaps(base, scope, runs)
    sources, rows = [], []
    with threadpool_limits(limits=1, user_api='blas'):
        for session in VISITS:
            tasks = PARTNERS + TASKS if all_tasks and session == 'ses-01' else TASKS
            paths, visit = image_plan(base, tasks, scope, ages, qc[session], session=session, selector=select)
            sources.extend(paths)
            rows.extend(visit)
    if all_tasks:
        actual = {(r['participant_id'], r['task'], r['cope_index'], r['retained_runs'])
                  for r in rows if r['task'] in PARTNERS}
        expected = {(s, t, k, ','.join(map(str, rr))) for (s, t), rr in partners.items()
                    for k in COPE_INDICES[t]}
        if actual != expected:
            raise PipelineError('Partner replacement differs from the original subjects, runs or contrasts')
        print(f'Partner replacement verified: {len(actual):,} matched conditions.')
    selected = {r['participant_id'] for r in rows}
    scope['guard'].check(selected, scope['subjects'])
    if selected & source_exclusions(base):
        raise PipelineError('A source exclusion changed during selection. Retry the export.')
    reserved = scope['guard'].holdout
    if len(reserved) != 62 or selected & reserved:
        raise PipelineError('Invalid protected pool or overlap in release')
    print('Protected pool overlap across both visits: 0 of 62.')
    if additional_visit:
        if any(sha256(path) != value for path, value in fingerprints.items()):
            raise PipelineError('Additional visit inputs changed during selection')
        counts = {t: sum(r['participant_id'] == additional_visit and r['task'] == t
                         and r['session'] == 'ses-02' for r in rows) for t in TASKS}
        print('Additional visit selected COPEs:', counts)
        if not any(counts.values()):
            raise PipelineError('No eligible maps selected for the additional visit')
    if snapshots != (sha256(registry), sha256(staged)):
        raise PipelineError('Registry or QC changed during selection. Retry after upstream processing finishes.')
    select.describe_runs()
    print('QC-passing runs without a registered fit:', dict(sorted(select.missing.items())))
    added = recent & {r['participant_id'] for r in rows if r['session'] == 'ses-02'}
    print(f'Wave 2 additions with at least one selected map: {len(added)}/{len(recent)}.')
    summary = release_summary(rows, all_tasks=all_tasks)
    print(summary, flush=True)
    spec = scope['c'].contrasts['ugr']
    contrasts = '\n'.join(f'| {k} | {item["name"]} |' for k, item in spec['copes'].items())
    notes = (Path(__file__).with_name('colleague_followup_readme.md').read_text()
             .format(summary=summary, contrasts=contrasts,
                     replacement=('This archive replaces both earlier packages.' if all_tasks else
                                  'Its session 01 Doors maps replace those in the first archive for longitudinal comparisons.'),
                     partners=PARTNER_NOTES if all_tasks else '',
                     qc_commit=QC_COMMIT, new_qc=MEASUREMENTS_COMMIT,
                     registry_hash=snapshots[0], staged_hash=snapshots[1]))
    if all_tasks:
        notes += f'- Original session 01 manifest `{original_hash}`\n'
    if fingerprints:
        notes += '\nOne additional session 02 visit used a separate AFNI plan and four complete QC rows.\n'
        for path, value in fingerprints.items():
            notes += f'- Additional {path.name} SHA-256 `{value}`\n'
    # Immutable folders let a later intake coexist with a verified earlier release.
    release = hashlib.sha256((notes + json.dumps(rows, sort_keys=True, default=str)).encode()).hexdigest()[:16]
    relative = (DESTINATION.with_name('afni6_all') if all_tasks else DESTINATION) / release
    destination = base.output(relative)
    if destination != base.root / relative:
        raise PipelineError('Follow-up export location resolves outside its designated work folder')
    if dry_run:
        print(f'Dry run complete. No archive written. Planned directory: {destination}')
    else:
        write_package(destination, sources, rows, notes)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-tasks', action='store_true', help='Include matched session 01 Shared Reward and Trust refits')
    parser.add_argument('--additional-visit', help='BIDS participant ID for the separate December 17 visit')
    parser.add_argument('--dry-run', action='store_true', help='Audit inputs and print counts without writing a ZIP')
    parser.add_argument('--staged-qc', default=STAGED_QC, help='Complete run QC snapshot under Linux2 work/')
    args = parser.parse_args()
    try:
        export_followup(load_config(), args.dry_run, args.staged_qc,
                        additional_visit=args.additional_visit, all_tasks=args.all_tasks)
    except (PipelineError, OSError, ValueError, KeyError, BadZipFile) as exc:
        sys.exit(f'Follow-up export stopped: {exc}')
