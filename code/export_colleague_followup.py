"""Export AFNI target-6 Doors outcomes and UGR decisions from both visits on Linux2."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

from threadpoolctl import threadpool_limits

from colleague_afni6 import AfniMaps
from colleague_roster import source_exclusions
from colleague_visit_qc import MEASUREMENTS_COMMIT
from doors_voxelwise import QC_COMMIT
from export_colleague_copes import baseline_ages, image_plan, task_counts, write_package
from scan_colleague_followup import REGISTRY, STAGED_QC, TASKS, followup_inputs, present, registered_qc
from utils import PipelineError, load_config, sha256


VISITS = ('ses-01', 'ses-02')
DESTINATION = Path('work/colleague_exports/coverage95/afni6')
COLLEAGUE_DESTINATION = DESTINATION.with_name('afni6_colleague')


def release_summary(rows, *, colleague=False):
    label = 'participants' if colleague else 'development participants'
    people = {r['participant_id'] for r in rows}
    lines = [f'{len(rows):,} signed COPEs from {len(people)} {label}.',
             '', '| Visit | Task | People | People with all contrasts | L1 COPEs | L2 COPEs |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    complete = {}
    missing = []
    for session in VISITS:
        visit = [r for r in rows if r['session'] == session]
        for task in TASKS:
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


def export_followup(base, dry_run=False, staged_qc=STAGED_QC, *, colleague=False):
    registry = base.repos['linux2'] / REGISTRY
    if not present(registry):
        raise PipelineError('Missing AFNI target-6 input registry')
    registry_hash = sha256(registry)
    scope, runs, staged, _, recent = followup_inputs(base, staged_qc, colleague=colleague)
    snapshots = registry_hash, sha256(staged)
    select = AfniMaps(base, scope, runs)
    ages = baseline_ages(base, scope['subjects'])
    qc = {s: registered_qc(base, scope['subjects'], s, runs, staged) for s in VISITS}
    sources, rows = [], []
    with threadpool_limits(limits=1, user_api='blas'):
        for session in VISITS:
            paths, visit = image_plan(base, TASKS, scope, ages, qc[session], session=session, selector=select)
            sources.extend(paths)
            rows.extend(visit)
    selected = {r['participant_id'] for r in rows}
    scope['guard'].check(selected, scope['subjects'])
    if selected & source_exclusions(base):
        raise PipelineError('A source exclusion changed during selection. Retry the export.')
    if colleague:
        extra = scope['extra']
        keys = [{(r['participant_id'], r['task'], r['cope_index']) for r in rows
                 if r['session'] == visit and r['participant_id'] in extra} for visit in VISITS]
        paired = {person for person, _, _ in keys[0] & keys[1]}
        print(f'Additional {len(extra)}: {len(selected & extra)} with any map, '
              f'{len(paired)} with a matching contrast at both visits.')
        print(f'Final paper holdout overlap across both visits: {len(selected & scope["guard"].holdout)}.')
    if snapshots != (sha256(registry), sha256(staged)):
        raise PipelineError('Registry or QC changed during selection. Retry after upstream processing finishes.')
    select.describe_runs()
    print('QC-passing runs without a registered fit:', dict(sorted(select.missing.items())))
    added = recent & {r['participant_id'] for r in rows if r['session'] == 'ses-02'}
    print(f'Wave 2 additions with at least one selected map: {len(added)}/{len(recent)}.')
    summary = release_summary(rows, colleague=colleague)
    print(summary, flush=True)
    spec = scope['c'].contrasts['ugr']
    contrasts = '\n'.join(f'| {k} | {item["name"]} |' for k, item in spec['copes'].items())
    exclusions = ('The final paper validation sample (50 people)' if colleague else
                  'Everyone ever reserved for\nvalidation (62 people)')
    notes = (Path(__file__).with_name('colleague_followup_readme.md').read_text()
             .format(summary=summary, exclusions=exclusions, contrasts=contrasts,
                     qc_commit=QC_COMMIT, new_qc=MEASUREMENTS_COMMIT,
                     registry_hash=snapshots[0], staged_hash=snapshots[1]))
    # Immutable folders let a later intake coexist with a verified earlier release.
    release = hashlib.sha256((notes + json.dumps(rows, sort_keys=True, default=str)).encode()).hexdigest()[:16]
    relative = (COLLEAGUE_DESTINATION if colleague else DESTINATION) / release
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
    parser.add_argument('--colleague', action='store_true',
                        help='Separate two-visit release excluding the final 50. Default excludes all 62.')
    parser.add_argument('--dry-run', action='store_true', help='Audit inputs and print counts without writing a ZIP')
    parser.add_argument('--staged-qc', default=STAGED_QC, help='Complete run QC snapshot under Linux2 work/')
    args = parser.parse_args()
    try:
        export_followup(load_config(), args.dry_run, args.staged_qc, colleague=args.colleague)
    except (PipelineError, OSError, ValueError, KeyError, BadZipFile) as exc:
        sys.exit(f'Follow-up export stopped: {exc}')
