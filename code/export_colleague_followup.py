"""Export follow-up Doors outcomes and both visits' UGR decision COPEs on Linux2."""
import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile

from threadpoolctl import threadpool_limits

from colleague_ugr import ugr_spec
from colleague_visit_qc import MEASUREMENTS_COMMIT, followup_run_qc
from doors_voxelwise import QC_COMMIT
from export_colleague_copes import baseline_ages, export_scope, image_plan, task_counts, write_package
from utils import PipelineError, load_config


VISITS = {'ses-01': ('ugr',), 'ses-02': ('socialdoors', 'doors', 'ugr')}
DESTINATION = Path('work/colleague_exports/coverage95/followup')


def release_summary(rows):
    people = {r['participant_id'] for r in rows}
    lines = [f'{len(rows):,} signed COPEs from {len(people)} development participants.',
             '', '| Visit | Task | People | People with all contrasts | L1 COPEs | L2 COPEs |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    complete = {}
    missing = []
    for session, tasks in VISITS.items():
        visit = [r for r in rows if r['session'] == session]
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
    paired_full = complete['ses-01', 'ugr'] & complete['ses-02', 'ugr']
    doors_full = complete['ses-02', 'socialdoors'] & complete['ses-02', 'doors']
    lines.extend(['', f'{len(paired)} people have at least one matching UGR contrast at both visits. '
                  f'{len(paired_full)} have all 17 at both visits. '
                  f'{len(doors_full)} have all four Doors outcome maps at follow-up.'])
    return '\n'.join(lines)


def export_followup(base, dry_run=False):
    destination = base.output(DESTINATION)
    if destination != base.root / DESTINATION:
        raise PipelineError('Follow-up export location resolves outside its designated work folder')
    scope = export_scope(base)
    # The paper's revised modeling configuration omits UGR. Extend only this private export.
    c = scope['c']
    c.repos['ugr'] = base.repos['ugr']
    spec = c.contrasts['ugr'] = ugr_spec(base)
    ages = baseline_ages(base, scope['subjects'])
    sources, rows = [], []
    with threadpool_limits(limits=1, user_api='blas'):
        for session, tasks in VISITS.items():
            qc = followup_run_qc(base, scope['subjects'], session, tasks)
            paths, visit = image_plan(base, tasks, scope, ages, qc, session=session)
            sources.extend(paths)
            rows.extend(visit)
    scope['guard'].check([r['participant_id'] for r in rows], scope['subjects'])
    summary = release_summary(rows)
    print(summary, flush=True)
    if dry_run:
        print('Dry run complete. No archive written.')
        return
    contrasts = '\n'.join(f'| {k} | {item["name"]} |' for k, item in spec['copes'].items())
    notes = (Path(__file__).with_name('colleague_followup_readme.md').read_text()
             .format(summary=summary, contrasts=contrasts, qc_commit=QC_COMMIT, new_qc=MEASUREMENTS_COMMIT))
    write_package(destination, sources, rows, notes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Audit inputs and print counts without writing a ZIP')
    try:
        export_followup(load_config(), parser.parse_args().dry_run)
    except (PipelineError, OSError, ValueError, BadZipFile) as exc:
        sys.exit(f'Follow-up export stopped: {exc}')
