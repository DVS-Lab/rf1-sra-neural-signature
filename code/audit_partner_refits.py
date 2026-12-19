"""Compare original session-1 partner runs with AFNI6 receipts. No voxel reads."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from zipfile import ZipFile

from colleague_roster import source_exclusions
from export_colleague_copes import (COPE_INDICES, PARTNERS, export_scope, parse_fsf,
                                    phase_dir, visit_feat_dir)
from scan_colleague_followup import fit_record, present
from utils import PipelineError, load_config, sha256


def status(folder, task, parents=()):
    record = fit_record(folder, task, parents)
    if record is None:
        return 'missing_or_stale'
    job = record['job']
    if job.get('diagnostic_only') or job['session'] != '01' or 'sub-' + job['subject'] != folder.parent.parent.name:
        raise PipelineError('Unexpected AFNI fit identity')
    for parent in parents:
        path = parent / 'no_tedana_success.json'
        entries = [v for v in record['dependencies'] if v['path'] == str(path)]
        if len(entries) != 1 or entries[0]['sha256'] != sha256(path):
            return 'changed_dependency'
    return 'present'


def audit(base):
    scope = export_scope(base)
    allowed = set(scope['subjects']) - source_exclusions(base)
    archive = base.output('work/colleague_exports/coverage95/all/subject_copes.zip')
    if not present(archive):
        raise PipelineError('Original all-task ZIP unavailable')
    with ZipFile(archive) as z:
        rows = list(csv.DictReader(z.read('images.csv').decode().splitlines()))
    scope['guard'].check({r['participant_id'] for r in rows}, scope['subjects'])
    for task in PARTNERS:
        people = defaultdict(dict)
        for row in rows:
            if row['task'] == task and row['session'] == 'ses-01':
                runs = tuple(map(int, row['retained_runs'].split(',')))
                if runs not in ((1,), (2,), (1, 2)):
                    raise PipelineError('Unexpected retained runs')
                people[row['participant_id']][int(row['cope_index'])] = runs
        if not people:
            raise PipelineError('Missing partner task in original ZIP')
        old, counts = Counter(), Counter()
        for subject, conditions in people.items():
            if subject not in allowed:
                counts['source_excluded'] += 1
                continue
            scope['guard'].check([subject], allowed)
            root = base.repos[task] / 'derivatives/fsl-no-tedana-afni6-v1' / subject / 'ses-01'
            stem = f'task-{task}_ses-01_model-1_type-act'
            folders = {}
            missing = False
            for run in sorted(set().union(*conditions.values())):
                original = (phase_dir(scope['c'], subject, 'L1', run) if task == 'sharedreward'
                            else visit_feat_dir(scope['c'], subject, task, 'L1', run, session='ses-01'))
                design = original / 'design.fsf'
                if present(design):
                    values = parse_fsf(design)
                    conf = Path(values.get('confoundev_files(1)', '')).name.lower()
                    kind = 'TEDANA' if 'tedana' in conf else 'other/unknown'
                    old[values.get('fmri(smooth)'), kind] += 1
                else:
                    old['unavailable'] += 1
                folder = root / f'L1_{stem}_run-{run}_sm-0.feat'
                folders[run] = folder
                if status(folder, task) != 'present':
                    missing = True
            if missing:
                counts['check_L1'] += 1
            elif set(conditions) != set(COPE_INDICES[task]):
                counts['partial_original'] += 1
            elif (1, 2) in conditions.values():
                counts['L2_' + status(root / f'L2_{stem}_sm-0.gfeat', task, list(folders.values()))] += 1
            else:
                counts['L1_only_present'] += 1
        print(task, 'original L1 runs by FEAT smoothing and confound filename', dict(old))
        print(task, 'original participants', len(people), 'same-run receipt checks', dict(counts), flush=True)
    print('Metadata only. Receipt presence does not establish valid maps. All 62 excluded.')


if __name__ == '__main__':
    audit(load_config())
