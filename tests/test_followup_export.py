"""Exercise the longitudinal release with synthetic visits, FEAT maps, and private locks."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import colleague_visit_qc
import doors_voxelwise
from colleague_afni6 import MOTION, SMOOTHED
from colleague_ugr import ugr_spec
from scan_colleague_followup import REGISTRY, STAGED_QC, TASKS, fit_folder, followup_inputs
from conftest import fsf_text, l2_text, save_nii
from export_colleague_copes import export_scope
from export_colleague_followup import export_followup
from longitudinal_pilot import release_rows
from revised_design import revised_config
from test_colleague_copes import colleague_data
from utils import PipelineError, sha256


OUTPUT = 'work/colleague_exports/coverage95/afni6'


def visit_rows(subject, session, task):
    return [dict(subject=subject, session=session[-2:], task=task, run=run,
                 tsnr=45 + run, fd_mean=.12 * run, brain_coverage_pct=95.,
                 tsnr_outlier=False, fd_mean_outlier=False, brain_coverage_outlier=True,
                 tedana_outlier=False) for run in ((1, 2) if task == 'ugr' else (1,))]


def feat(cfg, subject, session, task, run=None):
    source = 'historical' if session == 'ses-01' else 'wave2'
    return fit_folder(cfg, subject, session, task, source, run)


def sign(path):
    return dict(path=str(path), sha256=sha256(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)


def receipt(folder, job, parents=()):
    products = [sign(p) for p in folder.rglob('*') if p.is_file()]
    dependencies = [sign(p / 'no_tedana_success.json') for p in parents]
    name = 'no_tedana_l2_success.json' if parents else 'no_tedana_success.json'
    (folder / name).write_text(json.dumps(dict(job=job, outputs=products, dependencies=dependencies)))


def build_fits(cfg, subject, session, task):
    root = cfg.repos['linux2']
    source = 'historical' if session == 'ses-01' else 'wave2'
    spec = ugr_spec(cfg) if task == 'ugr' else revised_config(cfg).contrasts[task]
    if task != 'ugr':
        spec['copes'][3] = cfg.contrasts[task]['copes'][3]
        spec['ev_titles'][4] = 'miss'
    spec['smoothing'] = '0'
    columns = sorted(MOTION) + ['a_comp_cor_00', 'cosine00', 'non_steady_state_outlier00']
    nvol = len(spec['ev_titles']) + len(columns)
    parents, rows = [], []
    base = dict(subject=subject[4:], session=session[-2:], task=task, root=str(cfg.repos[spec['repository']]))
    for run in ((1, 2) if task == 'ugr' else (1,)):
        tr = 1.71 if session == 'ses-01' and task == 'ugr' and run == 1 else 1.615
        unit = feat(cfg, subject, session, task, run)
        unit.mkdir(parents=True)
        parents.append(unit)
        stem = f'{subject}_{session}_task-{task}_run-{run}'
        original = (cfg.fmriprep / subject / session / 'func' /
                    f'{stem}_part-mag_space-MNI152NLin6Asym_desc-preproc_bold.nii.gz')
        folder = root / 'derivatives' / SMOOTHED[source] / 'runs' / stem
        folder.mkdir(parents=True)
        bold = folder / f'{stem}_space-MNI152NLin6Asym_desc-smoothToFWHM6_bold.nii.gz'
        bold.write_bytes(b'never open the 4D data')
        smooth = folder / 'receipt.json'
        smooth.write_text(json.dumps(dict(target_mm=6, output_sha256=sha256(bold))))
        conf = root / 'derivatives' / 'confounds' / f'{stem}_desc-FmriprepOnlyConfounds.tsv'
        conf.parent.mkdir(exist_ok=True)
        conf.write_text('1 2 3')
        sidecar = cfg.bids / subject / session / 'func' / f'{stem}_echo-2_part-mag_bold.json'
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps(dict(RepetitionTime=tr)))
        rows.append(dict(subject=subject[4:], session=session[-2:], task=task, run=run, source=source,
                         original=str(original), bold=str(bold), sha256=sha256(bold),
                         afni_target_mm=6, feat_smoothing_mm=0, after_mm=5.84))
        (unit / 'design.fsf').write_text(fsf_text(spec, bold, rendered=True) +
            f'set fmri(tr) {tr}\nset fmri(npts) {nvol}\nset confoundev_files(1) "{conf}"\n'
            'set fmri(ndelete) 0\nset fmri(confoundevs) 1\nset fmri(motionevs) 0\n')
        contrast = np.zeros((spec['n_copes'], nvol))
        for k, item in spec['copes'].items():
            for i, weight in item['weights'].items():
                contrast[k-1, i-1] = weight
        np.savetxt(unit / 'design.con', contrast, header='/Matrix', comments='')
        np.savetxt(unit / 'design.mat', np.eye(nvol), header='/Matrix', comments='')
        for k in spec['copes']:
            save_nii(unit / f'stats/cope{k}.nii.gz', np.full((2, 3, 4), k + 100 * run))
        job = dict(base, output=str(unit), key=stem, run=str(run), after_mm=5.84, tr=tr, nvol=nvol, model=spec['model'],
                   bold=str(bold), original=str(original), confounds=str(conf), columns=columns,
                   inputs=[sign(p) for p in (bold, smooth, conf)])
        receipt(unit, job)
    if task == 'ugr':
        unit = feat(cfg, subject, session, task)
        unit.mkdir()
        (unit / 'design.fsf').write_text(l2_text(spec) + 'set fmri(smooth) 0\n' + ''.join(
            f'set feat_files({r}) "{p}"\n' for r, p in enumerate(parents, 1)))
        (unit / 'design.mat').write_text('/Matrix\n1\n1\n')
        (unit / 'design.con').write_text('/Matrix\n1\n')
        for k in spec['copes']:
            save_nii(unit / f'cope{k}.feat/stats/cope1.nii.gz', np.full((2, 3, 4), k + 150))
        receipt(unit, dict(base, output=str(unit), inputs=list(map(str, parents))), parents)
    return rows


@pytest.fixture
def followup_data(cfg, colleague_data, monkeypatch):
    people, protected = colleague_data
    qc_path = cfg.repos['linux2'] / cfg.paths['qc_table']
    quality = pd.read_csv(qc_path, sep='\t', dtype=str).to_dict('records')
    for task in ('socialdoors', 'doors'):
        first = visit_rows(people[0], 'ses-02', task)
        second = visit_rows(people[1], 'ses-02', task)
        # Deliberately reverse their baseline Social Doors eligibility.
        first[0]['fd_mean_outlier'] = task == 'socialdoors'
        quality.extend(first + second)
    for session in ('ses-01', 'ses-02'):
        visit = visit_rows(people[0], session, 'ugr')
        if session == 'ses-02':
            visit[0]['brain_coverage_pct'] = 94.99
        quality.extend(visit)
    # Both a primary and a supplemental holdout, and a project-level exclusion,
    # have complete, attractive follow-up inputs that must never reach image I/O.
    for s in (protected[0], protected[-1], people[3]):
        quality.extend(visit_rows(s, 'ses-02', 'doors'))
    pd.DataFrame(quality).to_csv(qc_path, sep='\t', index=False)
    # Both synthetic inventory revisions contain this identical set of runs.
    monkeypatch.setattr(colleague_visit_qc, 'qc_blob', lambda *args, **kwargs: qc_path.read_bytes())
    fingerprint = sha256(qc_path)
    monkeypatch.setattr(doors_voxelwise, 'QC_HASH', fingerprint)
    meta_path = revised_config(cfg, 'samples').output('provenance/samples.json')
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, 'qc_sha256': fingerprint}))
    return people, protected


@pytest.fixture
def afni_data(cfg, followup_data):
    people, protected = followup_data
    root = cfg.repos['linux2']
    staged = root / STAGED_QC
    staged.parent.mkdir(parents=True)
    staged.write_bytes((root / cfg.paths['qc_table']).read_bytes())
    registry = root / REGISTRY
    registry.parent.mkdir(parents=True)
    rows = []
    for session in ('ses-01', 'ses-02'):
        for task in TASKS:
            for subject in (people[:1] if task == 'ugr' else people[:2]):
                rows.extend(build_fits(cfg, subject, session, task))
    for subject in (protected[0], protected[-1], people[3]):
        rows.extend(build_fits(cfg, subject, 'ses-02', 'doors'))
    pd.DataFrame(rows).to_csv(registry, sep='\t', index=False)
    return people, protected


def test_qc_selection_and_longitudinal_archive(cfg, afni_data, monkeypatch, capsys):
    people, protected = afni_data
    original_load = nib.load

    def checked_load(path, *args, **kwargs):
        path = Path(path).resolve()
        assert not set(path.parts).intersection([people[3], *protected])
        assert not path.name.startswith('zstat')
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(nib, 'load', checked_load)
    out = cfg.output(OUTPUT)
    baseline_zip = out.parent / 'all/subject_copes.zip'
    baseline_zip.parent.mkdir(parents=True)
    baseline_zip.write_bytes(b'previous release')
    predicted = export_followup(cfg, dry_run=True)
    assert not out.exists()
    summary = capsys.readouterr().out
    assert all(task in summary for task in ('ugr', 'socialdoors', 'doors'))
    assert all(s not in summary for s in [*people, *protected])
    out = export_followup(cfg)
    assert out == predicted == export_followup(cfg)
    assert '1.71' in summary and '1.615' in summary
    assert 'ses-01 ugr, contributing runs = 2. FWHM median 5.840' in summary
    assert 'ses-02 ugr, contributing runs = 1.' in summary
    with ZipFile(out / 'subject_copes.zip') as archive:
        rows = list(csv.DictReader(archive.read('images.csv').decode().splitlines()))
        assert set(archive.namelist()) == {'README.md', 'images.csv', *(r['filename'] for r in rows)}
        assert len(archive.namelist()) == len(rows) + 2
    assert baseline_zip.read_bytes() == b'previous release'
    assert {r['participant_id'] for r in rows} == set(people[:2])
    assert all(Path(r['filename']).parent == Path('images') for r in rows)
    for session, level, runs in [('ses-01', 'L2', '1,2'), ('ses-02', 'L1', '2')]:
        ugr = [r for r in rows if r['session'] == session and r['task'] == 'ugr']
        assert sorted(int(r['cope_index']) for r in ugr) == list(range(1, 18))
        assert {r['participant_id'] for r in ugr} == {people[0]}
        for row in ugr:
            assert row['phase'] == 'decision' and row['outcome'] == ''
            assert row['source_level'] == level and row['retained_runs'] == runs
            assert session in row['filename'] and float(row['age']) == 27.
            assert float(row['tsnr']) == (46.5 if level == 'L2' else 47.)
            assert float(row['fd_mean']) == pytest.approx(.18 if level == 'L2' else .24)
            assert (row['tsnr_run1'] == '') == (level == 'L1')
            if row['cope_index'] == '1':
                assert np.all(nib.load(out / row['filename']).get_fdata() == (151 if level == 'L2' else 201))
    doors = [r for r in rows if r['task'] != 'ugr']
    assert len(doors) == 12 and {r['session'] for r in doors} == {'ses-01', 'ses-02'}
    assert {r['participant_id'] for r in doors if r['task'] == 'socialdoors'
            and r['session'] == 'ses-01'} == {people[0]}
    doors = [r for r in doors if r['session'] == 'ses-02']
    assert {r['participant_id'] for r in doors if r['task'] == 'socialdoors'} == {people[1]}
    assert {r['participant_id'] for r in doors if r['task'] == 'doors'} == set(people[:2])
    assert {r['contrast_name'] for r in doors} == {'win', 'loss'}
    assert all(r['phase'] == 'outcome' and r['source_level'] == 'L1' for r in doors)


@pytest.mark.parametrize('kind', ['protected', 'baseline'])
def test_source_aliased_to_wrong_person_or_visit_stops(cfg, afni_data, monkeypatch, kind):
    people, protected = afni_data
    source = feat(cfg, people[0], 'ses-02', 'doors', 1) / 'stats/cope1.nii.gz'
    target = (feat(cfg, protected[-1], 'ses-02', 'doors', 1) if kind == 'protected' else
              feat(cfg, people[0], 'ses-01', 'doors', 1)) / 'stats/cope1.nii.gz'
    source.unlink()
    source.symlink_to(target)
    original_load = nib.load

    def checked_load(path, *args, **kwargs):
        assert Path(path) != source, 'opened the aliased image'
        if kind == 'protected':
            assert Path(path).resolve() != target
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(nib, 'load', checked_load)
    with pytest.raises(PipelineError, match='Redirected input'):
        export_followup(cfg)
    assert not cfg.output(OUTPUT).exists()


def test_missing_requested_task_session_never_publishes_partial_zip(cfg, afni_data):
    people, _ = afni_data
    # Follow-up records exist. Only this unit can contribute usable Social Doors images.
    feat_dir = feat(cfg, people[1], 'ses-02', 'socialdoors', 1)
    feat_dir.rename(feat_dir.with_suffix('.unavailable'))
    with pytest.raises(PipelineError):
        export_followup(cfg)
    assert not cfg.output(OUTPUT).exists()


@pytest.mark.parametrize('kind,match', [
    ('receipt', 'stale COPE'), ('design', 'Changed since fitting'), ('tedana', 'fMRIPrep-only'),
    ('timing', 'timing disagree'), ('target', 'AFNI registry'), ('cross_visit', 'unexpected runs or visits'),
    ('stale_l1', 'Changed since fitting'), ('missing_l2', 'No QC-qualified fitted COPEs for ses-01 ugr'),
    ('no_fallback', 'No QC-qualified fitted COPEs for ses-01 socialdoors'),
])
def test_reject_mixed_or_stale_models(cfg, afni_data, kind, match):
    people, _ = afni_data
    person = people[0]
    root = cfg.repos['linux2']
    first = feat(cfg, person, 'ses-01', 'ugr', 1)
    second = feat(cfg, person, 'ses-01', 'ugr')
    if kind == 'receipt':
        (first / 'stats/cope17.nii.gz').write_bytes(b'stale')
    elif kind == 'design':
        (first / 'design.fsf').write_text('set fmri(smooth) 5')
    elif kind == 'timing':
        meta, = (cfg.bids / person / 'ses-01/func').glob('*_task-ugr_run-1_*.json')
        meta.write_text('{"RepetitionTime": 1.615}')
    elif kind == 'tedana':
        path = first / 'no_tedana_success.json'
        record = json.loads(path.read_text())
        record['job']['columns'].append('tedana_ICA_01')
        path.write_text(json.dumps(record))
    elif kind == 'target':
        data = pd.read_csv(root / REGISTRY, sep='\t', dtype=str)
        data.loc[0, 'afni_target_mm'] = '5'
        data.to_csv(root / REGISTRY, sep='\t', index=False)
    elif kind == 'cross_visit':
        path = second / 'no_tedana_l2_success.json'
        record = json.loads(path.read_text())
        record['job']['inputs'][0] = str(feat(cfg, person, 'ses-02', 'ugr', 1))
        path.write_text(json.dumps(record))
    elif kind == 'stale_l1':
        path = first / 'no_tedana_success.json'
        path.write_text(path.read_text() + '\n')
    elif kind == 'missing_l2':
        second.rename(second.with_suffix('.unavailable'))
    elif kind == 'no_fallback':
        # The original 5 mm fit is present and QC-passing for this baseline.
        folder = feat(cfg, person, 'ses-01', 'socialdoors', 1)
        folder.rename(folder.with_suffix('.unavailable'))
    with pytest.raises(PipelineError, match=match):
        export_followup(cfg)
    assert not cfg.output(OUTPUT).exists()


def test_new_wave_requires_current_qc_and_preserves_previous_zip(cfg, afni_data, monkeypatch):
    people, _ = afni_data
    first = export_followup(cfg)
    fingerprint = sha256(first / 'subject_copes.zip')
    root = cfg.repos['linux2']
    person = people[2]
    rows = build_fits(cfg, person, 'ses-02', 'socialdoors')
    pd.DataFrame(rows).to_csv(root / REGISTRY, sep='\t', index=False, mode='a', header=False)
    with pytest.raises(PipelineError, match='Staged QC does not cover'):
        export_followup(cfg)
    updated = root / 'work/new-batch/qc/run_qc.tsv'
    updated.parent.mkdir(parents=True)
    new = visit_rows(person, 'ses-02', 'socialdoors')
    # Recalibrated flags cannot veto passing metrics or rescue a failed baseline.
    new[0]['tsnr_outlier'] = True
    previous = pd.read_csv(root / STAGED_QC, sep='\t', dtype=str)
    pd.concat([previous, pd.DataFrame(new)]).to_csv(updated, sep='\t', index=False)
    fences = b'paradigm\tmetric\tlower_fence\tupper_fence\nsocialdoors\ttsnr\t7\t60\nsocialdoors\tfd_mean\t0\t.5\n'
    monkeypatch.setattr(colleague_visit_qc, 'qc_blob', lambda root, commit, name, expected:
                        fences if name == 'thresholds.tsv' else (root / 'qc/run_qc.tsv').read_bytes())
    second = export_followup(cfg, staged_qc=updated)
    assert second != first and sha256(first / 'subject_copes.zip') == fingerprint
    with ZipFile(second / 'subject_copes.zip') as archive:
        rows = list(csv.DictReader(archive.read('images.csv').decode().splitlines()))
        assert len([r for r in rows if r['participant_id'] == person]) == 2


def test_separate_colleague_release_keeps_final_50_out_of_both_visits(cfg, afni_data, monkeypatch, capsys):
    people, held = afni_data
    paired, single, blocked = held[38:41]  # Original reservations outside the final 50.
    final = set(held[:38] + held[50:])
    root = cfg.repos['linux2']
    manifest = revised_config(cfg, 'samples').output('work/manifest.tsv')
    original_hash = sha256(manifest)
    (cfg.exclusions / ('Smith-SRA-' + blocked[4:] + '-2')).mkdir()
    fits, quality = [], []
    for visit in ('ses-01', 'ses-02'):
        for person in [paired, single, blocked, held[0], held[-1]]:
            fits.extend(build_fits(cfg, person, visit, 'ugr'))
            q = visit_rows(person, visit, 'ugr')
            if person == paired:
                q[0]['brain_coverage_pct'] = 94.99 if visit == 'ses-02' else 95.
            if person == single and visit == 'ses-01':
                q[0]['fd_mean_outlier'] = True
                q[1]['tsnr_outlier'] = True
            quality.extend(q)
    pd.DataFrame(fits).to_csv(root / REGISTRY, sep='\t', index=False, mode='a', header=False)
    table = root / cfg.paths['qc_table']
    pd.DataFrame(quality).to_csv(table, sep='\t', index=False, mode='a', header=False,
                                 columns=pd.read_csv(table, sep='\t', nrows=0).columns)
    (root / STAGED_QC).write_bytes(table.read_bytes())
    monkeypatch.setattr(doors_voxelwise, 'QC_HASH', sha256(table))
    meta = revised_config(cfg, 'samples').output('provenance/samples.json')
    meta.write_text(json.dumps({**json.loads(meta.read_text()), 'qc_sha256': sha256(table)}))

    original_load = nib.load

    def checked_load(path, *args, **kwargs):
        assert not set(Path(path).parts) & (final | {blocked, people[3]})
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(nib, 'load', checked_load)
    old = export_followup(cfg)
    before = sha256(old / 'subject_copes.zip')
    assert not set(pd.read_csv(old / 'images.csv').participant_id) & set(held)
    capsys.readouterr()
    planned = export_followup(cfg, dry_run=True, colleague=True)
    text = capsys.readouterr().out
    assert 'Additional 12: 2 with any map, 1 with a matching contrast at both visits.' in text
    assert 'Final paper holdout overlap across both visits: 0.' in text
    assert not any(s in text for s in held + people)
    assert not planned.exists() and planned.parent != old.parent
    out = export_followup(cfg, colleague=True)
    assert planned == out and sha256(old / 'subject_copes.zip') == before
    with ZipFile(out / 'subject_copes.zip') as package:
        rows = list(csv.DictReader(package.read('images.csv').decode().splitlines()))
        assert 'final paper validation sample (50 people)' in package.read('README.md').decode()
        assert not any(s in name for name in package.namelist() for s in final | {blocked})
    assert set(rows[0]) == set(pd.read_csv(old / 'images.csv', nrows=0).columns)
    assert {r['participant_id'] for r in rows} == {*people[:2], single, paired}
    extra = [r for r in rows if r['participant_id'] in held]
    assert len(extra) == 3 * 17
    assert {(r['participant_id'], r['session'], r['retained_runs']) for r in extra} == {
        (paired, 'ses-01', '1,2'), (paired, 'ses-02', '2'), (single, 'ses-02', '1,2')}
    assert all(r['in_paper_partner_pair'] == r['in_paper_three_paradigm'] == 'False' for r in extra)
    assert sha256(manifest) == original_hash and export_scope(cfg)['guard'].holdout == set(held)
    with pytest.raises(PipelineError, match='existing verified AFNI6'):
        release_rows(cfg, out.name)
    # Even a copy into the pilot directory must be rejected before image access.
    out.rename(old.parent / out.name)
    with pytest.raises(PipelineError, match='outside the current development allowlist'):
        release_rows(cfg, out.name)


def test_colleague_rejects_changed_lock_before_any_image_access(cfg, afni_data, monkeypatch):
    manifest = revised_config(cfg, 'samples').output('work/manifest.tsv')
    manifest.write_text(manifest.read_text() + '\n')
    monkeypatch.setattr(nib, 'load', lambda *a, **k: pytest.fail('opened an image'))
    with pytest.raises(PipelineError, match='manifest changed'):
        export_followup(cfg, colleague=True)
    assert not cfg.output('work/colleague_exports').exists()


def test_colleague_roster_rejects_reintroduced_people_and_unknown_ids(cfg, afni_data):
    people, held = afni_data
    expected = set(held[:38] + held[50:])
    scope, runs, _, _, _ = followup_inputs(cfg, STAGED_QC, colleague=True)
    assert scope['guard'].holdout == expected
    assert set(scope['subjects']) == set(people[:3] + held[38:50])
    assert not expected.intersection(key[0] for key in runs)
    for person in [held[0], held[-1], people[3], 'sub-unknown']:
        with pytest.raises(PipelineError, match='outside the approved'):
            scope['guard'].check([person], scope['subjects'])
        with pytest.raises(PipelineError, match='outside the approved'):
            scope['guard'].check([people[0]], scope['subjects'] + [person])


def test_separate_december_plan(cfg, afni_data, monkeypatch, capsys):
    people, held = afni_data
    root = cfg.repos['linux2']
    s = people[2]
    with pytest.raises(PipelineError, match='outside the approved'):
        export_followup(cfg, colleague=True, additional_visit=held[0])
    plan = root / 'derivatives' / SMOOTHED['wave2'] / '..' / f'{s}_ses-02/plan.json'
    plan = plan.resolve()
    plan.parent.mkdir()
    jobs, quality = [], []
    for task in TASKS:
        build_fits(cfg, s, 'ses-02', task)
        for row in visit_rows(s, 'ses-02', task):
            folder = feat(cfg, s, 'ses-02', task, row['run'])
            jobs.append(json.loads((folder / 'no_tedana_success.json').read_text())['job'])
            quality.append(dict(row, qc_complete=True, missing_metrics=''))
    plan.write_text(json.dumps(dict(runs=jobs)))
    table = root / 'work/wave2-finish-20261217-171747-192311/qc/run_qc.tsv'
    table.parent.mkdir(parents=True)
    pd.DataFrame(quality + [dict(quality[0], subject=people[0], qc_complete=False)]).to_csv(
        table, sep='\t', index=False)
    fences = b'paradigm\tmetric\tlower_fence\tupper_fence\nsocialdoors\ttsnr\t7\t60\nsocialdoors\tfd_mean\t0\t.5\nugr\ttsnr\t7\t60\nugr\tfd_mean\t0\t.5\n'
    monkeypatch.setattr(colleague_visit_qc, 'qc_blob', lambda root, commit, name, expected:
                        fences if name == 'thresholds.tsv' else (root / STAGED_QC).read_bytes())
    before = sha256(root / REGISTRY)
    out = export_followup(cfg, colleague=True, additional_visit=s)
    csv_rows = pd.read_csv(out / 'images.csv')
    assert len(csv_rows[(csv_rows.participant_id == s) & (csv_rows.session == 'ses-02')]) == 21
    assert sha256(root / REGISTRY) == before
    quality[0]['qc_complete'] = False
    pd.DataFrame(quality).to_csv(table, sep='\t', index=False)
    with pytest.raises(PipelineError, match='four new, complete'):
        export_followup(cfg, colleague=True, additional_visit=s)
