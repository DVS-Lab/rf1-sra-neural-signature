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
from colleague_ugr import ugr_spec
from conftest import con_text, fsf_text, l2_text, save_nii
from export_colleague_followup import export_followup
from revised_design import revised_config
from test_colleague_copes import colleague_data
from utils import PipelineError, sha256


OUTPUT = 'work/colleague_exports/coverage95/followup'


def feat(cfg, subject, session, task, run=None):
    repo = cfg.repos['ugr' if task == 'ugr' else 'socdoors']
    parent = repo / 'derivatives/fsl' / subject / session
    model = 3 if task == 'ugr' else 1
    unit = f'task-{task}_{session}_model-{model}_type-act'
    return (parent / f'L1_{unit}_run-{run}_sm-5.feat' if run else
            parent / f'L2_{unit}_sm-5.gfeat')


def make_visit(cfg, subject, session, task):
    ugr = task == 'ugr'
    spec = ugr_spec(cfg) if ugr else revised_config(cfg).contrasts[task]
    indices = range(1, 18) if ugr else (1, 2)
    quality = []
    shape = (2, 3, 4)
    for run in ((1, 2) if ugr else (1,)):
        unit = feat(cfg, subject, session, task, run)
        unit.mkdir(parents=True)
        bold = (cfg.fmriprep / subject / session / 'func' /
                f'{subject}_{session}_task-{task}_run-{run}_part-mag_space-MNI152NLin6Asym_desc-preproc_bold.nii.gz')
        (unit / 'design.fsf').write_text(fsf_text(spec, bold, rendered=True))
        contrast = con_text(spec)
        (unit / 'design.con').write_text(contrast)
        np.savetxt(unit / 'design.mat', np.eye(len(contrast.splitlines()[1].split())),
                   header='/Matrix', comments='')
        for k in indices:
            save_nii(unit / f'stats/cope{k}.nii.gz', np.full(shape, k + 100 * run))
        quality.append(dict(subject=subject, session=session[-2:], task=task, run=run,
                            tsnr=45 + run, fd_mean=.12 * run, brain_coverage_pct=95.,
                            tsnr_outlier=False, fd_mean_outlier=False,
                            brain_coverage_outlier=True, tedana_outlier=False))
    if ugr:
        unit = feat(cfg, subject, session, task)
        unit.mkdir()
        (unit / 'design.fsf').write_text(l2_text(spec) + ''.join(
            f'set feat_files({r}) "{feat(cfg, subject, session, task, r)}"\n' for r in (1, 2)))
        for k in indices:
            save_nii(unit / f'cope{k}.feat/stats/cope1.nii.gz', np.full(shape, k + 150))
    return quality


@pytest.fixture
def followup_data(cfg, colleague_data, monkeypatch):
    people, protected = colleague_data
    qc_path = cfg.repos['linux2'] / cfg.paths['qc_table']
    quality = pd.read_csv(qc_path, sep='\t', dtype=str).to_dict('records')
    for task in ('socialdoors', 'doors'):
        first = make_visit(cfg, people[0], 'ses-02', task)
        second = make_visit(cfg, people[1], 'ses-02', task)
        # Deliberately reverse their baseline Social Doors eligibility.
        first[0]['fd_mean_outlier'] = task == 'socialdoors'
        quality.extend(first + second)
    for session in ('ses-01', 'ses-02'):
        visit = make_visit(cfg, people[0], session, 'ugr')
        if session == 'ses-02':
            visit[0]['brain_coverage_pct'] = 94.99
        quality.extend(visit)
    # Both a primary and a supplemental holdout, and a project-level exclusion,
    # have complete, attractive follow-up inputs that must never reach image I/O.
    for s in (protected[0], protected[-1], people[3]):
        quality.extend(make_visit(cfg, s, 'ses-02', 'doors'))
    pd.DataFrame(quality).to_csv(qc_path, sep='\t', index=False)
    # Both synthetic inventory revisions contain this identical set of runs.
    monkeypatch.setattr(colleague_visit_qc, 'qc_blob', lambda *args, **kwargs: qc_path.read_bytes())
    fingerprint = sha256(qc_path)
    monkeypatch.setattr(doors_voxelwise, 'QC_HASH', fingerprint)
    meta_path = revised_config(cfg, 'samples').output('provenance/samples.json')
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, 'qc_sha256': fingerprint}))
    return people, protected


def test_qc_selection_and_longitudinal_archive(cfg, followup_data, monkeypatch, capsys):
    people, protected = followup_data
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
    export_followup(cfg, dry_run=True)
    assert not out.exists()
    summary = capsys.readouterr().out
    assert all(task in summary for task in ('ugr', 'socialdoors', 'doors'))
    assert all(s not in summary for s in [*people, *protected])
    export_followup(cfg)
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
    assert len(doors) == 6 and {r['session'] for r in doors} == {'ses-02'}
    assert {r['participant_id'] for r in doors if r['task'] == 'socialdoors'} == {people[1]}
    assert {r['participant_id'] for r in doors if r['task'] == 'doors'} == set(people[:2])
    assert {r['contrast_name'] for r in doors} == {'win', 'loss'}
    assert all(r['phase'] == 'outcome' and r['source_level'] == 'L1' for r in doors)


@pytest.mark.parametrize('kind', ['protected', 'baseline'])
def test_source_aliased_to_wrong_person_or_visit_stops(cfg, followup_data, monkeypatch, kind):
    people, protected = followup_data
    source = feat(cfg, people[0], 'ses-02', 'doors', 1) / 'stats/cope1.nii.gz'
    target = (feat(cfg, protected[-1], 'ses-02', 'doors', 1) if kind == 'protected' else
              feat(cfg, people[0], 'ses-01', 'doors', 1)) / 'stats/cope1.nii.gz'
    source.unlink()
    source.symlink_to(target)
    original_load = nib.load

    def checked_load(path, *args, **kwargs):
        assert Path(path).resolve() != target, 'opened the aliased image'
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(nib, 'load', checked_load)
    with pytest.raises(PipelineError):
        export_followup(cfg)
    assert not cfg.output(OUTPUT).exists()


def test_missing_requested_task_session_never_publishes_partial_zip(cfg, followup_data):
    people, _ = followup_data
    # Follow-up records exist. Only this unit can contribute usable Social Doors images.
    feat_dir = feat(cfg, people[1], 'ses-02', 'socialdoors', 1)
    feat_dir.rename(feat_dir.with_suffix('.unavailable'))
    with pytest.raises(PipelineError):
        export_followup(cfg)
    assert not cfg.output(OUTPUT).exists()
