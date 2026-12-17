"""Check follow-up counting with tiny synthetic receipts, protected IDs and mixed visits."""
import csv
import json
from pathlib import Path

import nibabel
import pytest

import scan_colleague_followup as inventory
from test_colleague_copes import colleague_data
from test_followup_export import followup_data
from utils import PipelineError


def record(folder, task, parents=()):
    outputs = []
    for k in inventory.COPE_INDICES[task]:
        image = folder / (f'cope{k}.feat/stats/cope1.nii.gz' if parents else f'stats/cope{k}.nii.gz')
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b'metadata check only')
        outputs.append(dict(path=str(image), size=image.stat().st_size, mtime_ns=image.stat().st_mtime_ns))
    job = dict(task=task, output=str(folder), inputs=[str(p) for p in parents])
    receipt = 'no_tedana_l2_success.json' if parents else 'no_tedana_success.json'
    (folder / receipt).write_text(json.dumps(dict(job=job, outputs=outputs)))


def test_scan_uses_verified_visits_and_qc_without_image_access(cfg, followup_data, monkeypatch, capsys):
    people, held = followup_data
    root = cfg.repos['linux2']
    staged = root / inventory.STAGED_QC
    staged.parent.mkdir(parents=True)
    staged.write_bytes((root / 'qc/run_qc.tsv').read_bytes())
    registry = root / inventory.REGISTRY
    registry.parent.mkdir(parents=True)
    (cfg.bids / people[0] / 'ses-02').mkdir(parents=True)
    (cfg.bids / people[1] / 'ses-02').mkdir(parents=True)
    raw = cfg.exclusions.parent / 'rf1-sra'
    for subject in (*people, held[0], held[-1]):
        (raw / ('Smith-SRA-' + subject.removeprefix('sub-') + '-2')).mkdir(parents=True)
    with registry.open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['subject', 'session', 'task', 'run', 'source', 'afni_target_mm', 'feat_smoothing_mm'])
        for subject in (held[0], held[-1], people[3]):
            writer.writerow([subject, '02', 'ugr', 1, 'wave2', 6, 0])
        for session, source in [('ses-01', 'historical'), ('ses-02', 'wave2')]:
            for task in inventory.TASKS:
                folders = []
                for run in ((1, 2) if task == 'ugr' else (1,)):
                    folder = inventory.fit_folder(cfg, people[0], session, task, source, run)
                    folders.append(folder)
                    writer.writerow([people[0].removeprefix('sub-'), session[-2:], task, run, source, 6, 0])
                    record(folder, task)
                if task == 'ugr' and session == 'ses-01':
                    record(inventory.fit_folder(cfg, people[0], session, task, source, None), task, folders)
    monkeypatch.setattr(nibabel, 'load', lambda *a, **k: pytest.fail('opened an image'))
    original = inventory.recorded_fit

    def allowed(folder, *args):
        assert people[0] in folder.parts
        return original(folder, *args)

    monkeypatch.setattr(inventory, 'recorded_fit', allowed)
    inventory.scan(cfg)
    report = capsys.readouterr().out
    assert 'Without a BIDS folder: 1' in report and 'Outside AFNI registry: 1' in report
    assert 'ses-01 ugr: 1 people with fits, 1 QC candidates (0 L1, 1 L2)' in report
    assert 'ses-02 ugr: 1 people with fits, 1 QC candidates (1 L1, 0 L2)' in report
    assert 'Matched candidates at both visits: socialdoors=0, doors=1, ugr=1' in report
    assert not any(s in report for s in [*people, *held])
    assert not cfg.output('work/colleague_exports').exists()


def test_metadata_checks_require_all_copes_and_correct_identity(tmp_path):
    folder = tmp_path / 'run.feat'
    record(folder, 'doors')
    assert inventory.recorded_fit(folder, 'doors')
    with pytest.raises(PipelineError, match='another output or task'):
        inventory.recorded_fit(folder, 'socialdoors')
    image = folder / 'stats/cope2.nii.gz'
    image.write_bytes(b'changed')
    assert not inventory.recorded_fit(folder, 'doors')
    image.unlink()
    image.symlink_to(folder / 'stats/cope1.nii.gz')
    with pytest.raises(PipelineError, match='Redirected input'):
        inventory.recorded_fit(folder, 'doors')
