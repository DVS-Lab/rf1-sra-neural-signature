"""Protected scans have convincing synthetic receipts. Opening even one header fails the test."""
import builtins
import io
import sys

import nibabel
import pandas as pd
import pytest

import audit_longitudinal_metadata as meta
import colleague_visit_qc
from export_colleague_followup import export_followup
from scan_colleague_followup import REGISTRY, STAGED_QC
from test_colleague_copes import colleague_data
from test_followup_export import afni_data, followup_data, build_fits, visit_rows, feat


def test_aggregate_only_with_both_locks(cfg, afni_data, monkeypatch, capsys):
    people, held = afni_data
    root = cfg.repos['linux2']
    rows, quality = [], []
    for s in [held[0], held[-1]]:
        rows.extend(build_fits(cfg, s, 'ses-01', 'doors'))
        quality.extend(visit_rows(s, 'ses-01', 'doors'))
    for v in meta.VISITS:
        rows.extend(build_fits(cfg, held[-1], v, 'ugr'))
        q = visit_rows(held[-1], v, 'ugr')
        if v == 'ses-02':
            q[0]['brain_coverage_pct'] = 94
        quality.extend(q)
    pd.DataFrame(rows).to_csv(root / REGISTRY, sep='\t', index=False, mode='a', header=False)
    raw = pd.concat([pd.read_csv(root / STAGED_QC, sep='\t', dtype=str), pd.DataFrame(quality)])
    raw.to_csv(root / STAGED_QC, sep='\t', index=False)
    fences = b'paradigm\tmetric\tlower_fence\tupper_fence\nsocialdoors\ttsnr\t7\t60\nsocialdoors\tfd_mean\t0\t.5\nugr\ttsnr\t7\t60\nugr\tfd_mean\t0\t.5\n'
    # Previous QC snapshot supplies baseline rows. Staged QC adds new second visits only.
    older = raw[~((raw.session == '02') & (raw.task == 'ugr') & (raw.subject == held[-1]))]
    monkeypatch.setattr(colleague_visit_qc, 'qc_blob', lambda root, commit, name, expected:
                        fences if name == 'thresholds.tsv' else older.to_csv(sep='\t', index=False).encode())
    pd.DataFrame(dict(participant_id=held, age=[70] + [32]*60 + [65])).to_csv(
        cfg.bids/'participants.tsv', sep='\t', index=False, mode='a', header=False)
    (cfg.bids / held[1] / 'ses-02').mkdir(parents=True)
    capsys.readouterr()

    def restricted(opener):
        def safe(file, *args, **kwargs):
            assert not str(file).endswith(('.nii', '.nii.gz', '.mat', '.fsf', '.con', 'Confounds.tsv'))
            return opener(file, *args, **kwargs)
        return safe

    with monkeypatch.context() as m:
        m.setattr(nibabel, 'load', lambda *a, **k: pytest.fail('image opened'))
        m.setattr(builtins, 'open', restricted(builtins.open))
        m.setattr(io, 'open', restricted(io.open))
        m.setattr(meta, 'load_config', lambda: cfg)
        m.setattr(sys, 'argv', ['audit_longitudinal_metadata.py'])
        intake, counts, ages = meta.audit(cfg)
        meta.main()
        m.setattr(sys, 'argv', ['audit_longitudinal_metadata.py', '--paper-overlap'])
        m.setattr(meta, 'baseline_ages', lambda *a: pytest.fail('unnecessary age lookup'))
        meta.main()
    text = capsys.readouterr().out
    assert 'Of 2 protected people with a same-task pair, 2 are in the final paper holdout' in text
    assert 'protected' in text and not any(s in text for s in held + people)
    assert not cfg.output('work/colleague_exports').exists()
    assert intake.set_index('group').loc['protected'].to_dict() == dict(
        roster=62, excluded=0, bids02=3, registered02=2, pending02=1)
    pairs = counts.set_index(['group', 'task']).paired
    assert pairs['protected', 'ugr'] == 1 and pairs['protected', 'doors'] == 2
    assert pairs['protected', 'all_three'] == 0
    age = ages.set_index(['group', 'subset'])
    assert age.loc[('protected', 'roster'), 'median'] == '32.0'
    assert age.loc[('protected', 'paired_doors'), ['60-69','70+','mean']].tolist() == [1, 1, '-']
    assert age.loc[('development', 'roster'), 'age_missing'] == 1
    assert age.loc[('development', 'any_matched_task'), 'n'] == 2
    # Neither the original nor supplemental protected participants can get into a later release.
    directory = export_followup(cfg)
    assert not set(pd.read_csv(directory / 'images.csv').participant_id).intersection(held)


def test_ugr_requires_l2_when_both_pass(cfg, afni_data):
    people, _ = afni_data
    path = feat(cfg, people[0], 'ses-01', 'ugr')
    path.rename(path.with_suffix('.missing'))
    _, counts, _ = meta.audit(cfg)
    assert counts.set_index(['group','task']).paired['development', 'ugr'] == 0


def test_reject_tampered_receipt_without_printing_id(cfg, afni_data, monkeypatch):
    _, held = afni_data
    path = feat(cfg, held[-1], 'ses-02', 'doors', 1) / 'stats/cope2.nii.gz'
    path.write_bytes(b'changed')
    monkeypatch.setattr(meta, 'load_config', lambda: cfg)
    monkeypatch.setattr(sys, 'argv', ['audit_longitudinal_metadata.py'])
    with pytest.raises(SystemExit, match='stale AFNI') as e:
        meta.main()
    assert held[-1] not in str(e.value)


def test_final_paper_overlap_uses_qualified_partition_and_counts_each_person_once(
        cfg, colleague_data, monkeypatch):
    _, held = colleague_data
    # Original qualifier, original who failed primary QC, and two supplemental qualifiers.
    # The last person has two visits but no task in common.
    levels = {(s, v, task): 'L1' for s in (held[0], held[38], held[50], held[51])
              for v in meta.VISITS for task in ('socialdoors', 'doors')}
    levels[held[1], 'ses-01', 'ugr'] = 'L2'
    levels[held[1], 'ses-02', 'doors'] = 'L1'

    def inventory(base, people, staged):
        assert people == set(held)
        return people, set(), set(), levels

    monkeypatch.setattr(meta, 'visit_inventory', inventory)
    assert meta.paper_overlap(cfg) == (4, 3, 1)
