from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

import colleague_visit_qc as visits
import export_colleague_copes as pack
from utils import PipelineError


def qc_row(session, task, run, *, coverage=99, fd='FALSE', subject='A'):
    return dict(subject=subject, session=session, task=task, run=run,
                tsnr=20, fd_mean=.12, brain_coverage_pct=coverage,
                tsnr_outlier='FALSE', fd_mean_outlier=fd,
                brain_coverage_outlier='TRUE', tedana_outlier='FALSE')


def test_visit_specific_frozen_measurements_and_flags(monkeypatch):
    rows = [qc_row('01', 'socialdoors', 1, coverage=94),
            qc_row('ses-02', 'socialdoors', 1, coverage=95),
            qc_row('1', 'ugr', 1, fd='TRUE'), qc_row('02', 'ugr', 2),
            qc_row('02', 'ugr', 1, subject='B')]
    table = pd.DataFrame(rows).to_csv(index=False, sep='\t').encode()
    monkeypatch.setattr(pack, 'frozen_qc_tables', lambda base: (table, None, None))
    default = pack.frozen_run_qc(None, ['sub-A'])
    assert list(default.index) == [('sub-A', 'socialdoors', 1)]
    assert pack.run_qc_reason(default.iloc[0]) == 'coverage_below_95pct'

    tasks = ('ugr', 'socialdoors')
    first = pack.frozen_run_qc(None, ['sub-A'], session='ses-01', tasks=tasks)
    second = pack.frozen_run_qc(None, ['sub-A'], session='ses-02', tasks=tasks)
    assert pack.run_qc_reason(first.loc[('sub-A', 'ugr', 1)]) == 'motion_or_tsnr_outlier'
    assert set(second.index) == {('sub-A', 'ugr', 2), ('sub-A', 'socialdoors', 1)}
    assert all(pack.run_qc_reason(row) == '' for _, row in second.iterrows())


def test_duplicate_followup_run_and_unknown_session_rejected(monkeypatch):
    row = qc_row('02', 'ugr', 1)
    table = pd.DataFrame([row, row]).to_csv(index=False, sep='\t').encode()
    monkeypatch.setattr(pack, 'frozen_qc_tables', lambda base: (table, None, None))
    with pytest.raises(PipelineError, match='Duplicate ses-02'):
        pack.frozen_run_qc(None, ['sub-A'], session='ses-02', tasks=('ugr',))
    with pytest.raises(PipelineError, match='Unexpected QC session'):
        pack.frozen_run_qc(None, ['sub-A'], session='02')


def test_only_new_run_keys_get_original_paradigm_fences(monkeypatch):
    original_rows = [qc_row('02', 'ugr', 1, fd='TRUE')]
    older = pd.DataFrame(original_rows).to_csv(index=False, sep='\t').encode()
    newer_rows = [qc_row('02', 'ugr', 1), qc_row('02', 'ugr', 2, fd='TRUE'),
                  dict(qc_row('02', 'doors', 1), fd_mean=.3),
                  dict(qc_row('02', 'socialdoors', 1), tsnr=5),
                  dict(qc_row('02', 'ugr', 1, subject='C'), tsnr=''),
                  qc_row('02', 'ugr', 1, subject='B')]
    newer = pd.DataFrame(newer_rows).to_csv(index=False, sep='\t').encode()
    fences = b'paradigm\tmetric\tlower_fence\tupper_fence\nugr\ttsnr\t7\t60\nugr\tfd_mean\t0\t.5\nsocialdoors\ttsnr\t10\t70\nsocialdoors\tfd_mean\t0\t.2\n'
    monkeypatch.setattr(pack, 'frozen_qc_tables', lambda base: (older, None, None))
    monkeypatch.setattr(visits, 'qc_blob', lambda root, commit, name, expected:
                        {'run_qc.tsv': newer, 'thresholds.tsv': fences}[name])
    base = SimpleNamespace(repos={'linux2': 'source'})
    qc = visits.followup_run_qc(base, ['sub-A', 'sub-C'], 'ses-02', ('ugr', 'socialdoors', 'doors'))
    assert len(qc) == 5
    assert pack.run_qc_reason(qc.loc[('sub-A', 'ugr', 1)]) == 'motion_or_tsnr_outlier'
    assert pack.run_qc_reason(qc.loc[('sub-A', 'ugr', 2)]) == ''
    for task in ('doors', 'socialdoors'):
        assert pack.run_qc_reason(qc.loc[('sub-A', task, 1)]) == 'motion_or_tsnr_outlier'
    assert pack.run_qc_reason(qc.loc[('sub-C', 'ugr', 1)]) == 'unknown_qc'


def test_missing_or_changed_qc_blob_stops(tmp_path, monkeypatch):
    with pytest.raises(PipelineError, match='fetch origin'):
        visits.qc_blob(tmp_path, 'missing', 'run_qc.tsv', '0' * 64)
    monkeypatch.setattr(visits.subprocess, 'check_output', lambda *a, **kw: b'test')
    with pytest.raises(PipelineError, match='fingerprint mismatch'):
        visits.qc_blob(tmp_path, 'commit', 'run_qc.tsv', '0' * 64)
    assert visits.qc_blob(tmp_path, 'commit', 'run_qc.tsv', sha256(b'test').hexdigest()) == b'test'
