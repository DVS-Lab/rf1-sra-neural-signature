"""Use synthetic, independently labeled releases for the isolated retest pilot."""
import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import longitudinal_pilot as pilot
from conftest import save_nii
from export_colleague_copes import write_package
from revised_samples import RevisedGuard
from utils import sha256, PipelineError


def test_ridge_matches_explicit_primal_and_uses_no_returnee_to_fit():
    gen = np.random.default_rng(18)
    vectors = gen.normal(size=(18, 4))
    ages = np.r_[np.arange(10)+40, [20, 42, 69, 82]*2]
    preds, sim = pilot.predict(vectors, ages, 10)
    z = (ages - ages[:10].mean()) / ages[:10].std()
    for name, x in [('static', vectors), ('age_varying', np.c_[vectors, vectors*z[:, None]])]:
        beta = np.linalg.solve(x[:10].T @ x[:10] + np.eye(x.shape[1]), x[:10].T @ np.ones(10))
        np.testing.assert_allclose(preds[name].ravel(), x[10:] @ beta)
    np.testing.assert_allclose(sim, vectors[10:14] @ vectors[14:].T)
    vectors[14:] *= -1
    again, _ = pilot.predict(vectors, ages, 10)
    for name in preds:
        np.testing.assert_allclose(again[name][0], preds[name][0])
        np.testing.assert_allclose(again[name][1], -preds[name][1])


def test_agreement_penalizes_offset_and_bootstrap_is_paired():
    x = np.arange(20.)
    assert pilot.icc(x, x) == pytest.approx(1)
    assert pilot.icc(x, x+10) < .5
    assert np.isnan(pilot.icc(x*0, x*0))
    score = np.stack([x, x+1])
    out, delta = pilot.summarize(dict(static=score, age_varying=score), x+20, np.ones((40,2)))
    assert all(v == 0 for v in delta.values())
    assert out['static']['accuracy_1'] == .975
    assert np.isnan(out['static']['age_adjusted_r'])


@pytest.fixture
def pilot_data(cfg, monkeypatch):
    ids = [f'sub-toy{i:02}' for i in range(14)]
    held = {f'sub-held{i:02}' for i in range(62)}
    scope = dict(guard=RevisedGuard(frozenset(ids),frozenset(held)),subjects=ids)
    monkeypatch.setattr(pilot, 'export_scope', lambda b: scope)
    cfg.exclusions.mkdir(exist_ok=True)
    cfg.bids.mkdir(parents=True, exist_ok=True)
    # A BIDS returnee without second-visit maps must also stay out of training.
    (cfg.bids / ids[6] / 'ses-02').mkdir(parents=True)
    rng = np.random.default_rng(5)
    template = cfg.templateflow / 'tpl-MNI152NLin6Asym' / pilot.TEMPLATE
    save_nii(template, np.ones((2,3,4)))
    monkeypatch.setattr(pilot, 'TEMPLATE_SHA', sha256(template))
    release = 'ffeebbaa00112233'
    source, rows = [], []
    for i, s in enumerate(ids):
        for visit in pilot.VISITS if i >= 7 else pilot.VISITS[:1]:
            for task in pilot.TASKS:
                for k in ((10,) if task == 'ugr' else (1,2)):
                    suffix = '' if task == 'ugr' else {1:'_win', 2:'_loss'}[k]
                    filename = f'images/{s}_{visit}_task-{task}_cope-{k:02d}{suffix}.nii.gz'
                    path = cfg.root / 'synthetic' / filename
                    save_nii(path, rng.normal(size=(2,3,4)))
                    source.append(path)
                    rows.append(dict(participant_id=s, session=visit, task=task, cope_index=k,
                                     filename=filename, age=21+i*4, fd_mean=.1, tsnr=45.,
                                     space='MNI152NLin6Asym', source_sha256=sha256(path)))
    write_package(cfg.output(pilot.DESTINATION / release), source, rows, 'synthetic')
    return release, scope, ids


def test_readonly_plan_then_isolated_pilot(cfg, pilot_data, monkeypatch, capsys):
    release, scope, ids = pilot_data
    folder = cfg.output(pilot.DESTINATION / release)
    original = sha256(folder / 'subject_copes.zip')
    with monkeypatch.context() as m:
        m.setattr(nib, 'load', lambda p: pytest.fail('opened image in plan'))
        pilot.run(cfg, release)
        assert not cfg.output('work/longitudinal_pilot').exists()
    assert '6 baseline training, 7 independent development pairs' in capsys.readouterr().out
    load = nib.load
    def guarded(path):
        assert ids[6] not in str(path)
        return load(path)
    monkeypatch.setattr(nib, 'load', guarded)
    result = pilot.run(cfg, release, analyze=True)
    assert result == pilot.run(cfg, release, analyze=True)
    assert len(pd.read_csv(result/'models.tsv',sep='\t')) == 8
    assert len(pd.read_csv(result/'paired.tsv',sep='\t')) == 4
    assert not json.loads((result/'methods.json').read_text())['protected_scored']
    assert (result / 'stability.png').stat().st_size > 1000
    assert all('sub-toy' not in p.read_text() for p in result.iterdir() if p.suffix != '.png')
    assert sha256(folder / 'subject_copes.zip') == original
    assert not cfg.output('results').exists()


def test_removed_person_blocks_entire_pilot_before_image_io(cfg, pilot_data, monkeypatch):
    release, scope, ids = pilot_data
    monkeypatch.setattr(nib, 'load', lambda p: pytest.fail('opened image'))
    scope['subjects'].remove(ids[-1])
    with pytest.raises(PipelineError, match='outside'):
        pilot.run(cfg, release, analyze=True)
    with pytest.raises(PipelineError):
        pilot.run(cfg, '../other', analyze=True)
