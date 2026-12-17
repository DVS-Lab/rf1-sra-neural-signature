"""Separate development-only paired-visit pilot. Read one existing AFNI6 release by ID."""
import argparse
import csv
from hashlib import sha256 as digest
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cross_valence_anatomy import asset_sha
from export_colleague_copes import COPE_INDICES, export_scope
from export_colleague_followup import DESTINATION, VISITS
from inventory import same_grid
from scan_colleague_followup import TASKS
from utils import PipelineError, load_config, sha256


TEMPLATE = 'tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz'
TEMPLATE_SHA = 'e4e2b284170271afdafe26ac0997b2af5a0f5ddac35e28a7e796b52e8bc5adb1'
# Positive minus negative class, with equal weight for each outcome.
CONTRASTS = {
    'doors_social_minus_monetary': [('socialdoors', 1, .5), ('socialdoors', 2, .5),
                                      ('doors', 1, -.5), ('doors', 2, -.5)],
    'ugr_social_minus_nonsocial_constant': [('ugr', 10, 1.)],
    'socialdoors_win_minus_loss': [('socialdoors', 1, 1.), ('socialdoors', 2, -1.)],
    'doors_win_minus_loss': [('doors', 1, 1.), ('doors', 2, -1.)],
}
SEED = 20261217
BOOT = 5000
ALPHA = 1.0


def release_rows(base, release):
    """Check all identities and paths before loading any image, even a template."""
    if not re.fullmatch('[a-f0-9]{16}', release):
        raise PipelineError('Expected a 16-character AFNI6 release ID')
    scope = export_scope(base)
    blocked = {'sub-' + m[1] for p in base.exclusions.iterdir()
               if (m := re.match(r'Smith-SRA-([A-Za-z0-9]+)(?:-|$)', p.name, re.I)) and p.is_dir()}
    allowed = set(scope['subjects']) - blocked
    folder = base.output(DESTINATION / release)
    manifest, archive = folder / 'images.csv', folder / 'subject_copes.zip'
    if (folder != base.root / DESTINATION / release or manifest.resolve() != manifest
            or archive.resolve() != archive or not manifest.is_file() or not archive.is_file()):
        raise PipelineError('Use an existing verified AFNI6 release on Linux2')
    with ZipFile(archive) as package:
        if package.read('images.csv') != manifest.read_bytes():
            raise PipelineError('Manifest differs from archived copy')
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    people = {r['participant_id'] for r in rows}
    if not people or not people <= allowed:
        raise PipelineError('Release contains someone outside the current development allowlist')
    scope['guard'].check(people, allowed)
    ages, index = {}, {}
    for row in rows:
        person, visit, task = (row[k] for k in ('participant_id', 'session', 'task'))
        k = int(row['cope_index'])
        key = person, visit, task, k
        if (key in index or visit not in VISITS or task not in TASKS or k not in COPE_INDICES[task]
                or row['space'] != 'MNI152NLin6Asym'):
            raise PipelineError('Duplicate or unexpected release row')
        label = '' if task == 'ugr' else {1: '_win', 2: '_loss'}[k]
        filename = f'images/{person}_{visit}_task-{task}_cope-{k:02d}{label}.nii.gz'
        if (row['filename'] != filename or (folder / filename).resolve() != folder / filename
                or (folder / filename).stat().st_nlink != 1):
            raise PipelineError('Unexpected image name or link in release')
        if row['age'] != ages.setdefault(person, row['age']):
            raise PipelineError('Baseline age differs between rows')
        index[key] = row
    ages = {s: float(a) for s, a in ages.items() if a}
    if not all(np.isfinite(a) and a > 0 for a in ages.values()):
        raise PipelineError('Invalid age in release')
    returning = {s for s, v, _, _ in index if v == 'ses-02'}
    # Reserve even development returnees whose second visit failed QC or awaits fitting.
    if not base.bids.is_dir():
        raise PipelineError('BIDS inventory unavailable')
    returning.update(s for s in people if (base.bids / s / 'ses-02').is_dir())
    return folder, index, ages, returning


def split_people(index, ages, returning, terms):
    def complete(visit):
        return {s for s in ages if all((s, visit, task, k) in index for task, k, _ in terms)}
    first, second = map(complete, VISITS)
    train = sorted(first - returning)
    test = sorted(first & second)
    if set(train) & set(test):
        raise PipelineError('A paired evaluation participant entered training')
    return train, test


def paired_vectors(base, folder, index, terms, train, test):
    """Spatially center and unit-normalize each contrast on one independent template mask."""
    template = base.templateflow / 'tpl-MNI152NLin6Asym' / TEMPLATE
    if not template.is_file() or asset_sha(template) != TEMPLATE_SHA:
        raise PipelineError('TemplateFlow MNI152NLin6Asym res-02 brain mask missing or changed')
    grid = None
    order = [(s, 'ses-01') for s in train + test] + [(s, 'ses-02') for s in test]
    quality = []
    for i, (s, v) in enumerate(order):
        rows = [index[s, v, task, k] for task, k, _ in terms]
        quality.append([np.mean([float(r[m]) for r in rows]) for m in ('fd_mean', 'tsnr')])
        for row, (_, _, weight) in zip(rows, terms):
            path = folder / row['filename']
            if path.resolve() != path or sha256(path) != row['sha256']:
                raise PipelineError('Image changed since export')
            image = nib.load(path)
            if grid is None:
                grid = image
                mask = resample_from_to(nib.load(template), grid, order=0).get_fdata() > 0
                if mask.sum() < 2:
                    raise PipelineError('Empty analysis mask')
                vectors = np.zeros((len(order), int(mask.sum())), dtype=np.float32)
            if len(image.shape) != 3 or not same_grid(grid, image):
                raise PipelineError('Incompatible image grid')
            vectors[i] += weight * image.get_fdata(dtype=np.float32, caching='unchanged')[mask]
        vectors[i] -= vectors[i].mean(dtype=np.float64)
        length = np.linalg.norm(vectors[i])
        if not np.isfinite(length) or length <= 0:
            raise PipelineError('Empty or non-finite within-person difference')
        vectors[i] /= length
    return vectors, np.asarray(quality)


def predict(vectors, age, ntrain):
    """Dual ridge on oriented differences, equivalent to equally weighted +/- pairs without intercept."""
    fit_age = age[:ntrain]
    if np.std(fit_age) == 0:
        raise PipelineError('Training ages have no variation')
    z = (age - fit_age.mean()) / fit_age.std()
    if not np.array_equal(z[ntrain:].reshape(2, -1)[0], z[ntrain:].reshape(2, -1)[1]):
        raise PipelineError('Evaluation ages must be fixed across visits')
    gram = (vectors @ vectors.T).astype(float)
    predictions = {}
    for name, kernel in [('static', gram), ('age_varying', gram * (1 + np.outer(z, z)))]:
        dual = np.linalg.solve(kernel[:ntrain, :ntrain] + ALPHA*np.eye(ntrain), np.ones(ntrain))
        predictions[name] = (kernel[ntrain:, :ntrain] @ dual).reshape(2, -1)
    n = (len(age) - ntrain) // 2
    similarity = gram[ntrain:ntrain+n, ntrain+n:]
    return predictions, similarity


def icc(x, y):
    """Two-way absolute-agreement single-measure ICC(A,1) across visits, last axis = participants."""
    n = x.shape[-1]
    people = 2 * ((x+y)/2).var(axis=-1, ddof=1)
    error = (x-y).var(axis=-1, ddof=1) / 2
    visit = n * (x-y).mean(axis=-1)**2 / 2
    denominator = people + error + 2*(visit-error)/n
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(denominator > 1e-14, (people-error)/denominator, np.nan)


def correlation(x, y):
    a, b = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-12 else np.nan


def summarize(predictions, ages, quality):
    # Each draw uses the same returnees for both visits and both models. Training is fixed.
    n = len(ages)
    draws = np.random.default_rng(SEED).integers(n, size=(BOOT, n))
    def bounds(values):
        good = np.isfinite(values)
        if n < 5 or good.mean() < .95:
            return np.nan, np.nan
        return np.quantile(values[good], [.025, .975])
    summary, boot = {}, {}
    adjustment = np.column_stack([np.ones(n), ages-ages.mean()])
    delta_qc = quality[-n:] - quality[-2*n:-n]
    for name, (x, y) in predictions.items():
        scores = np.column_stack([x, y])
        residuals = scores - adjustment @ np.linalg.lstsq(adjustment, scores, rcond=None)[0]
        boot[name] = icc(x[draws], y[draws])
        low, high = bounds(boot[name])
        result = dict(icc=float(icc(x, y)), icc_low=low, icc_high=high, r=correlation(x, y),
                      age_adjusted_r=correlation(*residuals.T), mean_change=float((y-x).mean()),
                      change_fd_r=correlation(y-x, delta_qc[:, 0]),
                      change_tsnr_r=correlation(y-x, delta_qc[:, 1]))
        for i, score in enumerate([x, y], 1):
            result[f'accuracy_{i}'] = float(((score > 0) + .5*(score == 0)).mean())
            result[f'margin_age_r_{i}'] = correlation(score, ages)
        summary[name] = result
    lo, hi = bounds(boot['age_varying'] - boot['static'])
    delta = dict(delta_icc=summary['age_varying']['icc'] - summary['static']['icc'],
                 delta_icc_low=lo, delta_icc_high=hi)
    return summary, delta


def plot_summary(results, differences, path):
    """Show matched denominators and uncertainty without any participant points."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    labels = {'doors_social_minus_monetary': 'Social − monetary Doors',
              'ugr_social_minus_nonsocial_constant': 'UGR social − nonsocial',
              'socialdoors_win_minus_loss': 'Social Doors win − loss',
              'doors_win_minus_loss': 'Monetary Doors win − loss'}
    fig = Figure(figsize=(12, 5.8), facecolor='white')
    axes = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1, 1.2, 1]})
    fig.subplots_adjust(left=.25, right=.98, top=.75, bottom=.18, wspace=.25)
    fig.text(.03, .92, 'Decoding across two visits', fontsize=19, weight='bold', color='#172B44')
    fig.text(.03, .86, 'Development pairs only   /   Baseline age used at both visits', fontsize=11)
    colors = {'static': '#22608C', 'age_varying': '#BD4819'}
    fig.legend(handles=[Line2D([], [], marker='o', color=c, label=k.replace('_', ' ').title(), lw=0)
                        for k, c in colors.items()], ncol=2, loc='upper right', frameon=False,
               bbox_to_anchor=(.98,.965))
    names = list(differences.contrast)
    y = np.arange(len(names))
    for j, (ax, title) in enumerate(zip(axes, ['Session 1 accuracy', 'Session 2 accuracy', 'Agreement  ICC(A,1)'])):
        ax.set_title(title, fontsize=12, weight='bold', pad=14)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E1E7EF')
        ax.tick_params(axis='y', length=0, pad=12)
        ax.set_yticks(y, [f'{labels[r.contrast]}  (n={r.paired})' for r in differences.itertuples()]
                      if j == 0 else ['']*len(y))
        ax.set_ylim(len(names)-.5, -.5)
        ax.axvline(.5 if j < 2 else 0, color='#65758A', lw=1, ls='--')
        if j < 2:
            ax.set_xlim(-.03, 1.03)
            ax.set_xticks([0,.25,.5,.75,1], ['0%','25%','50%','75%','100%'])
        for shift, (model, color) in zip([-.11,.11], colors.items()):
            data = results[results.model == model].set_index('contrast').loc[names]
            if j == 2:
                ax.hlines(y+shift, data.icc_low, data.icc_high, color=color, lw=2)
            ax.scatter(data['accuracy_' + str(j+1)] if j < 2 else data.icc, y+shift,
                       s=48, color=color, zorder=3)
    axes[2].set_xlim(min(-1.05, axes[2].get_xlim()[0]), 1.05)
    fig.text(.03, .055, 'ICC bars show 95% paired bootstrap intervals with training fixed. '
             'Dashed lines mark chance accuracy and zero agreement.', fontsize=10, color='#394F63')
    fig.savefig(path, dpi=160)


def run(base, release, *, analyze=False):
    folder, index, ages, returning = release_rows(base, release)
    plan = {name: split_people(index, ages, returning, terms) for name, terms in CONTRASTS.items()}
    print(f'Development release {release}. All protected participants excluded. '
          f'{len({k[0] for k in index} - ages.keys())} participants lack baseline age.')
    for name, (train, test) in plan.items():
        print(f'{name}: {len(train)} baseline training, {len(test)} independent development pairs.', flush=True)
    if not analyze:
        print('Plan only. No images loaded. Use --analyze to run this separate pilot.')
        return
    models, comparisons = [], []
    with threadpool_limits(limits=1, user_api='blas'):
        for name, (train, test) in plan.items():
            if len(train) < 2 or len(test) < 3 or len({ages[s] for s in train}) < 2:
                print(f'{name} skipped for insufficient pairs or training age variation.')
                continue
            vectors, qc = paired_vectors(base, folder, index, CONTRASTS[name], train, test)
            age = np.array([ages[s] for s in train + test + test])
            scores, sim = predict(vectors, age, len(train))
            result, delta = summarize(scores, age[-len(test):], qc)
            counts = dict(contrast=name, train=len(train), paired=len(test))
            comparisons.append(dict(**counts, within_spatial_r=np.diag(sim).mean(),
                                    between_spatial_r=sim[~np.eye(len(test), dtype=bool)].mean(), **delta))
            for model, values in result.items():
                models.append(dict(**counts, model=model, **values))
            del vectors
    if not models:
        raise PipelineError('No evaluable paired contrasts')
    results = pd.DataFrame(models)
    differences = pd.DataFrame(comparisons)
    print(results[['contrast','model','paired','accuracy_1','accuracy_2','icc','age_adjusted_r']].round(3)
          .to_string(index=False))
    print(differences.round(3).to_string(index=False))
    relative = Path('work/longitudinal_pilot') / release
    output = base.output(relative)
    if output != base.root / relative:
        raise PipelineError('Redirected private output')
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Every successful execution has its own private aggregate directory.
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / 'summary'
        stage.mkdir(mode=0o700)
        results.to_csv(stage / 'models.tsv', index=False, sep='\t', na_rep='NA')
        differences.to_csv(stage / 'paired.tsv', index=False, sep='\t', na_rep='NA')
        plot_summary(results, differences, stage / 'stability.png')
        provenance = dict(release=release, manifest_sha256=sha256(folder / 'images.csv'),
                          script_sha256=sha256(Path(__file__)), template_sha256=TEMPLATE_SHA,
                          contrasts=CONTRASTS, bootstrap=BOOT, seed=SEED, alpha=ALPHA,
                          protected_scored=False, age='baseline_fixed_for_both_visits')
        (stage / 'methods.json').write_text(json.dumps(provenance, indent=2) + '\n')
        fingerprint = digest(b''.join(p.read_bytes() for p in sorted(stage.iterdir()))).hexdigest()[:16]
        target = output / fingerprint
        if target.exists():
            if target.is_symlink() or any((target / p.name).is_symlink() or
                                          (target / p.name).read_bytes() != p.read_bytes() for p in stage.iterdir()):
                raise PipelineError('Prior summary changed')
        else:
            stage.rename(target)
    print(f'Private pilot summaries: {target}')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', required=True, help='Existing 16-character AFNI6 export directory ID')
    parser.add_argument('--analyze', action='store_true', help='Read development images and run the pilot')
    args = parser.parse_args()
    os.umask(0o077)
    try:
        run(load_config(), args.release, analyze=args.analyze)
    except (PipelineError, ValueError, OSError, KeyError, BadZipFile) as exc:
        sys.exit(f'Longitudinal pilot stopped: {exc}')
