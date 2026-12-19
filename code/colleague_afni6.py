"""Select only receipt-backed AFNI target-6 activation fits for the private two-visit ZIP."""
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

import nibabel as nib
import numpy as np

from colleague_ugr import ugr_spec
from export_colleague_copes import COPE_INDICES, DOORS, PARTNERS, SubjectCope, qualifying_runs
from final_stress_sources import phase_spec
from inventory import header_info, same_grid
from preflight import estimable_contrasts, parse_fsf, read_feat_matrix, verify_design_con, verify_l1, verify_l2
from scan_colleague_followup import TASKS, VARIANTS, fit_folder, fit_record, present
from utils import InputUnavailable, PipelineError, sha256


SMOOTHED = {'historical': 'smoothness-evaluation-6mm-v1', 'wave2': 'wave2-no-tedana-afni6-v1/after'}
MOTION = {'trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z', 'framewise_displacement'}


def check_signature(path, entries):
    """Match the upstream receipt format. Never open a location supplied by a receipt."""
    match = [item for item in entries if item['path'] == str(path)]
    if len(match) != 1 or not present(path):
        raise PipelineError(f'Missing or ambiguous signed input/product {path.name}')
    stat = path.stat()
    saved = match[0]
    if (saved['size'] != stat.st_size or saved['mtime_ns'] != stat.st_mtime_ns
            or (not path.name.endswith('.nii.gz') and saved['sha256'] != sha256(path))):
        raise PipelineError(f'Changed since fitting: {path.name}')


def verified_design(folder, subject, session, task, parents=()):
    if folder.resolve() != folder or list(folder.parent.glob(folder.stem + '+*' + folder.suffix)):
        raise PipelineError('Redirected or competing FEAT output')
    if not folder.exists():
        return None
    record = fit_record(folder, task, parents)
    if record is None:
        raise PipelineError('Partial FEAT output or stale COPE receipt. Check upstream fits before export.')
    job = record['job']
    if (job['subject'], job['session']) != (subject[4:], session[-2:]) or job.get('diagnostic_only'):
        raise PipelineError('Wrong participant, visit or diagnostic job')
    for name in ('design.fsf', 'design.con', 'design.mat'):
        check_signature(folder / name, record['outputs'])
    return record, parse_fsf(folder / 'design.fsf')


def check_l1(c, key, row, folder, job, values):
    subject, session, task, run = key
    spec = c.contrasts[task]
    stem = f'{subject}_{session}_task-{task}_run-{run}'
    root = c.repos['linux2'] / 'derivatives'
    original = c.fmriprep / subject / session / 'func' / (
        f'{stem}_part-mag_space-{c.analysis["space"]}_desc-preproc_bold.nii.gz')
    bold = root / SMOOTHED[row['source']] / 'runs' / stem / (
        f'{stem}_space-{c.analysis["space"]}_desc-smoothToFWHM6_bold.nii.gz')
    if (job['key'] != stem or int(job['run']) != run or job['model'] != spec['model']
            or job['root'] != str(c.repos[spec['repository']])
            or job['original'] != row['original'] or row['original'] != str(original)
            or job['bold'] != row['bold'] or row['bold'] != str(bold)
            or values['feat_files(1)'] != str(bold)):
        raise PipelineError('AFNI run identity, model or BOLD path mismatch')
    check_signature(bold, job['inputs'])
    receipt = bold.parent / 'receipt.json'
    check_signature(receipt, job['inputs'])
    saved = json.loads(receipt.read_text())
    if (saved['target_mm'] != 6 or not re.fullmatch('[0-9a-f]{64}', row['sha256'])
            or saved['output_sha256'] != row['sha256']):
        raise PipelineError('AFNI target or registered input digest mismatch')
    achieved = float(row['after_mm'])
    if (not math.isfinite(achieved) or achieved <= 0
            or not math.isclose(achieved, job['after_mm'], abs_tol=1e-5)):
        raise PipelineError('Measured smoothness differs between AFNI registry and fit')
    tr = float(job['tr'])
    sidecar = c.bids / subject / session / 'func' / f'{stem}_echo-2_part-mag_bold.json'
    if (not present(sidecar) or not math.isfinite(tr) or tr <= 0
            or not math.isclose(json.loads(sidecar.read_text())['RepetitionTime'], tr, abs_tol=1e-5)
            or not math.isclose(float(values['fmri(tr)']), tr, abs_tol=1e-5)
            or float(values['fmri(npts)']) != job['nvol']):
        raise PipelineError('Acquisition and fitted timing disagree')
    confounds = Path(job['confounds'])
    cols = job['columns']
    if (not confounds.is_relative_to(root) or confounds.name != f'{stem}_desc-FmriprepOnlyConfounds.tsv'
            or values['confoundev_files(1)'] != str(confounds)
            or len(set(cols)) != len(cols) or not (MOTION | {'a_comp_cor_00'}).issubset(cols)
            or any(not re.fullmatch(r'a_comp_cor_0[0-5]|cosine\d+|non_steady_state_outlier\d+', col)
                   for col in set(cols) - MOTION)):
        raise PipelineError('Expected fMRIPrep-only motion, FD, aCompCor and optional cosine/nonsteady columns')
    check_signature(confounds, job['inputs'])
    verify_l1(values, spec, rendered=True)
    if any(float(values[f'fmri({field})']) != expected
           for field, expected in [('ndelete', 0), ('confoundevs', 1), ('motionevs', 0)]):
        raise PipelineError('Unexpected nuisance or volume-deletion settings')
    contrasts = verify_design_con(folder / 'design.con', spec)
    design = read_feat_matrix(folder / 'design.mat')
    if design.shape != (job['nvol'], len(spec['ev_titles']) + len(cols)):
        raise PipelineError('Unexpected fitted design dimensions')
    ok = estimable_contrasts(design, contrasts)
    return {k for k in COPE_INDICES[task] if ok[k-1]}


def check_l2(c, subject, session, task, source, parents):
    if parents[0].parent != parents[1].parent:
        raise PipelineError('L1 runs came from different processing variants')
    output = fit_folder(c, subject, session, task, source, None)
    result = verified_design(output, subject, session, task, parents)
    if result is None:
        return None
    record, values = result
    verify_l2(values, c.contrasts[task])
    if float(values['fmri(smooth)']) != 0:
        raise PipelineError('Extra smoothing in fixed effects')
    for i, parent in enumerate(parents, 1):
        if values[f'feat_files({i})'] != str(parent):
            raise PipelineError('L2 design uses unexpected inputs')
        check_signature(parent / 'no_tedana_success.json', record['dependencies'])
    for name, n in [('design.mat', 2), ('design.con', 1)]:
        matrix = read_feat_matrix(output / name)
        if matrix.shape != (n, 1) or not np.allclose(matrix, 1):
            raise PipelineError('L2 must be a within-visit fixed-effects mean')
    return output


class AfniMaps:
    """Share the original image manifest and QC code, with a distinct fitted-map source."""

    def __init__(self, base, scope, runs):
        self.runs = runs
        self.grid = None
        self.used = {}
        self.missing = Counter()
        # Only change the private export copy of the modeling specification.
        c = scope['c']
        c.repos['ugr'] = base.repos['ugr']
        c.contrasts['ugr'] = ugr_spec(base)
        tasks = TASKS
        if 'partner_runs' in scope:
            tasks += PARTNERS
            c.contrasts['sharedreward'] = dict(phase_spec(), repository='sharedreward')
            c.contrasts['trust']['ev_titles'][10] = 'miss'
        for task in tasks:
            spec = c.contrasts[task]
            if task in DOORS:
                spec['ev_titles'][4] = 'miss'
                spec['copes'][3] = base.contrasts[task]['copes'][3]
            spec.update(smoothing='0', suffix='sm-0')
            for source in {v['source'] for k, v in runs.items() if k[2] == task}:
                root = c.repos[spec['repository']] / 'derivatives' / VARIANTS[source]
                if root.resolve() != root or not root.is_dir():
                    raise PipelineError(f'Missing or redirected AFNI6 fit tree: {root}')

    def describe_runs(self):
        """Count contributing L1 runs once each, even for 17-contrast UGR fits."""
        for session, task in sorted({key[1:3] for key in self.used}):
            subset = [v for k, v in self.used.items() if k[1:3] == (session, task)]
            tr_counts = Counter(tr for tr, _, _ in subset)
            blur = [v[1] for v in subset]
            components = [v[2] for v in subset]
            print(f'{session} {task}, contributing runs = {len(subset)}. '
                  f'FWHM median {median(blur):.3f} mm (range {min(blur):.3f}–{max(blur):.3f}). '
                  f'Runs by TR in seconds {dict(sorted(tr_counts.items()))}. '
                  f'aCompCor columns {min(components)}–{max(components)}.')

    def __call__(self, scope, qc, subject, task, *, session):
        requested = None
        if task in PARTNERS:
            if session != 'ses-01':
                raise PipelineError('Partner maps are session 01 only')
            requested = scope['partner_runs'].get((subject, task))
            if not requested:
                raise InputUnavailable('outside_original_partner_sample')
        passing, reason = qualifying_runs(scope, qc, subject, task, requested=requested)
        if requested and requested != passing:
            raise PipelineError('Original partner runs no longer pass frozen QC')
        if not passing:
            raise InputUnavailable(reason)
        c = scope['c']
        fitted, metrics = {}, {}
        for run in passing:
            key = subject, session, task, run
            row = self.runs.get(key)
            if row is None:
                self.missing[session, task, 'unregistered'] += 1
                continue
            folder = fit_folder(c, subject, session, task, row['source'], run)
            design = verified_design(folder, subject, session, task)
            if design is None:
                self.missing[session, task, 'missing_L1'] += 1
                continue
            record, values = design
            job = record['job']
            fitted[run] = folder, check_l1(c, key, row, folder, job, values)
            metrics[run] = (round(job['tr'], 5), job['after_mm'],
                            sum(col.startswith('a_comp_cor_') for col in job['columns']))
        if requested and tuple(fitted) != requested:
            raise PipelineError('Missing original partner run in AFNI6 registry or fits')
        if not fitted:
            raise InputUnavailable('no_registered_AFNI6_fit')
        l2 = None
        if len(fitted) == 2:
            parents = [fitted[r][0] for r in (1, 2)]
            l2 = check_l2(c, subject, session, task, self.runs[subject, session, task, 1]['source'], parents)
        images, missing = {}, {}
        for k in COPE_INDICES[task]:
            runs = tuple(r for r, (_, estimable) in fitted.items() if k in estimable)
            if not runs:
                missing[k] = 'inestimable'
                continue
            if len(runs) == 2:
                if l2 is None:
                    missing[k] = 'two_usable_L1s_without_L2'
                    continue
                stats, number = l2 / f'cope{k}.feat/stats', 1
            else:
                stats, number = fitted[runs[0]][0] / 'stats', k
            path = stats / f'cope{number}.nii.gz'
            try:
                header_info(path, c.analysis['space'])
            except InputUnavailable as exc:
                raise PipelineError('Invalid recorded AFNI6 COPE header') from exc
            image = nib.load(path)
            if self.grid is None:
                self.grid = image
            if not same_grid(image, self.grid):
                raise PipelineError('Inconsistent grid across AFNI6 maps')
            zstat = stats / f'zstat{number}.nii.gz'
            images[k] = SubjectCope(path, c.contrasts[task]['copes'][k]['name'], runs, present(zstat))
        if requested and (missing or any(im.runs != requested for im in images.values())):
            raise PipelineError('Missing or inestimable partner contrast or changed run membership')
        if not images:
            raise InputUnavailable('+'.join(sorted(set(missing.values()))))
        for run in {r for image in images.values() for r in image.runs}:
            self.used[subject, session, task, run] = metrics[run]
        return images, missing
