"""Extend the first colleague archive's QC decisions to newly measured runs."""
from hashlib import sha256
from io import BytesIO
import subprocess

import pandas as pd

from doors_voxelwise import QC_COMMIT
from export_colleague_copes import QC_METRICS, frozen_run_qc, visit_run_qc
from utils import PipelineError


MEASUREMENTS_COMMIT = '587162a840910d40166f92d27647c5ed2e721cb1'
MEASUREMENTS_HASH = 'e2adf0c556dc5d32f2622cb1a06c7f9adce5f11e84bec3080001eb3035c8dab5'
FENCES_HASH = '978a53f9f9da84c294a65c5f458fb8a8389bb494302dbdf6d327d88989b76442'
PARADIGM = {'ugr': 'ugr', 'socialdoors': 'socialdoors', 'doors': 'socialdoors'}


def qc_blob(root, commit, name, expected_hash):
    """Read a pinned source blob without changing the Linux2 source checkout."""
    try:
        data = subprocess.check_output(['git', '-C', str(root), 'show', f'{commit}:qc/{name}'],
                                       stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise PipelineError(f'Missing QC source {commit}:qc/{name}. Run git -C "{root}" '
                            f'fetch origin {commit} and retry.') from exc
    if sha256(data).hexdigest() != expected_hash:
        raise PipelineError(f'QC source fingerprint mismatch for {commit}:qc/{name}')
    return data


def followup_run_qc(base, people, session, tasks):
    """Prioritize all original rows, including original exclusions and unknowns."""
    if not set(tasks) <= PARADIGM.keys():
        raise PipelineError('Unexpected task for the longitudinal QC extension')
    root = base.repos['linux2']
    original = frozen_run_qc(base, people, session=session, tasks=tasks)
    raw = qc_blob(root, MEASUREMENTS_COMMIT, 'run_qc.tsv', MEASUREMENTS_HASH)
    newer = visit_run_qc(raw, people, session, tasks)
    return extend_qc(root, original, newer, session)


def extend_qc(root, original, newer, session):
    """Use the first archive's fences for new measurements in a single visit."""
    # Ignore the newer snapshot's recalibrated flags. Only its new measurements
    # are needed; the first release already has its final decision on older keys.
    added = newer.loc[~newer.index.isin(original.index), list(QC_METRICS)].copy()
    if not added.empty:
        raw_fences = qc_blob(root, QC_COMMIT, 'thresholds.tsv', FENCES_HASH)
        fences = pd.read_csv(BytesIO(raw_fences), sep='\t', float_precision='round_trip')
        fences = fences.set_index(['paradigm', 'metric'], verify_integrity=True)
        paradigms = added.index.get_level_values('task').map(PARADIGM)
        for metric, fence_column in (('tsnr', 'lower_fence'), ('fd_mean', 'upper_fence')):
            limits = paradigms.map(fences.xs(metric, level='metric')[fence_column]).to_numpy()
            if pd.isna(limits).any():
                raise PipelineError('Missing original QC fence for a requested task')
            outside = added[metric].lt(limits) if metric == 'tsnr' else added[metric].gt(limits)
            added[metric + '_outlier'] = outside.where(added[metric].notna(), None)
    print(f'{session} allowed QC rows by task, original: '
          f'{original.groupby(level="task").size().to_dict()}, additional: '
          f'{added.groupby(level="task").size().to_dict()}.', flush=True)
    return pd.concat([original, added]).sort_index()
