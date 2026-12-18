"""Read the frozen primary validation roster without changing either paper lock."""
from dataclasses import dataclass
from hashlib import sha256 as digest
from io import BytesIO
import re

import pandas as pd

import doors_voxelwise as locks
from characterization_audit import PRIMARY
from revised_design import revised_config
from utils import PipelineError, subject_id


def source_exclusions(base):
    if not base.exclusions.is_dir():
        raise PipelineError('Current source exclusions are unavailable')
    return {'sub-' + m[1] for p in base.exclusions.iterdir()
            if (m := re.match(r'Smith-SRA-([A-Za-z0-9]+)(?:-|$)', p.name, re.I)) and p.is_dir()}


def final_paper_holdout(base, protected):
    """Use the verified v4 primary split, independent of current visit or export QC."""
    # The caller obtained protected from frozen_development_rows. Bind this read to the same bytes.
    raw = revised_config(base, 'samples').output('work/manifest.tsv').read_bytes()
    if digest(raw).hexdigest() != locks.MANIFEST_HASH:
        raise PipelineError('Frozen sample manifest changed during roster selection')
    frame = pd.read_csv(BytesIO(raw), sep='\t', keep_default_na=False)
    selected = (frame.policy.eq(PRIMARY) & frame.cohort.eq('partner_pair')
                & frame.partition.eq('holdout') & frame.eligible.eq(True))
    paper = frozenset(frame.loc[selected, 'subject'])
    if len(protected) != 62 or len(paper) != 50 or not paper <= protected:
        raise PipelineError('Invalid frozen primary holdout membership')
    return paper


@dataclass(frozen=True)
class ColleagueGuard:
    """Permission to export these visits only. This never grants permission to model."""
    allowed: frozenset
    holdout: frozenset

    def __post_init__(self):
        if len(self.holdout) != 50 or self.holdout & self.allowed or not self.allowed:
            raise PipelineError('Invalid colleague release roster')
        for subject in self.allowed:
            subject_id(subject)

    def check(self, subjects, allowed):
        selected = set(allowed)
        if not selected or not selected <= self.allowed or not set(subjects) <= selected:
            raise PipelineError('Participant outside the approved colleague release roster')
