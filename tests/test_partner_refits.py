import nibabel
import pytest

import audit_partner_refits as audit
from test_colleague_copes import colleague_data, pack


def test_compare_original_runs_only(cfg, colleague_data, monkeypatch, capsys):
    people, protected = colleague_data
    pack.export(cfg, 'all')
    capsys.readouterr()
    monkeypatch.setattr(nibabel, 'load', lambda *a, **k: pytest.fail('opened image'))
    audit.audit(cfg)
    text = capsys.readouterr().out
    assert text.count('check_L1') == 2
    assert not any(s in text for s in protected + people)

    def receipt(folder, task, parents=()):
        assert folder.parent.parent.name in people[:3]
        assert 'fsl-no-tedana-afni6-v1' in folder.parts
        return 'changed_dependency' if parents else 'present'

    monkeypatch.setattr(audit, 'status', receipt)
    audit.audit(cfg)
    text = capsys.readouterr().out
    assert 'L1_only_present' in text and 'L2_changed_dependency' in text
