import copy

import pytest
import yaml

from laundernet.utils.config import REQUIRED_CASES, CaseConfigError, load_cases, validate_cases


def test_project_cases_yaml_has_exactly_the_required_cases(project_root):
    cases = load_cases(project_root)
    assert list(cases) == list(REQUIRED_CASES)
    assert all(len(c["seeds"]) >= 1 for c in cases.values())


def test_extra_case_is_rejected(project_root):
    cfg = yaml.safe_load((project_root / "configs" / "cases.yaml").read_text())
    bad = copy.deepcopy(cfg)
    bad["allowed_cases"].append("NotARealCase")
    with pytest.raises(CaseConfigError):
        validate_cases(bad)
    bad = copy.deepcopy(cfg)
    bad["cases"]["NotARealCase"] = bad["cases"]["BitmartHack"]
    with pytest.raises(CaseConfigError):
        validate_cases(bad)


def test_missing_case_and_bad_seed_rejected(project_root):
    cfg = yaml.safe_load((project_root / "configs" / "cases.yaml").read_text())
    bad = copy.deepcopy(cfg)
    bad["allowed_cases"].remove("VulcanForged")
    with pytest.raises(CaseConfigError):
        validate_cases(bad)
    bad = copy.deepcopy(cfg)
    bad["cases"]["VulcanForged"]["seeds"] = ["0x123"]
    with pytest.raises(CaseConfigError):
        validate_cases(bad)
