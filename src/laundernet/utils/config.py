"""Configuration loading and the seven-case guard."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# The seven RQ1 cases.  Hard-coded on purpose: the experiment is fixed by the thesis.
REQUIRED_CASES = (
    "AscendEXHacker",
    "BitmartHack",
    "CreamFinance",
    "EasyfiHacker",
    "HarvestFinance",
    "NexusMutualHacker",
    "VulcanForged",
    "FakeMetadiumPresale",
    "PlusTokenPonzi",
    "UpbitHack",
    "BybitExploiter",
)


def project_root() -> Path:
    """Project root = directory that contains `configs/`.

    Resolution order: $LAUNDERNET_ROOT, current working directory, package location.
    """
    env = os.environ.get("LAUNDERNET_ROOT")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd()
    if (cwd / "configs").is_dir():
        return cwd
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs").is_dir():
            return parent
    return cwd


def load_yaml(name: str, root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    path = root / "configs" / name
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_dotenv(root: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines); does not override existing env vars."""
    root = root or project_root()
    path = root / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class CaseConfigError(ValueError):
    """Raised when configs/cases.yaml does not describe exactly the seven RQ1 cases."""


def validate_cases(cfg: dict[str, Any]) -> None:
    allowed = list(cfg.get("allowed_cases") or [])
    cases = cfg.get("cases") or {}
    if len(allowed) != len(set(allowed)):
        raise CaseConfigError("Duplicate entries in allowed_cases")
    if sorted(allowed) != sorted(REQUIRED_CASES):
        extra = sorted(set(allowed) - set(REQUIRED_CASES))
        missing = sorted(set(REQUIRED_CASES) - set(allowed))
        raise CaseConfigError(
            f"allowed_cases must be exactly the {len(REQUIRED_CASES)} RQ1 cases. extra={extra} missing={missing}"
        )
    if sorted(cases) != sorted(REQUIRED_CASES):
        extra = sorted(set(cases) - set(REQUIRED_CASES))
        missing = sorted(set(REQUIRED_CASES) - set(cases))
        raise CaseConfigError(f"cases section mismatch. extra={extra} missing={missing}")
    for name, case in cases.items():
        seeds = case.get("seeds") or []
        if not seeds:
            raise CaseConfigError(f"{name}: at least one seed address is required")
        for s in seeds:
            if not is_address(s):
                raise CaseConfigError(f"{name}: invalid seed address {s!r}")
        if not isinstance(case.get("start_timestamp"), int):
            raise CaseConfigError(f"{name}: start_timestamp (int, unix seconds) is required")


def is_address(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 42 or not value.startswith("0x"):
        return False
    try:
        int(value[2:], 16)
    except ValueError:
        return False
    return True


def load_cases(root: Path | None = None) -> dict[str, dict[str, Any]]:
    cfg = load_yaml("cases.yaml", root)
    validate_cases(cfg)
    out = {}
    for name in REQUIRED_CASES:
        case = dict(cfg["cases"][name])
        case["seeds"] = [s.lower() for s in case["seeds"]]
        case["name"] = name
        out[name] = case
    return out


def resolve_case_list(case: str | None, all_cases: bool, root: Path | None = None) -> list[str]:
    """Translate CLI flags into a validated list of case names."""
    cases = load_cases(root)
    if all_cases:
        return list(REQUIRED_CASES)
    if not case:
        raise SystemExit("Specify --case NAME or --all-cases")
    if case not in cases:
        raise SystemExit(f"Unknown case {case!r}. Allowed: {', '.join(REQUIRED_CASES)}")
    return [case]


class Paths:
    """Every on-disk location used by the pipeline, in one place."""

    def __init__(self, root: Path | None = None, run: str | None = None):
        """`run` (e.g. "corrected/run_001") redirects every DERIVED output — graphs,
        checkpoints and results — to results/<run>/ so that earlier experiments are
        never overwritten.  Raw data, the request cache, normalized transfers and
        labels are shared inputs and stay where they are."""
        self.root = root or project_root()
        self.data = self.root / "data"
        self.raw = self.data / "raw"
        self.processed = self.data / "processed"
        self.labels = self.data / "labels"
        self.cache = self.data / "cache"
        self.reference = self.root / "reference"
        self.reports = self.root / "reports"
        self.run = run
        if run:
            self.results = self.root / "results" / run
            self.graphs = self.results / "graphs"
            self.checkpoints = self.results / "checkpoints"
        else:
            self.graphs = self.data / "graphs"
            self.results = self.root / "results"
            self.checkpoints = self.root / "checkpoints"

    def raw_case(self, case: str) -> Path:
        return self.raw / case

    def processed_case(self, case: str) -> Path:
        return self.processed / case

    def labels_case(self, case: str) -> Path:
        return self.labels / case

    def graph_dir(self, kind: str, case: str) -> Path:
        return self.graphs / kind / case

    def result_dir(self, kind: str, case: str | None = None) -> Path:
        p = self.results / kind
        return p / case if case else p

    @staticmethod
    def ensure(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path
