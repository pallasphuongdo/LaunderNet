import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture
def project_root() -> Path:
    return ROOT


def T(frm, to, value, ts=1_000, tx_type="EOA", h="0x01", asset="ETH", dec=18, rid=None, err=0, block=None):
    """Compact normalized-transfer row for tests."""
    raw = int(round(value * 10 ** (dec if dec >= 0 else 0)))
    return {"record_id": rid or f"{tx_type[0]}:{h}:{frm}:{to}:{value}", "tx_hash": h, "block_number": block or ts,
            "timestamp": ts, "tx_type": tx_type, "from": frm, "to": to, "value_raw": str(raw), "value": float(value),
            "asset": asset, "token_symbol": "", "token_decimals": dec, "is_error": err, "gas": 0, "gas_price": 0,
            "gas_used": 0, "trace_id": "", "log_index": -1, "source": "test"}
