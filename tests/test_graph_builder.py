import pandas as pd

from laundernet.graph.graph_builder import load_case_data
from laundernet.utils.config import Paths


def test_load_case_data_accepts_empty_address_metadata(tmp_path):
    paths = Paths(tmp_path)
    case_dir = paths.processed_case("case")
    case_dir.mkdir(parents=True)
    pd.DataFrame(columns=["tx_hash", "from", "to", "block_number", "value"]).to_csv(
        case_dir / "transfers.csv.gz", index=False, compression="gzip"
    )
    (case_dir / "address_meta.csv").write_text("")

    data = load_case_data(paths, {"name": "case", "seeds": []})

    assert list(data.meta.columns) == ["address"]
    assert data.activity.count("0x" + "0" * 40) == (None, False)
