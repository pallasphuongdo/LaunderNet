"""Formula 3 (ETTracker Eq. 3): L(a)=L1 if L1=L2=L3, else label of highest-priority source."""
import pytest

from laundernet.sp.formula3 import formula3, fuse_sources


def test_all_sources_agree_returns_l1():
    assert formula3(["CEX", "CEX", "CEX"]) == ("CEX", 0)


def test_disagreement_takes_highest_priority_source():
    # P(S1) > P(S2) > P(S3): Etherscan wins
    assert formula3(["CEX", "DEX", "Mixer"]) == ("CEX", 0)
    assert formula3(["DEX", "CEX", "CEX"]) == ("DEX", 0)


def test_missing_s1_falls_to_next_available_source():
    assert formula3([None, "DEX", "Mixer"]) == ("DEX", 1)
    assert formula3([None, None, "Mixer"]) == ("Mixer", 2)
    assert formula3([None, None, None]) == (None, None)


def test_strict_literal_reading_only_selects_s1():
    assert formula3([None, "DEX", "DEX"], strict=True) == (None, None)
    assert formula3(["NFT", "DEX", "DEX"], strict=True) == ("NFT", 0)


def test_custom_priorities_change_the_winner():
    assert formula3(["A", "B", "C"], priorities=[1, 3, 2]) == ("B", 1)
    with pytest.raises(ValueError):
        formula3(["A", "B", "C"], priorities=[1, 1, 2])


def test_fuse_sources_records_provenance():
    out = fuse_sources({"etherscan": {"0xa": "CEX"}, "xblock": {"0xa": "DEX", "0xb": "DEX"}, "dune": {"0xc": "Mixer"}})
    assert out == {"0xa": ("CEX", "etherscan"), "0xb": ("DEX", "xblock"), "0xc": ("Mixer", "dune")}
