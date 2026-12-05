import hashlib
import json
from pathlib import Path

import pytest

from nvda.data import canonical_sha256, load_csv_bars, validate_bars

CSV = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"


def bar(d, o=120.0, h=124.0, l=119.0, c=123.0, v=210000000):
    return {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": v}


def test_clean_rows_pass():
    rep = validate_bars([bar("2025-03-06"), bar("2025-03-07", 123, 126, 122, 125)])
    assert rep.n_invalid == 0 and len(rep.valid) == 2


@pytest.mark.parametrize(
    "row,err",
    [
        (bar("2025-03-06", c=None), "close_not_finite"),
        (bar("2025-03-06", c=float("nan")), "close_not_finite"),
        (bar("2025-03-06", v=-5), "volume_negative"),
        (bar("2025-03-06", v=10.5), "volume_fractional"),
        (bar("2025-03-06", h=118.0), "high_below_ohlc"),
        (bar("2025-03-06", l=121.0), "low_above_ohlc"),
        (bar("2025-03-06", o=-1.0), "open_not_positive"),
        (bar("2025-13-45"), "invalid_date"),
        (bar("2025-03-06", o="abc"), "open_not_finite"),
    ],
)
def test_malformed_rows_rejected(row, err):
    rep = validate_bars([bar("2025-03-05"), row])
    assert rep.n_invalid == 1
    assert err in rep.invalid[0]["errors"]
    assert list(rep.valid["date"]) == ["2025-03-05"]


def test_duplicate_dates_rejected_as_group():
    rep = validate_bars([bar("2025-03-05"), bar("2025-03-06"), bar("2025-03-06", c=122.0)])
    assert rep.n_invalid == 2
    assert all("duplicate_date" in i["errors"] for i in rep.invalid)


def test_zero_volume_allowed():
    assert validate_bars([bar("2025-03-06", v=0)]).n_invalid == 0


def test_valid_output_sorted():
    rep = validate_bars([bar("2025-03-07"), bar("2025-03-06")])
    assert list(rep.valid["date"]) == ["2025-03-06", "2025-03-07"]


def test_canonical_hash_matches_spec_reference():
    bars = [bar("2025-03-06"), bar("2025-03-05", 119, 122, 118, 120, 200000000)]
    ref = sorted(bars, key=lambda b: b["date"])
    expected = hashlib.sha256(
        json.dumps(ref, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()
    assert canonical_sha256(bars) == expected
    assert len(expected) == 64 and expected == expected.lower()


def test_canonical_hash_none_on_nan():
    assert canonical_sha256([bar("2025-03-06", c=float("nan"))]) is None


@pytest.mark.skipif(not CSV.exists(), reason="dev CSV not present")
def test_dev_csv_is_clean():
    rep = validate_bars(load_csv_bars(CSV))
    assert rep.n_invalid == 0
    assert len(rep.valid) > 1000
