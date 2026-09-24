from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_imo_a2_three_systems.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("analyze_imo_a2_three_systems", SCRIPT)
assert spec is not None and spec.loader is not None
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_exact_mcnemar_matches_basic_three_system_report() -> None:
    assert analysis._exact_mcnemar(3, 1) == 0.625
    assert analysis._exact_mcnemar(5, 1) == 0.21875
    assert analysis._exact_mcnemar(0, 0) == 1.0


def test_wilson_interval_matches_basic_graph_report() -> None:
    low, high = analysis._wilson_interval(16, 30)
    assert round(low * 100, 2) == 36.14
    assert round(high * 100, 2) == 69.77


def test_paired_bootstrap_direction_is_left_minus_right() -> None:
    result = analysis._paired_bootstrap(
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        resamples=100,
        seed=7,
    )
    assert result["observed_mean_delta"] == 1 / 3
