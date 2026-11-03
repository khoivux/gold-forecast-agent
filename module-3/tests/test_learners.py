"""The online learners must be the ones the config describes, whatever the library version.

On 2026-11-03 every M2 result stopped reproducing: scikit-learn had been
downgraded from 1.9 to 1.5.2 by an unrelated install, and CapyMOA's
PassiveAggressive, which passes the step cap as eta0, silently ran with a cap
of 1.0 instead of 0.001 on the older version. Nothing failed; the forecasts
just diverged. This test fails instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.regime_library import task_setup                  # noqa: E402
from learners.online import _SKLEARN_VERSION, build_schema, make_learner  # noqa: E402


def test_passive_aggressive_step_cap_matches_config():
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    cfg, names, kind, *_ = task_setup("return", config)
    assert kind == "passive_aggressive"
    cap = float(config["tasks"]["return"]["params"]["max_step_size"])
    epsilon = float(config["tasks"]["return"]["params"]["epsilon"])
    inner = make_learner(kind, build_schema(names), cfg, "M2").model.sklearner
    effective = inner.C if _SKLEARN_VERSION < (1, 8) else inner.eta0
    assert effective == cap, f"step cap {effective} != configured {cap}"
    assert inner.epsilon == epsilon
