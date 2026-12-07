"""BFCL category names, free of any ``bfcl_eval`` import.

Analysis code (bootstrap layouts, login-node environments) needs the category
names without loading the pinned upstream package; the loader and scorer
import them from here too, so there is one definition.
"""

from __future__ import annotations

IRRELEVANCE_CATEGORY = "irrelevance"
# Scored non-live AST categories, in BFCL order; their unweighted mean is bfcl_accuracy.
AST_CATEGORY_NAMES: tuple[str, ...] = ("simple_python", "multiple", "parallel", "parallel_multiple")
TEST_CATEGORY_NAMES: tuple[str, ...] = (*AST_CATEGORY_NAMES, IRRELEVANCE_CATEGORY)
# Unscored live single-turn categories: the calibration and warmup pool.
LIVE_CATEGORY_NAMES: tuple[str, ...] = (
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
)
# Prefix-cache study: what precedes the system prompt (``none`` or a per-request ``timestamp``).
PREFIX_NONCE_NAMES: tuple[str, ...] = ("none", "timestamp")
