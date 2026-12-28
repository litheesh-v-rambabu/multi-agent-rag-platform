"""Pick the triage classifier: the QLoRA adapter when one is configured and loadable,
otherwise the CPU baseline (trained once per process on the labelled tickets)."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_classifier(adapter_dir: str = ""):
    if adapter_dir and Path(adapter_dir, "triage_meta.json").exists():
        try:
            from .qlora import QLoRATriageClassifier

            return QLoRATriageClassifier(adapter_dir)
        except Exception as exc:  # missing GPU libraries, bad adapter, ...
            log.warning("QLoRA adapter at %s could not be loaded (%s); using the baseline", adapter_dir, exc)
    from .baseline import train_baseline

    clf, _ = train_baseline()
    return clf
