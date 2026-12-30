from __future__ import annotations

import importlib.util
from typing import Any, Callable

VALID_SCRIPTS = {"raw", "traditional", "simplified"}


class ScriptNormalizationError(Exception):
    def __init__(
        self,
        message: str,
        error_code: str = "OPTIONAL_DEPENDENCY_MISSING",
    ) -> None:
        super().__init__(message)
        self.error_code = error_code


def is_opencc_available() -> bool:
    return importlib.util.find_spec("opencc") is not None


def _load_opencc(config: str) -> Any:
    import opencc

    return opencc.OpenCC(config)


def normalize_script(
    text: str,
    script: str = "raw",
    converter_factory: Callable[[str], Any] | None = None,
) -> str:
    mode = (script or "raw").strip().lower()
    if mode not in VALID_SCRIPTS:
        raise ScriptNormalizationError(
            f"Unsupported script '{script}'. Expected one of: raw, traditional, simplified.",
            error_code="INVALID_SCRIPT",
        )
    if mode == "raw" or not text:
        return text

    config = "s2hk" if mode == "traditional" else "t2s"
    try:
        factory = converter_factory or _load_opencc
        converter = factory(config)
    except (ImportError, ModuleNotFoundError) as exc:
        raise ScriptNormalizationError(
            "OpenCC is not installed. Install worker/requirements-opencc.txt to enable "
            "Traditional/Simplified script conversion.",
            error_code="OPTIONAL_DEPENDENCY_MISSING",
        ) from exc

    return str(converter.convert(text))
