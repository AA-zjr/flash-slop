"""Shared fail-closed environment variable parsers (stdlib-only)."""

from __future__ import annotations

import math
import os
from typing import Iterable

_FALSE_TOKENS = frozenset(("0", "off", "false"))
_TRUE_TOKENS = frozenset(("1", "on", "true"))
_FALSE_YESNO = _FALSE_TOKENS | frozenset(("no",))
_TRUE_YESNO = _TRUE_TOKENS | frozenset(("yes",))
_AUTO_TOKENS = frozenset(("", "auto"))


def _read_raw(name: str, default: str, raw: str | None) -> str:
    val = os.environ.get(name, default) if raw is None else str(raw)
    return val.strip()


def env_bool(
    name: str,
    default: str = "0",
    *,
    raw: str | None = None,
    strict_01: bool = False,
    allow_yes_no: bool = False,
    exc_type: type[Exception] = RuntimeError,
) -> bool:
    s = _read_raw(name, default, raw).lower()
    if strict_01:
        if s == "1":
            return True
        if s == "0":
            return False
        raise exc_type(f"Invalid {name}={s!r}; expected 0 or 1")
    t_set = _TRUE_YESNO if allow_yes_no else _TRUE_TOKENS
    f_set = _FALSE_YESNO if allow_yes_no else _FALSE_TOKENS
    if s in t_set:
        return True
    if s in f_set:
        return False
    expected = "0, 1, off, on, false, true" + (", no, yes" if allow_yes_no else "")
    raise exc_type(f"Invalid {name}={s!r}; expected one of: {expected}")


def env_tristate(
    name: str,
    default: str = "auto",
    *,
    raw: str | None = None,
    allow_yes_no: bool = True,
    exc_type: type[Exception] = RuntimeError,
) -> str:
    s = _read_raw(name, default, raw).lower()
    if s in _AUTO_TOKENS:
        return "auto"
    t_set = _TRUE_YESNO if allow_yes_no else _TRUE_TOKENS
    f_set = _FALSE_YESNO if allow_yes_no else _FALSE_TOKENS
    if s in t_set:
        return "1"
    if s in f_set:
        return "0"
    raise exc_type(f"Invalid {name}={s!r}; expected auto, 0, or 1")


def env_choice(
    name: str,
    choices: Iterable[str],
    default: str,
    *,
    raw: str | None = None,
    exc_type: type[Exception] = RuntimeError,
) -> str:
    allowed = tuple(choices)
    s = _read_raw(name, default, raw).lower()
    if s in allowed:
        return s
    raise exc_type(f"Invalid {name}={s!r}; expected one of: {', '.join(allowed)}")


def env_int(
    name: str,
    default: str | int,
    *,
    raw: str | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
    exc_type: type[Exception] = RuntimeError,
) -> int:
    s = _read_raw(name, str(default), raw)
    try:
        val = int(s)
    except ValueError as exc:
        raise exc_type(f"Invalid {name}={s!r}; expected integer") from exc
    if min_val is not None and val < min_val:
        raise exc_type(f"Invalid {name}={val}; must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise exc_type(f"Invalid {name}={val}; must be <= {max_val}")
    return val


def env_float(
    name: str,
    default: str | float,
    *,
    raw: str | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    max_exclusive: float | None = None,
    allow_auto: bool = False,
    exc_type: type[Exception] = RuntimeError,
) -> float | None:
    s = _read_raw(name, str(default), raw).lower()
    if allow_auto and s in _AUTO_TOKENS:
        return None
    try:
        val = float(s)
    except ValueError as exc:
        expected = "'auto' or finite float" if allow_auto else "finite float"
        raise exc_type(f"Invalid {name}={s!r}; expected {expected}") from exc
    if not math.isfinite(val):
        raise exc_type(f"Invalid {name}={s!r}; expected finite float")
    if min_val is not None and val < min_val:
        raise exc_type(f"Invalid {name}={val}; must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise exc_type(f"Invalid {name}={val}; must be <= {max_val}")
    if max_exclusive is not None and val >= max_exclusive:
        raise exc_type(f"Invalid {name}={val}; must be < {max_exclusive}")
    return val


def require_not_disabled(
    flag_name: str,
    enabled: bool,
    require_name: str,
    require: bool,
    *,
    disabled_value: str = "0",
) -> None:
    if require and not enabled:
        raise RuntimeError(
            f"{require_name}=1 conflicts with {flag_name}={disabled_value} (incompatible)"
        )
