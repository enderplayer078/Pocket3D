"""Generic hot-swappable provider registry shared by every Pocket3D subsystem.

Resolution order for ``registry.get()``:
  1. explicit ``provider_id`` argument
  2. env var ``POCKET3D_<KIND>_PROVIDER`` (e.g. ``POCKET3D_ASR_PROVIDER=typhoon_asr``)
  3. the provider registered with ``default=True``
  4. remaining providers by descending ``priority``
With ``require_available=True`` (default) the first candidate whose ``is_available()`` is truthy wins,
so a missing model/venv falls back gracefully instead of crashing the studio.

Providers can be registered as an instance, a zero-arg class/factory, or a lazy ``"module:Attr"``
string (nothing heavy is imported until the provider is actually requested).
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class _Entry:
    provider_id: str
    target: Any  # instance | callable factory | "module:Attr"
    priority: int = 0
    description: str = ""
    instance: Any = None
    load_error: str | None = field(default=None)


class ProviderNotFoundError(LookupError):
    pass


class ProviderRegistry:
    def __init__(self, kind: str, protocol: type | None = None) -> None:
        self.kind = kind
        self.protocol = protocol
        self.env_var = f"POCKET3D_{kind.upper()}_PROVIDER"
        self._entries: dict[str, _Entry] = {}
        self._default: str | None = None

    # ---------- registration ----------
    def register(
        self,
        provider_id: str,
        provider: Any,
        *,
        default: bool = False,
        priority: int = 0,
        description: str = "",
        overwrite: bool = True,
    ) -> None:
        if provider_id in self._entries and not overwrite:
            raise ValueError(f"{self.kind}: provider '{provider_id}' already registered")
        self._entries[provider_id] = _Entry(provider_id, provider, priority, description)
        if default:
            self._default = provider_id

    def provider(self, provider_id: str, **kw: Any) -> Callable[[Any], Any]:
        """Decorator form: ``@ASR_REGISTRY.provider("my_asr", default=True)`` on a class."""
        def deco(obj: Any) -> Any:
            self.register(provider_id, obj, **kw)
            return obj
        return deco

    def unregister(self, provider_id: str) -> None:
        self._entries.pop(provider_id, None)
        if self._default == provider_id:
            self._default = None

    def set_default(self, provider_id: str) -> None:
        if provider_id not in self._entries:
            raise ProviderNotFoundError(f"{self.kind}: unknown provider '{provider_id}'")
        self._default = provider_id

    # ---------- lookup ----------
    def ids(self) -> list[str]:
        return [e.provider_id for e in sorted(self._entries.values(), key=lambda e: -e.priority)]

    def __contains__(self, provider_id: str) -> bool:
        return provider_id in self._entries

    def _instantiate(self, e: _Entry) -> Any:
        if e.instance is not None:
            return e.instance
        target = e.target
        if isinstance(target, str):
            mod, _, attr = target.partition(":")
            target = getattr(importlib.import_module(mod), attr)
        inst = target() if isinstance(target, type) or (callable(target) and not self._conforms(target)) else target
        if not self._conforms(inst):
            raise TypeError(f"{self.kind}: provider '{e.provider_id}' does not satisfy {self.protocol.__name__}")
        e.instance = inst
        return inst

    def _conforms(self, obj: Any) -> bool:
        return self.protocol is None or isinstance(obj, self.protocol)

    def _candidates(self, provider_id: str | None) -> list[str]:
        order: list[str] = []
        for pid in (provider_id, os.environ.get(self.env_var) or None, self._default, *self.ids()):
            if pid and pid not in order:
                order.append(pid)
        return order

    def get(self, provider_id: str | None = None, *, require_available: bool = True, fallback: bool = True) -> Any:
        """Return a provider instance (see module docstring for resolution order)."""
        if provider_id and provider_id not in self._entries:
            raise ProviderNotFoundError(f"{self.kind}: unknown provider '{provider_id}' (have {self.ids()})")
        tried: list[str] = []
        for pid in self._candidates(provider_id):
            e = self._entries.get(pid)
            if e is None:
                continue
            try:
                inst = self._instantiate(e)
                ok = (not require_available) or bool(inst.is_available())
            except Exception as exc:  # noqa: BLE001 - provider bugs must not take down the router
                e.load_error = f"{type(exc).__name__}: {exc}"
                ok = False
            if ok:
                return inst
            tried.append(pid)
            if provider_id and not fallback:
                break
        raise ProviderNotFoundError(f"{self.kind}: no available provider (tried {tried})")

    def available(self) -> list[str]:
        out = []
        for pid in self.ids():
            try:
                if self._instantiate(self._entries[pid]).is_available():
                    out.append(pid)
            except Exception as exc:  # noqa: BLE001
                self._entries[pid].load_error = f"{type(exc).__name__}: {exc}"
        return out

    def describe(self) -> list[dict[str, Any]]:
        """JSON-safe listing for UIs / debugging (does not instantiate lazy providers)."""
        return [
            {"provider_id": e.provider_id, "priority": e.priority, "default": e.provider_id == self._default,
             "loaded": e.instance is not None, "description": e.description, "load_error": e.load_error,
             "target": e.target if isinstance(e.target, str) else getattr(e.target, "__name__", type(e.target).__name__)}
            for e in sorted(self._entries.values(), key=lambda e: -e.priority)
        ]
