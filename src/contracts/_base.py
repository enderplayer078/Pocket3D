"""Stdlib-only base for Pocket3D plug-and-play contracts.

Every contract is a ``@dataclass`` that also inherits :class:`ContractBase`, which gives it:

* ``to_dict()`` / ``to_json()`` / ``save_json(path)``  — JSON-safe (Path -> str, numpy -> list/float)
* ``from_dict(d)`` / ``from_json(s)`` / ``load_json(path)`` — nested dataclasses rebuilt; unknown keys
  are kept in ``extra`` (forward compatible: a v11 producer never breaks a v10 consumer)
* ``json_schema()`` — JSON Schema (draft 2020-12) generated from the type hints
* ``validate()`` — schema errors + per-contract semantic checks, returns ``list[str]`` (empty == valid)

Zero heavy deps on purpose: importable from mesh3d (py3.11), wepm-mlx / sand3d-bpy (py3.13) and Blender.
"""
from __future__ import annotations

import dataclasses
import json
import os
import types
import typing
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

CONTRACT_VERSION = "1.0"

Status = Literal["ok", "partial", "failed", "skipped"]

_HINTS_CACHE: dict[type, dict[str, Any]] = {}


def _hints(cls: type) -> dict[str, Any]:
    if cls not in _HINTS_CACHE:
        _HINTS_CACHE[cls] = get_type_hints(cls)
    return _HINTS_CACHE[cls]


def to_jsonable(v: Any) -> Any:
    """Recursively convert dataclasses / Paths / numpy values / tuples into plain JSON types."""
    if isinstance(v, ContractBase):
        return v.to_dict()
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: to_jsonable(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [to_jsonable(x) for x in v]
    if type(v).__module__ == "numpy":  # numpy scalar or ndarray, without importing numpy
        return to_jsonable(v.tolist()) if hasattr(v, "tolist") else v.item()
    return v


def _is_union(tp: Any) -> bool:
    return get_origin(tp) is Union or isinstance(tp, types.UnionType)


def _coerce(value: Any, tp: Any) -> Any:
    if value is None or tp is Any:
        return value
    if _is_union(tp):
        args = [a for a in get_args(tp) if a is not type(None)]
        for a in args:  # prefer a dataclass branch for dict payloads
            if isinstance(value, dict) and isinstance(a, type) and issubclass(a, ContractBase):
                return a.from_dict(value)
        return _coerce(value, args[0]) if len(args) == 1 else value
    origin = get_origin(tp)
    if isinstance(tp, type) and issubclass(tp, ContractBase):
        return tp.from_dict(value) if isinstance(value, dict) else value
    if origin in (list, typing.List) and isinstance(value, (list, tuple)):
        (item_tp,) = get_args(tp) or (Any,)
        return [_coerce(x, item_tp) for x in value]
    if origin is tuple and isinstance(value, (list, tuple)):
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(x, args[0]) for x in value)
        return tuple(_coerce(x, a) for x, a in zip(value, args)) if len(args) == len(value) else tuple(value)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if tp is str and isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def schema_for_type(tp: Any) -> dict[str, Any]:
    """Map a Python type hint onto a JSON-Schema fragment."""
    if tp is Any:
        return {}
    if _is_union(tp):
        args = get_args(tp)
        subs = [schema_for_type(a) for a in args if a is not type(None)]
        if type(None) in args:
            subs.append({"type": "null"})
        return subs[0] if len(subs) == 1 else {"anyOf": subs}
    origin = get_origin(tp)
    if origin is Literal:
        return {"enum": list(get_args(tp))}
    if isinstance(tp, type) and issubclass(tp, ContractBase):
        return tp.json_schema(_nested=True)
    if origin in (list, typing.List):
        (item_tp,) = get_args(tp) or (Any,)
        return {"type": "array", "items": schema_for_type(item_tp)}
    if origin is tuple:
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": schema_for_type(args[0])}
        return {"type": "array", "prefixItems": [schema_for_type(a) for a in args],
                "minItems": len(args), "maxItems": len(args)}
    if origin in (dict, typing.Dict) or tp is dict:
        return {"type": "object"}
    return {str: {"type": "string"}, int: {"type": "integer"}, float: {"type": "number"},
            bool: {"type": "boolean"}, list: {"type": "array"}}.get(tp, {})


_JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, (list, tuple)),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validate_against_schema(inst: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Minimal JSON-Schema validator (type/enum/anyOf/properties/required/items/prefixItems/min/maxItems)."""
    errs: list[str] = []
    if "anyOf" in schema:
        if all(validate_against_schema(inst, s, path) for s in schema["anyOf"]):
            errs.append(f"{path}: {inst!r} matches none of anyOf")
        return errs
    t = schema.get("type")
    if t and not _JSON_TYPES[t](inst):
        return [f"{path}: expected {t}, got {type(inst).__name__}"]
    if "enum" in schema and inst not in schema["enum"]:
        errs.append(f"{path}: {inst!r} not in {schema['enum']}")
    if isinstance(inst, dict):
        for req in schema.get("required", []):
            if req not in inst:
                errs.append(f"{path}: missing required '{req}'")
        for k, sub in schema.get("properties", {}).items():
            if k in inst:
                errs.extend(validate_against_schema(inst[k], sub, f"{path}.{k}"))
    if isinstance(inst, (list, tuple)):
        if "minItems" in schema and len(inst) < schema["minItems"]:
            errs.append(f"{path}: needs >= {schema['minItems']} items")
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            errs.append(f"{path}: needs <= {schema['maxItems']} items")
        for i, (x, sub) in enumerate(zip(inst, schema.get("prefixItems", []))):
            errs.extend(validate_against_schema(x, sub, f"{path}[{i}]"))
        if "items" in schema:
            for i, x in enumerate(inst):
                errs.extend(validate_against_schema(x, schema["items"], f"{path}[{i}]"))
    return errs


class ContractBase:
    """Mixin for contract dataclasses. Subclasses may override ``_semantic_errors``."""

    # Names of fields holding filesystem paths (checked by ``missing_files``).
    PATH_FIELDS: typing.ClassVar[tuple[str, ...]] = ()

    def __post_init__(self) -> None:
        """Normalize Path -> str and plain dicts/lists -> nested contract objects."""
        hints = _hints(type(self))
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            v = getattr(self, f.name)
            if isinstance(v, os.PathLike):
                object.__setattr__(self, f.name, os.fspath(v))
            elif isinstance(v, (dict, list, tuple)):
                object.__setattr__(self, f.name, _coerce(v, hints[f.name]))

    # ---------- serialization ----------
    def to_dict(self) -> dict[str, Any]:
        return {f.name: to_jsonable(getattr(self, f.name)) for f in dataclasses.fields(self)}  # type: ignore[arg-type]

    def to_json(self, **kw: Any) -> str:
        kw.setdefault("ensure_ascii", False)
        kw.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kw)

    def save_json(self, path: str | os.PathLike[str]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, strict: bool = False):  # noqa: ANN206
        if isinstance(d, cls):
            return d
        hints = _hints(cls)
        names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
        kwargs = {k: _coerce(v, hints[k]) for k, v in d.items() if k in names}
        unknown = {k: v for k, v in d.items() if k not in names}
        if unknown:
            if strict:
                raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
            if "extra" in names:
                kwargs["extra"] = {**unknown, **(kwargs.get("extra") or {})}
        return cls(**kwargs)

    @classmethod
    def from_json(cls, s: str, **kw: Any):  # noqa: ANN206
        return cls.from_dict(json.loads(s), **kw)

    @classmethod
    def load_json(cls, path: str | os.PathLike[str], **kw: Any):  # noqa: ANN206
        return cls.from_json(Path(path).read_text(encoding="utf-8"), **kw)

    # ---------- schema / validation ----------
    @classmethod
    def json_schema(cls, *, _nested: bool = False) -> dict[str, Any]:
        hints = _hints(cls)
        props: dict[str, Any] = {}
        required: list[str] = []
        for f in dataclasses.fields(cls):  # type: ignore[arg-type]
            props[f.name] = schema_for_type(hints[f.name])
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                required.append(f.name)
        schema: dict[str, Any] = {"title": cls.__name__, "type": "object", "properties": props,
                                  "required": required, "additionalProperties": True}
        doc = (cls.__doc__ or "").strip().splitlines()
        if doc:
            schema["description"] = doc[0]
        if not _nested:
            schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
                      "$id": f"pocket3d://contracts/{cls.__name__}/v{CONTRACT_VERSION}", **schema}
        return schema

    def _semantic_errors(self) -> list[str]:
        return []

    def validate(self) -> list[str]:
        """Return a list of human-readable problems (empty list == valid)."""
        return validate_against_schema(self.to_dict(), self.json_schema()) + self._semantic_errors()

    def is_valid(self) -> bool:
        return not self.validate()

    def missing_files(self) -> list[str]:
        """Path fields that are set but do not exist on disk (useful in QA / verifier tests)."""
        out = []
        for name in self.PATH_FIELDS:
            v = getattr(self, name, None)
            if v and not Path(v).exists():
                out.append(f"{name}={v}")
        return out


def status_errors(obj: Any, *, required_when_ok: tuple[str, ...]) -> list[str]:
    """Shared semantic rule: ``status=='ok'`` needs its main outputs; ``failed`` needs an ``error``."""
    errs = []
    if obj.status in ("ok", "partial"):
        errs += [f"status={obj.status} but '{n}' is empty" for n in required_when_ok if not getattr(obj, n)]
    if obj.status == "failed" and not obj.error:
        errs.append("status=failed requires a non-empty 'error'")
    return errs
