import copy
from datetime import datetime
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import yaml

# constants

STATE_SCHEMA_VERSION = 1

CF_MIN = -1.
CF_MAX = 1.
CF_CUTOFF = 0.2
CF_EPS = 1e-12

DEFAULT_FINDING_IMPORT = 3
DEFAULT_FINDING_COST = 2
DEFAULT_LINK_BONUS = 10.
DEFAULT_TOP_K_QUESTIONS = 5
DEFAULT_MAX_COST = 5
DEFAULT_SCORE_DIGITS = 5
DEFAULT_JSON_INDENT = 2
DEFAULT_START_DEPTH = 1
DEFAULT_HOP = 1
DEFAULT_INDENT_SPACES = 2

BACKWARD_OPS = frozenset({'==', 'eq', '!=', 'ne', '>', 'gt', '>=', 'gte', '<', 'lt', '<=', 'lte', 'in', 'not_in'})
HYPOTHESIS_OPS = frozenset({'present', 'absent', 'not_present', 'neg', 'gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='})
REACTIVE_OPS = frozenset({'present', 'not_present', 'absent', 'neg', 'ncc', 'gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=', 'eq', '=='})
MATH_OPS = frozenset({
    'linear', 'ratio', 'div', '/', 'add', '+', 'sub', '-', 'mul', '*',
    'pow', '**', '^', 'min', 'max', 'clamp',
    'ln', 'log', 'log10', 'exp', 'sqrt', 'abs', 'floor', 'ceil', 'round',
    'piecewise', 'step',
})
BIND_OPS = MATH_OPS
PIECEWISE_OPS = frozenset({'lt', '<', 'lte', '<=', 'gt', '>', 'gte', '>=', 'eq', '==', 'else', 'default'})
TEMPORAL_OPS = frozenset({
    'delta', 'ratio', 'rate', 'max_increase', 'max_decrease', 'excursion',
    'latest', 'earliest', 'min', 'max', 'mean', 'count',
    'sustained_duration', 'consecutive_count', 'event_within', 'time_since',
})
NUMERIC_CMP_OPS = frozenset({'lt', '<', 'lte', '<=', 'gt', '>', 'gte', '>=', 'eq', '=='})

# affine unit tables: canonical = (val + pre_offset) * scale

ANALYTE_UNITS: dict[str, dict[str, tuple[float, float]]] = {
    'creatinine': {
        'mg/dl': (0., 1.),
        'umol/l': (0., 1. / 88.4),
        'micromol/l': (0., 1. / 88.4),
        'mmol/l': (0., 1000. / 88.4),
    },
    'glucose': {
        'mg/dl': (0., 1.),
        'mmol/l': (0., 18.0182),
        'g/l': (0., 100.),
    },
    'calcium': {
        'mg/dl': (0., 1.),
        'mmol/l': (0., 4.008),
        'meq/l': (0., 2.004),
        'g/l': (0., 100.),
    },
    'albumin': {
        'g/dl': (0., 1.),
        'g/l': (0., 0.1),
        'mg/dl': (0., 1e-3),
    },
    'bilirubin': {
        'mg/dl': (0., 1.),
        'umol/l': (0., 1. / 17.1),
        'micromol/l': (0., 1. / 17.1),
    },
    'bun': {
        'mg/dl': (0., 1.),
        'mmol/l': (0., 2.801),
    },
    'lactate': {
        'mmol/l': (0., 1.),
        'meq/l': (0., 1.),
        'mg/dl': (0., 1. / 9.008),
    },
    'electrolyte': {
        'meq/l': (0., 1.),
        'mmol/l': (0., 1.),
        'meq/dl': (0., 10.),
        'mmol/dl': (0., 10.),
        'meq/ml': (0., 1000.),
        'mmol/ml': (0., 1000.),
    },
    'platelets': {
        '10^9/l': (0., 1.), 'x10^9/l': (0., 1.), 'k/ul': (0., 1.),
        '10^3/ul': (0., 1.), 'x10^3/ul': (0., 1.), '10^3/mm^3': (0., 1.),
        'k/mm^3': (0., 1.), 'billion/l': (0., 1.),
        '10^4/ul': (0., 10.), 'x10^4/ul': (0., 10.), '10^4/mm^3': (0., 10.), 'x10^4/mm^3': (0., 10.),
        '/ul': (0., 1e-3), 'ul': (0., 1e-3), '/mm^3': (0., 1e-3), 'mm^3': (0., 1e-3),
        'cells/ul': (0., 1e-3), 'perul': (0., 1e-3),
        '/l': (0., 1e-9), 'l': (0., 1e-9), 'cells/l': (0., 1e-9),
    },
    'wbc': {
        '10^9/l': (0., 1.), 'x10^9/l': (0., 1.), 'k/ul': (0., 1.),
        '10^3/ul': (0., 1.), 'x10^3/ul': (0., 1.), '10^3/mm^3': (0., 1.), 'k/mm^3': (0., 1.),
        '/ul': (0., 1e-3), 'ul': (0., 1e-3), '/mm^3': (0., 1e-3), 'mm^3': (0., 1e-3),
        'cells/ul': (0., 1e-3),
    },
    'hemoglobin': {
        'g/dl': (0., 1.),
        'g/l': (0., 0.1),
        'mmol/l': (0., 1.6114),
    },
    'troponin': {
        'ng/l': (0., 1.),
        'pg/ml': (0., 1.),
        'ng/ml': (0., 1000.),
        'ug/l': (0., 1000.),
        'ng/dl': (0., 10.),
    },
    'temperature': {
        'c': (0., 1.), 'degc': (0., 1.), 'celsius': (0., 1.),
        'f': (-32., 5. / 9.), 'degf': (-32., 5. / 9.), 'fahrenheit': (-32., 5. / 9.),
        'k': (-273.15, 1.), 'kelvin': (-273.15, 1.),
    },
    'weight': {
        'kg': (0., 1.),
        'lb': (0., 0.45359237), 'lbs': (0., 0.45359237),
        'g': (0., 1e-3),
        'oz': (0., 0.028349523125),
    },
    'height': {
        'cm': (0., 1.),
        'm': (0., 100.),
        'mm': (0., 0.1),
        'in': (0., 2.54), 'inch': (0., 2.54), 'inches': (0., 2.54),
        'ft': (0., 30.48), 'feet': (0., 30.48),
    },
    'pressure': {
        'mmhg': (0., 1.),
        'kpa': (0., 7.50061683),
    },
    'time': {
        'h': (0., 1.), 'hr': (0., 1.), 'hrs': (0., 1.), 'hour': (0., 1.), 'hours': (0., 1.),
        'min': (0., 1. / 60.), 'mins': (0., 1. / 60.), 'minute': (0., 1. / 60.), 'minutes': (0., 1. / 60.),
        's': (0., 1. / 3600.), 'sec': (0., 1. / 3600.), 'secs': (0., 1. / 3600.), 'second': (0., 1. / 3600.), 'seconds': (0., 1. / 3600.),
        'd': (0., 24.), 'day': (0., 24.), 'days': (0., 24.),
        'wk': (0., 168.), 'wks': (0., 168.), 'week': (0., 168.), 'weeks': (0., 168.),
    },
}

_DOSING_AMOUNT_UNITS: dict[str, tuple[str, float]] = {
    'ng': ('mass', 1e-6),
    'mcg': ('mass', 1e-3), 'ug': ('mass', 1e-3),
    'mg': ('mass', 1.0),
    'g': ('mass', 1000.0), 'gm': ('mass', 1000.0), 'gram': ('mass', 1000.0), 'grams': ('mass', 1000.0),
    'ul': ('volume', 1e-3),
    'ml': ('volume', 1.0),
    'l': ('volume', 1000.0), 'liter': ('volume', 1000.0), 'liters': ('volume', 1000.0),
    'mu': ('units', 1e-3), 'milliunit': ('units', 1e-3), 'milliunits': ('units', 1e-3),
    'u': ('units', 1.0), 'unit': ('units', 1.0), 'units': ('units', 1.0), 'iu': ('units', 1.0),
    'ku': ('units', 1000.0),
    'umol': ('moles', 1e-3),
    'mmol': ('moles', 1.0),
    'mol': ('moles', 1000.0),
    'meq': ('equiv', 1.0),
    'eq': ('equiv', 1000.0),
}
_DOSING_NORM_UNITS: dict[str, str] = {
    'kg': 'kg',
    'm2': 'm2', 'm^2': 'm2', 'm²': 'm2', 'bsa': 'm2',
}
_DOSING_TIME_HOURS: dict[str, float] = {
    's': 1.0 / 3600.0, 'sec': 1.0 / 3600.0, 'secs': 1.0 / 3600.0, 'second': 1.0 / 3600.0, 'seconds': 1.0 / 3600.0,
    'min': 1.0 / 60.0, 'mins': 1.0 / 60.0, 'minute': 1.0 / 60.0, 'minutes': 1.0 / 60.0,
    'h': 1.0, 'hr': 1.0, 'hrs': 1.0, 'hour': 1.0, 'hours': 1.0,
    'd': 24.0, 'day': 24.0, 'days': 24.0,
    'wk': 168.0, 'wks': 168.0, 'week': 168.0, 'weeks': 168.0,
}

# register or extend an analyte unit conversion table at runtime for any specialty

def register_analyte_units(analyte: str, unit_table: dict[str, tuple[float, float]]):
    akey = analyte.strip().lower()
    if not akey:
        raise ValueError('analyte name must be non-empty')
    norm_tbl = {_norm_unit(u): (float(pre), float(scale)) for u, (pre, scale) in unit_table.items()}
    ANALYTE_UNITS.setdefault(akey, {}).update(norm_tbl)

_NIM_CORE = None

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))

def compact_dict(**kwargs) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if exists(v) and v != ''}

def slugify_label(val: Any) -> str:
    return re.sub(r'[^a-z0-9]+', '_', str(val).strip().lower()).strip('_')

def kb_fingerprint(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys = True, separators = (',', ':'), default = str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]

def save_state_file(state: dict[str, Any], path: str | Path, *, json_indent: int = DEFAULT_JSON_INDENT):
    save_kb(state, path, json_indent = json_indent)

def load_state_file(path: str | Path) -> dict[str, Any]:
    return load_kb(path)

def _norm_unit(unit: str) -> str:
    return unit.strip().lower().replace('µ', 'u').replace('μ', 'u').replace('°', '').replace(' ', '')

def convert_clinical_unit(
    val: float,
    from_unit: str,
    to_unit: str,
    *,
    analyte: str | None = None,
    custom_conversions: dict[str, Any] | None = None,
) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f'non-finite value for unit conversion: {val!r}')
    u_from = _norm_unit(from_unit)
    u_to = _norm_unit(to_unit)
    if u_from == u_to:
        return fval

    if exists(custom_conversions):
        norm_custom = {_norm_unit(k): v for k, v in custom_conversions.items()}
        if u_from in norm_custom:
            spec = norm_custom[u_from]
            if isinstance(spec, (int, float)) and not isinstance(spec, bool):
                return fval * float(spec)
            if isinstance(spec, dict):
                pre = float(spec.get('pre_offset', 0.))
                scale = float(spec.get('scale', 1.))
                post = float(spec.get('offset', spec.get('post_offset', 0.)))
                return (fval + pre) * scale + post

    table: dict[str, tuple[float, float]] | None = None
    if exists(analyte):
        akey = analyte.strip().lower()
        if akey not in ANALYTE_UNITS:
            raise ValueError(f'unknown clinical analyte for unit conversion: {analyte!r}')
        table = ANALYTE_UNITS[akey]
    else:
        matches = [tbl for tbl in ANALYTE_UNITS.values() if u_from in tbl and u_to in tbl]
        if len(matches) == 1:
            table = matches[0]
        elif len(matches) > 1:
            raise ValueError(f'ambiguous unit conversion {from_unit!r} -> {to_unit!r}; specify analyte')

    if not exists(table) or u_from not in table or u_to not in table:
        raise ValueError(f'unsupported unit conversion {from_unit!r} -> {to_unit!r}' + (f' for {analyte}' if exists(analyte) else ''))

    pre1, scale1 = table[u_from]
    pre2, scale2 = table[u_to]
    canonical = (fval + pre1) * scale1
    return (canonical / scale2) - pre2

def _norm_dosing_token(unit: str) -> str:
    return (
        unit.strip().lower()
        .replace('µ', 'u')
        .replace('μ', 'u')
        .replace('²', '2')
        .replace('m^2', 'm2')
        .replace(' ', '')
        .replace('per_', '/')
    )

# parse dimensional dosing unit <amount>[/<kg|m2>][/<s|min|h|day|wk>] into (dim, scale, norm, time_h)

def parse_dosing_unit(unit: str) -> tuple[str, float, str | None, float | None] | None:
    tok = _norm_dosing_token(unit)
    if not tok:
        return None
    parts = [p for p in tok.split('/') if p]
    if not parts or len(parts) > 3:
        return None
    amt = _DOSING_AMOUNT_UNITS.get(parts[0])
    if not exists(amt):
        return None
    dim, scale = amt
    norm_kind: str | None = None
    time_h: float | None = None
    for part in parts[1:]:
        if part in _DOSING_NORM_UNITS:
            if exists(norm_kind):
                return None
            norm_kind = _DOSING_NORM_UNITS[part]
        elif part in _DOSING_TIME_HOURS:
            if exists(time_h):
                return None
            time_h = _DOSING_TIME_HOURS[part]
        else:
            return None
    return dim, scale, norm_kind, time_h

# multiplier converting <rate in unit> * dt_hours into amount delivered over dt_hours

def rate_time_multiplier_per_hour(unit: str) -> float:
    parsed = parse_dosing_unit(unit)
    if exists(parsed) and exists(parsed[3]) and parsed[3] > 0.0:
        return 1.0 / parsed[3]
    tok = _norm_dosing_token(unit)
    for suf, hrs in (('/s', 1.0 / 3600.0), ('/sec', 1.0 / 3600.0), ('/min', 1.0 / 60.0), ('/day', 24.0), ('/d', 24.0), ('/wk', 168.0), ('/week', 168.0)):
        if tok.endswith(suf):
            return 1.0 / hrs
    return 1.0

# dimensional dosing converter across mass, volume, units, moles, weight (/kg), bsa (/m2), and time basis

def convert_intervention_quantity(
    val: float,
    given_unit: str,
    target_unit: str,
    *,
    weight_kg: float | None = None,
    bsa_m2: float | None = None,
) -> tuple[float, str, bool]:
    if not given_unit or not target_unit:
        return val, target_unit or given_unit, True
    if _norm_dosing_token(given_unit) == _norm_dosing_token(target_unit):
        return val, target_unit, True

    p_from = parse_dosing_unit(given_unit)
    p_to = parse_dosing_unit(target_unit)
    if not exists(p_from) or not exists(p_to):
        return val, given_unit, False

    dim_f, scale_f, norm_f, time_f = p_from
    dim_t, scale_t, norm_t, time_t = p_to
    if dim_f != dim_t:
        return val, given_unit, False
    if exists(time_f) != exists(time_t):
        return val, given_unit, False

    w = float(weight_kg) if is_finite_number(weight_kg) and float(weight_kg) > 0.0 else None
    bsa = float(bsa_m2) if is_finite_number(bsa_m2) and float(bsa_m2) > 0.0 else None

    out = float(val) * scale_f
    if norm_f == 'kg':
        if not exists(w):
            return val, given_unit, False
        out *= w
    elif norm_f == 'm2':
        if not exists(bsa):
            return val, given_unit, False
        out *= bsa

    if norm_t == 'kg':
        if not exists(w):
            return val, given_unit, False
        out /= w
    elif norm_t == 'm2':
        if not exists(bsa):
            return val, given_unit, False
        out /= bsa

    if exists(time_f) and exists(time_t):
        out *= (time_t / time_f)

    out /= scale_t
    return out, target_unit, True

def _is_valid_specimen_quality(quality: Any) -> bool:
    if not exists(quality):
        return True
    q = str(quality).strip().lower()
    return q in ('', 'valid', 'ok', 'normal')

def normalize_measurements(
    measurements: dict[str, Any] | None,
    *,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
    invalid_log: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    if not exists(measurements):
        return {}, []

    specs = default(unit_specs, {})
    m_units = default(measurement_units, {})
    out: dict[str, float] = {}
    log: list[dict[str, Any]] = []

    for key, raw in measurements.items():
        if isinstance(raw, dict) and 'value' in raw:
            qual = raw.get('quality')
            if not _is_valid_specimen_quality(qual):
                if exists(invalid_log):
                    invalid_log.append(dict(
                        key = key,
                        quality = str(qual).strip().lower(),
                        specimen_id = raw.get('specimen_id'),
                        raw_value = raw.get('value'),
                        unit = raw.get('unit') or m_units.get(key),
                    ))
                continue
            val = float(raw['value'])
            src_unit = raw.get('unit') or m_units.get(key)
        else:
            val = float(raw)
            src_unit = m_units.get(key)

        if not math.isfinite(val):
            raise ValueError(f'non-finite measurement for {key}: {raw!r}')

        if exists(src_unit) and key in specs:
            spec = specs[key]
            target_unit = spec.get('canonical') or spec.get('unit')
            if exists(target_unit):
                conv = convert_clinical_unit(
                    val,
                    src_unit,
                    target_unit,
                    analyte = spec.get('analyte'),
                    custom_conversions = spec.get('conversions'),
                )
                if _norm_unit(src_unit) != _norm_unit(target_unit):
                    log.append(dict(
                        key = key,
                        raw_value = val,
                        from_unit = src_unit,
                        value = round(conv, DEFAULT_SCORE_DIGITS),
                        to_unit = target_unit,
                    ))
                val = conv
        elif exists(src_unit) and key not in specs:
            raise ValueError(f'unit {src_unit!r} provided for measurement {key!r}, but KB declares no canonical unit for {key!r}')

        out[key] = val

    return out, log

def normalize_backward_facts(
    facts: dict[str, Any] | None,
    *,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not exists(facts):
        return {}, []

    specs = default(unit_specs, {})
    m_units = default(measurement_units, {})
    out: dict[str, Any] = {}
    log: list[dict[str, Any]] = []

    for key, raw in facts.items():
        bare = key.split('.', 1)[1] if '.' in key else key
        if isinstance(raw, dict) and 'value' in raw and 'unit' in raw:
            src_unit = raw['unit']
            val = float(raw['value'])
            cf = raw.get('cf')
        elif (key in m_units or bare in m_units) and isinstance(raw, (int, float)) and not isinstance(raw, bool):
            src_unit = m_units.get(key, m_units.get(bare))
            val = float(raw)
            cf = None
        else:
            out[key] = raw
            continue

        spec = specs.get(key) or specs.get(bare)
        if not exists(spec):
            raise ValueError(f'unit {src_unit!r} provided for fact {key!r}, but KB declares no canonical unit for {key!r}')
        target_unit = spec.get('canonical') or spec.get('unit')
        conv = convert_clinical_unit(
            val,
            src_unit,
            target_unit,
            analyte = spec.get('analyte'),
            custom_conversions = spec.get('conversions'),
        )
        if _norm_unit(src_unit) != _norm_unit(target_unit):
            log.append(dict(
                key = key,
                raw_value = val,
                from_unit = src_unit,
                value = round(conv, DEFAULT_SCORE_DIGITS),
                to_unit = target_unit,
            ))
        out[key] = dict(value = conv, cf = float(cf)) if exists(cf) else conv

    return out, log

# temporal / longitudinal feature evaluation

def _parse_time_val(t: Any) -> float:
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        ft = float(t)
        if not math.isfinite(ft):
            raise ValueError(f'non-finite timestamp: {t!r}')
        return ft
    if isinstance(t, str):
        dt = datetime.fromisoformat(t.strip().replace('Z', '+00:00'))
        return dt.timestamp() / 3600.
    raise ValueError(f'unsupported timestamp value: {t!r}')

def _eval_num_cmp(op: str, lhs: float, rhs: float) -> bool:
    op_l = op.lower()
    if op_l in ('lt', '<'):
        return lhs < rhs
    if op_l in ('lte', '<='):
        return lhs <= rhs
    if op_l in ('gt', '>'):
        return lhs > rhs
    if op_l in ('gte', '>='):
        return lhs >= rhs
    if op_l in ('eq', '=='):
        return abs(lhs - rhs) <= CF_EPS
    raise ValueError(f'unknown numeric comparison op: {op!r}')

def _normalize_series_and_events(
    series: dict[str, list[Any]] | None,
    events: dict[str, list[Any]] | None,
    *,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
    invalid_samples: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, list[float]], list[dict[str, Any]]]:
    specs = default(unit_specs, {})
    m_units = default(measurement_units, {})
    norm_series: dict[str, list[tuple[float, float]]] = {}
    norm_events: dict[str, list[float]] = {}
    conv_log: list[dict[str, Any]] = []

    for key, pts in default(series, {}).items():
        parsed: list[tuple[float, float]] = []
        for pt in pts:
            if isinstance(pt, dict):
                ts = _parse_time_val(pt.get('t', pt.get('time', pt.get('hours'))))
                src_unit = pt.get('unit') or m_units.get(key)
                qual = pt.get('quality')
                raw_val = pt.get('value')
                if not _is_valid_specimen_quality(qual):
                    inv_val: float | None = None
                    if exists(raw_val) and not isinstance(raw_val, bool):
                        try:
                            fv = float(raw_val)
                            if math.isfinite(fv):
                                inv_val = fv
                        except (TypeError, ValueError):
                            inv_val = None
                    if exists(invalid_samples):
                        invalid_samples.append(dict(
                            key = key,
                            t = ts,
                            value = inv_val,
                            unit = src_unit,
                            quality = str(qual).strip().lower(),
                            specimen_id = pt.get('specimen_id'),
                        ))
                    continue
                if isinstance(raw_val, bool) or not exists(raw_val):
                    raise ValueError(f'invalid series value for {key!r}: {raw_val!r}')
                val = float(raw_val)
            elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                ts = _parse_time_val(pt[0])
                val = float(pt[1])
                src_unit = pt[2] if len(pt) >= 3 else m_units.get(key)
            else:
                raise ValueError(f'invalid series point for {key!r}: {pt!r}')

            if not math.isfinite(val):
                raise ValueError(f'non-finite series value for {key!r}: {val!r}')
            if exists(src_unit):
                if key not in specs:
                    raise ValueError(f'unit {src_unit!r} provided for series {key!r}, but KB declares no canonical unit for {key!r}')
                spec = specs[key]
                target_unit = spec.get('canonical') or spec.get('unit')
                conv = convert_clinical_unit(
                    val,
                    src_unit,
                    target_unit,
                    analyte = spec.get('analyte'),
                    custom_conversions = spec.get('conversions'),
                )
                if _norm_unit(src_unit) != _norm_unit(target_unit):
                    conv_log.append(dict(
                        key = f'series:{key}',
                        t = ts,
                        raw_value = val,
                        from_unit = src_unit,
                        value = round(conv, DEFAULT_SCORE_DIGITS),
                        to_unit = target_unit,
                    ))
                val = conv
            parsed.append((ts, val))
        parsed.sort(key = lambda pair: pair[0])
        norm_series[key] = parsed

    for ename, evs in default(events, {}).items():
        ts_list: list[float] = []
        for item in (evs if isinstance(evs, (list, tuple)) else [evs]):
            if isinstance(item, dict):
                t_raw = item.get('t', item.get('time', item.get('hours')))
                t_val = _parse_time_val(t_raw)
                if 'unit' in item:
                    t_val = convert_clinical_unit(t_val, item['unit'], 'h', analyte = 'time')
                ts_list.append(t_val)
            else:
                ts_list.append(_parse_time_val(item))
        ts_list.sort()
        norm_events[ename] = ts_list

    return norm_series, norm_events, conv_log

def evaluate_temporal_features(
    specs: list[dict[str, Any]] | None,
    *,
    series: dict[str, list[Any]] | None = None,
    events: dict[str, list[Any]] | None = None,
    now: float | str | None = None,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
) -> tuple[dict[str, float], list[str], list[str], dict[str, Any], list[dict[str, Any]]]:
    invalid_samples: list[dict[str, Any]] = []
    norm_series, norm_events, conv_log = _normalize_series_and_events(
        series,
        events,
        unit_specs = unit_specs,
        measurement_units = measurement_units,
        invalid_samples = invalid_samples,
    )

    all_ts = (
        [t for pts in norm_series.values() for t, _ in pts]
        + [t for ts in norm_events.values() for t in ts]
        + [item['t'] for item in invalid_samples]
    )
    now_h = _parse_time_val(now) if exists(now) else (max(all_ts) if all_ts else 0.)

    derived_meas: dict[str, float] = {}
    derived_findings: list[str] = []
    derived_facts: list[str] = []
    latest_series: dict[str, float] = {}

    for item in invalid_samples:
        if item['t'] <= now_h + CF_EPS:
            for fk in (f"specimen_invalid:{item['key']}", f"specimen_{item['quality']}:{item['key']}"):
                if fk not in derived_facts:
                    derived_facts.append(fk)

    for key, pts in norm_series.items():
        elig = [(t, v) for t, v in pts if t <= now_h + CF_EPS]
        if elig:
            latest_series[key] = elig[-1][1]

    for spec in default(specs, ()):
        fid = spec['id']
        op = str(spec.get('op', spec.get('kind', 'delta'))).lower()
        window = spec.get('window_hours')
        window_h = float(window) if exists(window) else None
        val: float | None = None

        if op in (
            'delta', 'ratio', 'rate', 'max_increase', 'max_decrease', 'excursion',
            'latest', 'earliest', 'min', 'max', 'mean', 'count', 'sustained_duration', 'consecutive_count',
        ):
            skey = spec['series']
            pts = [(t, v) for t, v in norm_series.get(skey, ()) if t <= now_h + CF_EPS]
            if exists(window_h):
                pts = [(t, v) for t, v in pts if t >= now_h - window_h - CF_EPS]

            min_samples = int(spec.get('min_samples', 2 if op in ('delta', 'ratio', 'rate', 'max_increase', 'max_decrease', 'excursion') else 1))
            if op == 'count':
                if 'cmp_op' in spec or 'threshold' in spec:
                    cmp_op = str(spec.get('cmp_op', 'gte'))
                    thr = float(spec['threshold'])
                    val = float(sum(1 for _, v in pts if _eval_num_cmp(cmp_op, v, thr)))
                else:
                    val = float(len(pts))
            elif len(pts) >= min_samples:
                vals = [v for _, v in pts]
                if op == 'latest':
                    val = vals[-1]
                elif op == 'earliest':
                    val = vals[0]
                elif op == 'min':
                    val = min(vals)
                elif op == 'max':
                    val = max(vals)
                elif op == 'mean':
                    val = sum(vals) / len(vals)
                elif op in ('delta', 'ratio'):
                    baseline = str(spec.get('baseline', 'min' if op == 'ratio' else 'earliest')).lower()
                    if baseline == 'min':
                        ref = min(vals[:-1]) if len(vals) > 1 else vals[0]
                    elif baseline == 'max':
                        ref = max(vals[:-1]) if len(vals) > 1 else vals[0]
                    elif baseline == 'previous':
                        ref = vals[-2]
                    else:
                        ref = vals[0]
                    if op == 'delta':
                        val = vals[-1] - ref
                    elif abs(ref) > CF_EPS:
                        val = vals[-1] / ref
                elif op == 'rate':
                    dt = pts[-1][0] - pts[0][0]
                    if dt > CF_EPS:
                        per_h = float(spec.get('per_hours', 1.))
                        val = ((vals[-1] - vals[0]) / dt) * per_h
                elif op == 'max_increase':
                    min_so_far = vals[0]
                    best_inc = 0.0
                    for v in vals[1:]:
                        best_inc = max(best_inc, v - min_so_far)
                        min_so_far = min(min_so_far, v)
                    val = best_inc
                elif op == 'max_decrease':
                    max_so_far = vals[0]
                    best_dec = 0.0
                    for v in vals[1:]:
                        best_dec = max(best_dec, max_so_far - v)
                        max_so_far = max(max_so_far, v)
                    val = best_dec
                elif op == 'excursion':
                    val = max(vals) - min(vals)
                elif op in ('sustained_duration', 'consecutive_count'):
                    cmp_op = str(spec.get('cmp_op', spec.get('predicate_op', 'lt')))
                    thr = float(spec.get('threshold', spec.get('value')))
                    run_pts: list[tuple[float, float]] = []
                    for t, v in reversed(pts):
                        if _eval_num_cmp(cmp_op, v, thr):
                            run_pts.append((t, v))
                        else:
                            break
                    if op == 'consecutive_count':
                        val = float(len(run_pts))
                    else:
                        val = (run_pts[0][0] - run_pts[-1][0]) if len(run_pts) >= 2 else 0.

        elif op == 'event_within':
            ev_name = spec['event']
            ev_times = norm_events.get(ev_name, ())
            ref_name = spec.get('ref_event')
            if exists(ref_name):
                ref_times = norm_events.get(ref_name, ())
                ref_t = ref_times[0] if ref_times else None
            else:
                ref_t = now_h
            direction = str(spec.get('direction', 'before')).lower()
            hit = False
            if exists(ref_t) and exists(window_h):
                for et in ev_times:
                    if direction == 'after':
                        if ref_t - CF_EPS <= et <= ref_t + window_h + CF_EPS:
                            hit = True
                            break
                    elif direction == 'either':
                        if abs(et - ref_t) <= window_h + CF_EPS:
                            hit = True
                            break
                    else:
                        if ref_t - window_h - CF_EPS <= et <= ref_t + CF_EPS:
                            hit = True
                            break
            elif exists(ref_t) and ev_times:
                hit = True
            val = 1. if hit else 0.

        elif op == 'time_since':
            if 'from_event' in spec and 'to_event' in spec:
                t_from = norm_events.get(spec['from_event'], ())
                t_to = norm_events.get(spec['to_event'], ())
                if t_from and t_to:
                    mode = str(spec.get('mode', 'first')).lower()
                    val = (t_to[-1] - t_from[-1]) if mode == 'latest' else (t_to[0] - t_from[0])
            else:
                ev_times = [t for t in norm_events.get(spec['event'], ()) if t <= now_h + CF_EPS]
                if ev_times:
                    val = now_h - ev_times[-1]

        if exists(val) and math.isfinite(val):
            derived_meas[fid] = round(val, DEFAULT_SCORE_DIGITS)
            if op == 'event_within' and val >= 0.5:
                if spec.get('derive_finding'):
                    derived_findings.append(spec['derive_finding'])
                if spec.get('assert_fact'):
                    derived_facts.append(spec['assert_fact'])

    summary = dict(
        now_hours = round(now_h, DEFAULT_SCORE_DIGITS),
        latest_series = latest_series,
        features = dict(derived_meas),
        derived_findings = list(derived_findings),
        derived_facts = list(derived_facts),
        invalid_samples = [item for item in invalid_samples if item['t'] <= now_h + CF_EPS],
    )
    return derived_meas, derived_findings, derived_facts, summary, conv_log

# patient demographic, anthropometric & chronic baseline derivations

def derive_patient_profile_metrics(
    profile: dict[str, Any] | None,
    current_meas: dict[str, float],
    *,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    if not exists(profile) or not isinstance(profile, dict):
        return {}, {}

    derived_meas: dict[str, float] = {}
    derived_facts: dict[str, str] = {}

    def _safe_finite_float(raw: Any) -> float | None:
        if not exists(raw) or isinstance(raw, bool):
            return None
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    def _parse_bool_flag(raw: Any) -> bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return math.isfinite(float(raw)) and float(raw) != 0.0
        if isinstance(raw, str):
            return raw.strip().lower() in ('true', '1', 'yes', 'y', 'on')
        return False

    def _iter_profile_tags(raw: Any):
        if isinstance(raw, str):
            if raw.strip():
                yield raw
            return
        if isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    yield item

    age = profile.get('age_years', profile.get('age', current_meas.get('age_years')))
    age_f = _safe_finite_float(age)
    age_months_f = _safe_finite_float(profile.get('age_months'))
    age_weeks_f = _safe_finite_float(profile.get('age_weeks'))
    age_days_f = _safe_finite_float(profile.get('age_days'))
    if not exists(age_f):
        if exists(age_months_f) and age_months_f >= 0.0:
            age_f = age_months_f / 12.0
        elif exists(age_weeks_f) and age_weeks_f >= 0.0:
            age_f = age_weeks_f / 52.1775
        elif exists(age_days_f) and age_days_f >= 0.0:
            age_f = age_days_f / 365.25
    if exists(age_f) and age_f < 0.0:
        age_f = None
    is_pediatric = exists(age_f) and age_f < 18.0
    if exists(age_f):
        derived_meas['age_years'] = round(age_f, DEFAULT_SCORE_DIGITS)
        if exists(age_days_f) and age_days_f >= 0.0:
            derived_meas['age_days'] = round(age_days_f, DEFAULT_SCORE_DIGITS)
        if exists(age_months_f) and age_months_f >= 0.0:
            derived_meas['age_months'] = round(age_months_f, DEFAULT_SCORE_DIGITS)
        if not is_pediatric:
            derived_meas['age_adjusted_ddimer_uln'] = max(500., age_f * 10.) if age_f > 50. else 500.

    sex_raw = profile.get('sex')
    sex_norm: str | None = None
    if exists(sex_raw) and not isinstance(sex_raw, bool):
        s = str(sex_raw).strip().lower()
        if s in ('f', 'female'):
            sex_norm = 'female'
            derived_meas['sex_female'] = 1.0
            derived_facts['patient_sex:female'] = 'true'
        elif s in ('m', 'male'):
            sex_norm = 'male'
            derived_meas['sex_female'] = 0.0
            derived_facts['patient_sex:male'] = 'true'

    h_raw = profile.get('height_cm', profile.get('height'))
    height_cm: float | None = None
    if exists(h_raw):
        if isinstance(h_raw, dict) and 'value' in h_raw:
            hv = _safe_finite_float(h_raw.get('value'))
            if exists(hv):
                height_cm = convert_clinical_unit(hv, h_raw.get('unit', 'cm'), 'cm', analyte = 'height')
        else:
            height_cm = _safe_finite_float(h_raw)
        if not exists(height_cm) or not math.isfinite(height_cm) or height_cm <= 0.:
            height_cm = None
        else:
            derived_meas['height_cm'] = round(height_cm, DEFAULT_SCORE_DIGITS)

    w_raw = profile.get('weight_kg', profile.get('weight'))
    weight_kg: float | None = None
    if exists(w_raw):
        if isinstance(w_raw, dict) and 'value' in w_raw:
            wv = _safe_finite_float(w_raw.get('value'))
            if exists(wv):
                weight_kg = convert_clinical_unit(wv, w_raw.get('unit', 'kg'), 'kg', analyte = 'weight')
        else:
            weight_kg = _safe_finite_float(w_raw)
    elif 'weight_kg' in current_meas:
        weight_kg = _safe_finite_float(current_meas['weight_kg'])
    if not exists(weight_kg) or not math.isfinite(weight_kg) or weight_kg <= 0.:
        weight_kg = None
    else:
        derived_meas['weight_kg'] = round(weight_kg, DEFAULT_SCORE_DIGITS)

    ibw_kg: float | None = None
    adj_bw_kg: float | None = None
    if exists(height_cm):
        if exists(weight_kg):
            height_m = height_cm / 100.0
            derived_meas['bmi'] = round(weight_kg / (height_m * height_m), DEFAULT_SCORE_DIGITS)
            derived_meas['bsa_m2'] = round(math.sqrt(height_cm * weight_kg / 3600.0), DEFAULT_SCORE_DIGITS)

        # devine ibw / adjusted body weight is adult-only (age >= 18, or unknown age with adult stature >= 145 cm)
        adult_stature_ok = (not is_pediatric) and (exists(age_f) or height_cm >= 145.0)
        if adult_stature_ok:
            height_in = height_cm / 2.54
            if sex_norm == 'female':
                ibw_kg = max(30.0, 45.5 + 2.3 * (height_in - 60.0))
            elif sex_norm == 'male':
                ibw_kg = max(30.0, 50.0 + 2.3 * (height_in - 60.0))
            else:
                ibw_kg = max(30.0, 47.75 + 2.3 * (height_in - 60.0))
            derived_meas['ibw_kg'] = round(ibw_kg, DEFAULT_SCORE_DIGITS)
            if exists(weight_kg):
                # monotone, c0-continuous dosing weight: actual weight if <= ibw, smooth ibw + 0.4*(abw - ibw) above ibw
                adj_bw_kg = weight_kg if weight_kg <= ibw_kg else (ibw_kg + 0.4 * (weight_kg - ibw_kg))
                derived_meas['adj_bw_kg'] = round(adj_bw_kg, DEFAULT_SCORE_DIGITS)

    scr_f = _safe_finite_float(current_meas.get('serum_creatinine'))
    if not is_pediatric and exists(age_f) and exists(weight_kg) and exists(scr_f) and scr_f > CF_EPS:
        wt_cg = adj_bw_kg if exists(adj_bw_kg) else weight_kg
        sex_factor = 0.85 if sex_norm == 'female' else 1.0
        cg = max(0.0, ((140.0 - age_f) * wt_cg) / (72.0 * scr_f) * sex_factor)
        derived_meas['cockcroft_gault_crcl'] = round(cg, DEFAULT_SCORE_DIGITS)

    for com in _iter_profile_tags(profile.get('comorbidities')):
        slug = slugify_label(com)
        if slug:
            derived_facts[f'chronic:{slug}'] = 'true'

    has_explicit_pregnant = 'pregnant' in profile and exists(profile.get('pregnant'))
    is_pregnant = _parse_bool_flag(profile.get('pregnant')) if has_explicit_pregnant else False
    ga_f = _safe_finite_float(profile.get('gestational_age_weeks'))
    if exists(ga_f) and ga_f > 0.:
        if not has_explicit_pregnant:
            is_pregnant = True
        if is_pregnant:
            derived_meas['gestational_age_weeks'] = round(ga_f, DEFAULT_SCORE_DIGITS)
            derived_meas['trimester'] = 1.0 if ga_f < 14.0 else (2.0 if ga_f < 28.0 else 3.0)
    if is_pregnant:
        derived_facts['patient_state:pregnant'] = 'true'

    for st in (*_iter_profile_tags(profile.get('special_states')), *_iter_profile_tags(profile.get('states'))):
        slug = slugify_label(st)
        if slug:
            derived_facts[f'patient_state:{slug}'] = 'true'

    for al in _iter_profile_tags(profile.get('allergies')):
        slug = slugify_label(al)
        if slug:
            derived_facts[f'allergy:{slug}'] = 'true'

    for med in (*_iter_profile_tags(profile.get('medications')), *_iter_profile_tags(profile.get('home_medications'))):
        slug = slugify_label(med)
        if slug:
            derived_facts[f'home_med:{slug}'] = 'true'

    attrs = profile.get('attributes')
    if isinstance(attrs, dict):
        for ak, av in attrs.items():
            kslug = slugify_label(ak)
            if not kslug or not exists(av):
                continue
            if isinstance(av, bool):
                derived_facts[f'profile:{kslug}'] = 'true' if av else 'false'
                if av:
                    derived_facts[f'profile:{kslug}:true'] = 'true'
            elif isinstance(av, (int, float)) and math.isfinite(float(av)):
                derived_meas[f'profile_{kslug}'] = round(float(av), DEFAULT_SCORE_DIGITS)
            elif isinstance(av, str) and av.strip():
                vslug = slugify_label(av)
                derived_facts[f'profile:{kslug}'] = av.strip()
                if vslug:
                    derived_facts[f'profile:{kslug}:{vslug}'] = 'true'

    baselines = profile.get('baselines') or {}
    if isinstance(baselines, dict) and baselines:
        norm_base, _ = normalize_measurements(
            baselines,
            unit_specs = unit_specs,
            measurement_units = measurement_units,
        )
        for lab, bval in norm_base.items():
            derived_meas[f'{lab}_baseline'] = round(bval, DEFAULT_SCORE_DIGITS)
            if lab in current_meas:
                cur = float(current_meas[lab])
                derived_meas[f'{lab}_delta_from_baseline'] = round(cur - bval, DEFAULT_SCORE_DIGITS)
                if abs(bval) > CF_EPS:
                    derived_meas[f'{lab}_ratio_to_baseline'] = round(cur / bval, DEFAULT_SCORE_DIGITS)

    return derived_meas, derived_facts

def get_nim_core():
    global _NIM_CORE
    if not exists(_NIM_CORE):
        import nimporter_plus  # noqa: F401
        from clinical_calculator_tooluse.nim import expert_engine
        _NIM_CORE = expert_engine
    return _NIM_CORE

def combine_cf(cf1: float, cf2: float, *, eps: float = CF_EPS) -> float:
    if not (math.isfinite(cf1) and math.isfinite(cf2)):
        raise ValueError('certainty factors must be finite')
    if cf1 == 0.:
        return max(CF_MIN, min(CF_MAX, cf2))
    if cf2 == 0.:
        return max(CF_MIN, min(CF_MAX, cf1))

    if cf1 > 0. and cf2 > 0.:
        combined = cf1 + cf2 * (CF_MAX - cf1)
    elif cf1 < 0. and cf2 < 0.:
        combined = cf1 + cf2 * (CF_MAX + cf1)
    else:
        denom = CF_MAX - min(abs(cf1), abs(cf2))
        combined = 0. if denom <= eps else (cf1 + cf2) / denom

    return max(CF_MIN, min(CF_MAX, combined))

def run_calculators(
    calculator_inputs: dict[str, dict[str, Any]],
    registry: dict[str, Callable[..., Any]],
    *,
    label_attrs: tuple[str, ...] = (),
    score_digits: int = DEFAULT_SCORE_DIGITS,
) -> dict[str, dict[str, Any]]:
    outputs: dict[str, dict[str, Any]] = {}

    for name, kwargs in calculator_inputs.items():
        if name not in registry:
            raise ValueError(f'unknown calculator: {name}')

        res = registry[name](**kwargs)
        if isinstance(res, (int, float)) and not isinstance(res, bool):
            entry: dict[str, Any] = dict(score = round(float(res), score_digits))
        elif isinstance(res, dict):
            entry = dict(res)
            if 'score' in entry:
                entry['score'] = round(float(entry['score']), score_digits)
        else:
            entry = dict(score = round(float(res.score), score_digits))
            for attr in label_attrs:
                if hasattr(res, attr):
                    val = getattr(res, attr)
                    entry[attr] = val.value if hasattr(val, 'value') else val

        outputs[name] = entry

    return outputs

# yaml / json io & validation

def load_kb(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    suffix = p.suffix.lower()
    raw = p.read_text(encoding = 'utf-8')

    if suffix in ('.yml', '.yaml'):
        data = yaml.safe_load(raw)
    elif suffix == '.json':
        data = json.loads(raw)
    else:
        raise ValueError(f'unsupported kb file extension {suffix!r}; expected .yml, .yaml, or .json')

    if not isinstance(data, dict):
        raise ValueError(f'kb file {p} must contain a top-level mapping')

    return data

def save_kb(kb: dict[str, Any], path: str | Path, *, json_indent: int = DEFAULT_JSON_INDENT):
    p = Path(path)
    p.parent.mkdir(parents = True, exist_ok = True)
    suffix = p.suffix.lower()

    if suffix in ('.yml', '.yaml'):
        p.write_text(yaml.safe_dump(kb, sort_keys = False), encoding = 'utf-8')
    elif suffix == '.json':
        p.write_text(json.dumps(kb, indent = json_indent), encoding = 'utf-8')
    else:
        raise ValueError(f'unsupported kb file extension {suffix!r}; expected .yml, .yaml, or .json')

def _check_cf(val: Any, label: str):
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f'{label}: cf must be finite number, got {val!r}')
    if not (CF_MIN <= float(val) <= CF_MAX):
        raise ValueError(f'{label}: cf must be in [{CF_MIN}, {CF_MAX}], got {val!r}')

def validate_math_expr(node: dict[str, Any], primary_key: str, fallback_key: str, default_op: str, label: str):
    op = str(node.get(primary_key, node.get(fallback_key, default_op))).lower()
    if op not in MATH_OPS:
        raise ValueError(f'{label}: unknown op: {op!r}')

    offset_keys = [k for k in ('offset', 'intercept', 'bias', 'const') if k in node and exists(node[k])]
    if len(offset_keys) > 1:
        raise ValueError(f'{label}: conflicting offset aliases {offset_keys}; specify only one')
    for ok in offset_keys:
        ov = node[ok]
        if isinstance(ov, bool) or not isinstance(ov, (int, float)) or not math.isfinite(float(ov)):
            raise ValueError(f'{label}: {ok!r} must be a finite number, got {ov!r}')
    if 'scale' in node and exists(node['scale']):
        sv = node['scale']
        if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)):
            raise ValueError(f'{label}: "scale" must be a finite number, got {sv!r}')

    if op == 'linear':
        terms = node.get('terms')
        if not isinstance(terms, list) or not terms:
            raise ValueError(f'{label}: linear expression missing non-empty "terms" list')
        for idx, t in enumerate(terms):
            if not isinstance(t, dict) or not isinstance(t.get('var'), str) or not t['var'].strip():
                raise ValueError(f'{label}.terms[{idx}]: linear term must be a dict with non-empty "var"')
            w_keys = [k for k in ('coef', 'weight', 'factor') if k in t and exists(t[k])]
            if len(w_keys) > 1:
                raise ValueError(f'{label}.terms[{idx}]: conflicting weight aliases {w_keys}; specify only one')
            for wk in w_keys:
                wv = t[wk]
                if isinstance(wv, bool) or not isinstance(wv, (int, float)) or not math.isfinite(float(wv)):
                    raise ValueError(f'{label}.terms[{idx}]: {wk!r} must be a finite number, got {wv!r}')
    elif op in ('div', '/', 'ratio'):
        has_num = ('numerator' in node) or ('left' in node)
        has_den = ('denominator' in node) or ('right' in node)
        if not (has_num and has_den):
            raise ValueError(f'{label}: {op} requires numerator/denominator or left/right')
    elif op in ('sub', '-'):
        for req in ('left', 'right'):
            if req not in node:
                raise ValueError(f'{label}: missing {req!r}')
    elif op in ('pow', '**', '^'):
        has_b = ('base' in node) or ('left' in node)
        has_e = ('exponent' in node) or ('right' in node)
        if not (has_b and has_e):
            raise ValueError(f'{label}: pow requires base/exponent or left/right')
    elif op in ('add', '+', 'mul', '*', 'min', 'max'):
        if not node.get('vars') and not ('left' in node and 'right' in node):
            raise ValueError(f'{label}: {op} requires "vars" or ("left", "right")')
    elif op == 'clamp':
        if not any(k in node for k in ('var', 'arg', 'input', 'left')):
            raise ValueError(f'{label}: clamp missing argument')
        if not any(k in node for k in ('lo', 'min', 'hi', 'max')):
            raise ValueError(f'{label}: clamp requires at least one of lo/hi')
    elif op in ('piecewise', 'step'):
        if not any(k in node for k in ('var', 'arg', 'input', 'left')):
            raise ValueError(f'{label}: piecewise missing argument')
        cases = node.get('cases', [])
        if not cases:
            raise ValueError(f'{label}: piecewise missing non-empty "cases"')
        for i, c in enumerate(cases):
            cop = str(c.get('op', 'else')).lower()
            if cop not in PIECEWISE_OPS:
                raise ValueError(f'{label}.cases[{i}]: unknown op {cop!r}')
            if cop not in ('else', 'default') and ('value' not in c and 'threshold' not in c):
                raise ValueError(f'{label}.cases[{i}]: missing "value" or "threshold"')
            if not any(k in c for k in ('result', 'then', 'output', 'default', 'else')):
                raise ValueError(f'{label}.cases[{i}]: missing result')
    else:
        if not any(k in node for k in ('var', 'arg', 'input', 'left')):
            raise ValueError(f'{label}: {op} missing argument')

# evaluate a declarative math expression dict against numeric env (matches expert_engine.nim)

def eval_math_expr_py(node: dict[str, Any], env: dict[str, float]) -> float | None:
    op = str(node.get('op', node.get('kind', 'linear'))).lower()

    def _resolve(opd: Any) -> float | None:
        if isinstance(opd, (int, float)) and not isinstance(opd, bool):
            fv = float(opd)
            return fv if math.isfinite(fv) else None
        if isinstance(opd, str):
            v = env.get(opd)
            return float(v) if exists(v) and math.isfinite(float(v)) else None
        if isinstance(opd, dict):
            if 'value' in opd and exists(opd['value']) and not isinstance(opd['value'], bool):
                fv = float(opd['value'])
                return fv if math.isfinite(fv) else None
            if 'const' in opd and exists(opd['const']) and not isinstance(opd['const'], bool):
                fv = float(opd['const'])
                return fv if math.isfinite(fv) else None
            if isinstance(opd.get('var'), str):
                v = env.get(opd['var'])
                return float(v) if exists(v) and math.isfinite(float(v)) else None
        return None

    offset = 0.0
    for ok in ('offset', 'intercept', 'bias', 'const'):
        if ok in node and exists(node[ok]) and not isinstance(node[ok], bool):
            offset = float(node[ok])
            break
    scale = float(node['scale']) if ('scale' in node and exists(node['scale']) and not isinstance(node['scale'], bool)) else 1.0

    val: float
    if op == 'linear':
        acc = 0.0
        for t in node.get('terms') or ():
            rv = _resolve(t.get('var'))
            if not exists(rv):
                return None
            w = 1.0
            for wk in ('coef', 'weight', 'factor'):
                if wk in t and exists(t[wk]) and not isinstance(t[wk], bool):
                    w = float(t[wk])
                    break
            acc += w * rv
        val = scale * acc + offset
    elif op in ('add', '+'):
        opds = node.get('vars') or [node.get('left'), node.get('right')]
        acc = 0.0
        for o in opds:
            rv = _resolve(o)
            if not exists(rv):
                return None
            acc += rv
        val = scale * acc + offset
    elif op in ('sub', '-'):
        a, b = _resolve(node.get('left')), _resolve(node.get('right'))
        if not (exists(a) and exists(b)):
            return None
        val = scale * (a - b) + offset
    elif op in ('mul', '*'):
        opds = node.get('vars') or [node.get('left'), node.get('right')]
        acc = 1.0
        for o in opds:
            rv = _resolve(o)
            if not exists(rv):
                return None
            acc *= rv
        val = scale * acc + offset
    elif op in ('div', '/', 'ratio'):
        a = _resolve(node.get('numerator', node.get('left')))
        b = _resolve(node.get('denominator', node.get('right')))
        if not (exists(a) and exists(b)) or abs(b) <= CF_EPS:
            return None
        val = scale * (a / b) + offset
    elif op in ('pow', '**', '^'):
        a = _resolve(node.get('base', node.get('left')))
        b = _resolve(node.get('exponent', node.get('right')))
        if not (exists(a) and exists(b)):
            return None
        if (a < 0.0 and abs(b - round(b)) > CF_EPS) or (a == 0.0 and b <= 0.0):
            return None
        val = scale * math.pow(a, b) + offset
    elif op == 'min':
        opds = node.get('vars') or [node.get('left'), node.get('right')]
        vals = [_resolve(o) for o in opds]
        if not vals or any(not exists(x) for x in vals):
            return None
        val = min(vals)  # type: ignore[arg-type]
    elif op == 'max':
        opds = node.get('vars') or [node.get('left'), node.get('right')]
        vals = [_resolve(o) for o in opds]
        if not vals or any(not exists(x) for x in vals):
            return None
        val = max(vals)  # type: ignore[arg-type]
    elif op == 'clamp':
        a = _resolve(node.get('var', node.get('arg', node.get('input', node.get('left')))))
        if not exists(a):
            return None
        lo = _resolve(node.get('lo', node.get('min'))) if ('lo' in node or 'min' in node) else None
        hi = _resolve(node.get('hi', node.get('max'))) if ('hi' in node or 'max' in node) else None
        if ('lo' in node or 'min' in node) and not exists(lo):
            return None
        if ('hi' in node or 'max' in node) and not exists(hi):
            return None
        val = a
        if exists(lo):
            val = max(lo, val)
        if exists(hi):
            val = min(hi, val)
    elif op in ('piecewise', 'step'):
        a = _resolve(node.get('var', node.get('arg', node.get('input', node.get('left')))))
        if not exists(a):
            return None
        matched = None
        for c in node.get('cases') or ():
            cop = str(c.get('op', 'else')).lower()
            res_raw = c.get('result', c.get('then', c.get('output', c.get('default', c.get('else')))))
            if cop in ('else', 'default'):
                matched = _resolve(res_raw)
                break
            thr = _resolve(c.get('value', c.get('threshold')))
            if not exists(thr):
                return None
            if _eval_num_cmp(cop, a, thr):
                matched = _resolve(res_raw)
                break
        if not exists(matched) and 'default' in node:
            matched = _resolve(node['default'])
        if not exists(matched):
            return None
        val = matched
    else:
        a = _resolve(node.get('var', node.get('arg', node.get('input', node.get('left')))))
        if not exists(a):
            return None
        if op in ('ln', 'log'):
            if a <= 0.0:
                return None
            val = scale * math.log(a) + offset
        elif op == 'log10':
            if a <= 0.0:
                return None
            val = scale * math.log10(a) + offset
        elif op == 'exp':
            val = scale * math.exp(a) + offset
        elif op == 'sqrt':
            if a < 0.0:
                return None
            val = scale * math.sqrt(a) + offset
        elif op == 'abs':
            val = scale * abs(a) + offset
        elif op == 'floor':
            val = scale * math.floor(a) + offset
        elif op == 'ceil':
            val = scale * math.ceil(a) + offset
        elif op == 'round':
            val = scale * round(a) + offset
        else:
            return None

    return val if math.isfinite(val) else None

def validate_unit_specs(units: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not exists(units):
        return {}
    if not isinstance(units, dict):
        raise ValueError('units must be a dict mapping measurement key -> unit spec')
    out: dict[str, dict[str, Any]] = {}
    for key, spec in units.items():
        if isinstance(spec, str):
            spec = dict(canonical = spec)
        if not isinstance(spec, dict):
            raise ValueError(f'unit spec for {key!r} must be a dict or canonical unit string')
        canon = spec.get('canonical') or spec.get('unit')
        if not canon:
            raise ValueError(f'unit spec for {key!r} missing "canonical" unit')
        analyte = spec.get('analyte')
        if exists(analyte) and analyte.strip().lower() not in ANALYTE_UNITS:
            raise ValueError(f'unit spec for {key!r} references unknown analyte {analyte!r}')
        out[key] = dict(spec, canonical = canon)
    return out

def validate_temporal_specs(specs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not exists(specs):
        return []
    if not isinstance(specs, list):
        raise ValueError('temporal specs must be a list')
    seen: set[str] = set()
    for i, s in enumerate(specs):
        if not isinstance(s, dict) or not s.get('id'):
            raise ValueError(f'temporal spec[{i}] missing "id"')
        sid = s['id']
        if sid in seen:
            raise ValueError(f'duplicate temporal feature id: {sid!r}')
        seen.add(sid)
        op = str(s.get('op', s.get('kind', 'delta'))).lower()
        if op not in TEMPORAL_OPS:
            raise ValueError(f'temporal feature {sid!r} unknown op: {op!r}')
        if op in ('event_within', 'time_since'):
            if op == 'time_since' and ('from_event' in s or 'to_event' in s):
                if not ('from_event' in s and 'to_event' in s):
                    raise ValueError(f'temporal feature {sid!r} time_since requires both from_event and to_event')
            elif 'event' not in s:
                raise ValueError(f'temporal feature {sid!r} missing "event"')
        else:
            if 'series' not in s:
                raise ValueError(f'temporal feature {sid!r} missing "series"')
        if op in ('sustained_duration', 'consecutive_count'):
            cmp_op = str(s.get('cmp_op', s.get('predicate_op', 'lt'))).lower()
            if cmp_op not in NUMERIC_CMP_OPS:
                raise ValueError(f'temporal feature {sid!r} unknown cmp_op: {cmp_op!r}')
            if 'threshold' not in s and 'value' not in s:
                raise ValueError(f'temporal feature {sid!r} missing "threshold"')
    return specs

def _iter_keyed(container: Any):
    if isinstance(container, dict):
        for k, v in container.items():
            yield (v.get('id', k) if isinstance(v, dict) else k), (v if isinstance(v, dict) else {})
    elif isinstance(container, list):
        for v in container:
            yield v['id'], v

def validate_backward_kb(kb: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(kb, dict):
        raise ValueError('backward kb must be a dict')

    params = kb.get('parameters', [])
    param_map: dict[str, dict[str, Any]] = {}
    for p in params:
        ctx = p.get('context', p.get('context_name', 'root'))
        key = f"{ctx}.{p['name']}"
        param_map[key] = p

    if param_map:
        for c in kb.get('contexts', []):
            cname = c['name']
            for field_name in ('initial_data', 'goals'):
                for pname in c.get(field_name, []):
                    key = f'{cname}.{pname}'
                    if key not in param_map:
                        raise ValueError(f'backward context {cname!r} {field_name} references undeclared parameter {key!r}')

    rules = kb.get('rules', [])
    if not isinstance(rules, list):
        raise ValueError('backward kb.rules must be a list')

    seen_ids: set[str] = set()
    for i, r in enumerate(rules):
        rid = r.get('id', f'rule[{i}]')
        if rid in seen_ids:
            raise ValueError(f'duplicate backward rule id: {rid!r}')
        seen_ids.add(rid)

        if 'cf' in r:
            _check_cf(r['cf'], rid)

        premises = r.get('premises', [])
        conclusions = r.get('conclusions', [])
        if not premises:
            raise ValueError(f'backward rule {rid} must define at least one premise')
        if not conclusions:
            raise ValueError(f'backward rule {rid} must define at least one conclusion')

        for pr in premises:
            if 'param' not in pr:
                raise ValueError(f'backward rule {rid} premise missing "param"')
            op = pr.get('op', '==')
            if op not in BACKWARD_OPS:
                raise ValueError(f'backward rule {rid} unknown premise op: {op!r}')
            key = f"{pr.get('context', 'root')}.{pr['param']}"
            if param_map and key not in param_map:
                raise ValueError(f'backward rule {rid} premise references undeclared parameter {key!r}')
            if op in ('in', 'not_in'):
                vals = pr.get('values', pr.get('value') if isinstance(pr.get('value'), list) else [])
                if not vals:
                    raise ValueError(f'backward rule {rid} premise {key!r} with op {op!r} requires non-empty values')
            if key in param_map and param_map[key].get('valid'):
                valids = {str(v) for v in param_map[key]['valid']}
                if op in ('==', 'eq', '!=', 'ne') and str(pr.get('value')) not in valids:
                    raise ValueError(f'backward rule {rid} premise {key!r} value {pr.get("value")!r} not in valid values {sorted(valids)}')
                if op in ('in', 'not_in'):
                    vals = pr.get('values', pr.get('value') if isinstance(pr.get('value'), list) else [])
                    for iv in vals:
                        if str(iv) not in valids:
                            raise ValueError(f'backward rule {rid} premise {key!r} value {iv!r} not in valid values {sorted(valids)}')

        for co in conclusions:
            if 'param' not in co or 'value' not in co:
                raise ValueError(f'backward rule {rid} conclusion missing "param" or "value"')
            key = f"{co.get('context', 'root')}.{co['param']}"
            if param_map and key not in param_map:
                raise ValueError(f'backward rule {rid} conclusion references undeclared parameter {key!r}')
            if key in param_map and param_map[key].get('valid'):
                valids = {str(v) for v in param_map[key]['valid']}
                if str(co['value']) not in valids:
                    raise ValueError(f'backward rule {rid} conclusion {key!r} value {co["value"]!r} not in valid values {sorted(valids)}')

    if 'units' in kb:
        validate_unit_specs(kb['units'])
    if 'temporal' in kb:
        validate_temporal_specs(kb['temporal'])

    return kb

def validate_hypothesis_kb(kb: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(kb, dict):
        raise ValueError('hypothesis kb must be a dict')

    finding_ids: set[str] = set()
    finding_items: list[tuple[str, dict[str, Any]]] = []
    for fid, f in _iter_keyed(kb.get('findings', {})):
        if fid in finding_ids:
            raise ValueError(f'duplicate finding id: {fid!r}')
        finding_ids.add(fid)
        finding_items.append((fid, f))

    for fid, f in finding_items:
        for rel in ('implies', 'excludes', 'requires'):
            for tid in f.get(rel) or ():
                if tid not in finding_ids:
                    raise ValueError(f'finding {fid!r} {rel} unknown finding {tid!r}')
                if tid == fid:
                    raise ValueError(f'finding {fid!r} cannot {rel} itself')

    seen_metrics: set[str] = set()
    for m in kb.get('computed_metrics', []):
        mid = m.get('id')
        if not mid:
            raise ValueError('computed_metric missing "id"')
        if mid in seen_metrics:
            raise ValueError(f'duplicate computed_metric id: {mid!r}')
        seen_metrics.add(mid)
        validate_math_expr(m, 'kind', 'op', 'linear', f'computed_metric {mid!r}')

    hyp_ids: set[str] = set()
    hyp_items: list[tuple[str, dict[str, Any]]] = []
    for hid, h in _iter_keyed(kb.get('hypotheses', {})):
        if hid in hyp_ids:
            raise ValueError(f'duplicate hypothesis id: {hid!r}')
        hyp_ids.add(hid)
        hyp_items.append((hid, h))

    for hid, h in hyp_items:
        for pe in h.get('profile') or ():
            fid = pe.get('finding_id')
            if fid not in finding_ids:
                raise ValueError(f'hypothesis {hid!r} profile references unknown finding {fid!r}')
        for lnk in h.get('links') or ():
            tid = lnk.get('target_id')
            if tid not in hyp_ids:
                raise ValueError(f'hypothesis {hid!r} link references unknown hypothesis {tid!r}')
            if tid == hid:
                raise ValueError(f'hypothesis {hid!r} cannot link to itself')
        for tid in h.get('supersedes') or ():
            if tid not in hyp_ids:
                raise ValueError(f'hypothesis {hid!r} supersedes unknown hypothesis {tid!r}')
            if tid == hid:
                raise ValueError(f'hypothesis {hid!r} cannot supersede itself')
        def _validate_res_item(rc: dict[str, Any]):
            if not isinstance(rc, dict):
                raise ValueError(f'hypothesis {hid!r} resolution_condition must be a dict')
            if 'any_of' in rc:
                sub = rc['any_of']
                if not isinstance(sub, list) or not sub:
                    raise ValueError(f'hypothesis {hid!r} resolution_condition any_of must be a non-empty list')
                for item in sub:
                    _validate_res_item(item)
                return
            if 'all_of' in rc:
                sub = rc['all_of']
                if not isinstance(sub, list) or not sub:
                    raise ValueError(f'hypothesis {hid!r} resolution_condition all_of must be a non-empty list')
                for item in sub:
                    _validate_res_item(item)
                return
            if 'finding_id' not in rc:
                raise ValueError(f'hypothesis {hid!r} resolution_condition missing "finding_id"')
            op = str(rc.get('op', 'present')).lower()
            if op not in HYPOTHESIS_OPS:
                raise ValueError(f'hypothesis {hid!r} resolution_condition unknown op: {op!r}')
            if op in ('present', 'absent', 'not_present', 'neg'):
                if rc['finding_id'] not in finding_ids:
                    raise ValueError(f'hypothesis {hid!r} resolution_condition references unknown finding {rc["finding_id"]!r}')
            else:
                rval = rc.get('value')
                if not isinstance(rval, (int, float)) or isinstance(rval, bool) or not math.isfinite(float(rval)):
                    raise ValueError(f'hypothesis {hid!r} resolution_condition on {rc["finding_id"]!r} requires finite numeric "value"')

        res_conds = h.get('resolution_conditions') or ()
        res_min = int(h.get('resolution_min_match', 0) or 0)
        if res_min < 0 or (res_conds and res_min > len(res_conds)):
            raise ValueError(f'hypothesis {hid!r} resolution_min_match ({res_min}) out of range [0, {len(res_conds)}]')
        for rc in res_conds:
            _validate_res_item(rc)

    rules = kb.get('rules', [])
    if not isinstance(rules, list):
        raise ValueError('hypothesis kb.rules must be a list')

    seen_rules: set[str] = set()
    for i, r in enumerate(rules):
        rid = r.get('id')
        if not rid:
            raise ValueError(f'hypothesis rule[{i}] missing "id"')
        if rid in seen_rules:
            raise ValueError(f'duplicate hypothesis rule id: {rid!r}')
        seen_rules.add(rid)
        if 'cf' in r:
            _check_cf(r['cf'], rid)

        raw_conds = r.get('conditions')
        raw_any = r.get('any_conditions')
        if exists(raw_conds) and not isinstance(raw_conds, list):
            raise ValueError(f'hypothesis rule {rid} "conditions" must be a list')
        if exists(raw_any) and not isinstance(raw_any, list):
            raise ValueError(f'hypothesis rule {rid} "any_conditions" must be a list')
        conds = raw_conds or []
        any_conds = raw_any or []
        if not conds and not any_conds:
            raise ValueError(f'hypothesis rule {rid} must define at least one condition or any_condition')
        min_match = int(r.get('min_match', 0) or 0)
        if min_match < 0 or min_match > len(conds):
            raise ValueError(f'hypothesis rule {rid} min_match ({min_match}) out of range for condition count ({len(conds)})')

        for c in (*conds, *any_conds):
            if 'finding_id' not in c:
                raise ValueError(f'hypothesis rule {rid} condition missing "finding_id"')
            op = str(c.get('op', 'present')).lower()
            if op not in HYPOTHESIS_OPS:
                raise ValueError(f'hypothesis rule {rid} unknown condition op: {op!r}')
            if op in ('present', 'absent', 'not_present', 'neg'):
                if c['finding_id'] not in finding_ids:
                    raise ValueError(f'hypothesis rule {rid} condition references unknown finding {c["finding_id"]!r}')
            else:
                if 'value' not in c or not exists(c['value']) or isinstance(c['value'], bool):
                    raise ValueError(f'hypothesis rule {rid} numeric condition {op!r} missing numeric "value"')
                try:
                    fv = float(c['value'])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'hypothesis rule {rid} numeric condition value not numeric: {c["value"]!r}') from exc
                if not math.isfinite(fv):
                    raise ValueError(f'hypothesis rule {rid} numeric condition value must be finite: {c["value"]!r}')

        df = r.get('derive_finding')
        if exists(df) and df not in finding_ids:
            raise ValueError(f'hypothesis rule {rid} derive_finding references unknown finding {df!r}')
        th = r.get('target_hypothesis_id')
        if exists(th) and th not in hyp_ids:
            raise ValueError(f'hypothesis rule {rid} target_hypothesis_id references unknown hypothesis {th!r}')

    if 'config' in kb and exists(kb['config']) and not isinstance(kb['config'], dict):
        raise ValueError('hypothesis kb.config must be a dict')
    if 'units' in kb:
        validate_unit_specs(kb['units'])
    if 'temporal' in kb:
        validate_temporal_specs(kb['temporal'])

    return kb

def validate_reactive_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError('reactive spec must be a dict')

    seen_binds: set[str] = set()
    for b in spec.get('binds', []):
        if 'name' not in b:
            raise ValueError("reactive bind missing 'name'")
        bname = b['name']
        if bname in seen_binds:
            raise ValueError(f'duplicate reactive bind name: {bname!r}')
        seen_binds.add(bname)
        validate_math_expr(b, 'op', 'kind', 'div', f'reactive bind {bname}')

    seen_rules: set[str] = set()
    for i, r in enumerate(spec.get('rules', [])):
        rid = r.get('id')
        if not rid:
            raise ValueError(f'reactive rule[{i}] missing "id"')
        if rid in seen_rules:
            raise ValueError(f'duplicate reactive rule id: {rid!r}')
        seen_rules.add(rid)
        raw_rc = r.get('conditions')
        raw_rany = r.get('any_conditions')
        if exists(raw_rc) and not isinstance(raw_rc, list):
            raise ValueError(f'reactive rule {rid} "conditions" must be a list')
        if exists(raw_rany) and not isinstance(raw_rany, list):
            raise ValueError(f'reactive rule {rid} "any_conditions" must be a list')
        all_conds = (*(raw_rc or ()), *(raw_rany or ()))
        if not all_conds:
            raise ValueError(f'reactive rule {rid} must define at least one condition or any_condition')
        for c in all_conds:
            op = str(c.get('op', 'present')).lower()
            if op not in REACTIVE_OPS:
                raise ValueError(f'reactive rule {rid} unknown condition op: {op!r}')
            if op == 'ncc':
                if not c.get('keys'):
                    raise ValueError(f'reactive rule {rid} ncc condition missing "keys"')
            elif 'key' not in c:
                raise ValueError(f'reactive rule {rid} condition missing "key"')
            if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='):
                if 'value' not in c or not exists(c['value']) or isinstance(c['value'], bool):
                    raise ValueError(f'reactive rule {rid} numeric condition {op!r} missing "value"')
                try:
                    fv = float(c['value'])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'reactive rule {rid} numeric condition value not numeric: {c["value"]!r}') from exc
                if not math.isfinite(fv):
                    raise ValueError(f'reactive rule {rid} numeric condition value must be finite: {c["value"]!r}')
            elif op in ('eq', '=='):
                if 'value' not in c or not exists(c['value']):
                    raise ValueError(f'reactive rule {rid} equality condition missing "value"')
        for list_field in ('outputs', 'alerts', 'assert_facts', 'supersedes'):
            if list_field in r and exists(r[list_field]) and not isinstance(r[list_field], list):
                raise ValueError(f'reactive rule {rid} field {list_field!r} must be a list, got {type(r[list_field]).__name__}')
        for af in r.get('assert_facts') or ():
            if not (isinstance(af, str) or (isinstance(af, dict) and 'key' in af)):
                raise ValueError(f'reactive rule {rid} assert_facts entry must be a string or dict with "key", got {af!r}')
        for o in r.get('outputs') or ():
            if not (isinstance(o, str) or (isinstance(o, dict) and 'name' in o)):
                raise ValueError(f'reactive rule {rid} output entry must be a string or dict with "name", got {o!r}')

    indeg: dict[str, int] = {rid: 0 for rid in seen_rules}
    sup_adj: dict[str, list[str]] = {rid: [] for rid in seen_rules}
    for r in spec.get('rules', []):
        rid = r['id']
        for sid in r.get('supersedes') or ():
            if sid == rid:
                raise ValueError(f'reactive rule {rid} cannot supersede itself')
            if sid not in seen_rules:
                raise ValueError(f'reactive rule {rid} supersedes unknown rule {sid!r}')
            sup_adj[rid].append(sid)
            indeg[sid] += 1
    queue = [rid for rid, deg in indeg.items() if deg == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in sup_adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if visited != len(seen_rules):
        cyc = sorted(rid for rid, deg in indeg.items() if deg > 0)
        raise ValueError(f'reactive rules contain a supersedes cycle involving: {cyc}')

    if 'units' in spec:
        validate_unit_specs(spec['units'])
    if 'temporal' in spec:
        validate_temporal_specs(spec['temporal'])

    return spec

def resolve_spec(spec_or_path: dict[str, Any] | str | Path, validator) -> dict[str, Any]:
    data = load_kb(spec_or_path) if isinstance(spec_or_path, (str, Path)) else spec_or_path
    return validator(data)

# kb builders

def param(
    context: str,
    name: str,
    kind: str = 'string',
    *,
    ask_first: bool | None = None,
    askable: bool | None = None,
    cost: int | None = None,
    question: str | None = None,
    valid: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name,
        context = context,
        kind = kind,
        ask_first = ask_first,
        askable = askable,
        cost = cost,
        question = question,
        valid = list(valid) if exists(valid) else None,
    )

def prem(context: str, name: str, op: str, value: Any) -> dict[str, Any]:
    if op in ('in', 'not_in'):
        return dict(context = context, param = name, op = op, values = list(value))
    return dict(context = context, param = name, op = op, value = value)

def concl(context: str, name: str, value: Any) -> dict[str, Any]:
    return dict(context = context, param = name, value = value)

def backward_rule(
    rule_id: str,
    cf: float,
    premises: list[dict[str, Any]],
    conclusions: list[dict[str, Any]],
    *,
    name: str | None = None,
    rationale: str = '',
    citation: str = '',
    quote: str = '',
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id,
        name = name if exists(name) and name != rule_id else None,
        cf = cf,
        premises = premises,
        conclusions = conclusions,
        rationale = rationale,
        citation = citation,
        quote = quote,
        source = source,
    )

def finding(
    name: str = '',
    *,
    category: str = 'finding',
    import_level: int = DEFAULT_FINDING_IMPORT,
    cost: int = DEFAULT_FINDING_COST,
    derived_only: bool = False,
    predisposing: bool = False,
    evidence_group: str = '',
    implies: list[str] | tuple[str, ...] | None = None,
    excludes: list[str] | tuple[str, ...] | None = None,
    requires: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name,
        category = category,
        import_level = import_level,
        cost = cost,
        derived_only = True if derived_only else None,
        predisposing = True if predisposing else None,
        evidence_group = evidence_group,
        implies = list(implies) if exists(implies) else None,
        excludes = list(excludes) if exists(excludes) else None,
        requires = list(requires) if exists(requires) else None,
    )

def profile_entry(finding_id: str, evoking: int, frequency: int) -> dict[str, Any]:
    return dict(finding_id = finding_id, evoking = evoking, frequency = frequency)

def causal_link(
    target_id: str,
    kind: str = 'predisposes',
    bonus: float = DEFAULT_LINK_BONUS,
    *,
    reverse_bonus: float | None = None,
) -> dict[str, Any]:
    return compact_dict(target_id = target_id, kind = kind, bonus = bonus, reverse_bonus = reverse_bonus)

def hypothesis(
    name: str,
    profile: list[dict[str, Any]],
    *,
    category: str = 'general',
    critical: bool = False,
    require_rule: bool = False,
    persist_until_resolved: bool = False,
    resolution_conditions: list[dict[str, Any]] | None = None,
    resolution_min_match: int = 0,
    links: list[dict[str, Any]] | None = None,
    suggestions: list[str] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name,
        category = category,
        critical = True if critical else None,
        require_rule = True if require_rule else None,
        persist_until_resolved = True if persist_until_resolved else None,
        resolution_conditions = resolution_conditions or None,
        resolution_min_match = resolution_min_match if resolution_min_match > 0 else None,
        profile = profile,
        links = links or None,
        suggestions = suggestions,
    )

def cond(finding_id: str, op: str = 'present', value: float | None = None) -> dict[str, Any]:
    return compact_dict(finding_id = finding_id, op = op, value = value)

def forward_rule(
    rule_id: str,
    conditions: list[dict[str, Any]] | None = None,
    *,
    any_conditions: list[dict[str, Any]] | None = None,
    cf: float = CF_MAX,
    derive: str | None = None,
    target: str | None = None,
    min_match: int = 0,
    conclude: bool = False,
    name: str | None = None,
    evidence_group: str = '',
    alert_level: str = 'none',
    recommendation: str = '',
    rationale: str = '',
    citation: str = '',
    quote: str = '',
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id,
        name = name,
        conditions = conditions or None,
        any_conditions = any_conditions or None,
        cf = cf,
        min_match = min_match if min_match > 0 else None,
        conclude = True if conclude else None,
        derive_finding = derive,
        target_hypothesis_id = target,
        evidence_group = evidence_group,
        alert_level = alert_level if alert_level != 'none' else None,
        recommendation = recommendation,
        rationale = rationale,
        citation = citation,
        quote = quote,
        source = source,
    )

def reactive_cond(key: str, op: str = 'present', value: float | str | None = None) -> dict[str, Any]:
    return compact_dict(key = key, op = op, value = value)

def ncc(*keys: str) -> dict[str, Any]:
    return dict(op = 'ncc', keys = list(keys))

def reactive_rule(
    rule_id: str,
    *,
    conditions: list[dict[str, Any]] | None = None,
    any_conditions: list[dict[str, Any]] | None = None,
    assert_facts: list[str | dict[str, Any]] | None = None,
    alerts: list[str] | None = None,
    outputs: list[dict[str, Any] | str] | None = None,
    supersedes: list[str] | None = None,
    salience: int = 0,
    citation: str = '',
    quote: str = '',
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id,
        salience = salience if salience else None,
        conditions = conditions,
        any_conditions = any_conditions,
        assert_facts = assert_facts,
        alerts = alerts,
        outputs = outputs,
        supersedes = supersedes,
        citation = citation,
        quote = quote,
        source = source,
    )

def temporal_feature(
    feature_id: str,
    op: str,
    *,
    series: str | None = None,
    event: str | None = None,
    from_event: str | None = None,
    to_event: str | None = None,
    ref_event: str | None = None,
    window_hours: float | None = None,
    baseline: str | None = None,
    cmp_op: str | None = None,
    threshold: float | None = None,
    per_hours: float | None = None,
    min_samples: int | None = None,
    direction: str | None = None,
    derive_finding: str | None = None,
    assert_fact: str | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = feature_id,
        op = op,
        series = series,
        event = event,
        from_event = from_event,
        to_event = to_event,
        ref_event = ref_event,
        window_hours = window_hours,
        baseline = baseline,
        cmp_op = cmp_op,
        threshold = threshold,
        per_hours = per_hours,
        min_samples = min_samples,
        direction = direction,
        derive_finding = derive_finding,
        assert_fact = assert_fact,
    )

# explanations

def proof_for(how_trace: list[dict[str, Any]], target: str | None = None) -> list[dict[str, Any]]:
    if not exists(target):
        return list(how_trace)

    by_target: dict[str, list[int]] = {}
    for idx, step in enumerate(how_trace):
        by_target.setdefault(step['target'], []).append(idx)

    needed: set[int] = set()
    stack = [target]
    seen_targets: set[str] = set()

    while stack:
        cur = stack.pop()
        if cur in seen_targets:
            continue
        seen_targets.add(cur)
        for idx in by_target.get(cur, ()):
            needed.add(idx)
            for p in how_trace[idx].get('premises', ()):
                if p['key'] in by_target:
                    stack.append(p['key'])

    return [step for idx, step in enumerate(how_trace) if idx in needed]

def format_why_chain(question: dict[str, Any] | None, *, start_depth: int = DEFAULT_START_DEPTH) -> str:
    if not exists(question):
        return 'Consultation concluded; no pending question.'

    lines = [f"Asking {question['key']}: {question['question']}"]
    for depth, frame in enumerate(reversed(question.get('why_chain', ())), start = start_depth):
        rid = frame['rule_id']
        rname = frame.get('rule_name', rid)
        label = f'{rid} ({rname})' if rname and rname != rid else rid
        lines.append(f"  {depth}. to evaluate {label} for {frame['goal']}")
    return '\n'.join(lines)

def format_blocked_goals(blocked_goals: dict[str, list[dict[str, Any]]], target: str | None = None) -> str:
    keys = [target] if exists(target) else sorted(blocked_goals)
    lines = []
    for key in keys:
        entries = blocked_goals.get(key, ())
        if not entries:
            continue
        lines.append(f'No rules derived {key} (blocked by pending/unknown inputs):')
        for e in entries:
            miss = ', '.join(e.get('missing_inputs', ()))
            via = ', '.join(e.get('blocked_premises', ()))
            val = e.get('candidate_value', '')
            lines.append(f"  - {e['rule_id']} -> {val}: waiting on {miss} (via {via})")
    return '\n'.join(lines)

def format_how_trace(
    how_trace: list[dict[str, Any]],
    target: str | None = None,
    *,
    blocked_goals: dict[str, list[dict[str, Any]]] | None = None,
    default_hop: int = DEFAULT_HOP,
) -> str:
    steps = proof_for(how_trace, target)
    if not steps:
        if exists(blocked_goals):
            blocked_msg = format_blocked_goals(blocked_goals, target)
            if blocked_msg:
                return blocked_msg
        return f'No rules derived {target}.' if exists(target) else 'No rules fired.'

    lines = []
    for step in steps:
        prems = ', '.join(f"{p['key']} (cf={p['cf']})" for p in step.get('premises', ()))
        lines.append(
            f"[hop {step.get('hop', default_hop)}] {step['rule_id']}: {step['target']}={step['value']} "
            f"(prem_cf={step['premise_cf']}, rule_cf={step['rule_cf']} -> combined_cf={step['combined_cf']}) "
            f'<- {prems}'
        )
    return '\n'.join(lines)

def format_backward_chain(node: dict[str, Any], indent: int = 0, *, indent_spaces: int = DEFAULT_INDENT_SPACES) -> str:
    pad = ' ' * (indent * indent_spaces)
    via = f" via {node['via_rule']}" if node.get('via_rule') else ''
    polarity = f" [rule_out, cf={node['rule_cf']}]" if node.get('rule_out') else ''
    kind = node.get('goal_kind', 'unknown')
    suffix = ' -> (see above)' if kind == 'ref' else ''
    lines = [f"{pad}- {node['goal']} [{kind}]{via}{polarity}{suffix}"]
    for sub in node.get('subgoals', ()):
        lines.append(format_backward_chain(sub, indent + 1, indent_spaces = indent_spaces))
    return '\n'.join(lines)

# backward chaining engine

class BackwardEngine:
    def __init__(self, kb: dict[str, Any] | str | Path):
        self._core = get_nim_core()
        self.kb = resolve_spec(kb, validate_backward_kb)
        self._handle = int(self._core.create_backward_engine(json.dumps(self.kb)))

    @classmethod
    def from_file(cls, path: str | Path) -> 'BackwardEngine':
        return cls(load_kb(path))

    def reload(self, kb: dict[str, Any] | str | Path):
        self.kb = resolve_spec(kb, validate_backward_kb)
        self._core.reload_backward_engine(self._handle, json.dumps(self.kb))

    def consult(
        self,
        facts: dict[str, Any] | None = None,
        *,
        goals: list[str] | tuple[str, ...] | None = None,
        interactive: bool = False,
        measurement_units: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        unit_specs = validate_unit_specs(self.kb.get('units'))
        norm_facts, _ = normalize_backward_facts(facts, unit_specs = unit_specs, measurement_units = measurement_units)
        raw = self._core.backward_consult_json(
            self._handle,
            json.dumps(norm_facts),
            json.dumps(list(default(goals, ()))),
            bool(interactive),
        )
        return json.loads(raw)

    def start_session(
        self,
        initial_facts: dict[str, Any] | None = None,
        *,
        goals: list[str] | tuple[str, ...] | None = None,
        measurement_units: dict[str, str] | None = None,
    ) -> 'BackwardSession':
        return BackwardSession(self, initial_facts = initial_facts, goals = goals, measurement_units = measurement_units)

    def kb_fingerprint(self) -> str:
        return kb_fingerprint(self.kb)

    def explain_how(self, result: dict[str, Any], target: str | None = None) -> str:
        return format_how_trace(result.get('how_trace', []), target, blocked_goals = result.get('blocked_goals'))

def _canonical_unit_for(key: str, unit_specs: dict[str, dict[str, Any]] | None) -> str | None:
    if not unit_specs:
        return None
    spec = unit_specs.get(key) or (unit_specs.get(key.split('.', 1)[1]) if '.' in key else None)
    if isinstance(spec, dict):
        return spec.get('canonical') or spec.get('unit')
    return None

def _stamp_raw_measurement(
    key: str,
    raw: Any,
    *,
    unit_specs: dict[str, dict[str, Any]] | None,
    measurement_units: dict[str, str] | None,
) -> dict[str, Any]:
    m_units = default(measurement_units, {})
    if isinstance(raw, dict) and 'value' in raw:
        val = float(raw['value'])
        unit = raw.get('unit') or m_units.get(key) or _canonical_unit_for(key, unit_specs)
        out = dict(value = val, unit = unit) if exists(unit) else dict(value = val)
        for meta_k in ('quality', 'specimen_id', 'source'):
            if exists(raw.get(meta_k)):
                out[meta_k] = raw[meta_k]
        return out
    val = float(raw)
    unit = m_units.get(key) or _canonical_unit_for(key, unit_specs)
    return dict(value = val, unit = unit) if exists(unit) else dict(value = val)

def _stamp_raw_backward_fact(
    key: str,
    raw: Any,
    *,
    unit_specs: dict[str, dict[str, Any]] | None,
    measurement_units: dict[str, str] | None,
) -> Any:
    m_units = default(measurement_units, {})
    bare = key.split('.', 1)[1] if '.' in key else key
    if isinstance(raw, dict) and 'value' in raw:
        val = raw['value']
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            unit = raw.get('unit') or m_units.get(key) or m_units.get(bare) or _canonical_unit_for(key, unit_specs)
            out = dict(value = float(val))
            if exists(unit):
                out['unit'] = unit
            if exists(raw.get('cf')):
                out['cf'] = float(raw['cf'])
            return out
        return copy.deepcopy(raw)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        unit = m_units.get(key) or m_units.get(bare) or _canonical_unit_for(key, unit_specs)
        if exists(unit):
            return dict(value = float(raw), unit = unit)
    return copy.deepcopy(raw)

def _re_normalize_raw_measurements(
    raw_measurements: dict[str, dict[str, Any]],
    fallback_measurements: dict[str, float],
    unit_specs: dict[str, dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    to_norm: dict[str, Any] = {}
    out: dict[str, float] = {}
    for k, entry in raw_measurements.items():
        if isinstance(entry, dict) and 'value' in entry:
            if 'unit' in entry and k in unit_specs:
                to_norm[k] = entry
            elif 'unit' in entry:
                out[k] = float(fallback_measurements.get(k, entry['value']))
            else:
                out[k] = float(entry['value'])
        else:
            out[k] = float(entry)
    normed, conv = normalize_measurements(to_norm, unit_specs = unit_specs)
    out.update(normed)
    return out, conv

def _re_normalize_raw_backward_facts(
    raw_facts: dict[str, Any],
    fallback_facts: dict[str, Any],
    unit_specs: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    to_norm: dict[str, Any] = {}
    out: dict[str, Any] = {}
    for k, entry in raw_facts.items():
        bare = k.split('.', 1)[1] if '.' in k else k
        if isinstance(entry, dict) and 'value' in entry and 'unit' in entry:
            if k in unit_specs or bare in unit_specs:
                to_norm[k] = entry
            elif k in fallback_facts:
                out[k] = copy.deepcopy(fallback_facts[k])
            else:
                out[k] = dict(value = entry['value'], cf = entry['cf']) if 'cf' in entry else entry['value']
        else:
            out[k] = copy.deepcopy(entry)
    normed, conv = normalize_backward_facts(to_norm, unit_specs = unit_specs)
    out.update(normed)
    return out, conv

class BackwardSession:
    def __init__(
        self,
        engine: BackwardEngine,
        *,
        initial_facts: dict[str, Any] | None = None,
        goals: list[str] | tuple[str, ...] | None = None,
        measurement_units: dict[str, str] | None = None,
    ):
        self.engine = engine
        self.goals = tuple(default(goals, ()))
        self.measurement_units: dict[str, str] = dict(default(measurement_units, {}))
        unit_specs = validate_unit_specs(self.engine.kb.get('units'))
        init_raw = dict(default(initial_facts, {}))
        self.raw_facts: dict[str, Any] = {
            k: _stamp_raw_backward_fact(k, v, unit_specs = unit_specs, measurement_units = self.measurement_units)
            for k, v in init_raw.items()
        }
        self.facts, _ = normalize_backward_facts(
            init_raw,
            unit_specs = unit_specs,
            measurement_units = self.measurement_units or None,
        )
        self.last_result = self.engine.consult(
            self.facts,
            goals = self.goals,
            interactive = True,
        )

    @property
    def is_concluded(self) -> bool:
        return self.last_result['status'] in ('concluded', 'undetermined')

    @property
    def has_conclusions(self) -> bool:
        return self.last_result['status'] == 'concluded'

    def next_question(self) -> dict[str, Any] | None:
        return self.last_result.get('next_question')

    def why(self) -> list[dict[str, Any]]:
        q = self.next_question()
        return list(q.get('why_chain', [])) if exists(q) else []

    def explain_why(self) -> str:
        return format_why_chain(self.next_question())

    def how(self, target: str | None = None) -> list[dict[str, Any]]:
        return proof_for(self.last_result.get('how_trace', []), target)

    def explain_how(self, target: str | None = None) -> str:
        return format_how_trace(self.last_result.get('how_trace', []), target, blocked_goals = self.last_result.get('blocked_goals'))

    def blocked_goals(self) -> dict[str, list[dict[str, Any]]]:
        return dict(self.last_result.get('blocked_goals', {}))

    def findings(self) -> dict[str, list[dict[str, Any]]]:
        return dict(self.last_result.get('goal_findings', {}))

    def answer(self, key: str, value: Any, *, cf: float = CF_MAX, unit: str | None = None) -> dict[str, Any]:
        unit_specs = validate_unit_specs(self.engine.kb.get('units'))
        if not exists(value) or (isinstance(value, str) and value.strip().lower() == 'unknown'):
            raw_entry: Any = None
        elif exists(unit):
            raw_entry = dict(value = value, unit = unit)
            if cf != CF_MAX:
                raw_entry['cf'] = float(cf)
        elif cf != CF_MAX:
            if isinstance(value, dict) and 'value' in value:
                raw_entry = {**value, 'cf': float(cf)}
            else:
                raw_entry = dict(value = value, cf = float(cf))
        else:
            raw_entry = value

        self.raw_facts[key] = _stamp_raw_backward_fact(
            key,
            raw_entry,
            unit_specs = unit_specs,
            measurement_units = self.measurement_units,
        )
        norm_one, _ = normalize_backward_facts(
            {key: raw_entry},
            unit_specs = unit_specs,
            measurement_units = self.measurement_units or None,
        )
        self.facts[key] = norm_one[key]

        self.last_result = self.engine.consult(
            self.facts,
            goals = self.goals,
            interactive = True,
        )
        return self.last_result

    def retract_fact(self, key: str) -> dict[str, Any]:
        self.facts.pop(key, None)
        self.raw_facts.pop(key, None)
        self.last_result = self.engine.consult(
            self.facts,
            goals = self.goals,
            interactive = True,
        )
        return self.last_result

    def snapshot(self) -> dict[str, Any]:
        return dict(
            kind = 'backward_session',
            schema_version = STATE_SCHEMA_VERSION,
            kb_fingerprint = self.engine.kb_fingerprint(),
            facts = copy.deepcopy(self.facts),
            raw_facts = copy.deepcopy(self.raw_facts),
            goals = list(self.goals),
            measurement_units = dict(self.measurement_units),
            last_result = copy.deepcopy(self.last_result),
        )

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        if state.get('kind') != 'backward_session':
            raise ValueError(f"expected kind='backward_session', got {state.get('kind')!r}")
        if int(state.get('schema_version', 0)) != STATE_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {state.get('schema_version')!r}")
        fp_match = state.get('kb_fingerprint') == self.engine.kb_fingerprint()
        if strict and not recompute and not fp_match:
            raise ValueError(
                f"backward_session kb_fingerprint mismatch ({state.get('kb_fingerprint')} != {self.engine.kb_fingerprint()}); "
                'pass strict=False or recompute=True to migrate onto modified KB'
            )
        self.facts = copy.deepcopy(dict(state.get('facts') or {}))
        self.raw_facts = copy.deepcopy(dict(state.get('raw_facts') or self.facts))
        self.goals = tuple(state.get('goals') or ())
        self.measurement_units = dict(state.get('measurement_units') or {})

        # exact O(1) snapshot restoration when KB matches and recompute=False
        if not recompute and fp_match and isinstance(state.get('last_result'), dict):
            self.last_result = copy.deepcopy(state['last_result'])
            return self.last_result

        # migration or explicit recompute: re-normalize raw_facts against current engine units
        unit_specs = validate_unit_specs(self.engine.kb.get('units'))
        self.facts, _ = _re_normalize_raw_backward_facts(self.raw_facts, self.facts, unit_specs)
        self.last_result = self.engine.consult(
            self.facts,
            goals = self.goals,
            interactive = True,
        )
        return self.last_result

    @classmethod
    def from_dict(
        cls,
        engine: BackwardEngine,
        state: dict[str, Any],
        *,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'BackwardSession':
        sess = cls.__new__(cls)
        sess.engine = engine
        sess.facts = {}
        sess.raw_facts = {}
        sess.goals = ()
        sess.measurement_units = {}
        sess.last_result = {}
        sess.restore(state, strict = strict, recompute = recompute)
        return sess

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls,
        engine: BackwardEngine,
        path: str | Path,
        *,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'BackwardSession':
        return cls.from_dict(engine, load_state_file(path), strict = strict, recompute = recompute)

# bitset hypothesis engine

class HypothesisEngine:
    def __init__(self, kb: dict[str, Any] | str | Path):
        self._core = get_nim_core()
        self.kb = resolve_spec(kb, validate_hypothesis_kb)
        self._handle = int(self._core.create_hypothesis_engine(json.dumps(self.kb)))

    @classmethod
    def from_file(cls, path: str | Path) -> 'HypothesisEngine':
        return cls(load_kb(path))

    def reload(self, kb: dict[str, Any] | str | Path):
        self.kb = resolve_spec(kb, validate_hypothesis_kb)
        self._core.reload_hypothesis_engine(self._handle, json.dumps(self.kb))

    def stats(self) -> dict[str, Any]:
        return json.loads(self._core.hypothesis_stats_json(self._handle))

    @staticmethod
    def _pack_case(
        present: list[str] | tuple[str, ...],
        absent: list[str] | tuple[str, ...],
        present_cfs: dict[str, float] | None,
        measurements: dict[str, float] | None,
        hypothesis_cfs: dict[str, float] | None,
    ) -> str:
        return json.dumps(dict(
            present = list(present),
            absent = list(absent),
            present_cfs = dict(default(present_cfs, {})),
            measurements = dict(default(measurements, {})),
            hypothesis_cfs = dict(default(hypothesis_cfs, {})),
        ))

    def infer(
        self,
        *,
        present: list[str] | tuple[str, ...] = (),
        absent: list[str] | tuple[str, ...] = (),
        present_cfs: dict[str, float] | None = None,
        measurements: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None,
        series: dict[str, list[Any]] | None = None,
        events: dict[str, list[Any]] | None = None,
        now: float | str | None = None,
        hypothesis_cfs: dict[str, float] | None = None,
        config: dict[str, Any] | None = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS,
        max_cost: int = DEFAULT_MAX_COST,
    ) -> dict[str, Any]:
        unit_specs = validate_unit_specs(self.kb.get('units'))
        norm_meas, conv_log = normalize_measurements(
            measurements,
            unit_specs = unit_specs,
            measurement_units = measurement_units,
        )
        pres_list = list(present)
        temporal_specs = self.kb.get('temporal')
        temporal_summary: dict[str, Any] | None = None
        if exists(series) or exists(events):
            t_meas, t_find, _, temporal_summary, t_conv = evaluate_temporal_features(
                temporal_specs,
                series = series,
                events = events,
                now = now,
                unit_specs = unit_specs,
                measurement_units = measurement_units,
            )
            conv_log.extend(t_conv)
            for k, v in temporal_summary['latest_series'].items():
                norm_meas.setdefault(k, v)
            for k, v in t_meas.items():
                norm_meas.setdefault(k, v)
            for fid in t_find:
                if fid not in pres_list:
                    pres_list.append(fid)

        raw = self._core.hypothesis_infer_json(
            self._handle,
            self._pack_case(pres_list, absent, present_cfs, norm_meas, hypothesis_cfs),
            json.dumps(config) if exists(config) else '',
            int(top_k_questions),
            int(max_cost),
        )
        res = json.loads(raw)
        self._resolve_temporal_missing(res)
        if conv_log:
            res['unit_conversions'] = conv_log
        if exists(temporal_summary) and (temporal_summary['features'] or temporal_summary['latest_series']):
            res['temporal'] = temporal_summary
        return res

    def _temporal_source_map(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for spec in self.kb.get('temporal') or ():
            if not isinstance(spec, dict) or not spec.get('id'):
                continue
            srcs: list[str] = []
            for k in ('series', 'event', 'from_event', 'to_event', 'ref_event'):
                if spec.get(k) and spec[k] not in srcs:
                    srcs.append(spec[k])
            if srcs:
                out[spec['id']] = srcs
        return out

    def _resolve_temporal_missing(self, res: dict[str, Any]):
        tmap = self._temporal_source_map()
        if not tmap:
            return
        # resolve temporal feature ids to orderable series/events in recommended_measurements
        if 'recommended_measurements' in res:
            merged: dict[str, dict[str, Any]] = {}
            for item in res['recommended_measurements']:
                mid = item['measurement_id']
                targets = tmap.get(mid, [mid])
                for tgt in targets:
                    if tgt not in merged:
                        merged[tgt] = dict(
                            measurement_id = tgt,
                            utility = item['utility'],
                            target_hypotheses = list(item['target_hypotheses']),
                            via_derived = list(item.get('via_derived', ())),
                            via_temporal = [mid] if mid in tmap else [],
                        )
                    else:
                        merged[tgt]['utility'] = max(merged[tgt]['utility'], item['utility'])
                        for h in item['target_hypotheses']:
                            if h not in merged[tgt]['target_hypotheses']:
                                merged[tgt]['target_hypotheses'].append(h)
                        for d in item.get('via_derived', ()):
                            if d not in merged[tgt]['via_derived']:
                                merged[tgt]['via_derived'].append(d)
                        if mid in tmap and mid not in merged[tgt]['via_temporal']:
                            merged[tgt]['via_temporal'].append(mid)
            ordered = sorted(merged.values(), key = lambda x: (-x['utility'], x['measurement_id']))
            for x in ordered:
                if not x['via_temporal']:
                    del x['via_temporal']
            res['recommended_measurements'] = ordered
        if 'comorbidity_screening' in res:
            for item in res['comorbidity_screening']:
                resolved_m: list[str] = []
                for m in item.get('missing_inputs', ()):
                    for tgt in tmap.get(m, [m]):
                        if tgt not in resolved_m:
                            resolved_m.append(tgt)
                item['missing_inputs'] = sorted(resolved_m)

    def backward_chain(
        self,
        goal_id: str,
        *,
        present: list[str] | tuple[str, ...] = (),
        absent: list[str] | tuple[str, ...] = (),
        present_cfs: dict[str, float] | None = None,
        measurements: dict[str, float] | None = None,
        hypothesis_cfs: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        raw = self._core.hypothesis_backward_chain_json(
            self._handle,
            goal_id,
            self._pack_case(present, absent, present_cfs, measurements, hypothesis_cfs),
        )
        res = json.loads(raw)
        tmap = self._temporal_source_map()
        if tmap and 'missing_inputs' in res:
            resolved: list[str] = []
            for m in res['missing_inputs']:
                for tgt in tmap.get(m, [m]):
                    if tgt not in resolved:
                        resolved.append(tgt)
            res['missing_inputs'] = sorted(resolved)
        return res

    def explain_backward_chain(self, bc: dict[str, Any]) -> str:
        return format_backward_chain(bc)

# reactive / tms engine

class ReactiveEngine:
    def __init__(self, spec: dict[str, Any] | str | Path):
        self._core = get_nim_core()
        self.spec = resolve_spec(spec, validate_reactive_spec)
        self._handle = int(self._core.create_reactive_engine(json.dumps(self.spec)))
        self._raw_measurements: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_file(cls, path: str | Path) -> 'ReactiveEngine':
        return cls(load_kb(path))

    def reset(self):
        self._core.reactive_reset(self._handle)
        self._raw_measurements.clear()

    def update(
        self,
        *,
        assert_facts: list[str] | dict[str, Any] | None = None,
        retract_facts: list[str] | tuple[str, ...] | None = None,
        measurements: dict[str, Any] | None = None,
        retract_measurements: list[str] | tuple[str, ...] | None = None,
        measurement_units: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        norm_meas: dict[str, float] | None = None
        unit_specs: dict[str, dict[str, Any]] = {}
        if exists(measurements):
            unit_specs = validate_unit_specs(self.spec.get('units'))
            norm_meas, _ = normalize_measurements(
                measurements,
                unit_specs = unit_specs,
                measurement_units = measurement_units,
            )
        raw = self._core.reactive_update_json(
            self._handle,
            json.dumps(assert_facts) if exists(assert_facts) else '',
            json.dumps(list(retract_facts)) if exists(retract_facts) else '',
            json.dumps(norm_meas) if exists(norm_meas) else '',
            json.dumps(list(retract_measurements)) if exists(retract_measurements) else '',
        )
        res = json.loads(raw)
        if exists(measurements):
            for mk, raw_v in measurements.items():
                if exists(norm_meas) and mk in norm_meas:
                    self._raw_measurements[mk] = _stamp_raw_measurement(
                        mk,
                        raw_v,
                        unit_specs = unit_specs,
                        measurement_units = measurement_units,
                    )
        if exists(retract_measurements):
            for mk in retract_measurements:
                self._raw_measurements.pop(mk, None)
        return res

    def assert_fact(self, key: str, value: Any = 'true') -> dict[str, Any]:
        return self.update(assert_facts = {key: str(value)})

    def retract_fact(self, key: str) -> dict[str, Any]:
        return self.update(retract_facts = [key])

    def set_measurements(self, measurements: dict[str, float]) -> dict[str, Any]:
        return self.update(measurements = measurements)

    def retract_measurement(self, key: str) -> dict[str, Any]:
        return self.update(retract_measurements = [key])

    def state(self) -> dict[str, Any]:
        return json.loads(self._core.reactive_state_json(self._handle))

    def kb_fingerprint(self) -> str:
        return kb_fingerprint(self.spec)

    def snapshot(self) -> dict[str, Any]:
        snap = json.loads(self._core.reactive_snapshot_json(self._handle))
        snap['kind'] = 'reactive_engine'
        snap['kb_fingerprint'] = self.kb_fingerprint()
        unit_specs = validate_unit_specs(self.spec.get('units'))
        raw_m: dict[str, dict[str, Any]] = {}
        for mk, mv in (snap.get('measurements') or {}).items():
            if mk in self._raw_measurements:
                raw_m[mk] = copy.deepcopy(self._raw_measurements[mk])
            else:
                raw_m[mk] = _stamp_raw_measurement(mk, mv, unit_specs = unit_specs, measurement_units = None)
        snap['raw_measurements'] = raw_m
        return snap

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        if state.get('kind', 'reactive_engine') != 'reactive_engine':
            raise ValueError(f"expected kind='reactive_engine', got {state.get('kind')!r}")
        if int(state.get('schema_version', STATE_SCHEMA_VERSION)) != STATE_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {state.get('schema_version')!r}")
        if strict and not recompute and exists(state.get('kb_fingerprint')) and state['kb_fingerprint'] != self.kb_fingerprint():
            raise ValueError(
                f"reactive_engine kb_fingerprint mismatch ({state.get('kb_fingerprint')} != {self.kb_fingerprint()}); "
                'pass strict=False, recompute=True to migrate onto modified rules'
            )
        raw_m = copy.deepcopy(dict(state.get('raw_measurements') or {}))
        payload = state
        if recompute and raw_m:
            unit_specs = validate_unit_specs(self.spec.get('units'))
            renorm_meas, _ = _re_normalize_raw_measurements(raw_m, state.get('measurements') or {}, unit_specs)
            payload = {**state, 'measurements': renorm_meas}
        try:
            res = json.loads(self._core.reactive_restore_json(self._handle, json.dumps(payload), bool(recompute)))
        except Exception as err:
            if type(err).__name__ == 'ValueError' and not isinstance(err, ValueError):
                raise ValueError(str(err)) from err
            raise
        if raw_m:
            self._raw_measurements = raw_m
        else:
            unit_specs = validate_unit_specs(self.spec.get('units'))
            self._raw_measurements = {
                mk: _stamp_raw_measurement(mk, mv, unit_specs = unit_specs, measurement_units = None)
                for mk, mv in (state.get('measurements') or {}).items()
            }
        return res

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    def load_state(self, path: str | Path, *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        return self.restore(load_state_file(path), strict = strict, recompute = recompute)

# shared cross-engine bridging helpers

def _apply_intervention_event_to_ledger(
    ledger: dict[str, dict[str, Any]],
    item: dict[str, Any],
    default_t: float,
    *,
    strict: bool = True,
    allow_overrides: bool = False,
):
    name = slugify_label(item['name'])
    if not name:
        if strict:
            raise ValueError(f'invalid intervention name: {item!r}')
        return
    act = str(item.get('action', 'start')).strip().lower()
    t_ev = _parse_time_val(item['at_time']) if exists(item.get('at_time')) else default_t
    rec = ledger.get(name)
    if not exists(rec):
        rec = dict(
            name = name,
            active = False,
            dose = None,
            rate = None,
            unit = str(item.get('unit', '')),
            route = str(item.get('route', '')),
            started_at = t_ev,
            last_given_at = t_ev,
            last_updated_at = t_ev,
            stopped_at = None,
            cumulative_dose = 0.0,
            bolus_count = 0,
            total_active_hours = 0.0,
        )
        ledger[name] = rec
    if item.get('unit'):
        rec['unit'] = str(item['unit'])
    if item.get('route'):
        rec['route'] = str(item['route'])
    if act == 'bolus':
        d = float(item.get('dose', 0.0) or 0.0)
        rec['dose'] = d
        rec['cumulative_dose'] = round(float(rec.get('cumulative_dose', 0.0)) + d, DEFAULT_SCORE_DIGITS)
        rec['bolus_count'] = int(rec.get('bolus_count', 0)) + 1
        rec['last_given_at'] = t_ev
        rec['last_updated_at'] = t_ev
    elif act in ('start', 'adjust', 'resume'):
        if not rec['active']:
            rec['started_at'] = t_ev
        rec['active'] = True
        rec['stopped_at'] = None
        if exists(item.get('rate')):
            rec['rate'] = float(item['rate'])
        if exists(item.get('dose')):
            d = float(item['dose'])
            rec['dose'] = d
            if act == 'start' and not exists(item.get('rate')):
                rec['cumulative_dose'] = round(float(rec.get('cumulative_dose', 0.0)) + d, DEFAULT_SCORE_DIGITS)
        rec['last_given_at'] = t_ev
        rec['last_updated_at'] = t_ev
    elif act in ('stop', 'hold', 'discontinue'):
        rec['active'] = False
        rec['rate'] = 0.0
        rec['stopped_at'] = t_ev
        rec['last_updated_at'] = t_ev
    elif strict:
        raise ValueError(f'unknown intervention action {act!r} for {name!r}')
    if allow_overrides:
        if exists(item.get('total_active_hours')):
            rec['total_active_hours'] = float(item['total_active_hours'])
        if exists(item.get('cumulative_dose')):
            rec['cumulative_dose'] = float(item['cumulative_dose'])

def _project_interventions_ledger(
    ledger: dict[str, dict[str, Any]],
    now_h: float | None,
) -> tuple[dict[str, float], dict[str, str]]:
    i_meas: dict[str, float] = {}
    i_facts: dict[str, str] = {}
    for name, rec in ledger.items():
        i_facts[f'intervention_given:{name}'] = 'true'
        if rec.get('active'):
            i_facts[f'active_intervention:{name}'] = 'true'
            if exists(rec.get('rate')):
                i_meas[f'rate_{name}'] = round(float(rec['rate']), DEFAULT_SCORE_DIGITS)
        else:
            i_meas[f'rate_{name}'] = 0.0
        i_meas[f'cumulative_{name}'] = round(float(rec.get('cumulative_dose', 0.0)), DEFAULT_SCORE_DIGITS)
        i_meas[f'hours_on_{name}'] = round(float(rec.get('total_active_hours', 0.0)), DEFAULT_SCORE_DIGITS)
        if exists(now_h) and exists(rec.get('last_given_at')):
            i_meas[f'hours_since_{name}'] = round(max(0.0, now_h - float(rec['last_given_at'])), DEFAULT_SCORE_DIGITS)
    return i_meas, i_facts

def _bridge_calculator_outputs(
    calc_out: dict[str, dict[str, Any]],
    meas: dict[str, float],
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    calc_backward_facts: dict[str, Any] = {}
    calc_reactive_facts: dict[str, str] = {}
    calc_hyp_candidates: list[str] = []
    for cname, entry in calc_out.items():
        if 'score' in entry:
            score_f = float(entry['score'])
            meas[f'calc_{cname}_score'] = score_f
            calc_backward_facts[f'calc.{cname}_score'] = score_f
        for attr, val in entry.items():
            if attr == 'score' or not exists(val):
                continue
            if is_finite_number(val):
                meas[f'calc_{cname}_{attr}'] = float(val)
                calc_backward_facts[f'calc.{cname}_{attr}'] = float(val)
            else:
                sval = str(val)
                slug = slugify_label(sval)
                calc_backward_facts[f'calc.{cname}_{attr}'] = sval
                calc_reactive_facts[f'calc:{cname}:{attr}'] = sval
                if slug:
                    calc_reactive_facts[f'calc:{cname}:{attr}:{slug}'] = 'true'
                    calc_hyp_candidates.append(f'calc_{cname}_{attr}_{slug}')
                    calc_hyp_candidates.append(f'calc_{cname}_{slug}')
    return calc_backward_facts, calc_reactive_facts, calc_hyp_candidates

def _build_auto_backward_facts(
    backward_engine: BackwardEngine,
    hyp_engine: HypothesisEngine | None,
    calc_backward_facts: dict[str, Any],
    meas: dict[str, float],
    present: list[str] | tuple[str, ...],
    absent: list[str] | tuple[str, ...],
    reactive_fact_keys: set[str],
) -> tuple[dict[str, Any], set[str]]:
    b_params = backward_engine.kb.get('parameters', [])
    b_param_keys = {f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}" for p in b_params}
    auto_bf: dict[str, Any] = dict(calc_backward_facts)

    metric_preview: dict[str, float] = {}
    if exists(hyp_engine) and meas and hyp_engine.kb.get('computed_metrics'):
        metric_ids = {m['id'] for m in hyp_engine.kb.get('computed_metrics', [])}
        if any(p['name'] in metric_ids for p in b_params):
            metric_preview = hyp_engine.infer(measurements = meas, top_k_questions = 0).get('computed_metrics', {})

    available_nums = {**metric_preview, **meas}
    pres_set = set(present)
    abs_set = set(absent)
    for p in b_params:
        pname = p['name']
        pkey = f"{p.get('context', p.get('context_name', 'root'))}.{pname}"
        if pkey in auto_bf:
            continue
        if pname in available_nums:
            auto_bf[pkey] = available_nums[pname]
        elif str(p.get('kind', '')).lower() == 'bool':
            if pname in pres_set or pname in reactive_fact_keys:
                auto_bf[pkey] = True
            elif pname in abs_set:
                auto_bf[pkey] = False
    return auto_bf, b_param_keys

def _infer_hypotheses_bridged(
    hyp_engine: HypothesisEngine,
    *,
    present: list[str] | tuple[str, ...],
    absent: list[str] | tuple[str, ...],
    present_cfs: dict[str, float] | None,
    meas: dict[str, float],
    calc_hyp_candidates: list[str],
    backward_out: dict[str, Any] | None,
    config: dict[str, Any] | None,
    top_k_questions: int,
    max_cost: int,
) -> tuple[dict[str, Any], list[str]]:
    hkb = hyp_engine.kb
    declared_findings = {fid for fid, _ in _iter_keyed(hkb.get('findings', {}))}
    declared_hyps = {hid for hid, _ in _iter_keyed(hkb.get('hypotheses', {}))}

    hyp_present = list(present)
    for cand in calc_hyp_candidates:
        if cand in declared_findings and cand not in hyp_present:
            hyp_present.append(cand)

    hyp_present_cfs = dict(default(present_cfs, {}))
    hyp_ext_cfs: dict[str, float] = {}
    if exists(backward_out):
        for g_key, vals in backward_out['goal_findings'].items():
            for item in vals:
                icf = float(item['cf'])
                if icf <= CF_CUTOFF:
                    continue
                val_str = str(item['value'])
                g_slug, v_slug = slugify_label(g_key), slugify_label(val_str)
                for cand_f in (f'{g_key}:{val_str}', f'{g_slug}_{v_slug}', val_str):
                    if cand_f in declared_findings and cand_f not in hyp_present_cfs:
                        hyp_present_cfs[cand_f] = icf
                for cand_h in (val_str, f'{g_slug}_{v_slug}'):
                    if cand_h in declared_hyps:
                        hyp_ext_cfs[cand_h] = combine_cf(hyp_ext_cfs.get(cand_h, 0.), icf)

    hyp_out = hyp_engine.infer(
        present = hyp_present,
        absent = absent,
        present_cfs = hyp_present_cfs or None,
        measurements = meas,
        hypothesis_cfs = hyp_ext_cfs or None,
        config = config,
        top_k_questions = top_k_questions,
        max_cost = max_cost,
    )
    return hyp_out, hyp_present

def _disconfirmed_hypotheses(hkb: dict[str, Any], hyp_out: dict[str, Any]) -> set[str]:
    rule_target_map = {
        str(r.get('id', '')): str(r.get('target_hypothesis_id', ''))
        for r in hkb.get('rules', [])
        if isinstance(r, dict) and r.get('id') and r.get('target_hypothesis_id')
    }
    return {
        rule_target_map[str(fr.get('rule_id', ''))]
        for fr in hyp_out.get('fired_rules', ())
        if str(fr.get('rule_id', '')) in rule_target_map and float(fr.get('effective_cf', 0.0)) < -CF_CUTOFF
    }

def _post_hypothesis_backward_consult(
    backward_engine: BackwardEngine,
    *,
    auto_bf: dict[str, Any],
    explicit_bf: dict[str, Any],
    active_hids: set[str],
    ruled_out_hids: set[str],
    goals: list[str] | tuple[str, ...] | None,
    fallback_out: dict[str, Any] | None,
) -> dict[str, Any] | None:
    diag_params = [
        p for p in backward_engine.kb.get('parameters', [])
        if p.get('context', p.get('context_name', 'root')) == 'diagnosis'
    ]
    if not diag_params:
        return fallback_out

    post_bf = dict(auto_bf)
    for p in diag_params:
        hid = p['name']
        pkey = f'diagnosis.{hid}'
        if pkey in explicit_bf:
            continue
        if hid in active_hids:
            post_bf[pkey] = True
        elif hid in ruled_out_hids:
            post_bf[pkey] = False
    return backward_engine.consult(post_bf, goals = goals, interactive = False)

def _build_reactive_bridge_payload(
    reactive_spec: dict[str, Any],
    *,
    base_facts: dict[str, Any],
    temporal_reactive_facts: list[str],
    extra_reactive_facts: list[str] | dict[str, Any] | None,
    present: list[str] | tuple[str, ...],
    absent: list[str] | tuple[str, ...],
    meas: dict[str, float],
    hyp_out: dict[str, Any] | None,
    backward_out: dict[str, Any] | None,
    active_diagnoses: list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    facts: dict[str, str] = {k: str(v) for k, v in base_facts.items()}
    reactive_meas = dict(meas)
    bind_names = {b['name'] for b in reactive_spec.get('binds', [])}

    for k in temporal_reactive_facts:
        facts[k] = 'true'
    if isinstance(extra_reactive_facts, dict):
        for k, v in extra_reactive_facts.items():
            facts[k] = str(v)
    elif isinstance(extra_reactive_facts, (list, tuple)):
        for k in extra_reactive_facts:
            facts[k] = 'true'

    for fid in present:
        facts[f'finding:{fid}'] = 'true'
    for fid in absent:
        facts[f'absent_finding:{fid}'] = 'true'

    if exists(active_diagnoses):
        for hid in active_diagnoses:
            facts[f'hypothesis:{hid}'] = 'true'

    if exists(hyp_out):
        for h in hyp_out['concluded_hypotheses']:
            hid = h['hypothesis_id']
            if not exists(active_diagnoses):
                facts[f'hypothesis:{hid}'] = 'true'
            reactive_meas[f'hyp_score_{hid}'] = float(h['total_score'])
            reactive_meas[f'hyp_cf_{hid}'] = float(h['rule_cf'])

        for h in hyp_out['active_hypotheses']:
            hid = h['hypothesis_id']
            t_sc = float(h['total_score'])
            p_sc = float(h['positive_score'])
            r_cf = float(h['rule_cf'])
            reactive_meas[f'hyp_score_{hid}'] = t_sc
            reactive_meas[f'hyp_cf_{hid}'] = r_cf
            if t_sc > 0. or r_cf > CF_CUTOFF:
                facts[f'active_hypothesis:{hid}'] = 'true'
            if h.get('critical') and (t_sc > 0. or p_sc >= 20. or r_cf > CF_CUTOFF):
                facts[f'critical_differential:{hid}'] = 'true'

        for df in hyp_out['derived_findings']:
            facts[f"finding:{df['finding_id']}"] = 'true'
        for al in hyp_out.get('alerts', ()):
            facts[f"hyp_alert:{al['rule_id']}"] = 'true'
        for mname, mval in hyp_out.get('computed_metrics', {}).items():
            fval = float(mval)
            reactive_meas[f'metric_{mname}'] = fval
            if mname not in reactive_meas and mname not in bind_names:
                reactive_meas[mname] = fval

    if exists(backward_out):
        for g_key, vals in backward_out['goal_findings'].items():
            if not vals:
                continue
            facts[f'backward:{g_key}'] = str(vals[0]['value'])
            for item in vals:
                icf = float(item['cf'])
                if icf > CF_CUTOFF:
                    vstr = str(item['value'])
                    facts[f'{g_key}:{vstr}'] = 'true'
                    reactive_meas[f'backward_cf_{slugify_label(g_key)}_{slugify_label(vstr)}'] = icf

    return facts, reactive_meas

# unified engine

class ExpertEngine:
    def __init__(
        self,
        *,
        backward_kb: dict[str, Any] | str | Path | None = None,
        hypothesis_kb: dict[str, Any] | str | Path | None = None,
        reactive_spec: dict[str, Any] | str | Path | None = None,
        calculators: dict[str, Callable[..., Any]] | None = None,
        label_attrs: tuple[str, ...] = (),
        units: dict[str, Any] | None = None,
        temporal: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.backward = BackwardEngine(backward_kb) if exists(backward_kb) else None
        self.hypotheses = HypothesisEngine(hypothesis_kb) if exists(hypothesis_kb) else None
        self.reactive = ReactiveEngine(reactive_spec) if exists(reactive_spec) else None
        self.calculators = dict(default(calculators, {}))
        self.label_attrs = tuple(label_attrs)
        self.metadata = dict(default(metadata, {}))

        merged_units: dict[str, dict[str, Any]] = {}
        for sub_kb in (
            self.backward.kb if exists(self.backward) else None,
            self.hypotheses.kb if exists(self.hypotheses) else None,
            self.reactive.spec if exists(self.reactive) else None,
        ):
            if exists(sub_kb) and 'units' in sub_kb:
                merged_units.update(validate_unit_specs(sub_kb['units']))
        if exists(units):
            merged_units.update(validate_unit_specs(units))
        self.units = merged_units

        # propagate unified bundle units into sub-engines so direct .reactive.update() / .backward.consult() normalize SI units cleanly
        if self.units:
            if exists(self.backward):
                self.backward.kb = {**self.backward.kb, 'units': {**self.units, **validate_unit_specs(self.backward.kb.get('units'))}}
            if exists(self.hypotheses):
                self.hypotheses.kb = {**self.hypotheses.kb, 'units': {**self.units, **validate_unit_specs(self.hypotheses.kb.get('units'))}}
            if exists(self.reactive):
                self.reactive.spec = {**self.reactive.spec, 'units': {**self.units, **validate_unit_specs(self.reactive.spec.get('units'))}}

        merged_temporal: list[dict[str, Any]] = []
        seen_tids: set[str] = set()
        for src_list in (
            self.backward.kb.get('temporal') if exists(self.backward) else None,
            self.hypotheses.kb.get('temporal') if exists(self.hypotheses) else None,
            self.reactive.spec.get('temporal') if exists(self.reactive) else None,
            temporal,
        ):
            for spec in validate_temporal_specs(src_list):
                if spec['id'] not in seen_tids:
                    seen_tids.add(spec['id'])
                    merged_temporal.append(spec)
        self.temporal = merged_temporal
        if self.temporal and exists(self.hypotheses):
            self.hypotheses.kb = {**self.hypotheses.kb, 'temporal': list(self.temporal)}

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        calculators: dict[str, Callable[..., Any]] | None = None,
        label_attrs: tuple[str, ...] = (),
    ) -> 'ExpertEngine':
        return cls(
            backward_kb = cfg.get('backward'),
            hypothesis_kb = cfg.get('hypotheses'),
            reactive_spec = cfg.get('reactive'),
            calculators = calculators,
            label_attrs = label_attrs,
            units = cfg.get('units'),
            temporal = cfg.get('temporal'),
            metadata = {k: cfg[k] for k in ('name', 'version', 'source', 'guideline', 'provenance') if k in cfg},
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        calculators: dict[str, Callable[..., Any]] | None = None,
        label_attrs: tuple[str, ...] = (),
    ) -> 'ExpertEngine':
        p = Path(path)
        cfg = load_kb(p)
        base = p.parent

        def resolve_ref(entry):
            if isinstance(entry, str):
                ref = Path(entry)
                return ref if ref.is_absolute() else base / ref
            return entry

        return cls(
            backward_kb = resolve_ref(cfg.get('backward')),
            hypothesis_kb = resolve_ref(cfg.get('hypotheses')),
            reactive_spec = resolve_ref(cfg.get('reactive')),
            calculators = calculators,
            label_attrs = label_attrs,
            units = cfg.get('units'),
            temporal = cfg.get('temporal'),
            metadata = {k: cfg[k] for k in ('name', 'version', 'source', 'guideline', 'provenance') if k in cfg},
        )

    def run(
        self,
        *,
        calculators: dict[str, dict[str, Any]] | None = None,
        backward_facts: dict[str, Any] | None = None,
        backward_goals: list[str] | tuple[str, ...] | None = None,
        present: list[str] | tuple[str, ...] = (),
        absent: list[str] | tuple[str, ...] = (),
        present_cfs: dict[str, float] | None = None,
        measurements: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None,
        series: dict[str, list[Any]] | None = None,
        events: dict[str, list[Any]] | None = None,
        interventions: list[dict[str, Any]] | None = None,
        now: float | str | None = None,
        reactive_facts: list[str] | dict[str, Any] | None = None,
        patient_profile: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS,
        max_cost: int = DEFAULT_MAX_COST,
    ) -> dict[str, Any]:
        # 1. unit normalization, specimen quality filtering, temporal features & patient profile baselines/anthropometrics
        invalid_meas: list[dict[str, Any]] = []
        meas, conv_log = normalize_measurements(
            measurements,
            unit_specs = self.units,
            measurement_units = measurement_units,
            invalid_log = invalid_meas,
        )
        explicit_meas_keys = set(meas.keys())

        pres_list = list(present)
        temporal_reactive_facts: list[str] = []
        for item in invalid_meas:
            for fk in (f"specimen_invalid:{item['key']}", f"specimen_{item['quality']}:{item['key']}"):
                if fk not in temporal_reactive_facts:
                    temporal_reactive_facts.append(fk)
        temporal_summary: dict[str, Any] = {}
        if exists(series) or exists(events):
            t_meas, t_find, t_facts, temporal_summary, t_conv = evaluate_temporal_features(
                self.temporal,
                series = series,
                events = events,
                now = now,
                unit_specs = self.units,
                measurement_units = measurement_units,
            )
            conv_log.extend(t_conv)
            for k, v in temporal_summary['latest_series'].items():
                if k not in explicit_meas_keys:
                    meas[k] = v
            for k, v in t_meas.items():
                if k not in explicit_meas_keys:
                    meas[k] = v
            for fid in t_find:
                if fid not in pres_list:
                    pres_list.append(fid)
            temporal_reactive_facts.extend(t_facts)

        profile_meas, profile_facts = derive_patient_profile_metrics(
            patient_profile,
            meas,
            unit_specs = self.units,
            measurement_units = measurement_units,
        )
        for k, v in profile_meas.items():
            meas.setdefault(k, v)

        interv_facts: dict[str, str] = {}
        if exists(interventions):
            now_h_run = _parse_time_val(now) if exists(now) else 0.0
            tmp_ledger: dict[str, dict[str, Any]] = {}
            for item in interventions:
                _apply_intervention_event_to_ledger(tmp_ledger, item, now_h_run, strict = False, allow_overrides = True)
            interv_meas, interv_facts = _project_interventions_ledger(tmp_ledger, now_h_run)
            for k, v in interv_meas.items():
                meas.setdefault(k, v)

        # 2. deterministic calculators -> measurements + cross-engine bridges
        calc_out = (
            run_calculators(calculators, self.calculators, label_attrs = self.label_attrs)
            if exists(calculators) else {}
        )
        calc_backward_facts, calc_reactive_facts, calc_hyp_candidates = _bridge_calculator_outputs(calc_out, meas)

        # 3. backward chaining (auto-bridges matching calc facts, measurements, and hypothesis computed_metrics without overwriting explicit backward_facts)
        backward_out = None
        if exists(self.backward):
            rfact_set: set[str] = set(temporal_reactive_facts)
            if isinstance(reactive_facts, dict):
                rfact_set |= {k for k, v in reactive_facts.items() if str(v).lower() not in ('false', '0', 'no')}
            elif isinstance(reactive_facts, (list, tuple)):
                rfact_set |= set(reactive_facts)
            auto_bf, b_param_keys = _build_auto_backward_facts(
                self.backward,
                self.hypotheses,
                calc_backward_facts,
                meas,
                pres_list,
                absent,
                rfact_set,
            )

            if exists(backward_facts):
                norm_bf, bf_conv = normalize_backward_facts(
                    backward_facts,
                    unit_specs = self.units,
                    measurement_units = measurement_units,
                )
                conv_log.extend(bf_conv)
                auto_bf.update(norm_bf)
                backward_out = self.backward.consult(auto_bf, goals = backward_goals, interactive = False)
            elif b_param_keys & set(auto_bf):
                backward_out = self.backward.consult(auto_bf, goals = backward_goals, interactive = False)

        # 4. hypothesis scoring (receives calculators, temporal, and declared backward bridges)
        hyp_out = None
        if exists(self.hypotheses):
            hyp_out, _ = _infer_hypotheses_bridged(
                self.hypotheses,
                present = pres_list,
                absent = absent,
                present_cfs = present_cfs,
                meas = meas,
                calc_hyp_candidates = calc_hyp_candidates,
                backward_out = backward_out,
                config = config,
                top_k_questions = top_k_questions,
                max_cost = max_cost,
            )

        # 4b. optional post-hypothesis backward pass when backward declares diagnosis.<hid> parameters
        if exists(self.backward) and exists(hyp_out):
            backward_out = _post_hypothesis_backward_consult(
                self.backward,
                auto_bf = auto_bf,
                explicit_bf = default(backward_facts, {}),
                active_hids = {c['hypothesis_id'] for c in hyp_out.get('concluded_hypotheses', ())},
                ruled_out_hids = _disconfirmed_hypotheses(self.hypotheses.kb, hyp_out),
                goals = backward_goals,
                fallback_out = backward_out,
            )

        # 5. reactive / tms
        reactive_out = None
        if exists(self.reactive):
            self.reactive.reset()
            facts_to_assert, reactive_meas = _build_reactive_bridge_payload(
                self.reactive.spec,
                base_facts = {**profile_facts, **interv_facts, **calc_reactive_facts},
                temporal_reactive_facts = temporal_reactive_facts,
                extra_reactive_facts = reactive_facts,
                present = pres_list,
                absent = absent,
                meas = meas,
                hyp_out = hyp_out,
                backward_out = backward_out,
            )
            reactive_out = self.reactive.update(assert_facts = facts_to_assert, measurements = reactive_meas)

        return dict(
            calculators = calc_out,
            backward = backward_out,
            hypotheses = hyp_out,
            reactive = reactive_out,
            unit_conversions = conv_log,
            temporal = temporal_summary,
            profile_metrics = profile_meas,
            invalid_measurements = invalid_meas,
        )

    def kb_fingerprint(self) -> str:
        return kb_fingerprint(dict(
            backward = self.backward.kb if exists(self.backward) else None,
            hypotheses = self.hypotheses.kb if exists(self.hypotheses) else None,
            reactive = self.reactive.spec if exists(self.reactive) else None,
            units = self.units,
            temporal = self.temporal,
        ))

    def start_session(
        self,
        *,
        session_id: str = 'default',
        persist_diagnoses: bool = True,
        backward_goals: list[str] | tuple[str, ...] | None = None,
        config: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None,
        patient_profile: dict[str, Any] | None = None,
    ) -> 'ExpertSession':
        return ExpertSession(
            self,
            session_id = session_id,
            persist_diagnoses = persist_diagnoses,
            backward_goals = backward_goals,
            config = config,
            measurement_units = measurement_units,
            patient_profile = patient_profile,
        )

    def restore_session(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> 'ExpertSession':
        return ExpertSession.from_dict(self, state, strict = strict, recompute = recompute)

    def load_session(self, path: str | Path, *, strict: bool = True, recompute: bool = False) -> 'ExpertSession':
        return ExpertSession.load_state(self, path, strict = strict, recompute = recompute)

# stateful longitudinal clinical session

def _eval_res_item(
    c: dict[str, Any],
    *,
    present_set: set[str],
    absent_set: set[str],
    all_meas: dict[str, float],
) -> bool:
    if 'any_of' in c:
        return any(_eval_res_item(sub, present_set = present_set, absent_set = absent_set, all_meas = all_meas) for sub in c['any_of'])
    if 'all_of' in c:
        return all(_eval_res_item(sub, present_set = present_set, absent_set = absent_set, all_meas = all_meas) for sub in c['all_of'])
    fid = c['finding_id']
    op = str(c.get('op', 'present')).lower()
    if op == 'present':
        return fid in present_set
    if op == 'absent':
        return fid in absent_set
    if op in ('not_present', 'neg'):
        return fid not in present_set
    if fid in all_meas and exists(c.get('value')):
        return _eval_num_cmp(op, float(all_meas[fid]), float(c['value']))
    return False

def _eval_resolution_conditions(
    hyp_def: dict[str, Any],
    *,
    present_set: set[str],
    absent_set: set[str],
    all_meas: dict[str, float],
) -> bool:
    conds = hyp_def.get('resolution_conditions') or ()
    if not conds:
        return False
    min_match = int(hyp_def.get('resolution_min_match', 0) or 0)
    need = min_match if min_match > 0 else len(conds)
    hits = sum(int(_eval_res_item(c, present_set = present_set, absent_set = absent_set, all_meas = all_meas)) for c in conds)
    return hits >= need

def _extract_math_expr_vars(node: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    def _add(val: Any):
        if isinstance(val, str):
            out.add(val)
        elif isinstance(val, dict) and isinstance(val.get('var'), str):
            out.add(val['var'])
    for t in node.get('terms') or ():
        _add(t.get('var'))
    for k in ('numerator', 'denominator', 'left', 'right', 'base', 'exponent', 'var', 'arg', 'input', 'lo', 'min', 'hi', 'max', 'default'):
        if k in node:
            _add(node[k])
    for v in node.get('vars') or ():
        _add(v)
    for c in node.get('cases') or ():
        for k in ('result', 'then', 'output', 'default', 'else'):
            if k in c:
                _add(c[k])
    return out

def _collect_hyp_supporting_inputs(
    hkb: dict[str, Any],
    temporal_specs: list[dict[str, Any]],
    hid: str,
    hyp_out: dict[str, Any],
    concluded_entry: dict[str, Any],
) -> set[str]:
    fired_ids = {fr['rule_id'] for fr in hyp_out.get('fired_rules', ())}
    metrics_by_id = {m['id']: m for m in hkb.get('computed_metrics', []) if isinstance(m, dict) and 'id' in m}
    temp_by_id = {t['id']: t for t in (temporal_specs or ()) if isinstance(t, dict) and 'id' in t}
    temp_by_df: dict[str, list[dict[str, Any]]] = {}
    for t in (temporal_specs or ()):
        if isinstance(t, dict) and t.get('derive_finding'):
            temp_by_df.setdefault(t['derive_finding'], []).append(t)

    derive_rules: dict[str, list[dict[str, Any]]] = {}
    confirm_rules: list[dict[str, Any]] = []
    for r in hkb.get('rules', []):
        if r.get('id') not in fired_ids:
            continue
        if exists(r.get('derive_finding')):
            derive_rules.setdefault(r['derive_finding'], []).append(r)
        if r.get('target_hypothesis_id') == hid and float(r.get('cf', 0.)) > CF_CUTOFF:
            confirm_rules.append(r)

    supports: set[str] = set()
    visited: set[str] = set()

    def _expand_var(vname: str):
        if vname in visited:
            return
        visited.add(vname)
        if vname in metrics_by_id:
            for dep in _extract_math_expr_vars(metrics_by_id[vname]):
                _expand_var(dep)
        elif vname in temp_by_id:
            supports.add(vname)
            ts = temp_by_id[vname]
            for sk in ('series', 'event', 'from_event', 'to_event', 'ref_event'):
                if ts.get(sk):
                    supports.add(ts[sk])
        else:
            supports.add(vname)

    def _expand_finding(fid: str):
        if fid in visited:
            return
        visited.add(fid)
        supports.add(fid)
        for ts in temp_by_df.get(fid, ()):
            for sk in ('series', 'event', 'from_event', 'to_event', 'ref_event'):
                if ts.get(sk):
                    supports.add(ts[sk])
        for dr in derive_rules.get(fid, ()):
            _expand_rule(dr)

    def _expand_rule(rule: dict[str, Any]):
        for c in (*rule.get('conditions', []), *rule.get('any_conditions', [])):
            fid = c['finding_id']
            op = str(c.get('op', 'present')).lower()
            if op in ('present', 'absent', 'not_present', 'neg'):
                _expand_finding(fid)
            else:
                _expand_var(fid)

    if confirm_rules:
        for cr in confirm_rules:
            _expand_rule(cr)
    else:
        for fid in concluded_entry.get('explained_findings', ()):
            _expand_finding(fid)
    return supports

def _find_missing_reactive_measurements(
    rspec: dict[str, Any] | None,
    current_facts: dict[str, str],
    current_meas: dict[str, float],
    temporal_specs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not exists(rspec):
        return []
    binds_by_name = {b['name']: b for b in rspec.get('binds', []) if isinstance(b, dict) and 'name' in b}
    tmap: dict[str, list[str]] = {}
    for ts in (temporal_specs or ()):
        if isinstance(ts, dict) and ts.get('id'):
            srcs = [ts[k] for k in ('series', 'event', 'from_event', 'to_event', 'ref_event') if ts.get(k)]
            if srcs:
                tmap[ts['id']] = srcs

    def _raw_deps(var_name: str, seen: set[str]) -> set[str]:
        if var_name in seen:
            return set()
        seen.add(var_name)
        if var_name in binds_by_name:
            acc: set[str] = set()
            for dep in _extract_math_expr_vars(binds_by_name[var_name]):
                acc |= _raw_deps(dep, seen)
            return acc
        return {var_name}

    def _fact_cond_ok(c: dict[str, Any], allow_active_hyp: bool = False) -> bool | None:
        op = str(c.get('op', 'present')).lower()
        if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='):
            return None
        if op == 'ncc':
            return not all(k in current_facts for k in c.get('keys', ()))
        key = c['key']
        exp = str(c.get('value', ''))
        has = (key in current_facts) and (not exp or current_facts[key] == exp)
        if not has and allow_active_hyp and op == 'present' and key.startswith('hypothesis:'):
            hid = key[len('hypothesis:'):]
            has = (f'active_hypothesis:{hid}' in current_facts) or (f'critical_differential:{hid}' in current_facts)
        if op in ('present', 'eq', '=='):
            return has
        if op in ('not_present', 'absent', 'neg'):
            return not has
        return None

    missing_map: dict[str, dict[str, Any]] = {}
    for r in rspec.get('rules', []):
        conds = list(r.get('conditions', []))
        any_conds = list(r.get('any_conditions', []))
        if not conds and not any_conds:
            continue

        # require all fact-guards in conditions to hold (allowing active/critical differentials at lower priority for parallel workup)
        fact_ok = True
        exact_match = True
        for c in conds:
            fc = _fact_cond_ok(c, allow_active_hyp = False)
            if fc is False:
                if _fact_cond_ok(c, allow_active_hyp = True) is True:
                    exact_match = False
                else:
                    fact_ok = False
                    break
        if not fact_ok:
            continue
        if any_conds:
            any_exact = [_fact_cond_ok(c, allow_active_hyp = False) for c in any_conds]
            if all(exists(x) for x in any_exact) and not any(any_exact):
                any_act = [_fact_cond_ok(c, allow_active_hyp = True) for c in any_conds]
                if not any(any_act):
                    continue
                exact_match = False

        # check if any already-known numeric condition in AND-conditions is already falsified
        num_falsified = False
        rule_missing_raw: set[str] = set()
        for c in conds:
            op = str(c.get('op', 'present')).lower()
            if op not in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='):
                continue
            k = c['key']
            if k in current_meas:
                if not _eval_num_cmp(op, float(current_meas[k]), float(c['value'])):
                    num_falsified = True
                    break
            else:
                rule_missing_raw |= _raw_deps(k, set())
        if num_falsified:
            continue

        # check outputs referencing binds whose raw deps are missing
        for out_item in r.get('outputs') or ():
            if isinstance(out_item, dict) and out_item.get('from_bind'):
                bname = out_item['from_bind']
                if bname not in current_meas:
                    rule_missing_raw |= _raw_deps(bname, set())

        # check numeric any_conditions only if none of them already holds
        if any_conds:
            any_already_true = False
            any_missing: set[str] = set()
            for c in any_conds:
                fc = _fact_cond_ok(c)
                if fc is True:
                    any_already_true = True
                    break
                if not exists(fc):
                    op = str(c.get('op', 'present')).lower()
                    k = c['key']
                    if k in current_meas:
                        if _eval_num_cmp(op, float(current_meas[k]), float(c['value'])):
                            any_already_true = True
                            break
                    else:
                        any_missing |= _raw_deps(k, set())
            if not any_already_true:
                rule_missing_raw |= any_missing

        sal = int(r.get('salience', 0) or 0)
        rid = str(r.get('id', ''))
        for raw_k in rule_missing_raw:
            if raw_k in current_meas:
                continue
            if any(raw_k.startswith(p) for p in (
                'hyp_score_', 'hyp_cf_', 'metric_', 'backward_cf_', 'calc_',
                'cumulative_', 'rate_', 'hours_on_', 'hours_since_', 'profile_',
            )) or any(raw_k.endswith(s) for s in ('_baseline', '_delta_from_baseline', '_ratio_to_baseline')) or raw_k in {
                'sex_female', 'bmi', 'ibw_kg', 'adj_bw_kg', 'bsa_m2', 'age_adjusted_ddimer_uln', 'cockcroft_gault_crcl',
                'gestational_age_weeks', 'trimester', 'age_years', 'age_days', 'age_months',
            }:
                continue
            for tgt in tmap.get(raw_k, [raw_k]):
                if tgt in current_meas:
                    continue
                entry = missing_map.get(tgt)
                util = round((25.0 if exact_match else 15.0) + max(0, sal) * 0.5, DEFAULT_SCORE_DIGITS)
                if not exists(entry):
                    missing_map[tgt] = dict(
                        measurement_id = tgt,
                        utility = util,
                        target_hypotheses = [],
                        via_reactive = [rid],
                    )
                else:
                    entry['utility'] = max(entry['utility'], util)
                    if rid not in entry['via_reactive']:
                        entry['via_reactive'].append(rid)

    return sorted(missing_map.values(), key = lambda x: (-x['utility'], x['measurement_id']))

# surface unknown external reactive safety-gate facts on rules whose trigger guard already holds

def _find_missing_reactive_facts(
    rspec: dict[str, Any] | None,
    current_facts: dict[str, str],
    temporal_specs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not exists(rspec):
        return []
    asserted_by_rules = {
        (a if isinstance(a, str) else a['key'])
        for r in rspec.get('rules', [])
        for a in (r.get('assert_facts') or ())
    } | {
        t['assert_fact'] for t in (temporal_specs or ()) if isinstance(t, dict) and t.get('assert_fact')
    }

    def _is_external_input_fact(k: str) -> bool:
        if k in asserted_by_rules:
            return False
        return not any(k.startswith(p) for p in (
            'hypothesis:', 'active_hypothesis:', 'critical_differential:',
            'finding:', 'absent_finding:', 'hyp_alert:', 'calc:', 'backward:',
            'specimen_invalid:', 'specimen_', 'active_intervention:', 'intervention_given:',
            'chronic:', 'patient_sex:', 'patient_state:', 'allergy:', 'home_med:', 'profile:',
        ))

    rec_map: dict[str, dict[str, Any]] = {}
    for r in rspec.get('rules', []):
        conds = list(r.get('conditions', []))
        any_conds = list(r.get('any_conditions', []))
        sal = int(r.get('salience', 0) or 0)
        rid = str(r.get('id', ''))

        # rule is relevant if it has at least one satisfied non-external trigger (e.g., active hypothesis or classifier fact)
        # or is a high-salience (>= 40) override rule with alerts
        has_active_trigger = False
        blocked_by_other = False
        ext_needed: list[str] = []

        for c in conds:
            op = str(c.get('op', 'present')).lower()
            if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='):
                continue
            if op == 'ncc':
                if all(k in current_facts for k in c.get('keys', ())):
                    blocked_by_other = True
                    break
                continue
            k = c['key']
            exp = str(c.get('value', ''))
            present_now = (k in current_facts) and (not exp or current_facts[k] == exp)
            if op in ('not_present', 'absent', 'neg'):
                if present_now:
                    blocked_by_other = True
                    break
            elif op in ('present', 'eq', '=='):
                if present_now:
                    if not _is_external_input_fact(k):
                        has_active_trigger = True
                elif _is_external_input_fact(k):
                    ext_needed.append(k)
                else:
                    blocked_by_other = True
                    break

        if blocked_by_other:
            continue
        if any_conds:
            any_matched = False
            any_ext: list[str] = []
            for c in any_conds:
                op = str(c.get('op', 'present')).lower()
                if op in ('present', 'eq', '=='):
                    k = c['key']
                    exp = str(c.get('value', ''))
                    if (k in current_facts) and (not exp or current_facts[k] == exp):
                        any_matched = True
                        if not _is_external_input_fact(k):
                            has_active_trigger = True
                    elif _is_external_input_fact(k):
                        any_ext.append(k)
            if not any_matched:
                if any_ext and has_active_trigger:
                    ext_needed.extend(any_ext)
                else:
                    continue

        if not ext_needed or not has_active_trigger:
            continue
        for fk in ext_needed:
            if fk in current_facts:
                continue
            entry = rec_map.get(fk)
            if not exists(entry):
                rec_map[fk] = dict(fact_key = fk, salience = sal, target_rules = [rid], alerts = list(r.get('alerts') or ()))
            else:
                entry['salience'] = max(entry['salience'], sal)
                if rid not in entry['target_rules']:
                    entry['target_rules'].append(rid)
                for al in r.get('alerts') or ():
                    if al not in entry['alerts']:
                        entry['alerts'].append(al)

    return sorted(rec_map.values(), key = lambda x: (-x['salience'], x['fact_key']))

# longitudinal stateful patient session with diagnosis persistence, live tms, and serialization

class ExpertSession:
    def __init__(
        self,
        engine: ExpertEngine,
        *,
        session_id: str = 'default',
        persist_diagnoses: bool = True,
        backward_goals: list[str] | tuple[str, ...] | None = None,
        config: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None,
        patient_profile: dict[str, Any] | None = None,
    ):
        self.engine = engine
        self.session_id = session_id
        self.persist_diagnoses = bool(persist_diagnoses)
        self.backward_goals: tuple[str, ...] = tuple(default(backward_goals, ()))
        self.config: dict[str, Any] | None = copy.deepcopy(config) if exists(config) else None
        self.measurement_units: dict[str, str] = dict(default(measurement_units, {}))
        self.patient_profile: dict[str, Any] = copy.deepcopy(dict(default(patient_profile, {})))

        # isolated reactive instance so concurrent sessions never collide on shared Nim handles
        self._reactive: ReactiveEngine | None = ReactiveEngine(engine.reactive.spec) if exists(engine.reactive) else None

        self.present: list[str] = []
        self.absent: list[str] = []
        self.present_cfs: dict[str, float] = {}
        self.measurements: dict[str, float] = {}
        self.raw_measurements: dict[str, dict[str, Any]] = {}
        self.invalid_measurements: list[dict[str, Any]] = []
        self.series: dict[str, list[dict[str, Any]]] = {}
        self.events: dict[str, list[Any]] = {}
        self.interventions: dict[str, dict[str, Any]] = {}
        self.calculators: dict[str, dict[str, Any]] = {}
        self.backward_facts: dict[str, Any] = {}
        self.raw_backward_facts: dict[str, Any] = {}
        self.reactive_facts: dict[str, str] = {}
        self.now: float | str | None = None
        self._last_clock_hours: float | None = None

        self.active_diagnoses: dict[str, dict[str, Any]] = {}
        self.resolved_diagnoses: dict[str, dict[str, Any]] = {}
        self.retracted_diagnoses: dict[str, dict[str, Any]] = {}
        self._meas_step: dict[str, int] = {}
        self._series_step: dict[str, int] = {}
        self._last_bridged_facts: dict[str, str] = {}
        self._last_reactive_meas: dict[str, float] = {}
        self.step_count: int = 0
        self.history: list[dict[str, Any]] = []
        self.last_result: dict[str, Any] = {}

    @property
    def reactive(self) -> ReactiveEngine | None:
        return self._reactive

    def resolve_diagnosis(self, hypothesis_id: str, *, reason: str = 'manual') -> dict[str, Any]:
        return self.update(resolve_diagnoses = [hypothesis_id], _resolve_reason = reason)

    def retract_specimen(self, specimen_id: str) -> dict[str, Any]:
        return self.update(retract_specimens = [specimen_id])

    def record_intervention(
        self,
        name: str,
        *,
        action: str = 'start',
        dose: float | None = None,
        rate: float | None = None,
        unit: str = '',
        route: str = '',
        at_time: float | str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = dict(name = name, action = action, unit = unit, route = route)
        if exists(dose):
            entry['dose'] = float(dose)
        if exists(rate):
            entry['rate'] = float(rate)
        if exists(at_time):
            entry['at_time'] = at_time
        return self.update(interventions = [entry], now = at_time if exists(at_time) else None)

    def _integrate_interventions_to(self, now_h: float):
        if not exists(self._last_clock_hours):
            self._last_clock_hours = now_h
            return
        if now_h <= self._last_clock_hours + CF_EPS:
            # never rewind the integration clock backwards on out-of-order timestamps
            return
        dt = now_h - self._last_clock_hours
        for rec in self.interventions.values():
            if not rec.get('active'):
                continue
            rec['total_active_hours'] = round(float(rec.get('total_active_hours', 0.)) + dt, DEFAULT_SCORE_DIGITS)
            rate = rec.get('rate')
            if exists(rate) and math.isfinite(float(rate)):
                mult = rate_time_multiplier_per_hour(str(rec.get('unit', '')))
                rec['cumulative_dose'] = round(float(rec.get('cumulative_dose', 0.)) + float(rate) * dt * mult, DEFAULT_SCORE_DIGITS)
            rec['last_updated_at'] = now_h
        self._last_clock_hours = now_h

    def _apply_intervention_event(self, item: dict[str, Any], default_t: float):
        _apply_intervention_event_to_ledger(self.interventions, item, default_t, strict = True)

    def _project_interventions(self, now_h: float | None) -> tuple[dict[str, float], dict[str, str]]:
        return _project_interventions_ledger(self.interventions, now_h)

    def _merge_findings(
        self,
        present: list[str] | tuple[str, ...],
        absent: list[str] | tuple[str, ...],
        retract_findings: list[str] | tuple[str, ...],
        present_cfs: dict[str, float] | None,
    ):
        for fid in present:
            if fid in self.absent:
                self.absent.remove(fid)
            if fid not in self.present:
                self.present.append(fid)

        for fid in absent:
            if fid in self.present:
                self.present.remove(fid)
            self.present_cfs.pop(fid, None)
            if fid not in self.absent:
                self.absent.append(fid)

        for fid in retract_findings:
            if fid in self.present:
                self.present.remove(fid)
            if fid in self.absent:
                self.absent.remove(fid)
            self.present_cfs.pop(fid, None)

        if exists(present_cfs):
            for fid, cf in present_cfs.items():
                self.present_cfs[fid] = float(cf)
                if float(cf) > CF_CUTOFF and fid in self.absent:
                    self.absent.remove(fid)

    def _merge_measurements_and_specimens(
        self,
        measurements: dict[str, Any] | None,
        retract_measurements: list[str] | tuple[str, ...],
        retract_specimens: list[str] | tuple[str, ...],
        step_units: dict[str, str],
    ) -> tuple[list[dict[str, Any]], set[str]]:
        conv_log: list[dict[str, Any]] = []
        step_invalid_meas: list[dict[str, Any]] = []
        specimen_retracted_keys: set[str] = set()

        if exists(measurements):
            norm_m, m_conv = normalize_measurements(
                measurements,
                unit_specs = self.engine.units,
                measurement_units = step_units,
                invalid_log = step_invalid_meas,
            )
            conv_log.extend(m_conv)
            self.measurements.update(norm_m)

            for mk, raw_v in measurements.items():
                if mk not in norm_m:
                    continue
                self._meas_step[mk] = self.step_count
                self.raw_measurements[mk] = _stamp_raw_measurement(
                    mk,
                    raw_v,
                    unit_specs = self.engine.units,
                    measurement_units = step_units,
                )
                self.invalid_measurements = [
                    m for m in self.invalid_measurements
                    if not (m.get('key') == mk and not m.get('specimen_id'))
                ]

            if step_invalid_meas:
                self.invalid_measurements.extend(step_invalid_meas)

        for mk in retract_measurements:
            self.measurements.pop(mk, None)
            self.raw_measurements.pop(mk, None)
            self._meas_step.pop(mk, None)
            self.invalid_measurements = [
                m for m in self.invalid_measurements
                if not (m.get('key') == mk and not m.get('specimen_id'))
            ]

        for sid in retract_specimens:
            for mk in list(self.raw_measurements):
                if self.raw_measurements[mk].get('specimen_id') == sid:
                    self.raw_measurements.pop(mk, None)
                    self.measurements.pop(mk, None)
                    self._meas_step.pop(mk, None)
                    specimen_retracted_keys.add(mk)

            for skey in list(self.series):
                removed_valid = False
                kept = []
                for pt in self.series[skey]:
                    if isinstance(pt, dict) and pt.get('specimen_id') == sid:
                        if _is_valid_specimen_quality(pt.get('quality')):
                            removed_valid = True
                    else:
                        kept.append(pt)
                if len(kept) != len(self.series[skey]):
                    if removed_valid:
                        specimen_retracted_keys.add(skey)
                    if kept:
                        self.series[skey] = kept
                    else:
                        self.series.pop(skey, None)
                        self._series_step.pop(skey, None)

            self.invalid_measurements = [m for m in self.invalid_measurements if m.get('specimen_id') != sid]

        return conv_log, specimen_retracted_keys

    def _merge_series_events_and_facts(
        self,
        *,
        series: dict[str, list[Any]] | None,
        retract_series: list[str] | tuple[str, ...],
        events: dict[str, list[Any]] | None,
        retract_events: list[str] | tuple[str, ...],
        interventions: list[dict[str, Any]] | None,
        calculators: dict[str, dict[str, Any]] | None,
        backward_facts: dict[str, Any] | None,
        retract_backward_facts: list[str] | tuple[str, ...],
        reactive_facts: list[str] | dict[str, Any] | None,
        retract_reactive_facts: list[str] | tuple[str, ...],
        resolve_diagnoses: list[str] | tuple[str, ...],
        resolve_reason: str,
        step_units: dict[str, str],
        conv_log: list[dict[str, Any]],
    ):
        if exists(series):
            for skey, pts in series.items():
                self._series_step[skey] = self.step_count
                buf = self.series.setdefault(skey, [])
                default_unit = step_units.get(skey) or _canonical_unit_for(skey, self.engine.units)
                for pt in pts:
                    if isinstance(pt, dict):
                        entry = copy.deepcopy(pt)
                        if not exists(entry.get('unit')) and exists(default_unit):
                            entry['unit'] = default_unit
                        buf.append(entry)
                    elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        entry = dict(t = pt[0], value = pt[1])
                        pt_unit = pt[2] if len(pt) >= 3 else default_unit
                        if exists(pt_unit):
                            entry['unit'] = pt_unit
                        buf.append(entry)
                    else:
                        raise ValueError(f'invalid series point for {skey!r}: {pt!r}')

        for skey in retract_series:
            self.series.pop(skey, None)
            self._series_step.pop(skey, None)

        if exists(events):
            for ename, evs in events.items():
                buf = self.events.setdefault(ename, [])
                for item in (evs if isinstance(evs, (list, tuple)) else [evs]):
                    buf.append(copy.deepcopy(item))

        for ename in retract_events:
            self.events.pop(ename, None)

        if exists(interventions):
            cur_t_h = _parse_time_val(self.now) if exists(self.now) else default(self._last_clock_hours, 0.0)
            for iv in interventions:
                self._apply_intervention_event(iv, cur_t_h)
            if not exists(self._last_clock_hours):
                self._last_clock_hours = cur_t_h

        if exists(calculators):
            self.calculators.update(copy.deepcopy(calculators))

        if exists(backward_facts):
            norm_bf, bf_conv = normalize_backward_facts(
                backward_facts,
                unit_specs = self.engine.units,
                measurement_units = step_units,
            )
            conv_log.extend(bf_conv)
            self.backward_facts.update(norm_bf)
            for bk, raw_bv in backward_facts.items():
                self.raw_backward_facts[bk] = _stamp_raw_backward_fact(
                    bk,
                    raw_bv,
                    unit_specs = self.engine.units,
                    measurement_units = step_units,
                )

        for bk in retract_backward_facts:
            self.backward_facts.pop(bk, None)
            self.raw_backward_facts.pop(bk, None)

        if isinstance(reactive_facts, dict):
            for k, v in reactive_facts.items():
                self.reactive_facts[k] = str(v)
        elif isinstance(reactive_facts, (list, tuple)):
            for k in reactive_facts:
                self.reactive_facts[k] = 'true'

        for k in (retract_reactive_facts or ()):
            self.reactive_facts.pop(k, None)

        for hid in (resolve_diagnoses or ()):
            if hid in self.active_diagnoses:
                rec = self.active_diagnoses.pop(hid)
                self.resolved_diagnoses[hid] = dict(
                    hypothesis_id = hid,
                    first_concluded_step = rec['first_concluded_step'],
                    resolved_step = self.step_count,
                    reason = resolve_reason,
                )

    def _update_diagnosis_lifecycle(
        self,
        hkb: dict[str, Any],
        hyp_out: dict[str, Any],
        hyp_present: list[str],
        meas: dict[str, float],
        retracted_keys: set[str],
    ) -> set[str]:
        hyp_defs = {hid: h for hid, h in _iter_keyed(hkb.get('hypotheses', {}))}
        present_all = set(hyp_present) | {f['finding_id'] for f in hyp_out['derived_findings']}
        absent_all = set(self.absent)
        all_num_vals = {**meas, **{k: float(v) for k, v in hyp_out.get('computed_metrics', {}).items()}}
        fresh_concluded = {c['hypothesis_id']: c for c in hyp_out['concluded_hypotheses']}

        # check additive resolution criteria first on currently active diagnoses
        resolved_now: set[str] = set()
        for hid in list(self.active_diagnoses):
            hdef = hyp_defs.get(hid, {})
            if hdef.get('resolution_conditions') and _eval_resolution_conditions(hdef, present_set = present_all, absent_set = absent_all, all_meas = all_num_vals):
                rec = self.active_diagnoses.pop(hid)
                self.resolved_diagnoses[hid] = dict(
                    hypothesis_id = hid,
                    first_concluded_step = rec['first_concluded_step'],
                    resolved_step = self.step_count,
                    reason = 'resolution_criteria_met',
                )
                resolved_now.add(hid)

        # activate or refresh freshly concluded hypotheses unless resolved or superseded
        candidate_fresh: dict[str, dict[str, Any]] = {}
        for hid, entry in fresh_concluded.items():
            if hid in resolved_now:
                continue
            hdef = hyp_defs.get(hid, {})
            if hid in self.resolved_diagnoses and hdef.get('resolution_conditions') and _eval_resolution_conditions(hdef, present_set = present_all, absent_set = absent_all, all_meas = all_num_vals):
                continue
            candidate_fresh[hid] = entry

        superseded_now = {
            low_id
            for high_id in (set(self.active_diagnoses) | set(candidate_fresh))
            for low_id in (hyp_defs.get(high_id, {}).get('supersedes') or ())
            if low_id != high_id
        }

        for hid, entry in candidate_fresh.items():
            if hid in superseded_now:
                continue
            self.resolved_diagnoses.pop(hid, None)
            self.retracted_diagnoses.pop(hid, None)
            prev = self.active_diagnoses.get(hid)
            supp = _collect_hyp_supporting_inputs(hkb, self.engine.temporal, hid, hyp_out, entry)
            self.active_diagnoses[hid] = dict(
                hypothesis_id = hid,
                first_concluded_step = prev['first_concluded_step'] if exists(prev) else self.step_count,
                last_confirmed_step = self.step_count,
                persisted = False,
                supporting_inputs = sorted(supp),
                entry = entry,
            )

        for low_id in list(self.active_diagnoses):
            if low_id in superseded_now:
                self.active_diagnoses.pop(low_id)

        # retract active diagnoses that were disconfirmed or lost supporting evidence; otherwise persist if configured
        disconfirmed_hids = _disconfirmed_hypotheses(hkb, hyp_out)
        for hid in list(self.active_diagnoses):
            if hid in fresh_concluded:
                continue
            rec = self.active_diagnoses[hid]
            supp = set(rec.get('supporting_inputs') or ())
            if hid in disconfirmed_hids:
                self.active_diagnoses.pop(hid)
                self.retracted_diagnoses[hid] = dict(
                    hypothesis_id = hid,
                    first_concluded_step = rec['first_concluded_step'],
                    retracted_step = self.step_count,
                    reason = 'explicitly_ruled_out',
                    retracted_keys = [],
                )
            elif retracted_keys and (not supp or bool(retracted_keys & supp)):
                self.active_diagnoses.pop(hid)
                self.retracted_diagnoses[hid] = dict(
                    hypothesis_id = hid,
                    first_concluded_step = rec['first_concluded_step'],
                    retracted_step = self.step_count,
                    reason = 'supporting_evidence_retracted',
                    retracted_keys = sorted(retracted_keys & supp) if supp else sorted(retracted_keys),
                )
            elif self.persist_diagnoses:
                self.active_diagnoses[hid]['persisted'] = True
            else:
                self.active_diagnoses.pop(hid)
                self.resolved_diagnoses[hid] = dict(
                    hypothesis_id = hid,
                    first_concluded_step = rec['first_concluded_step'],
                    resolved_step = self.step_count,
                    reason = 'entry_criteria_no_longer_met',
                )

        return disconfirmed_hids

    def _sync_live_reactive(
        self,
        *,
        base_facts: dict[str, str],
        temporal_reactive_facts: list[str],
        pres_eval: list[str],
        meas: dict[str, float],
        hyp_out: dict[str, Any] | None,
        backward_out: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
        if not exists(self._reactive):
            return None, [], []

        new_facts, reactive_meas = _build_reactive_bridge_payload(
            self._reactive.spec,
            base_facts = base_facts,
            temporal_reactive_facts = temporal_reactive_facts,
            extra_reactive_facts = self.reactive_facts,
            present = pres_eval,
            absent = self.absent,
            meas = meas,
            hyp_out = hyp_out,
            backward_out = backward_out,
            active_diagnoses = set(self.active_diagnoses),
        )

        to_retract = [k for k in self._last_bridged_facts if k not in new_facts]
        to_assert = {k: v for k, v in new_facts.items() if self._last_bridged_facts.get(k) != v}
        meas_to_retract = [k for k in self._last_reactive_meas if k not in reactive_meas]
        meas_delta = {k: v for k, v in reactive_meas.items() if self._last_reactive_meas.get(k) != v}

        if to_assert or to_retract or meas_delta or meas_to_retract or self.step_count == 1:
            reactive_out = self._reactive.update(
                assert_facts = to_assert or None,
                retract_facts = to_retract or None,
                measurements = meas_delta or None,
                retract_measurements = meas_to_retract or None,
            )
        else:
            reactive_out = self._reactive.state()

        self._last_bridged_facts = new_facts
        self._last_reactive_meas = reactive_meas

        missing_meas = _find_missing_reactive_measurements(
            self._reactive.spec,
            reactive_out.get('facts', {}),
            {**self._last_reactive_meas, **reactive_out.get('derived_measurements', {})},
            self.engine.temporal,
        )
        missing_facts = _find_missing_reactive_facts(
            self._reactive.spec,
            reactive_out.get('facts', {}),
            self.engine.temporal,
        )
        return reactive_out, missing_meas, missing_facts

    def update(
        self,
        *,
        calculators: dict[str, dict[str, Any]] | None = None,
        backward_facts: dict[str, Any] | None = None,
        retract_backward_facts: list[str] | tuple[str, ...] = (),
        backward_goals: list[str] | tuple[str, ...] | None = None,
        present: list[str] | tuple[str, ...] = (),
        absent: list[str] | tuple[str, ...] = (),
        retract_findings: list[str] | tuple[str, ...] = (),
        present_cfs: dict[str, float] | None = None,
        measurements: dict[str, Any] | None = None,
        retract_measurements: list[str] | tuple[str, ...] = (),
        retract_specimens: list[str] | tuple[str, ...] = (),
        measurement_units: dict[str, str] | None = None,
        series: dict[str, list[Any]] | None = None,
        retract_series: list[str] | tuple[str, ...] = (),
        events: dict[str, list[Any]] | None = None,
        retract_events: list[str] | tuple[str, ...] = (),
        interventions: list[dict[str, Any]] | None = None,
        patient_profile: dict[str, Any] | None = None,
        now: float | str | None = None,
        reactive_facts: list[str] | dict[str, Any] | None = None,
        retract_reactive_facts: list[str] | tuple[str, ...] = (),
        resolve_diagnoses: list[str] | tuple[str, ...] = (),
        config: dict[str, Any] | None = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS,
        max_cost: int = DEFAULT_MAX_COST,
        _resolve_reason: str = 'manual',
    ) -> dict[str, Any]:
        self.step_count += 1
        if exists(backward_goals):
            self.backward_goals = tuple(backward_goals)
        if exists(config):
            self.config = copy.deepcopy(config)
        if exists(patient_profile):
            if 'baselines' in patient_profile and isinstance(self.patient_profile.get('baselines'), dict):
                merged_b = {**self.patient_profile['baselines'], **dict(patient_profile['baselines'])}
                self.patient_profile.update(copy.deepcopy(patient_profile))
                self.patient_profile['baselines'] = merged_b
            else:
                self.patient_profile.update(copy.deepcopy(patient_profile))
        if exists(now):
            self.now = now
            self._integrate_interventions_to(_parse_time_val(now))

        step_units = {**self.measurement_units, **default(measurement_units, {})}
        if exists(measurement_units):
            self.measurement_units.update(measurement_units)

        # 1. merge findings, measurements, specimens, series, events, and facts
        self._merge_findings(present, absent, retract_findings, present_cfs)
        conv_log, specimen_retracted_keys = self._merge_measurements_and_specimens(
            measurements,
            retract_measurements,
            retract_specimens,
            step_units,
        )
        self._merge_series_events_and_facts(
            series = series,
            retract_series = retract_series,
            events = events,
            retract_events = retract_events,
            interventions = interventions,
            calculators = calculators,
            backward_facts = backward_facts,
            retract_backward_facts = retract_backward_facts,
            reactive_facts = reactive_facts,
            retract_reactive_facts = retract_reactive_facts,
            resolve_diagnoses = resolve_diagnoses,
            resolve_reason = _resolve_reason,
            step_units = step_units,
            conv_log = conv_log,
        )

        # 2. evaluate temporal features, patient profile metrics, and active interventions
        meas = dict(self.measurements)
        pres_eval = list(self.present)
        temporal_reactive_facts: list[str] = []
        for item in self.invalid_measurements:
            for fk in (f"specimen_invalid:{item['key']}", f"specimen_{item['quality']}:{item['key']}"):
                if fk not in temporal_reactive_facts:
                    temporal_reactive_facts.append(fk)

        temporal_summary: dict[str, Any] = {}
        if self.series or self.events:
            t_meas, t_find, t_facts, temporal_summary, t_conv = evaluate_temporal_features(
                self.engine.temporal,
                series = self.series,
                events = self.events,
                now = self.now,
                unit_specs = self.engine.units,
                measurement_units = step_units,
            )
            conv_log.extend(t_conv)
            for k, v in temporal_summary['latest_series'].items():
                if k not in meas or self._series_step.get(k, 0) > self._meas_step.get(k, 0):
                    meas[k] = v
            meas.update(t_meas)
            for fid in t_find:
                if fid not in pres_eval and fid not in self.absent:
                    pres_eval.append(fid)
            temporal_reactive_facts.extend(t_facts)

        profile_meas, profile_facts = derive_patient_profile_metrics(
            self.patient_profile,
            meas,
            unit_specs = self.engine.units,
            measurement_units = step_units,
        )
        for k, v in profile_meas.items():
            meas.setdefault(k, v)

        now_h_proj = _parse_time_val(self.now) if exists(self.now) else self._last_clock_hours
        interv_meas, interv_facts = self._project_interventions(now_h_proj)
        for k, v in interv_meas.items():
            meas.setdefault(k, v)

        # 3. calculators & pre-hypothesis backward chaining
        calc_out = (
            run_calculators(self.calculators, self.engine.calculators, label_attrs = self.engine.label_attrs)
            if self.calculators else {}
        )
        calc_backward_facts, calc_reactive_facts, calc_hyp_candidates = _bridge_calculator_outputs(calc_out, meas)

        backward_out = None
        auto_bf: dict[str, Any] = {}
        if exists(self.engine.backward):
            rfact_set = set(temporal_reactive_facts) | {k for k, v in self.reactive_facts.items() if str(v).lower() not in ('false', '0', 'no')}
            auto_bf, b_param_keys = _build_auto_backward_facts(
                self.engine.backward,
                self.engine.hypotheses,
                calc_backward_facts,
                meas,
                pres_eval,
                self.absent,
                rfact_set,
            )
            auto_bf.update(self.backward_facts)
            if self.backward_facts or (b_param_keys & set(auto_bf)):
                backward_out = self.engine.backward.consult(auto_bf, goals = self.backward_goals or None, interactive = False)

        # 4. hypothesis inference & diagnosis lifecycle
        hyp_out = None
        disconfirmed_hids: set[str] = set()
        if exists(self.engine.hypotheses):
            hyp_out, hyp_present = _infer_hypotheses_bridged(
                self.engine.hypotheses,
                present = pres_eval,
                absent = self.absent,
                present_cfs = self.present_cfs,
                meas = meas,
                calc_hyp_candidates = calc_hyp_candidates,
                backward_out = backward_out,
                config = self.config,
                top_k_questions = top_k_questions,
                max_cost = max_cost,
            )
            retracted_keys = (
                set(retract_findings)
                | set(retract_measurements)
                | set(retract_series)
                | set(retract_events)
                | set(retract_backward_facts)
                | specimen_retracted_keys
            )
            disconfirmed_hids = self._update_diagnosis_lifecycle(
                self.engine.hypotheses.kb,
                hyp_out,
                hyp_present,
                meas,
                retracted_keys,
            )

        # 5. optional post-hypothesis backward pass & incremental live tms update
        if exists(self.engine.backward) and exists(hyp_out):
            ruled_out_all = disconfirmed_hids | {
                hid for hid, rec in self.retracted_diagnoses.items()
                if rec.get('reason') == 'explicitly_ruled_out'
            }
            backward_out = _post_hypothesis_backward_consult(
                self.engine.backward,
                auto_bf = auto_bf,
                explicit_bf = self.backward_facts,
                active_hids = set(self.active_diagnoses),
                ruled_out_hids = ruled_out_all,
                goals = self.backward_goals or None,
                fallback_out = backward_out,
            )

        reactive_out, missing_reactive_meas, missing_reactive_facts = self._sync_live_reactive(
            base_facts = {**profile_facts, **interv_facts, **calc_reactive_facts},
            temporal_reactive_facts = temporal_reactive_facts,
            pres_eval = pres_eval,
            meas = meas,
            hyp_out = hyp_out,
            backward_out = backward_out,
        )

        result = dict(
            step = self.step_count,
            active_diagnoses = sorted(self.active_diagnoses),
            persisted_diagnoses = sorted(hid for hid, r in self.active_diagnoses.items() if r.get('persisted')),
            resolved_diagnoses = sorted(self.resolved_diagnoses),
            retracted_diagnoses = sorted(self.retracted_diagnoses),
            missing_reactive_measurements = missing_reactive_meas,
            missing_reactive_facts = missing_reactive_facts,
            profile_metrics = profile_meas,
            interventions = copy.deepcopy(self.interventions),
            invalid_measurements = list(self.invalid_measurements),
            calculators = calc_out,
            backward = backward_out,
            hypotheses = hyp_out,
            reactive = reactive_out,
            unit_conversions = conv_log,
            temporal = temporal_summary,
        )
        self.last_result = result
        self.history.append(dict(
            step = self.step_count,
            now = self.now,
            active_diagnoses = list(result['active_diagnoses']),
            resolved_diagnoses = list(result['resolved_diagnoses']),
            alerts = list(reactive_out.get('alerts', ())) if exists(reactive_out) else [],
            outputs = {k: v['value'] for k, v in reactive_out.get('outputs', {}).items()} if exists(reactive_out) else {},
        ))
        return result

    def snapshot(self) -> dict[str, Any]:
        return dict(
            kind = 'expert_session',
            schema_version = STATE_SCHEMA_VERSION,
            kb_fingerprint = self.engine.kb_fingerprint(),
            session_id = self.session_id,
            persist_diagnoses = self.persist_diagnoses,
            backward_goals = list(self.backward_goals),
            config = copy.deepcopy(self.config),
            measurement_units = dict(self.measurement_units),
            patient_profile = copy.deepcopy(self.patient_profile),
            present = list(self.present),
            absent = list(self.absent),
            present_cfs = dict(self.present_cfs),
            measurements = dict(self.measurements),
            raw_measurements = copy.deepcopy(self.raw_measurements),
            invalid_measurements = copy.deepcopy(self.invalid_measurements),
            series = copy.deepcopy(self.series),
            events = copy.deepcopy(self.events),
            interventions = copy.deepcopy(self.interventions),
            calculators = copy.deepcopy(self.calculators),
            backward_facts = copy.deepcopy(self.backward_facts),
            raw_backward_facts = copy.deepcopy(self.raw_backward_facts),
            reactive_facts = dict(self.reactive_facts),
            now = self.now,
            last_clock_hours = self._last_clock_hours,
            active_diagnoses = copy.deepcopy(self.active_diagnoses),
            resolved_diagnoses = copy.deepcopy(self.resolved_diagnoses),
            retracted_diagnoses = copy.deepcopy(self.retracted_diagnoses),
            meas_step = dict(self._meas_step),
            series_step = dict(self._series_step),
            last_bridged_facts = dict(self._last_bridged_facts),
            last_reactive_meas = dict(self._last_reactive_meas),
            step_count = self.step_count,
            history = copy.deepcopy(self.history),
            last_result = copy.deepcopy(self.last_result),
            reactive_snapshot = self._reactive.snapshot() if exists(self._reactive) else None,
        )

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        if state.get('kind') != 'expert_session':
            raise ValueError(f"expected kind='expert_session', got {state.get('kind')!r}")
        if int(state.get('schema_version', 0)) != STATE_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {state.get('schema_version')!r}")
        if strict and not recompute and state.get('kb_fingerprint') != self.engine.kb_fingerprint():
            raise ValueError(
                f"expert_session kb_fingerprint mismatch ({state.get('kb_fingerprint')} != {self.engine.kb_fingerprint()}); "
                'pass strict=False, recompute=True to migrate onto modified KB'
            )

        self.session_id = str(state.get('session_id', 'default'))
        self.persist_diagnoses = bool(state.get('persist_diagnoses', True))
        self.backward_goals = tuple(state.get('backward_goals') or ())
        self.config = copy.deepcopy(state.get('config'))
        self.measurement_units = dict(state.get('measurement_units') or {})
        self.patient_profile = copy.deepcopy(dict(state.get('patient_profile') or {}))
        self.present = list(state.get('present') or ())
        self.absent = list(state.get('absent') or ())
        self.present_cfs = {k: float(v) for k, v in (state.get('present_cfs') or {}).items()}
        self.measurements = {k: float(v) for k, v in (state.get('measurements') or {}).items()}
        self.raw_measurements = copy.deepcopy(dict(state.get('raw_measurements') or {}))
        if not self.raw_measurements and self.measurements:
            self.raw_measurements = {k: dict(value = v) for k, v in self.measurements.items()}
        self.invalid_measurements = copy.deepcopy(list(state.get('invalid_measurements') or ()))
        self.series = copy.deepcopy(dict(state.get('series') or {}))
        self.events = copy.deepcopy(dict(state.get('events') or {}))
        self.interventions = copy.deepcopy(dict(state.get('interventions') or {}))
        self.calculators = copy.deepcopy(dict(state.get('calculators') or {}))
        self.backward_facts = copy.deepcopy(dict(state.get('backward_facts') or {}))
        self.raw_backward_facts = copy.deepcopy(dict(state.get('raw_backward_facts') or self.backward_facts))
        self.reactive_facts = {k: str(v) for k, v in (state.get('reactive_facts') or {}).items()}
        self.now = state.get('now')
        self._last_clock_hours = state.get('last_clock_hours')
        self.active_diagnoses = copy.deepcopy(dict(state.get('active_diagnoses') or {}))
        self.resolved_diagnoses = copy.deepcopy(dict(state.get('resolved_diagnoses') or {}))
        self.retracted_diagnoses = copy.deepcopy(dict(state.get('retracted_diagnoses') or {}))
        self._meas_step = {k: int(v) for k, v in (state.get('meas_step') or {}).items()}
        self._series_step = {k: int(v) for k, v in (state.get('series_step') or {}).items()}
        self._last_bridged_facts = {k: str(v) for k, v in (state.get('last_bridged_facts') or {}).items()}
        self._last_reactive_meas = {k: float(v) for k, v in (state.get('last_reactive_meas') or {}).items()}
        self.step_count = int(state.get('step_count', 0))
        self.history = copy.deepcopy(list(state.get('history') or ()))

        if exists(self._reactive):
            rsnap = state.get('reactive_snapshot')
            if exists(rsnap) and not recompute:
                self._reactive.restore(rsnap, strict = strict, recompute = False)
            else:
                self._reactive.reset()

        if recompute:
            # re-normalize self-describing raw measurements & backward facts under the new KB's canonical units (lossless US <-> SI migration)
            if self.raw_measurements:
                self.measurements, _ = _re_normalize_raw_measurements(self.raw_measurements, self.measurements, self.engine.units)
            if self.raw_backward_facts:
                self.backward_facts, _ = _re_normalize_raw_backward_facts(self.raw_backward_facts, self.backward_facts, self.engine.units)

            saved_step = self.step_count
            saved_hist = list(self.history)
            if exists(self._reactive):
                self._reactive.reset()
            self._last_bridged_facts = {}
            self._last_reactive_meas = {}
            res = self.update()
            self.step_count = saved_step
            self.history = saved_hist
            res['step'] = saved_step
            self.last_result = res
            return res

        saved_last = state.get('last_result')
        if isinstance(saved_last, dict) and saved_last:
            self.last_result = copy.deepcopy(saved_last)
            if exists(self._reactive):
                self.last_result['reactive'] = self._reactive.state()
        else:
            self.last_result = dict(
                step = self.step_count,
                active_diagnoses = sorted(self.active_diagnoses),
                persisted_diagnoses = sorted(hid for hid, r in self.active_diagnoses.items() if r.get('persisted')),
                resolved_diagnoses = sorted(self.resolved_diagnoses),
                retracted_diagnoses = sorted(self.retracted_diagnoses),
                reactive = self._reactive.state() if exists(self._reactive) else None,
            )
        return self.last_result

    @classmethod
    def from_dict(
        cls,
        engine: ExpertEngine,
        state: dict[str, Any],
        *,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'ExpertSession':
        sess = cls(engine)
        sess.restore(state, strict = strict, recompute = recompute)
        return sess

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls,
        engine: ExpertEngine,
        path: str | Path,
        *,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'ExpertSession':
        return cls.from_dict(engine, load_state_file(path), strict = strict, recompute = recompute)
