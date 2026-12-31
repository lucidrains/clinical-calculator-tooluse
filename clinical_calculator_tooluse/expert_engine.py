from contextlib import contextmanager
from contextvars import ContextVar
import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Sequence

import yaml

from clinical_calculator_tooluse.rdbms_engine import (
    PostgreSQLAdapter,
    RDBMSAdapter,
    RDBMSCore,
    build_reasoning_trace,
    format_reasoning_trace,
)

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
BOUNDARY_EPS = 1e-3
APPROX_DEFAULT_TOL = 1e-2

BACKWARD_OPS = frozenset({
    '==', 'eq', '!=', 'ne', '>', 'gt', '>=', 'gte', '<', 'lt', '<=', 'lte', 'in', 'not_in',
})
HYPOTHESIS_OPS = frozenset({
    'present', 'absent', 'not_present', 'neg', 'gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=',
})
REACTIVE_OPS = frozenset({
    'present', 'not_present', 'absent', 'neg', 'ncc',
    'gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=', 'eq', '==', 'ne', '!=',
})
MATH_OPS = frozenset({
    'linear', 'ratio', 'div', '/', 'add', '+', 'sub', '-', 'mul', '*', 'pow', '**', '^',
    'min', 'max', 'clamp', 'coalesce', 'first', 'ln', 'log', 'log10', 'exp', 'sqrt', 'abs',
    'floor', 'ceil', 'round', 'norm_cdf', 'normal_cdf', 'phi',
    'interp1d', 'interp', 'spline', 'fact_agg', 'agg', 'piecewise', 'step',
})
BIND_OPS = MATH_OPS
PIECEWISE_OPS = frozenset({'lt', '<', 'lte', '<=', 'gt', '>', 'gte', '>=', 'eq', '==', 'else', 'default'})
TEMPORAL_OPS = frozenset({
    'delta', 'ratio', 'rate', 'max_increase', 'max_decrease', 'excursion',
    'latest', 'earliest', 'min', 'max', 'mean', 'count',
    'sustained_duration', 'consecutive_count', 'event_within', 'time_since',
})
NUMERIC_CMP_OPS = frozenset({'lt', '<', 'lte', '<=', 'gt', '>', 'gte', '>=', 'eq', '=='})
_NUM_INEQ_OPS = frozenset({'lt', '<', 'lte', '<=', 'gt', '>', 'gte', '>='})
_NORM_INEQ = {'<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte'}
_ABSENT_OPS = frozenset({'absent', 'not_present', 'neg'})
_BRIDGE_FACT_PREFIXES = (
    'hypothesis:', 'active_hypothesis:', 'critical_differential:', 'finding:', 'absent_finding:',
    'hyp_alert:', 'calc:', 'backward:', 'specimen_invalid:', 'specimen_', 'active_intervention:',
    'intervention_given:', 'chronic:', 'patient_sex:', 'patient_state:', 'allergy:',
    'home_med:', 'profile:', 'pgx:', 'hepatic:', 'peds_stage:', 'peds_preterm:',
)
_DERIVED_MEAS_PREFIXES = (
    'hyp_score_', 'hyp_cf_', 'metric_', 'backward_cf_', 'calc_',
    'cumulative_', 'rate_', 'hours_on_', 'hours_since_', 'profile_',
)
_DERIVED_MEAS_SUFFIXES = ('_baseline', '_delta_from_baseline', '_ratio_to_baseline')
_PROFILE_MEAS_KEYS = frozenset({
    'sex_female', 'bmi', 'ibw_kg', 'adj_bw_kg', 'bsa_m2', 'age_adjusted_ddimer_uln',
    'cockcroft_gault_crcl', 'ckd_epi_egfr', 'ckd_epi_cr_cysc_egfr', 'ckd_epi_cysc_egfr',
    'bedside_schwartz_egfr',
    'child_pugh_score', 'gestational_age_weeks', 'trimester',
    'birth_gestational_age_weeks', 'postmenstrual_age_weeks',
    'age_years', 'age_days', 'age_months',
})
_TEMPORAL_SOURCE_KEYS = ('series', 'event', 'from_event', 'to_event', 'ref_event')

# affine unit tables: canonical = (val + pre_offset) * scale

ANALYTE_UNITS: dict[str, dict[str, tuple[float, float]]] = {
    'creatinine': {
        'mg/dl': (0., 1.), 'umol/l': (0., 1. / 88.4),
        'micromol/l': (0., 1. / 88.4), 'mmol/l': (0., 1000. / 88.4),
    },
    'glucose': {'mg/dl': (0., 1.), 'mmol/l': (0., 18.0182), 'g/l': (0., 100.)},
    'calcium': {'mg/dl': (0., 1.), 'mmol/l': (0., 4.008), 'meq/l': (0., 2.004), 'g/l': (0., 100.)},
    'albumin': {'g/dl': (0., 1.), 'g/l': (0., 0.1), 'mg/dl': (0., 1e-3)},
    'bilirubin': {'mg/dl': (0., 1.), 'umol/l': (0., 1. / 17.1), 'micromol/l': (0., 1. / 17.1)},
    'bun': {'mg/dl': (0., 1.), 'mmol/l': (0., 2.801)},
    'lactate': {'mmol/l': (0., 1.), 'meq/l': (0., 1.), 'mg/dl': (0., 1. / 9.008)},
    'electrolyte': {
        'meq/l': (0., 1.), 'mmol/l': (0., 1.), 'meq/dl': (0., 10.), 'mmol/dl': (0., 10.),
        'meq/ml': (0., 1000.), 'mmol/ml': (0., 1000.),
    },
    'platelets': {
        **{u: (0., 1.) for u in (
            '10^9/l', 'x10^9/l', 'k/ul', '10^3/ul', 'x10^3/ul', '10^3/mm^3', 'k/mm^3', 'billion/l',
        )},
        **{u: (0., 10.) for u in ('10^4/ul', 'x10^4/ul', '10^4/mm^3', 'x10^4/mm^3')},
        **{u: (0., 1e-3) for u in ('/ul', 'ul', '/mm^3', 'mm^3', 'cells/ul', 'perul')},
        **{u: (0., 1e-9) for u in ('/l', 'l', 'cells/l')},
    },
    'wbc': {
        **{u: (0., 1.) for u in (
            '10^9/l', 'x10^9/l', 'k/ul', '10^3/ul', 'x10^3/ul', '10^3/mm^3', 'k/mm^3',
        )},
        **{u: (0., 1e-3) for u in ('/ul', 'ul', '/mm^3', 'mm^3', 'cells/ul')},
    },
    'hemoglobin': {'g/dl': (0., 1.), 'g/l': (0., 0.1), 'mmol/l': (0., 1.6114)},
    'troponin': {
        'ng/l': (0., 1.), 'pg/ml': (0., 1.), 'ng/ml': (0., 1000.), 'ug/l': (0., 1000.), 'ng/dl': (0., 10.),
    },
    'temperature': {
        **{u: (0., 1.) for u in ('c', 'degc', 'celsius')},
        **{u: (-32., 5. / 9.) for u in ('f', 'degf', 'fahrenheit')},
        **{u: (-273.15, 1.) for u in ('k', 'kelvin')},
    },
    'weight': {
        'kg': (0., 1.), 'lb': (0., 0.45359237), 'lbs': (0., 0.45359237),
        'g': (0., 1e-3), 'oz': (0., 0.028349523125),
    },
    'height': {
        'cm': (0., 1.), 'm': (0., 100.), 'mm': (0., 0.1), 'in': (0., 2.54),
        'inch': (0., 2.54), 'inches': (0., 2.54), 'ft': (0., 30.48), 'feet': (0., 30.48),
    },
    'pressure': {'mmhg': (0., 1.), 'kpa': (0., 7.50061683)},
    'cystatin_c': {'mg/l': (0., 1.), 'ug/ml': (0., 1.), 'mg/dl': (0., 10.)},
    'uacr': {'mg/g': (0., 1.), 'ug/mg': (0., 1.), 'mg/mmol': (0., 8.84), 'g/g': (0., 1000.)},
    'upcr': {'mg/g': (0., 1.), 'ug/mg': (0., 1.), 'g/g': (0., 1000.), 'mg/mmol': (0., 8.84)},
    'phosphorus': {'mg/dl': (0., 1.), 'mmol/l': (0., 3.097)},
    'magnesium': {'mg/dl': (0., 1.), 'mmol/l': (0., 2.431), 'meq/l': (0., 1.215)},
    'uric_acid': {'mg/dl': (0., 1.), 'umol/l': (0., 1. / 59.48), 'micromol/l': (0., 1. / 59.48), 'mmol/l': (0., 16.81)},
    'pth': {'pg/ml': (0., 1.), 'ng/l': (0., 1.), 'pmol/l': (0., 9.43)},
    'volume': {'l': (0., 1.), 'liter': (0., 1.), 'liters': (0., 1.), 'ml': (0., 1e-3)},
    'flow': {'l/s': (0., 1.), 'l/sec': (0., 1.), 'l/min': (0., 1. / 60.)},
    'fio2': {'fraction': (0., 1.), 'ratio': (0., 1.), 'pct': (0., 0.01), '%': (0., 0.01), 'percent': (0., 0.01)},
    'dlco': {'ml/min/mmhg': (0., 1.), 'mmol/min/kpa': (0., 2.987)},
    'd_dimer': {'ng/ml': (0., 1.), 'ug/l': (0., 1.), 'mg/l': (0., 1000.), 'ug/ml': (0., 1000.)},
    'eosinophils': {
        **{u: (0., 1.) for u in ('cells/ul', '/ul', 'ul', '/mm^3', 'mm^3', 'perul')},
        **{u: (0., 1000.) for u in ('10^9/l', 'x10^9/l', 'k/ul', '10^3/ul', 'x10^3/ul')},
    },
    'crp': {'mg/l': (0., 1.), 'ug/ml': (0., 1.), 'mg/dl': (0., 10.)},
    'cd4': {
        **{u: (0., 1.) for u in ('cells/ul', '/ul', 'ul', 'cells/mm^3', '/mm^3', 'mm^3')},
        **{u: (0., 1000.) for u in ('10^9/l', 'x10^9/l', 'k/ul', '10^3/ul')},
    },
    'mic': {'mg/l': (0., 1.), 'ug/ml': (0., 1.), 'mcg/ml': (0., 1.)},
    'disk_mm': {'mm': (0., 1.), 'cm': (0., 10.)},
    'vancomycin_level': {'mg/l': (0., 1.), 'ug/ml': (0., 1.), 'mcg/ml': (0., 1.)},
    'time': {
        **{u: (0., 1.) for u in ('h', 'hr', 'hrs', 'hour', 'hours')},
        **{u: (0., 1. / 60.) for u in ('min', 'mins', 'minute', 'minutes')},
        **{u: (0., 1. / 3600.) for u in ('s', 'sec', 'secs', 'second', 'seconds')},
        **{u: (0., 24.) for u in ('d', 'day', 'days')},
        **{u: (0., 168.) for u in ('wk', 'wks', 'week', 'weeks')},
    },
}

_DOSING_AMOUNT_UNITS: dict[str, tuple[str, float]] = {
    'ng': ('mass', 1e-6), 'mcg': ('mass', 1e-3), 'ug': ('mass', 1e-3), 'mg': ('mass', 1.),
    **{u: ('mass', 1000.) for u in ('g', 'gm', 'gram', 'grams')},
    'ul': ('volume', 1e-3), 'ml': ('volume', 1.),
    **{u: ('volume', 1000.) for u in ('l', 'liter', 'liters')},
    **{u: ('units', 1e-3) for u in ('mu', 'milliunit', 'milliunits')},
    **{u: ('units', 1.) for u in ('u', 'unit', 'units', 'iu')},
    'ku': ('units', 1000.), 'umol': ('moles', 1e-3), 'mmol': ('moles', 1.),
    'mol': ('moles', 1000.), 'meq': ('equiv', 1.), 'eq': ('equiv', 1000.),
}
_DOSING_NORM_UNITS = {'kg': 'kg', 'm2': 'm2', 'm^2': 'm2', 'm²': 'm2', 'bsa': 'm2'}
_DOSING_TIME_HOURS = {u: scale for u, (_, scale) in ANALYTE_UNITS['time'].items()}

_NIM_CORE = None
_ENGINE_BACKENDS: dict[str, Callable[[], Any]] = {}
_DEFAULT_ENGINE_BACKEND: ContextVar[Any] = ContextVar('clinical_expert_engine_backend', default = 'nim')
_ADAPTER_CORE_CACHE: dict[int, RDBMSCore] = {}

# core helpers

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
    encoded = json.dumps(obj, sort_keys = True, separators = (',', ':'), default = str).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()[:16]

def _norm_unit(unit: str) -> str:
    return unit.strip().lower().replace('µ', 'u').replace('μ', 'u').replace('°', '').replace(' ', '')

def _is_valid_specimen_quality(quality: Any) -> bool:
    if not exists(quality):
        return True
    return str(quality).strip().lower() in ('', 'valid', 'ok', 'normal')

def _specimen_invalid_facts(invalid_items: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(
        fk for it in invalid_items
        for fk in (f"specimen_invalid:{it['key']}", f"specimen_{it['quality']}:{it['key']}")
    ))

def _iter_keyed(container: Any):
    if isinstance(container, dict):
        for key, item in container.items():
            if isinstance(item, dict):
                yield item.get('id', key), item
            else:
                yield key, {}
    elif isinstance(container, list):
        for item in container:
            yield item['id'], item

def _parse_time_val(t: Any) -> float:
    if is_finite_number(t):
        return float(t)
    if isinstance(t, str):
        return datetime.fromisoformat(t.strip().replace('Z', '+00:00')).timestamp() / 3600.
    raise ValueError(f'unsupported timestamp value: {t!r}')

def _eval_num_cmp(op: str, lhs: float, rhs: float) -> bool:
    op_lower = op.lower()
    if op_lower in ('lt', '<'):
        return lhs < rhs
    if op_lower in ('lte', '<='):
        return lhs <= rhs
    if op_lower in ('gt', '>'):
        return lhs > rhs
    if op_lower in ('gte', '>='):
        return lhs >= rhs
    if op_lower in ('eq', '=='):
        return abs(lhs - rhs) <= CF_EPS
    if op_lower in ('ne', '!='):
        return abs(lhs - rhs) > CF_EPS
    raise ValueError(f'unknown numeric comparison op: {op!r}')

def _safe_float(raw: Any) -> float | None:
    if not exists(raw) or isinstance(raw, bool):
        return None
    try:
        fv = float(raw)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None

def get_nim_core():
    global _NIM_CORE
    if not exists(_NIM_CORE):
        import nimporter_plus  # noqa: F401
        from clinical_calculator_tooluse.nim import expert_engine
        _NIM_CORE = expert_engine
    return _NIM_CORE

def register_engine_backend(name: str, factory: Callable[[], Any]):
    """Register a custom engine backend factory by name (e.g. 'postgres_prod', 'custom_pg')."""
    key = name.strip().lower()
    if not key:
        raise ValueError('backend name must be non-empty')
    _ENGINE_BACKENDS[key] = factory

def get_default_engine_backend() -> Any:
    return _DEFAULT_ENGINE_BACKEND.get()

def set_default_engine_backend(backend: Any):
    _DEFAULT_ENGINE_BACKEND.set(default(backend, 'nim'))

@contextmanager
def use_engine_backend(backend: Any):
    """Context manager to swap the active expert-system engine backend cleanly."""
    token = _DEFAULT_ENGINE_BACKEND.set(default(backend, 'nim'))
    try:
        yield backend
    finally:
        _DEFAULT_ENGINE_BACKEND.reset(token)

def engine_backend_cache_key(backend: Any = None) -> tuple[Any, ...]:
    spec = backend if exists(backend) else get_default_engine_backend()
    if isinstance(spec, str):
        raw = spec.strip()
        low = raw.lower()
        if low in ('postgresql', 'postgres', 'pg', 'rdbms'):
            return ('postgresql', 'ephemeral')
        if low.startswith(('postgresql://', 'postgres://')):
            return ('postgresql', raw)
        return (low,)
    if isinstance(spec, RDBMSCore):
        return ('rdbms_core', id(spec))
    if isinstance(spec, RDBMSAdapter):
        return ('rdbms_adapter', id(spec))
    return ('custom', id(spec))

def _backend_display_name(core: Any) -> str:
    return core.dialect.name if isinstance(core, RDBMSCore) else getattr(core, 'backend_name', 'nim')

def resolve_engine_core(backend: Any = None) -> tuple[Any, str]:
    """Resolve a backend specifier ('nim', 'postgresql', 'postgresql://...', RDBMSAdapter, RDBMSCore, or custom) to (core, name)."""
    spec = backend if exists(backend) else get_default_engine_backend()
    if isinstance(spec, str):
        raw = spec.strip()
        low = raw.lower()
        if low == 'nim':
            return get_nim_core(), 'nim'
        if low in ('postgresql', 'postgres', 'pg', 'rdbms'):
            core = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
            return core, core.dialect.name
        if low.startswith(('postgresql://', 'postgres://')):
            core = RDBMSCore(PostgreSQLAdapter(raw))
            return core, core.dialect.name
        if low in _ENGINE_BACKENDS:
            core = _ENGINE_BACKENDS[low]()
            return core, _backend_display_name(core)
        raise ValueError(
            f"unknown engine backend {spec!r}; expected 'nim', 'postgresql', 'postgres', 'rdbms', "
            f"'postgresql://...', registered backend {sorted(_ENGINE_BACKENDS)}, RDBMSAdapter, or RDBMSCore"
        )
    if isinstance(spec, RDBMSCore):
        return spec, spec.dialect.name
    if isinstance(spec, RDBMSAdapter):
        aid = id(spec)
        core = _ADAPTER_CORE_CACHE.get(aid)
        if not exists(core) or core.adapter is not spec:
            core = RDBMSCore(spec)
            _ADAPTER_CORE_CACHE[aid] = core
        return core, core.dialect.name
    if callable(spec):
        core = spec()
        return core, _backend_display_name(core)
    if all(hasattr(spec, m) for m in ('create_backward_engine', 'create_hypothesis_engine', 'create_reactive_engine')):
        return spec, _backend_display_name(spec)
    raise ValueError(f'unsupported engine backend: {spec!r}')

def combine_cf(cf1: float, cf2: float, *, eps: float = CF_EPS) -> float:
    if not (math.isfinite(cf1) and math.isfinite(cf2)):
        raise ValueError('certainty factors must be finite')
    if cf1 == 0.:
        return max(CF_MIN, min(CF_MAX, cf2))
    if cf2 == 0.:
        return max(CF_MIN, min(CF_MAX, cf1))

    if cf1 > 0. and cf2 > 0.:
        out = cf1 + cf2 * (CF_MAX - cf1)
    elif cf1 < 0. and cf2 < 0.:
        out = cf1 + cf2 * (CF_MAX + cf1)
    else:
        denom = CF_MAX - min(abs(cf1), abs(cf2))
        out = 0. if denom <= eps else (cf1 + cf2) / denom

    return max(CF_MIN, min(CF_MAX, out))

def run_calculators(
    calculator_inputs: dict[str, dict[str, Any]],
    registry: dict[str, Callable[..., Any]],
    *, label_attrs: tuple[str, ...] = (), score_digits: int = DEFAULT_SCORE_DIGITS,
) -> dict[str, dict[str, Any]]:
    outputs: dict[str, dict[str, Any]] = {}
    for name, kwargs in calculator_inputs.items():
        if name not in registry:
            raise ValueError(f'unknown calculator: {name}')

        res = registry[name](**kwargs)
        if is_finite_number(res):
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

# unit, dosing & measurement normalization

def register_analyte_units(analyte: str, unit_table: dict[str, tuple[float, float]]):
    akey = analyte.strip().lower()
    if not akey:
        raise ValueError('analyte name must be non-empty')
    normalized = {_norm_unit(u): (float(pre), float(sc)) for u, (pre, sc) in unit_table.items()}
    ANALYTE_UNITS.setdefault(akey, {}).update(normalized)

def convert_clinical_unit(
    val: float, from_unit: str, to_unit: str,
    *, analyte: str | None = None, custom_conversions: dict[str, Any] | None = None,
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
            if is_finite_number(spec):
                return fval * float(spec)
            if isinstance(spec, dict):
                pre_off = float(spec.get('pre_offset', 0.))
                scale = float(spec.get('scale', 1.))
                post_off = float(spec.get('offset', spec.get('post_offset', 0.)))
                return (fval + pre_off) * scale + post_off

    table = None
    if exists(analyte):
        akey = analyte.strip().lower()
        if akey not in ANALYTE_UNITS:
            raise ValueError(f'unknown clinical analyte for unit conversion: {analyte!r}')
        table = ANALYTE_UNITS[akey]
    else:
        matches = [tbl for tbl in ANALYTE_UNITS.values() if u_from in tbl and u_to in tbl]
        if len(matches) > 1:
            raise ValueError(f'ambiguous unit conversion {from_unit!r} -> {to_unit!r}; specify analyte')
        table = matches[0] if matches else None

    if not exists(table) or u_from not in table or u_to not in table:
        suffix = f' for {analyte}' if exists(analyte) else ''
        raise ValueError(f'unsupported unit conversion {from_unit!r} -> {to_unit!r}{suffix}')

    pre1, sc1 = table[u_from]
    pre2, sc2 = table[u_to]
    return ((fval + pre1) * sc1 / sc2) - pre2

def _norm_dosing_token(unit: str) -> str:
    return (
        unit.strip().lower()
        .replace('µ', 'u').replace('μ', 'u').replace('²', '2')
        .replace('m^2', 'm2').replace(' ', '').replace('per_', '/')
    )

def parse_dosing_unit(unit: str) -> tuple[str, float, str | None, float | None] | None:
    parts = [p for p in _norm_dosing_token(unit).split('/') if p]
    if not parts or len(parts) > 3 or parts[0] not in _DOSING_AMOUNT_UNITS:
        return None

    dim, scale = _DOSING_AMOUNT_UNITS[parts[0]]
    norm_kind = None
    time_hours = None
    for part in parts[1:]:
        if part in _DOSING_NORM_UNITS and not exists(norm_kind):
            norm_kind = _DOSING_NORM_UNITS[part]
        elif part in _DOSING_TIME_HOURS and not exists(time_hours):
            time_hours = _DOSING_TIME_HOURS[part]
        else:
            return None
    return dim, scale, norm_kind, time_hours

def rate_time_multiplier_per_hour(unit: str) -> float:
    parsed = parse_dosing_unit(unit)
    if exists(parsed) and exists(parsed[3]) and parsed[3] > 0.:
        return 1. / parsed[3]

    tok = _norm_dosing_token(unit)
    suffix_hours = (
        ('/s', 1. / 3600.), ('/sec', 1. / 3600.), ('/min', 1. / 60.),
        ('/day', 24.), ('/d', 24.), ('/wk', 168.), ('/week', 168.),
    )
    for suffix, hours in suffix_hours:
        if tok.endswith(suffix):
            return 1. / hours
    return 1.

def convert_intervention_quantity(
    val: float, given_unit: str, target_unit: str,
    *, weight_kg: float | None = None, bsa_m2: float | None = None,
) -> tuple[float, str, bool]:
    if not given_unit or not target_unit:
        return val, target_unit or given_unit, True
    if _norm_dosing_token(given_unit) == _norm_dosing_token(target_unit):
        return val, target_unit, True

    parsed_from = parse_dosing_unit(given_unit)
    parsed_to = parse_dosing_unit(target_unit)
    if not exists(parsed_from) or not exists(parsed_to):
        return val, given_unit, False

    from_dim, from_scale, from_norm, from_time = parsed_from
    to_dim, to_scale, to_norm, to_time = parsed_to
    if from_dim != to_dim or exists(from_time) != exists(to_time):
        return val, given_unit, False

    scalars = dict(
        kg = float(weight_kg) if is_finite_number(weight_kg) and float(weight_kg) > 0. else None,
        m2 = float(bsa_m2) if is_finite_number(bsa_m2) and float(bsa_m2) > 0. else None,
    )

    out = float(val) * from_scale
    if exists(from_norm):
        if not exists(scalars[from_norm]):
            return val, given_unit, False
        out *= scalars[from_norm]
    if exists(to_norm):
        if not exists(scalars[to_norm]):
            return val, given_unit, False
        out /= scalars[to_norm]
    if exists(from_time) and exists(to_time):
        out *= to_time / from_time
    return out / to_scale, target_unit, True

def _convert_with_spec(
    val: float, src_unit: str | None, key: str, specs: dict[str, dict[str, Any]],
    log: list[dict[str, Any]], *, log_key: str | None = None,
    label: str = 'measurement', t: float | None = None,
) -> float:
    if not exists(src_unit):
        return val

    bare = key.split('.', 1)[1] if '.' in key else key
    spec = specs.get(key) or (specs.get(bare) if label == 'fact' else None)
    if not exists(spec):
        raise ValueError(
            f'unit {src_unit!r} provided for {label} {key!r}, '
            f'but KB declares no canonical unit for {key!r}'
        )

    target = spec.get('canonical') or spec.get('unit')
    if not exists(target):
        return val

    conv = convert_clinical_unit(
        val, src_unit, target, analyte = spec.get('analyte'), custom_conversions = spec.get('conversions'),
    )
    if _norm_unit(src_unit) != _norm_unit(target):
        entry = dict(
            key = default(log_key, key), raw_value = val, from_unit = src_unit,
            value = round(conv, DEFAULT_SCORE_DIGITS), to_unit = target,
        )
        if exists(t):
            entry['t'] = t
        log.append(entry)
    return conv

def normalize_measurements(
    measurements: dict[str, Any] | None, *,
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
                        key = key, quality = str(qual).strip().lower(), specimen_id = raw.get('specimen_id'),
                        raw_value = raw.get('value'), unit = raw.get('unit') or m_units.get(key),
                    ))
                continue
            val = float(raw['value'])
            src_unit = raw.get('unit') or m_units.get(key)
        else:
            val = float(raw)
            src_unit = m_units.get(key)

        if not math.isfinite(val):
            raise ValueError(f'non-finite measurement for {key}: {raw!r}')
        out[key] = _convert_with_spec(val, src_unit, key, specs, log)

    return out, log

def normalize_backward_facts(
    facts: dict[str, Any] | None, *,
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
        elif (key in m_units or bare in m_units) and is_finite_number(raw):
            src_unit = m_units.get(key, m_units.get(bare))
            val = float(raw)
            cf = None
        else:
            out[key] = raw
            continue

        conv = _convert_with_spec(val, src_unit, key, specs, log, label = 'fact')
        out[key] = dict(value = conv, cf = float(cf)) if exists(cf) else conv

    return out, log

# temporal features & patient profile derivations

def _normalize_series_and_events(
    series: dict[str, list[Any]] | None,
    events: dict[str, list[Any]] | None, *,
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
                    if exists(invalid_samples):
                        invalid_samples.append(dict(
                            key = key, t = ts, value = _safe_float(raw_val), unit = src_unit,
                            quality = str(qual).strip().lower(), specimen_id = pt.get('specimen_id'),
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
            val = _convert_with_spec(
                val, src_unit, key, specs, conv_log, log_key = f'series:{key}', label = 'series', t = ts,
            )
            parsed.append((ts, val))
        parsed.sort(key = lambda p: p[0])
        norm_series[key] = parsed

    for ename, evs in default(events, {}).items():
        ts_list = []
        for item in (evs if isinstance(evs, (list, tuple)) else [evs]):
            if isinstance(item, dict):
                tv = _parse_time_val(item.get('t', item.get('time', item.get('hours'))))
                if 'unit' in item:
                    tv = convert_clinical_unit(tv, item['unit'], 'h', analyte = 'time')
                ts_list.append(tv)
            else:
                ts_list.append(_parse_time_val(item))
        ts_list.sort()
        norm_events[ename] = ts_list

    return norm_series, norm_events, conv_log

def evaluate_temporal_features(
    specs: list[dict[str, Any]] | None, *,
    series: dict[str, list[Any]] | None = None,
    events: dict[str, list[Any]] | None = None,
    now: float | str | None = None,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
) -> tuple[dict[str, float], list[str], list[str], dict[str, Any], list[dict[str, Any]]]:
    invalid_samples: list[dict[str, Any]] = []
    norm_series, norm_events, conv_log = _normalize_series_and_events(
        series, events, unit_specs = unit_specs,
        measurement_units = measurement_units, invalid_samples = invalid_samples,
    )

    all_ts = (
        [t for pts in norm_series.values() for t, _ in pts]
        + [t for ts in norm_events.values() for t in ts]
        + [item['t'] for item in invalid_samples]
    )
    now_h = _parse_time_val(now) if exists(now) else (max(all_ts) if all_ts else 0.)

    derived_meas: dict[str, float] = {}
    derived_findings: list[str] = []
    derived_facts = _specimen_invalid_facts([i for i in invalid_samples if i['t'] <= now_h + CF_EPS])

    latest_series: dict[str, float] = {}
    for key, pts in norm_series.items():
        elig = [(t, v) for t, v in pts if t <= now_h + CF_EPS]
        if elig:
            latest_series[key] = elig[-1][1]

    for spec in default(specs, ()):
        fid = spec['id']
        op = str(spec.get('op', spec.get('kind', 'delta'))).lower()
        win_h = float(spec['window_hours']) if exists(spec.get('window_hours')) else None
        val: float | None = None

        if op == 'event_within':
            ev_times = norm_events.get(spec['event'], ())
            if exists(spec.get('ref_event')):
                ref_events = norm_events.get(spec['ref_event'])
                ref_t = ref_events[0] if ref_events else None
            else:
                ref_t = now_h

            direction = str(spec.get('direction', 'before')).lower()
            if exists(ref_t) and exists(win_h):
                if direction == 'after':
                    hit = any(ref_t - CF_EPS <= et <= ref_t + win_h + CF_EPS for et in ev_times)
                elif direction == 'either':
                    hit = any(abs(et - ref_t) <= win_h + CF_EPS for et in ev_times)
                else:
                    hit = any(ref_t - win_h - CF_EPS <= et <= ref_t + CF_EPS for et in ev_times)
            else:
                hit = exists(ref_t) and bool(ev_times)
            val = 1. if hit else 0.

        elif op == 'time_since':
            if 'from_event' in spec and 'to_event' in spec:
                tf = norm_events.get(spec['from_event'], ())
                tt = norm_events.get(spec['to_event'], ())
                if tf and tt:
                    if str(spec.get('mode', 'first')).lower() == 'latest':
                        val = tt[-1] - tf[-1]
                    else:
                        val = tt[0] - tf[0]
            else:
                ev_times = [t for t in norm_events.get(spec['event'], ()) if t <= now_h + CF_EPS]
                if ev_times:
                    val = now_h - ev_times[-1]

        elif op in TEMPORAL_OPS:
            pts = [
                (t, v) for t, v in norm_series.get(spec['series'], ())
                if t <= now_h + CF_EPS and (not exists(win_h) or t >= now_h - win_h - CF_EPS)
            ]
            two_sample_ops = ('delta', 'ratio', 'rate', 'max_increase', 'max_decrease', 'excursion')
            min_n = int(spec.get('min_samples', 2 if op in two_sample_ops else 1))

            if op == 'count':
                if 'cmp_op' in spec or 'threshold' in spec:
                    cmp_op = str(spec.get('cmp_op', 'gte'))
                    threshold = float(spec['threshold'])
                    val = float(sum(_eval_num_cmp(cmp_op, v, threshold) for _, v in pts))
                else:
                    val = float(len(pts))
            elif len(pts) >= min_n:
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
                elif op == 'excursion':
                    val = max(vals) - min(vals)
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
                        val = ((vals[-1] - vals[0]) / dt) * float(spec.get('per_hours', 1.))
                elif op in ('max_increase', 'max_decrease'):
                    ext = vals[0]
                    best = 0.
                    for v in vals[1:]:
                        if op == 'max_increase':
                            best = max(best, v - ext)
                            ext = min(ext, v)
                        else:
                            best = max(best, ext - v)
                            ext = max(ext, v)
                    val = best
                elif op in ('sustained_duration', 'consecutive_count'):
                    cop = str(spec.get('cmp_op', spec.get('predicate_op', 'lt')))
                    thr = float(spec.get('threshold', spec.get('value')))
                    run: list[float] = []
                    for t, v in reversed(pts):
                        if _eval_num_cmp(cop, v, thr):
                            run.append(t)
                        else:
                            break
                    if op == 'consecutive_count':
                        val = float(len(run))
                    else:
                        val = (run[0] - run[-1]) if len(run) >= 2 else 0.

        if exists(val) and math.isfinite(val):
            derived_meas[fid] = round(val, DEFAULT_SCORE_DIGITS)
            if op == 'event_within' and val >= 0.5:
                if spec.get('derive_finding'):
                    derived_findings.append(spec['derive_finding'])
                if spec.get('assert_fact'):
                    derived_facts.append(spec['assert_fact'])

    summary = dict(
        now_hours = round(now_h, DEFAULT_SCORE_DIGITS), latest_series = latest_series,
        features = dict(derived_meas), derived_findings = list(derived_findings),
        derived_facts = list(derived_facts),
        invalid_samples = [i for i in invalid_samples if i['t'] <= now_h + CF_EPS],
    )
    return derived_meas, derived_findings, derived_facts, summary, conv_log

def derive_patient_profile_metrics(
    profile: dict[str, Any] | None, current_meas: dict[str, float], *,
    unit_specs: dict[str, dict[str, Any]] | None = None,
    measurement_units: dict[str, str] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    if not isinstance(profile, dict):
        return {}, {}

    d_meas: dict[str, float] = {}
    d_facts: dict[str, str] = {}

    def _tags(raw: Any) -> list[str]:
        if isinstance(raw, str) and raw.strip():
            return [raw]
        if isinstance(raw, (list, tuple, set)):
            return [x for x in raw if isinstance(x, str) and x.strip()]
        return []

    def _pos_measure(raw: Any, canon: str, analyte: str) -> float | None:
        if isinstance(raw, dict) and 'value' in raw:
            fv = _safe_float(raw.get('value'))
            v = convert_clinical_unit(fv, raw.get('unit', canon), canon, analyte = analyte) if exists(fv) else None
        else:
            v = _safe_float(raw)
        return v if exists(v) and math.isfinite(v) and v > 0. else None

    age_f = _safe_float(profile.get('age_years', profile.get('age', current_meas.get('age_years'))))
    age_mo = _safe_float(profile.get('age_months', current_meas.get('age_months')))
    age_wk = _safe_float(profile.get('age_weeks'))
    age_d = _safe_float(profile.get('age_days', current_meas.get('age_days')))

    if exists(age_d) and age_d >= 0.:
        if not exists(age_f):
            age_f = age_d / 365.25
        if not exists(age_mo):
            age_mo = age_d / 30.4375
    elif exists(age_wk) and age_wk >= 0.:
        age_d = age_wk * 7.0
        if not exists(age_mo):
            age_mo = age_d / 30.4375
        if not exists(age_f):
            age_f = age_d / 365.25
    elif exists(age_mo) and age_mo >= 0.:
        if not exists(age_f):
            age_f = age_mo / 12.0
        age_d = age_mo * 30.4375
    elif exists(age_f) and age_f >= 0.:
        age_mo = age_f * 12.0
        age_d = age_f * 365.25
    if exists(age_f) and age_f < 0.:
        age_f = age_mo = age_d = None

    is_ped = exists(age_f) and age_f < 18.
    if exists(age_f):
        d_meas['age_years'] = round(age_f, DEFAULT_SCORE_DIGITS)
        if exists(age_d) and age_d >= 0.:
            d_meas['age_days'] = round(age_d, DEFAULT_SCORE_DIGITS)
        if exists(age_mo) and age_mo >= 0.:
            d_meas['age_months'] = round(age_mo, DEFAULT_SCORE_DIGITS)
        if is_ped:
            d_facts['patient_state:pediatric'] = 'true'
            if exists(age_d) and age_d <= 28.0:
                d_facts['peds_stage:neonate'] = 'true'
            elif exists(age_mo) and age_mo < 12.0:
                d_facts['peds_stage:infant'] = 'true'
            elif exists(age_mo) and age_mo < 24.0:
                d_facts['peds_stage:toddler'] = 'true'
            elif age_f < 6.0:
                d_facts['peds_stage:early_childhood'] = 'true'
            elif age_f < 12.0:
                d_facts['peds_stage:middle_childhood'] = 'true'
            else:
                d_facts['peds_stage:adolescent'] = 'true'
        else:
            d_meas['age_adjusted_ddimer_uln'] = max(500., age_f * 10.) if age_f > 50. else 500.

    sex_norm = None
    if exists(profile.get('sex')) and not isinstance(profile['sex'], bool):
        sex_str = str(profile['sex']).strip().lower()
        if sex_str in ('f', 'female', 'm', 'male'):
            sex_norm = 'female' if sex_str in ('f', 'female') else 'male'
            d_meas['sex_female'] = 1. if sex_norm == 'female' else 0.
            d_facts[f'patient_sex:{sex_norm}'] = 'true'

    height_cm = _pos_measure(profile.get('height_cm', profile.get('height')), 'cm', 'height')
    weight_kg = _pos_measure(
        profile.get('weight_kg', profile.get('weight', current_meas.get('weight_kg'))), 'kg', 'weight',
    )
    if exists(height_cm):
        d_meas['height_cm'] = round(height_cm, DEFAULT_SCORE_DIGITS)
    if exists(weight_kg):
        d_meas['weight_kg'] = round(weight_kg, DEFAULT_SCORE_DIGITS)

    adj_bw_kg = None
    if exists(height_cm):
        if exists(weight_kg):
            height_m = height_cm / 100.
            d_meas['bmi'] = round(weight_kg / (height_m * height_m), DEFAULT_SCORE_DIGITS)
            d_meas['bsa_m2'] = round(math.sqrt(height_cm * weight_kg / 3600.), DEFAULT_SCORE_DIGITS)
        if not is_ped and (exists(age_f) or height_cm >= 145.):
            base = 45.5 if sex_norm == 'female' else (50. if sex_norm == 'male' else 47.75)
            ibw = max(30., base + 2.3 * (height_cm / 2.54 - 60.))
            d_meas['ibw_kg'] = round(ibw, DEFAULT_SCORE_DIGITS)
            if exists(weight_kg):
                adj_bw_kg = weight_kg if weight_kg <= ibw else (ibw + 0.4 * (weight_kg - ibw))
                d_meas['adj_bw_kg'] = round(adj_bw_kg, DEFAULT_SCORE_DIGITS)

    scr = _safe_float(current_meas.get('serum_creatinine'))
    if not is_ped and exists(age_f) and exists(weight_kg) and exists(scr) and scr > CF_EPS:
        wt_cg = default(adj_bw_kg, weight_kg)
        sex_factor = 0.85 if sex_norm == 'female' else 1.
        crcl = max(0., ((140. - age_f) * wt_cg) / (72. * scr) * sex_factor)
        d_meas['cockcroft_gault_crcl'] = round(crcl, DEFAULT_SCORE_DIGITS)

    cysc = _safe_float(current_meas.get('cystatin_c', current_meas.get('serum_cystatin_c')))
    if not is_ped and exists(age_f) and exists(sex_norm) and exists(scr) and scr > CF_EPS:
        kappa = 0.7 if sex_norm == 'female' else 0.9
        alpha = -0.241 if sex_norm == 'female' else -0.302
        sex_mult = 1.012 if sex_norm == 'female' else 1.0
        ratio = scr / kappa
        egfr_val = 142. * (min(ratio, 1.) ** alpha) * (max(ratio, 1.) ** -1.200) * (0.9938 ** age_f) * sex_mult
        egfr_round = round(max(0., egfr_val), DEFAULT_SCORE_DIGITS)
        d_meas['ckd_epi_egfr'] = egfr_round
        if 'egfr' not in current_meas:
            d_meas['egfr'] = egfr_round

    if not is_ped and exists(age_f) and exists(sex_norm) and exists(cysc) and cysc > CF_EPS:
        c_ratio = cysc / 0.8
        cysc_sex = 0.932 if sex_norm == 'female' else 1.0
        cysc_egfr = 133. * (min(c_ratio, 1.) ** -0.499) * (max(c_ratio, 1.) ** -1.328) * (0.996 ** age_f) * cysc_sex
        d_meas['ckd_epi_cysc_egfr'] = round(max(0., cysc_egfr), DEFAULT_SCORE_DIGITS)
        if exists(scr) and scr > CF_EPS:
            # Inker et al., NEJM 2021 race-free combined Cr-CysC equation (KDIGO 2024 preferred confirmatory eGFR)
            kappa_cc = 0.7 if sex_norm == 'female' else 0.9
            alpha_cc = -0.219 if sex_norm == 'female' else -0.144
            sex_cc = 0.963 if sex_norm == 'female' else 1.0
            sr = scr / kappa_cc
            cc_egfr = (
                135. * (min(sr, 1.) ** alpha_cc) * (max(sr, 1.) ** -0.544)
                * (min(c_ratio, 1.) ** -0.323) * (max(c_ratio, 1.) ** -0.778)
                * (0.9961 ** age_f) * sex_cc
            )
            cc_round = round(max(0., cc_egfr), DEFAULT_SCORE_DIGITS)
            d_meas['ckd_epi_cr_cysc_egfr'] = cc_round
            if 'egfr' not in current_meas:
                d_meas['egfr'] = cc_round
        elif 'egfr' not in current_meas and 'egfr' not in d_meas:
            d_meas['egfr'] = d_meas['ckd_epi_cysc_egfr']

    # Bedside Schwartz (2009) pediatric eGFR (validated ages 1-17y; NOT applied <1y immature neonatal kidneys)
    if is_ped and exists(age_f) and age_f >= 1.0 and exists(height_cm) and exists(scr) and scr > CF_EPS:
        schwartz_round = round(max(0., 0.413 * height_cm / scr), DEFAULT_SCORE_DIGITS)
        d_meas['bedside_schwartz_egfr'] = schwartz_round
        if 'egfr' not in current_meas:
            d_meas['egfr'] = schwartz_round

    raw_rrt = profile.get('dialysis', profile.get('renal_replacement', profile.get('rrt')))
    if isinstance(raw_rrt, bool) and raw_rrt:
        d_facts['patient_state:hemodialysis'] = 'true'
    elif isinstance(raw_rrt, str) and raw_rrt.strip():
        rrt_slug = slugify_label(raw_rrt)
        if rrt_slug in ('hd', 'ihd', 'hemodialysis', 'esrd_hd', 'esrd_on_hd'):
            d_facts['patient_state:hemodialysis'] = 'true'
        elif rrt_slug in ('crrt', 'cvvh', 'cvvhd', 'cvvhdf', 'continuous_renal_replacement_therapy'):
            d_facts['patient_state:crrt'] = 'true'
        elif rrt_slug in ('pd', 'capd', 'ccpd', 'peritoneal_dialysis'):
            d_facts['patient_state:peritoneal_dialysis'] = 'true'

    raw_preg = profile.get('pregnant')
    has_preg = exists(raw_preg)
    if not has_preg:
        is_preg = False
    elif isinstance(raw_preg, bool):
        is_preg = raw_preg
    elif isinstance(raw_preg, (int, float)):
        is_preg = math.isfinite(float(raw_preg)) and float(raw_preg) != 0.
    else:
        is_preg = str(raw_preg).strip().lower() in ('true', '1', 'yes', 'y', 'on')

    # Disambiguate neonatal/infant birth gestational age vs maternal pregnancy gestational age
    birth_ga = _safe_float(profile.get('birth_gestational_age_weeks', profile.get('preterm_ga_weeks')))
    raw_ga = _safe_float(profile.get('gestational_age_weeks'))
    is_infant_ga = exists(age_f) and age_f < 2.0 and not (has_preg and is_preg)
    if not exists(birth_ga) and exists(raw_ga) and raw_ga > 0. and is_infant_ga:
        birth_ga = raw_ga
        raw_ga = None

    if exists(birth_ga) and 20.0 <= birth_ga <= 44.0:
        d_meas['birth_gestational_age_weeks'] = round(birth_ga, DEFAULT_SCORE_DIGITS)
        if exists(age_d) and age_d >= 0.:
            d_meas['postmenstrual_age_weeks'] = round(birth_ga + age_d / 7.0, DEFAULT_SCORE_DIGITS)
        if birth_ga < 37.0:
            d_facts['peds_stage:preterm'] = 'true'
            if birth_ga < 28.0:
                d_facts['peds_preterm:extremely_preterm'] = 'true'
            elif birth_ga < 32.0:
                d_facts['peds_preterm:very_preterm'] = 'true'
            else:
                d_facts['peds_preterm:moderate_late_preterm'] = 'true'

    if exists(raw_ga) and raw_ga > 0.:
        if not has_preg:
            is_preg = True
        if is_preg:
            d_meas['gestational_age_weeks'] = round(raw_ga, DEFAULT_SCORE_DIGITS)
            d_meas['trimester'] = 1. if raw_ga < 14. else (2. if raw_ga < 28. else 3.)
    if is_preg:
        d_facts['patient_state:pregnant'] = 'true'

    tag_groups = (
        ('chronic', ('comorbidities',)),
        ('patient_state', ('special_states', 'states')),
        ('allergy', ('allergies',)),
        ('home_med', ('medications', 'home_medications')),
    )
    for pfx, keys in tag_groups:
        for k in keys:
            for item in _tags(profile.get(k)):
                slug = slugify_label(item)
                if slug:
                    d_facts[f'{pfx}:{slug}'] = 'true'

    # Child-Pugh class / score derivation (explicit grade/score, or computed from labs when liver staging inputs exist)
    cp_class_set = False
    raw_cp_score = _safe_float(profile.get('child_pugh_score'))
    raw_cp = profile.get('child_pugh_class', profile.get('child_pugh'))
    if not exists(raw_cp_score) and exists(raw_cp) and not isinstance(raw_cp, bool):
        maybe_num = _safe_float(raw_cp)
        if exists(maybe_num):
            raw_cp_score = maybe_num
    if exists(raw_cp_score) and 5. <= raw_cp_score <= 15.:
        d_meas['child_pugh_score'] = round(raw_cp_score, DEFAULT_SCORE_DIGITS)
        cp_cls = 'a' if raw_cp_score <= 6. else ('b' if raw_cp_score <= 9. else 'c')
        d_facts[f'hepatic:child_pugh_{cp_cls}'] = 'true'
        cp_class_set = True
    elif isinstance(raw_cp, str) and raw_cp.strip():
        cp_slug = slugify_label(raw_cp)
        cp_map = {
            'a': 'a', 'class_a': 'a', 'child_pugh_a': 'a', 'child_pugh_class_a': 'a', 'mild': 'a',
            'b': 'b', 'class_b': 'b', 'child_pugh_b': 'b', 'child_pugh_class_b': 'b', 'moderate': 'b',
            'c': 'c', 'class_c': 'c', 'child_pugh_c': 'c', 'child_pugh_class_c': 'c', 'severe': 'c',
        }
        if cp_slug in cp_map:
            d_facts[f'hepatic:child_pugh_{cp_map[cp_slug]}'] = 'true'
            cp_class_set = True

    if not cp_class_set:
        has_asc_or_enc = exists(profile.get('ascites')) or exists(
            profile.get('encephalopathy', profile.get('hepatic_encephalopathy'))
        )
        has_cirr_tag = any(
            k in d_facts for k in (
                'chronic:cirrhosis', 'chronic:liver_cirrhosis',
                'chronic:decompensated_cirrhosis', 'chronic:chronic_liver_disease',
            )
        )
        bili_v = _safe_float(current_meas.get('bilirubin', current_meas.get('total_bilirubin')))
        alb_v = _safe_float(current_meas.get('albumin'))
        inr_v = _safe_float(current_meas.get('inr'))
        if (has_asc_or_enc or has_cirr_tag) and exists(bili_v) and exists(alb_v) and exists(inr_v):
            if bili_v >= 0. and alb_v > 0. and inr_v > 0.:
                asc_map = {
                    'none': 1, 'absent': 1, 'no': 1, '0': 1,
                    'mild': 2, 'slight': 2, 'moderate': 2, 'controlled': 2, '1': 2, '2': 2,
                    'severe': 3, 'tense': 3, 'refractory': 3, 'diuretic_refractory': 3, '3': 3,
                }
                enc_map = {
                    'none': 1, 'absent': 1, 'no': 1, 'grade_0': 1, '0': 1,
                    'mild': 2, 'moderate': 2, 'grade_1': 2, 'grade_2': 2, 'grade_1_2': 2, '1': 2, '2': 2,
                    'severe': 3, 'grade_3': 3, 'grade_4': 3, 'grade_3_4': 3, 'coma': 3, '3': 3, '4': 3,
                }
                asc_raw = slugify_label(str(profile.get('ascites', 'none')))
                enc_raw = slugify_label(str(profile.get('encephalopathy', profile.get('hepatic_encephalopathy', 'none'))))
                if asc_raw in asc_map and enc_raw in enc_map:
                    cp_pts = (
                        (1 if bili_v < 2.0 else (2 if bili_v <= 3.0 else 3))
                        + (1 if alb_v > 3.5 else (2 if alb_v >= 2.8 else 3))
                        + (1 if inr_v < 1.7 else (2 if inr_v <= 2.3 else 3))
                        + asc_map[asc_raw]
                        + enc_map[enc_raw]
                    )
                    d_meas['child_pugh_score'] = float(cp_pts)
                    cp_cls = 'a' if cp_pts <= 6 else ('b' if cp_pts <= 9 else 'c')
                    d_facts[f'hepatic:child_pugh_{cp_cls}'] = 'true'

    def _add_pgx_fact(gene_raw: str, state_raw: str):
        gslug = slugify_label(gene_raw)
        sslug = slugify_label(state_raw)
        if not gslug or not sslug:
            return
        if sslug.startswith(f'{gslug}_'):
            sslug = sslug[len(gslug) + 1:]
        if sslug:
            d_facts[f'pgx:{gslug}:{sslug}'] = 'true'

    for pgx_key in ('pgx', 'pharmacogenomics'):
        raw_pgx = profile.get(pgx_key)
        if isinstance(raw_pgx, dict):
            for gk, gv in raw_pgx.items():
                if not exists(gv):
                    continue
                vals = gv if isinstance(gv, (list, tuple, set)) else (gv,)
                for sv in vals:
                    if isinstance(sv, str) and sv.strip():
                        _add_pgx_fact(str(gk), sv)
        else:
            for item in _tags(raw_pgx):
                text = item.strip()
                if text.lower().startswith('pgx:'):
                    text = text[4:]
                if ':' in text and '*' not in text.split(':', 1)[0]:
                    gene_part, state_part = text.split(':', 1)
                    _add_pgx_fact(gene_part, state_part)
                elif '*' in text:
                    gene_part, state_part = text.split('*', 1)
                    _add_pgx_fact(gene_part, state_part)
                else:
                    parts = text.split(None, 1)
                    if len(parts) == 2:
                        _add_pgx_fact(parts[0], parts[1])
                    else:
                        slug = slugify_label(text)
                        if slug:
                            d_facts[f'pgx:{slug}'] = 'true'

    if isinstance(profile.get('attributes'), dict):
        for ak, av in profile['attributes'].items():
            kslug = slugify_label(ak)
            if not kslug or not exists(av):
                continue
            if isinstance(av, bool):
                d_facts[f'profile:{kslug}'] = 'true' if av else 'false'
                if av:
                    d_facts[f'profile:{kslug}:true'] = 'true'
            elif is_finite_number(av):
                d_meas[f'profile_{kslug}'] = round(float(av), DEFAULT_SCORE_DIGITS)
            elif isinstance(av, str) and av.strip():
                d_facts[f'profile:{kslug}'] = av.strip()
                vslug = slugify_label(av)
                if vslug:
                    d_facts[f'profile:{kslug}:{vslug}'] = 'true'

    if isinstance(profile.get('baselines'), dict) and profile['baselines']:
        norm_base, _ = normalize_measurements(
            profile['baselines'], unit_specs = unit_specs, measurement_units = measurement_units,
        )
        for lab, bval in norm_base.items():
            d_meas[f'{lab}_baseline'] = round(bval, DEFAULT_SCORE_DIGITS)
            if lab in current_meas:
                cur = float(current_meas[lab])
                d_meas[f'{lab}_delta_from_baseline'] = round(cur - bval, DEFAULT_SCORE_DIGITS)
                if abs(bval) > CF_EPS:
                    d_meas[f'{lab}_ratio_to_baseline'] = round(cur / bval, DEFAULT_SCORE_DIGITS)

    return d_meas, d_facts

# kb io, math expressions & validators

def _kb_format(p: Path) -> tuple[str, bool]:
    sufs = [s.lower() for s in p.suffixes]
    if len(sufs) >= 2 and sufs[-1] == '.gz' and sufs[-2] in ('.yml', '.yaml', '.json'):
        return sufs[-2], True
    if p.suffix.lower() in ('.yml', '.yaml', '.json'):
        return p.suffix.lower(), False
    raise ValueError(
        f'unsupported kb file extension {p.suffix!r}; '
        'expected .yml, .yaml, .json, .yml.gz, .yaml.gz, or .json.gz'
    )

def load_kb(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        hint = (
            " Run `python3 scripts/fetch_kbs.py` (or `just kb-fetch`) to download and compile public KBs."
            if p.name.endswith('.json.gz') else ''
        )
        raise FileNotFoundError(f'KB file not found: {p}.{hint}')
    fmt, is_gz = _kb_format(p)
    if is_gz:
        with gzip.open(p, 'rt', encoding = 'utf-8') as fh:
            raw = fh.read()
    else:
        raw = p.read_text(encoding = 'utf-8')

    data = yaml.safe_load(raw) if fmt in ('.yml', '.yaml') else json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f'kb file {p} must contain a top-level mapping')
    return data

def save_kb(kb: dict[str, Any], path: str | Path, *, json_indent: int | None = DEFAULT_JSON_INDENT):
    p = Path(path)
    p.parent.mkdir(parents = True, exist_ok = True)
    fmt, is_gz = _kb_format(p)

    if fmt in ('.yml', '.yaml'):
        text = yaml.safe_dump(kb, sort_keys = False)
    elif exists(json_indent):
        text = json.dumps(kb, indent = json_indent)
    else:
        text = json.dumps(kb, separators = (',', ':'))

    if is_gz:
        with p.open('wb') as raw_f, gzip.GzipFile(filename = '', mode = 'wb', fileobj = raw_f, mtime = 0) as gz:
            gz.write(text.encode('utf-8'))
    else:
        p.write_text(text, encoding = 'utf-8')

def save_state_file(state: dict[str, Any], path: str | Path, *, json_indent: int = DEFAULT_JSON_INDENT):
    save_kb(state, path, json_indent = json_indent)

def load_state_file(path: str | Path) -> dict[str, Any]:
    return load_kb(path)

def _check_cf(val: Any, label: str):
    if not is_finite_number(val):
        raise ValueError(f'{label}: cf must be finite number, got {val!r}')
    if not (CF_MIN <= float(val) <= CF_MAX):
        raise ValueError(f'{label}: cf must be in [{CF_MIN}, {CF_MAX}], got {val!r}')

def _check_finite(val: Any, label: str):
    if not is_finite_number(val):
        raise ValueError(f'{label} must be finite, got {val!r}')

def _extract_math_deps(node: dict[str, Any]) -> list[str]:
    deps: list[str] = []

    def _add(v: Any):
        key = None
        if isinstance(v, str):
            key = v
        elif isinstance(v, dict) and isinstance(v.get('var'), str):
            key = v['var']
        if exists(key) and key not in deps:
            deps.append(key)

    for term in node.get('terms') or ():
        _add(term.get('var'))
    for k in (
        'numerator', 'denominator', 'left', 'right', 'base', 'exponent',
        'var', 'arg', 'input', 'lo', 'min', 'hi', 'max', 'default',
    ):
        if k in node:
            _add(node[k])
    for item in node.get('vars') or ():
        _add(item)
    for case in node.get('cases') or ():
        for k in ('result', 'then', 'output', 'default', 'else'):
            if k in case:
                _add(case[k])
    return deps

def _extract_math_expr_vars(node: dict[str, Any]) -> set[str]:
    return set(_extract_math_deps(node))

def _find_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []
    seen_sigs: set[tuple[str, ...]] = set()

    def dfs(u: str):
        state[u] = 1
        stack.append(u)
        for v in graph.get(u, ()):
            if v not in graph:
                continue
            if state.get(v, 0) == 1:
                cyc = stack[stack.index(v):] + [v]
                sig = tuple(sorted(set(cyc)))
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    cycles.append(cyc)
            elif state.get(v, 0) == 0:
                dfs(v)
        stack.pop()
        state[u] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            dfs(node)
    return cycles

def validate_math_expr(
    node: dict[str, Any], primary_key: str, fallback_key: str, default_op: str, label: str,
):
    op = str(node.get(primary_key, node.get(fallback_key, default_op))).lower()
    if op not in MATH_OPS:
        raise ValueError(f'{label}: unknown op: {op!r}')

    off_keys = [k for k in ('offset', 'intercept', 'bias', 'const') if exists(node.get(k))]
    if len(off_keys) > 1:
        raise ValueError(f'{label}: conflicting offset aliases {off_keys}; specify only one')
    for ok in off_keys:
        _check_finite(node[ok], f'{label}: {ok!r}')
    if exists(node.get('scale')):
        _check_finite(node['scale'], f'{label}: "scale"')

    has_arg = any(k in node for k in ('var', 'arg', 'input', 'left'))
    if op == 'linear':
        terms = node.get('terms')
        if not isinstance(terms, list) or not terms:
            raise ValueError(f'{label}: linear expression missing non-empty "terms" list')
        for i, term in enumerate(terms):
            if not isinstance(term, dict) or not isinstance(term.get('var'), str) or not term['var'].strip():
                raise ValueError(f'{label}.terms[{i}]: linear term must be a dict with non-empty "var"')
            w_keys = [k for k in ('coef', 'weight', 'factor') if exists(term.get(k))]
            if len(w_keys) > 1:
                raise ValueError(f'{label}.terms[{i}]: conflicting weight aliases {w_keys}; specify only one')
            for wk in w_keys:
                _check_finite(term[wk], f'{label}.terms[{i}]: {wk!r}')
    elif op in ('div', '/', 'ratio'):
        if not (('numerator' in node or 'left' in node) and ('denominator' in node or 'right' in node)):
            raise ValueError(f'{label}: {op} requires numerator/denominator or left/right')
    elif op in ('sub', '-'):
        if 'left' not in node or 'right' not in node:
            raise ValueError(f'{label}: sub requires left and right')
    elif op in ('pow', '**', '^'):
        if not (('base' in node or 'left' in node) and ('exponent' in node or 'right' in node)):
            raise ValueError(f'{label}: pow requires base/exponent or left/right')
    elif op in ('add', '+', 'mul', '*', 'min', 'max', 'coalesce', 'first'):
        if not node.get('vars') and not ('left' in node and 'right' in node):
            raise ValueError(f'{label}: {op} requires "vars" or ("left", "right")')
    elif op == 'clamp':
        if not has_arg or not any(k in node for k in ('lo', 'min', 'hi', 'max')):
            raise ValueError(f'{label}: clamp missing argument or bounds')
    elif op in ('interp1d', 'interp', 'spline'):
        knots = node.get('knots')
        if not has_arg or not isinstance(knots, list) or not knots:
            raise ValueError(f'{label}: interp1d missing argument or non-empty "knots"')
        prev_x = None
        for i, pt in enumerate(knots):
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError(f'{label}.knots[{i}]: must be [x, y]')
            _check_finite(pt[0], f'{label}.knots[{i}][0]')
            _check_finite(pt[1], f'{label}.knots[{i}][1]')
            kx = float(pt[0])
            if exists(prev_x) and kx <= prev_x:
                raise ValueError(f'{label}: interp1d knots must have strictly increasing x')
            prev_x = kx
    elif op in ('fact_agg', 'agg'):
        pfx = node.get('prefix')
        if not isinstance(pfx, str) or not pfx:
            raise ValueError(f'{label}: fact_agg missing non-empty "prefix"')
        agg_k = str(node.get('agg', 'sum')).lower()
        if agg_k not in ('sum', 'count', 'max', 'min'):
            raise ValueError(f'{label}: fact_agg unknown agg {agg_k!r}')
        if exists(node.get('default')):
            _check_finite(node['default'], f'{label}.default')
    elif op in ('piecewise', 'step'):
        cases = node.get('cases', [])
        if not has_arg or not cases:
            raise ValueError(f'{label}: piecewise missing argument or non-empty "cases"')
        for i, case in enumerate(cases):
            cop = str(case.get('op', 'else')).lower()
            if cop not in PIECEWISE_OPS:
                raise ValueError(f'{label}.cases[{i}]: unknown op {cop!r}')
            if cop not in ('else', 'default') and 'value' not in case and 'threshold' not in case:
                raise ValueError(f'{label}.cases[{i}]: missing "value" or "threshold"')
            if not any(k in case for k in ('result', 'then', 'output', 'default', 'else')):
                raise ValueError(f'{label}.cases[{i}]: missing result')
    elif not has_arg:
        raise ValueError(f'{label}: {op} missing argument')

_UNARY_MATH_FNS = dict(
    ln = lambda a: math.log(a) if a > 0. else None,
    log = lambda a: math.log(a) if a > 0. else None,
    log10 = lambda a: math.log10(a) if a > 0. else None,
    exp = math.exp,
    sqrt = lambda a: math.sqrt(a) if a >= 0. else None,
    abs = abs, floor = math.floor, ceil = math.ceil, round = round,
    norm_cdf = lambda a: 0.5 * (1. + math.erf(a / math.sqrt(2.))),
    normal_cdf = lambda a: 0.5 * (1. + math.erf(a / math.sqrt(2.))),
    phi = lambda a: 0.5 * (1. + math.erf(a / math.sqrt(2.))),
)

def eval_math_expr_py(node: dict[str, Any], env: dict[str, float]) -> float | None:
    op = str(node.get('op', node.get('kind', 'linear'))).lower()

    def _resolve(operand: Any) -> float | None:
        if is_finite_number(operand):
            return float(operand)
        if isinstance(operand, str):
            return _safe_float(env.get(operand))
        if isinstance(operand, dict):
            for k in ('value', 'const'):
                if is_finite_number(operand.get(k)):
                    return float(operand[k])
            if isinstance(operand.get('var'), str):
                return _safe_float(env.get(operand['var']))
        return None

    def _arg0() -> float | None:
        return _resolve(next((node[k] for k in ('var', 'arg', 'input', 'left') if k in node), None))

    offset = next(
        (float(node[k]) for k in ('offset', 'intercept', 'bias', 'const') if is_finite_number(node.get(k))),
        0.,
    )
    scale = float(node['scale']) if is_finite_number(node.get('scale')) else 1.
    val: float | None = None

    if op == 'linear':
        acc = 0.
        for term in node.get('terms') or ():
            rv = _resolve(term.get('var'))
            if not exists(rv):
                return None
            w = next(
                (float(term[k]) for k in ('coef', 'weight', 'factor') if is_finite_number(term.get(k))), 1.,
            )
            acc += w * rv
        val = scale * acc + offset

    elif op in ('add', '+', 'mul', '*', 'min', 'max'):
        vals = [_resolve(o) for o in (node.get('vars') or [node.get('left'), node.get('right')])]
        if not vals or any(not exists(x) for x in vals):
            return None
        nums = [float(x) for x in vals if exists(x)]
        if op in ('add', '+'):
            val = scale * sum(nums) + offset
        elif op in ('mul', '*'):
            val = scale * math.prod(nums) + offset
        else:
            val = min(nums) if op == 'min' else max(nums)

    elif op in ('sub', '-', 'div', '/', 'ratio', 'pow', '**', '^'):
        if op in ('div', '/', 'ratio'):
            left_keys = ('numerator', 'left')
            right_keys = ('denominator', 'right')
        elif op in ('pow', '**', '^'):
            left_keys = ('base', 'left')
            right_keys = ('exponent', 'right')
        else:
            left_keys = ('left',)
            right_keys = ('right',)

        a = _resolve(next((node[k] for k in left_keys if k in node), None))
        b = _resolve(next((node[k] for k in right_keys if k in node), None))
        if not (exists(a) and exists(b)):
            return None
        if op in ('sub', '-'):
            val = scale * (a - b) + offset
        elif op in ('div', '/', 'ratio'):
            if abs(b) > CF_EPS:
                val = scale * (a / b) + offset
        else:
            bad_neg = a < 0. and abs(b - round(b)) > CF_EPS
            bad_zero = a == 0. and b <= 0.
            if not bad_neg and not bad_zero:
                val = scale * math.pow(a, b) + offset

    elif op == 'clamp':
        a = _arg0()
        if not exists(a):
            return None
        has_lo = 'lo' in node or 'min' in node
        has_hi = 'hi' in node or 'max' in node
        lo = _resolve(node.get('lo', node.get('min'))) if has_lo else None
        hi = _resolve(node.get('hi', node.get('max'))) if has_hi else None
        if (has_lo and not exists(lo)) or (has_hi and not exists(hi)):
            return None
        clamped = max(lo, a) if exists(lo) else a
        val = min(hi, clamped) if exists(hi) else clamped

    elif op in ('coalesce', 'first'):
        for operand in (node.get('vars') or [node.get('left'), node.get('right')]):
            rv = _resolve(operand)
            if exists(rv):
                val = scale * rv + offset
                break

    elif op in ('interp1d', 'interp', 'spline'):
        a = _arg0()
        ks = node.get('knots') or ()
        if exists(a) and ks:
            x = a + (float(node['arg_offset']) if is_finite_number(node.get('arg_offset')) else 0.)
            if len(ks) == 1 or x <= float(ks[0][0]):
                ry = float(ks[0][1])
            elif x >= float(ks[-1][0]):
                ry = float(ks[-1][1])
            else:
                lo, hi = 0, len(ks) - 1
                while hi - lo > 1:
                    mid = (lo + hi) >> 1
                    if float(ks[mid][0]) <= x:
                        lo = mid
                    else:
                        hi = mid
                frac = (x - float(ks[lo][0])) / (float(ks[hi][0]) - float(ks[lo][0]))
                ry = float(ks[lo][1]) + frac * (float(ks[hi][1]) - float(ks[lo][1]))
            val = scale * ry + offset

    elif op in ('fact_agg', 'agg'):
        return None

    elif op in ('piecewise', 'step'):
        a = _arg0()
        if not exists(a):
            return None
        for case in node.get('cases') or ():
            cop = str(case.get('op', 'else')).lower()
            res_raw = next(
                (case[k] for k in ('result', 'then', 'output', 'default', 'else') if k in case), None,
            )
            if cop in ('else', 'default'):
                val = _resolve(res_raw)
                break
            thr = _resolve(case.get('value', case.get('threshold')))
            if not exists(thr):
                return None
            if _eval_num_cmp(cop, a, thr):
                val = _resolve(res_raw)
                break
        if not exists(val) and 'default' in node:
            val = _resolve(node['default'])

    elif op in _UNARY_MATH_FNS:
        a = _arg0()
        res = _UNARY_MATH_FNS[op](a) if exists(a) else None
        if exists(res):
            val = scale * float(res) + offset

    return val if exists(val) and math.isfinite(val) else None

def validate_unit_specs(units: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not exists(units):
        return {}
    if not isinstance(units, dict):
        raise ValueError('units must be a dict mapping measurement key -> unit spec')

    out: dict[str, dict[str, Any]] = {}
    for k, raw_spec in units.items():
        spec = dict(canonical = raw_spec) if isinstance(raw_spec, str) else raw_spec
        if not isinstance(spec, dict):
            raise ValueError(f'unit spec for {k!r} must be a dict or canonical unit string')
        canon = spec.get('canonical') or spec.get('unit')
        if not canon:
            raise ValueError(f'unit spec for {k!r} missing "canonical" unit')
        analyte = spec.get('analyte')
        if exists(analyte) and analyte.strip().lower() not in ANALYTE_UNITS:
            raise ValueError(f'unit spec for {k!r} references unknown analyte {analyte!r}')
        out[k] = dict(spec, canonical = canon)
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
                    raise ValueError(
                        f'temporal feature {sid!r} time_since requires both from_event and to_event'
                    )
            elif 'event' not in s:
                raise ValueError(f'temporal feature {sid!r} missing "event"')
        elif 'series' not in s:
            raise ValueError(f'temporal feature {sid!r} missing "series"')

        if op in ('sustained_duration', 'consecutive_count'):
            cmp_op = str(s.get('cmp_op', s.get('predicate_op', 'lt'))).lower()
            if cmp_op not in NUMERIC_CMP_OPS or ('threshold' not in s and 'value' not in s):
                raise ValueError(f'temporal feature {sid!r} invalid cmp_op or missing threshold')
    return specs

def validate_backward_kb(kb: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(kb, dict):
        raise ValueError('backward kb must be a dict')

    pmap = {
        f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}": p
        for p in kb.get('parameters', [])
    }
    if pmap:
        for ctx in kb.get('contexts', []):
            ctx_name = ctx['name']
            for fn in ('initial_data', 'goals'):
                for pn in ctx.get(fn, []):
                    key = f'{ctx_name}.{pn}'
                    if key not in pmap:
                        raise ValueError(
                            f'backward context {ctx_name!r} {fn} references undeclared parameter {key!r}'
                        )

    rules = kb.get('rules', [])
    if not isinstance(rules, list):
        raise ValueError('backward kb.rules must be a list')

    seen: set[str] = set()
    for i, r in enumerate(rules):
        rid = r.get('id', f'rule[{i}]')
        if rid in seen:
            raise ValueError(f'duplicate backward rule id: {rid!r}')
        seen.add(rid)
        if 'cf' in r:
            _check_cf(r['cf'], rid)
        if not r.get('premises') or not r.get('conclusions'):
            raise ValueError(f'backward rule {rid} must define premises and conclusions')

        for pr in r['premises']:
            if 'param' not in pr:
                raise ValueError(f'backward rule {rid} premise missing "param"')
            op = pr.get('op', '==')
            if op not in BACKWARD_OPS:
                raise ValueError(f'backward rule {rid} unknown premise op: {op!r}')
            key = f"{pr.get('context', 'root')}.{pr['param']}"
            if pmap and key not in pmap:
                raise ValueError(f'backward rule {rid} premise references undeclared parameter {key!r}')
            raw_val = pr.get('value')
            vals = pr.get('values', raw_val if isinstance(raw_val, list) else [])
            if op in ('in', 'not_in') and not vals:
                raise ValueError(
                    f'backward rule {rid} premise {key!r} with op {op!r} requires non-empty values'
                )
            if key in pmap and pmap[key].get('valid'):
                valids = {str(v) for v in pmap[key]['valid']}
                if op in ('in', 'not_in'):
                    check = vals
                elif op in ('==', 'eq', '!=', 'ne'):
                    check = [raw_val]
                else:
                    check = ()
                for v in check:
                    if str(v) not in valids:
                        raise ValueError(
                            f'backward rule {rid} premise {key!r} value {v!r} '
                            f'not in valid values {sorted(valids)}'
                        )

        for co in r['conclusions']:
            if 'param' not in co or 'value' not in co:
                raise ValueError(f'backward rule {rid} conclusion missing "param" or "value"')
            key = f"{co.get('context', 'root')}.{co['param']}"
            if pmap and key not in pmap:
                raise ValueError(f'backward rule {rid} conclusion references undeclared parameter {key!r}')
            if key in pmap and pmap[key].get('valid'):
                if str(co['value']) not in {str(v) for v in pmap[key]['valid']}:
                    raise ValueError(
                        f'backward rule {rid} conclusion {key!r} value {co["value"]!r} not in valid values'
                    )

    if 'units' in kb:
        validate_unit_specs(kb['units'])
    if 'temporal' in kb:
        validate_temporal_specs(kb['temporal'])
    return kb

def validate_hypothesis_kb(kb: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(kb, dict):
        raise ValueError('hypothesis kb must be a dict')

    f_ids: set[str] = set()
    f_items: list[tuple[str, dict[str, Any]]] = []
    for fid, f in _iter_keyed(kb.get('findings', {})):
        if fid in f_ids:
            raise ValueError(f'duplicate finding id: {fid!r}')
        f_ids.add(fid)
        f_items.append((fid, f))

    for fid, f in f_items:
        for rel in ('implies', 'excludes', 'requires'):
            for tid in f.get(rel) or ():
                if tid == fid:
                    raise ValueError(f'finding {fid!r} cannot {rel} itself')
                if tid not in f_ids:
                    raise ValueError(f'finding {fid!r} {rel} references unknown finding {tid!r}')

    seen_m: set[str] = set()
    for m in kb.get('computed_metrics', []):
        mid = m.get('id')
        if not mid or mid in seen_m:
            raise ValueError(f'invalid/duplicate computed_metric id: {mid!r}')
        seen_m.add(mid)
        validate_math_expr(m, 'kind', 'op', 'linear', f'computed_metric {mid!r}')

    h_ids: set[str] = set()
    h_items: list[tuple[str, dict[str, Any]]] = []
    for hid, h in _iter_keyed(kb.get('hypotheses', {})):
        if hid in h_ids:
            raise ValueError(f'duplicate hypothesis id: {hid!r}')
        h_ids.add(hid)
        h_items.append((hid, h))

    def _val_cond(c: dict[str, Any], ctx_label: str):
        if not isinstance(c, dict):
            raise ValueError(f'{ctx_label} condition must be a dict')
        for grp in ('any_of', 'all_of'):
            if grp in c:
                if not isinstance(c[grp], list) or not c[grp]:
                    raise ValueError(f'{ctx_label} {grp} must be non-empty list')
                for sub in c[grp]:
                    _val_cond(sub, ctx_label)
                return
        if 'finding_id' not in c:
            raise ValueError(f'{ctx_label} condition missing "finding_id"')
        op = str(c.get('op', 'present')).lower()
        if op not in HYPOTHESIS_OPS:
            raise ValueError(f'{ctx_label} unknown condition op: {op!r}')
        fid = c['finding_id']
        if op in ('present', *_ABSENT_OPS):
            if fid not in f_ids:
                raise ValueError(f'{ctx_label} references unknown finding {fid!r}')
        else:
            _check_finite(c.get('value'), f'{ctx_label} numeric condition {fid!r}')

    for hid, h in h_items:
        for pe in h.get('profile') or ():
            pfid = pe.get('finding_id')
            if pfid not in f_ids:
                raise ValueError(f'hypothesis {hid!r} profile references unknown finding {pfid!r}')
        for lnk in h.get('links') or ():
            tid = lnk.get('target_id')
            if tid == hid:
                raise ValueError(f'hypothesis {hid!r} cannot link to itself')
            if tid not in h_ids:
                raise ValueError(f'hypothesis {hid!r} link references unknown hypothesis {tid!r}')
        for tid in h.get('supersedes') or ():
            if tid == hid:
                raise ValueError(f'hypothesis {hid!r} cannot supersede itself')
            if tid not in h_ids:
                raise ValueError(f'hypothesis {hid!r} supersedes unknown hypothesis {tid!r}')
        rc = h.get('resolution_conditions') or ()
        rmin = int(h.get('resolution_min_match', 0) or 0)
        if rmin < 0 or (rc and rmin > len(rc)):
            raise ValueError(f'hypothesis {hid!r} resolution_min_match out of range')
        for item in rc:
            _val_cond(item, f'hypothesis {hid!r} resolution_condition')

    rules = kb.get('rules', [])
    if not isinstance(rules, list):
        raise ValueError('hypothesis kb.rules must be a list')

    seen_r: set[str] = set()
    for i, r in enumerate(rules):
        rid = r.get('id')
        if not rid or rid in seen_r:
            raise ValueError(f'hypothesis rule[{i}] missing/duplicate id: {rid!r}')
        seen_r.add(rid)
        if 'cf' in r:
            _check_cf(r['cf'], rid)
        raw_conds = r.get('conditions')
        raw_any = r.get('any_conditions')
        if (exists(raw_conds) and not isinstance(raw_conds, list)) or (
            exists(raw_any) and not isinstance(raw_any, list)
        ):
            raise ValueError(f'hypothesis rule {rid} conditions/any_conditions must be lists')
        conds = raw_conds or []
        any_c = raw_any or []
        if not conds and not any_c:
            raise ValueError(f'hypothesis rule {rid} must define at least one condition')
        mm = int(r.get('min_match', 0) or 0)
        if mm < 0 or mm > len(conds):
            raise ValueError(f'hypothesis rule {rid} min_match out of range')
        for c in (*conds, *any_c):
            _val_cond(c, f'hypothesis rule {rid}')
        df = r.get('derive_finding')
        if exists(df) and df not in f_ids:
            raise ValueError(f'hypothesis rule {rid} derive_finding references unknown finding {df!r}')
        th = r.get('target_hypothesis_id')
        if exists(th) and th not in h_ids:
            raise ValueError(f'hypothesis rule {rid} target_hypothesis_id references unknown hypothesis {th!r}')

    if exists(kb.get('config')) and not isinstance(kb['config'], dict):
        raise ValueError('hypothesis kb.config must be a dict')
    if 'units' in kb:
        validate_unit_specs(kb['units'])
    if 'temporal' in kb:
        validate_temporal_specs(kb['temporal'])
    return kb

def validate_reactive_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError('reactive spec must be a dict')

    seen_b: set[str] = set()
    for b in spec.get('binds', []):
        bname = b.get('name')
        if not bname or bname in seen_b:
            raise ValueError(f'reactive bind missing/duplicate name: {bname!r}')
        seen_b.add(bname)
        validate_math_expr(b, 'op', 'kind', 'div', f'reactive bind {bname}')

    seen_r: set[str] = set()
    for i, r in enumerate(spec.get('rules', [])):
        rid = r.get('id')
        if not rid:
            raise ValueError(f'reactive rule[{i}] missing id')
        if rid in seen_r:
            raise ValueError(f'duplicate reactive rule id: {rid!r}')
        seen_r.add(rid)

        rc = r.get('conditions')
        rany = r.get('any_conditions')
        if (exists(rc) and not isinstance(rc, list)) or (exists(rany) and not isinstance(rany, list)):
            raise ValueError(f'reactive rule {rid} conditions/any_conditions must be lists')
        all_c = (*(rc or ()), *(rany or ()))
        if not all_c:
            raise ValueError(f'reactive rule {rid} must define at least one condition')

        for c in all_c:
            op = str(c.get('op', 'present')).lower()
            if op not in REACTIVE_OPS:
                raise ValueError(f'reactive rule {rid} unknown condition op: {op!r}')
            if op == 'ncc':
                if not c.get('keys'):
                    raise ValueError(f'reactive rule {rid} ncc condition missing "keys"')
            elif 'key' not in c:
                raise ValueError(f'reactive rule {rid} condition missing "key"')

            if op in _NUM_INEQ_OPS:
                has_vvar = isinstance(c.get('value_var'), str) and bool(c['value_var'].strip())
                raw_v = c.get('value')
                is_tpl_v = isinstance(raw_v, str) and '{' in raw_v and '}' in raw_v
                if not has_vvar and not is_tpl_v:
                    if 'value' not in c or not exists(raw_v):
                        raise ValueError(f'reactive rule {rid} numeric condition missing "value" or "value_var"')
                    _check_finite(raw_v, f'reactive rule {rid} numeric condition')
            elif op in ('eq', '==', 'ne', '!=') and not exists(c.get('value')):
                raise ValueError(f'reactive rule {rid} equality condition missing "value"')

        for lf in ('outputs', 'alerts', 'assert_facts', 'supersedes', 'supersedes_if_present'):
            if exists(r.get(lf)) and not isinstance(r[lf], list):
                raise ValueError(f'reactive rule {rid} {lf!r} must be a list')
        for af in r.get('assert_facts') or ():
            if not (isinstance(af, str) or (isinstance(af, dict) and 'key' in af)):
                raise ValueError(f'reactive rule {rid} invalid assert_facts entry')
        for o in r.get('outputs') or ():
            if not (isinstance(o, str) or (isinstance(o, dict) and 'name' in o)):
                raise ValueError(f'reactive rule {rid} output entry must be str or dict with "name"')

    sup_graph: dict[str, list[str]] = {rid: [] for rid in seen_r}
    for r in spec.get('rules', []):
        rid = r['id']
        for sid in r.get('supersedes') or ():
            if sid == rid or sid not in seen_r:
                raise ValueError(f'reactive rule {rid} invalid supersedes target {sid!r}')
            sup_graph[rid].append(sid)
        for sid in r.get('supersedes_if_present') or ():
            if sid == rid:
                raise ValueError(f'reactive rule {rid} cannot supersede itself via supersedes_if_present')
            if sid in seen_r and sid not in sup_graph[rid]:
                sup_graph[rid].append(sid)
    cycles = _find_cycles(sup_graph)
    if cycles:
        raise ValueError(f'reactive rules contain a supersedes cycle involving: {cycles[0]}')

    if exists(spec.get('facts')):
        if not isinstance(spec['facts'], list):
            raise ValueError('reactive spec "facts" must be a list')
        for i, item in enumerate(spec['facts']):
            if not (isinstance(item, str) or (isinstance(item, dict) and 'key' in item)):
                raise ValueError(f'reactive spec facts[{i}] must be str or dict with "key"')

    if 'units' in spec:
        validate_unit_specs(spec['units'])
    if 'temporal' in spec:
        validate_temporal_specs(spec['temporal'])
    return spec

def resolve_spec(spec_or_path: dict[str, Any] | str | Path, validator) -> dict[str, Any]:
    return validator(load_kb(spec_or_path) if isinstance(spec_or_path, (str, Path)) else spec_or_path)

# kb builders & explanation formatters

def param(
    context: str, name: str, kind: str = 'string', *, ask_first: bool | None = None,
    askable: bool | None = None, cost: int | None = None, question: str | None = None,
    valid: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name, context = context, kind = kind, ask_first = ask_first, askable = askable,
        cost = cost, question = question, valid = list(valid) if exists(valid) else None,
    )

def prem(context: str, name: str, op: str, value: Any) -> dict[str, Any]:
    val_field = {'values': list(value)} if op in ('in', 'not_in') else {'value': value}
    return dict(context = context, param = name, op = op, **val_field)

def concl(context: str, name: str, value: Any) -> dict[str, Any]:
    return dict(context = context, param = name, value = value)

def backward_rule(
    rule_id: str, cf: float, premises: list[dict[str, Any]], conclusions: list[dict[str, Any]], *,
    name: str | None = None, rationale: str = '', citation: str = '', quote: str = '',
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id, name = name if exists(name) and name != rule_id else None, cf = cf,
        premises = premises, conclusions = conclusions, rationale = rationale,
        citation = citation, quote = quote, source = source,
    )

def finding(
    name: str = '', *, category: str = 'finding', import_level: int = DEFAULT_FINDING_IMPORT,
    cost: int = DEFAULT_FINDING_COST, derived_only: bool = False, predisposing: bool = False,
    evidence_group: str = '', implies: list[str] | tuple[str, ...] | None = None,
    excludes: list[str] | tuple[str, ...] | None = None,
    requires: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name, category = category, import_level = import_level, cost = cost,
        derived_only = True if derived_only else None, predisposing = True if predisposing else None,
        evidence_group = evidence_group, implies = list(implies) if exists(implies) else None,
        excludes = list(excludes) if exists(excludes) else None,
        requires = list(requires) if exists(requires) else None,
    )

def profile_entry(finding_id: str, evoking: int, frequency: int) -> dict[str, Any]:
    return dict(finding_id = finding_id, evoking = evoking, frequency = frequency)

def causal_link(
    target_id: str, kind: str = 'predisposes', bonus: float = DEFAULT_LINK_BONUS, *,
    reverse_bonus: float | None = None,
) -> dict[str, Any]:
    return compact_dict(target_id = target_id, kind = kind, bonus = bonus, reverse_bonus = reverse_bonus)

def hypothesis(
    name: str, profile: list[dict[str, Any]], *, category: str = 'general', critical: bool = False,
    require_rule: bool = False, persist_until_resolved: bool = False,
    resolution_conditions: list[dict[str, Any]] | None = None, resolution_min_match: int = 0,
    links: list[dict[str, Any]] | None = None, suggestions: list[str] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name, category = category, critical = True if critical else None,
        require_rule = True if require_rule else None,
        persist_until_resolved = True if persist_until_resolved else None,
        resolution_conditions = resolution_conditions or None,
        resolution_min_match = resolution_min_match if resolution_min_match > 0 else None,
        profile = profile, links = links or None, suggestions = suggestions,
    )

def cond(finding_id: str, op: str = 'present', value: float | None = None) -> dict[str, Any]:
    return compact_dict(finding_id = finding_id, op = op, value = value)

def forward_rule(
    rule_id: str, conditions: list[dict[str, Any]] | None = None, *,
    any_conditions: list[dict[str, Any]] | None = None, cf: float = CF_MAX,
    derive: str | None = None, target: str | None = None, min_match: int = 0,
    conclude: bool = False, name: str | None = None, evidence_group: str = '',
    alert_level: str = 'none', recommendation: str = '', rationale: str = '',
    citation: str = '', quote: str = '', source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id, name = name, conditions = conditions or None,
        any_conditions = any_conditions or None, cf = cf,
        min_match = min_match if min_match > 0 else None, conclude = True if conclude else None,
        derive_finding = derive, target_hypothesis_id = target, evidence_group = evidence_group,
        alert_level = alert_level if alert_level != 'none' else None, recommendation = recommendation,
        rationale = rationale, citation = citation, quote = quote, source = source,
    )

def reactive_cond(key: str, op: str = 'present', value: float | str | None = None) -> dict[str, Any]:
    return compact_dict(key = key, op = op, value = value)

def ncc(*keys: str) -> dict[str, Any]:
    return dict(op = 'ncc', keys = list(keys))

def reactive_rule(
    rule_id: str, *, conditions: list[dict[str, Any]] | None = None,
    any_conditions: list[dict[str, Any]] | None = None,
    assert_facts: list[str | dict[str, Any]] | None = None, alerts: list[str] | None = None,
    outputs: list[dict[str, Any] | str] | None = None, supersedes: list[str] | None = None,
    supersedes_if_present: list[str] | None = None,
    salience: int = 0, citation: str = '', quote: str = '', source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id, salience = salience if salience else None, conditions = conditions,
        any_conditions = any_conditions, assert_facts = assert_facts, alerts = alerts,
        outputs = outputs, supersedes = supersedes, supersedes_if_present = supersedes_if_present,
        citation = citation, quote = quote, source = source,
    )

def temporal_feature(feature_id: str, op: str, **kwargs) -> dict[str, Any]:
    return compact_dict(id = feature_id, op = op, **kwargs)

def proof_for(how_trace: list[dict[str, Any]], target: str | None = None) -> list[dict[str, Any]]:
    if not exists(target):
        return list(how_trace)

    by_t: dict[str, list[int]] = {}
    for i, st in enumerate(how_trace):
        by_t.setdefault(st['target'], []).append(i)

    needed: set[int] = set()
    seen: set[str] = set()
    stack = [target]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for i in by_t.get(cur, ()):
            needed.add(i)
            stack.extend(p['key'] for p in how_trace[i].get('premises', ()) if p['key'] in by_t)
    return [st for i, st in enumerate(how_trace) if i in needed]

def format_why_chain(question: dict[str, Any] | None, *, start_depth: int = 1) -> str:
    if not exists(question):
        return 'Consultation concluded; no pending question.'
    lines = [f"Asking {question['key']}: {question['question']}"]
    for depth, frame in enumerate(reversed(question.get('why_chain', ())), start = start_depth):
        rid = frame['rule_id']
        rname = frame.get('rule_name', rid)
        rule_label = f'{rid} ({rname})' if rname and rname != rid else rid
        lines.append(f"  {depth}. to evaluate {rule_label} for {frame['goal']}")
    return '\n'.join(lines)

def format_blocked_goals(blocked_goals: dict[str, list[dict[str, Any]]], target: str | None = None) -> str:
    lines: list[str] = []
    for k in ([target] if exists(target) else sorted(blocked_goals)):
        entries = blocked_goals.get(k, ())
        if not entries:
            continue
        lines.append(f'No rules derived {k} (blocked by pending/unknown inputs):')
        for e in entries:
            missing = ', '.join(e.get('missing_inputs', ()))
            blocked = ', '.join(e.get('blocked_premises', ()))
            cand = e.get('candidate_value', '')
            lines.append(f"  - {e['rule_id']} -> {cand}: waiting on {missing} (via {blocked})")
    return '\n'.join(lines)

def format_how_trace(
    how_trace: list[dict[str, Any]], target: str | None = None, *,
    blocked_goals: dict[str, list[dict[str, Any]]] | None = None, default_hop: int = 1,
) -> str:
    steps = proof_for(how_trace, target)
    if not steps:
        if exists(blocked_goals):
            msg = format_blocked_goals(blocked_goals, target)
            if msg:
                return msg
        return f'No rules derived {target}.' if exists(target) else 'No rules fired.'

    lines: list[str] = []
    for st in steps:
        prems = ', '.join(f"{p['key']} (cf={p['cf']})" for p in st.get('premises', ()))
        lines.append(
            f"[hop {st.get('hop', default_hop)}] {st['rule_id']}: {st['target']}={st['value']} "
            f"(prem_cf={st['premise_cf']}, rule_cf={st['rule_cf']} "
            f"-> combined_cf={st['combined_cf']}) <- {prems}"
        )
    return '\n'.join(lines)

def format_backward_chain(node: dict[str, Any], indent: int = 0, *, indent_spaces: int = 2) -> str:
    via = f" via {node['via_rule']}" if node.get('via_rule') else ''
    pol = f" [rule_out, cf={node['rule_cf']}]" if node.get('rule_out') else ''
    kind = node.get('goal_kind', 'unknown')
    ref_suffix = ' -> (see above)' if kind == 'ref' else ''
    lines = [f"{' ' * (indent * indent_spaces)}- {node['goal']} [{kind}]{via}{pol}{ref_suffix}"]
    for sub in node.get('subgoals', ()):
        lines.append(format_backward_chain(sub, indent + 1, indent_spaces = indent_spaces))
    return '\n'.join(lines)

# unit stamping / re-normalization helpers for lossless snapshot migration

def _canonical_unit_for(key: str, unit_specs: dict[str, dict[str, Any]] | None) -> str | None:
    if not unit_specs:
        return None
    spec = unit_specs.get(key) or (unit_specs.get(key.split('.', 1)[1]) if '.' in key else None)
    return (spec.get('canonical') or spec.get('unit')) if isinstance(spec, dict) else None

def _stamp_raw(
    key: str, raw: Any, unit_specs: dict[str, dict[str, Any]] | None,
    m_units: dict[str, str] | None, *, backward: bool = False,
) -> Any:
    mu = default(m_units, {})
    bare = key.split('.', 1)[1] if '.' in key else key

    def _resolve_unit(explicit = None):
        return (
            explicit or mu.get(key)
            or (mu.get(bare) if backward else None)
            or _canonical_unit_for(key, unit_specs)
        )

    if isinstance(raw, dict) and 'value' in raw:
        v = raw['value']
        if backward and not is_finite_number(v):
            return copy.deepcopy(raw)
        out: dict[str, Any] = dict(value = float(v))
        unit = _resolve_unit(raw.get('unit'))
        if exists(unit):
            out['unit'] = unit
        if backward:
            if exists(raw.get('cf')):
                out['cf'] = float(raw['cf'])
        else:
            for mk in ('quality', 'specimen_id', 'source'):
                if exists(raw.get(mk)):
                    out[mk] = raw[mk]
        return out

    if backward and not is_finite_number(raw):
        return copy.deepcopy(raw)
    unit = _resolve_unit()
    if backward:
        return dict(value = float(raw), unit = unit) if exists(unit) else copy.deepcopy(raw)
    return dict(value = float(raw), unit = unit) if exists(unit) else dict(value = float(raw))

def _re_normalize_raw(
    raw_map: dict[str, Any], fallback: dict[str, Any],
    unit_specs: dict[str, dict[str, Any]], *, backward: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    to_norm: dict[str, Any] = {}
    out: dict[str, Any] = {}

    for k, entry in raw_map.items():
        bare = k.split('.', 1)[1] if '.' in k else k
        has_spec = (k in unit_specs) or (backward and bare in unit_specs)
        if isinstance(entry, dict) and 'value' in entry and 'unit' in entry:
            if has_spec:
                to_norm[k] = entry
            elif k in fallback:
                out[k] = copy.deepcopy(fallback[k]) if backward else float(fallback[k])
            elif backward:
                out[k] = dict(value = entry['value'], cf = entry['cf']) if 'cf' in entry else entry['value']
            else:
                out[k] = float(entry['value'])
        elif backward:
            out[k] = copy.deepcopy(entry)
        else:
            raw_val = entry['value'] if isinstance(entry, dict) and 'value' in entry else entry
            out[k] = float(raw_val)

    norm_fn = normalize_backward_facts if backward else normalize_measurements
    normed, conv = norm_fn(to_norm, unit_specs = unit_specs)
    out.update(normed)
    return out, conv

def _check_snapshot_header(
    state: dict[str, Any], kind: str, fp: str, *, strict: bool, recompute: bool,
    default_kind: str | None = None, default_ver: int = 0,
) -> bool:
    got_kind = state.get('kind', default_kind)
    if got_kind != kind:
        raise ValueError(f'expected kind={kind!r}, got {got_kind!r}')
    if int(state.get('schema_version', default_ver)) != STATE_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {state.get('schema_version')!r}")

    saved_fp = state.get('kb_fingerprint')
    fp_match = (saved_fp == fp) if exists(saved_fp) else exists(default_kind)
    if strict and not recompute and not fp_match:
        raise ValueError(
            f'{kind} kb_fingerprint mismatch ({saved_fp} != {fp}); '
            'pass strict=False, recompute=True to migrate'
        )
    return fp_match

# sub-engines: backward, hypothesis, reactive

class BackwardEngine:
    def __init__(self, kb: dict[str, Any] | str | Path, *, backend: Any = None):
        self._core, self.backend_name = resolve_engine_core(backend)
        self.backend = self._core if isinstance(self._core, RDBMSCore) else self.backend_name
        self.kb = resolve_spec(kb, validate_backward_kb)
        self._handle = int(self._core.create_backward_engine(json.dumps(self.kb)))

    @property
    def rdbms(self) -> RDBMSCore | None:
        return self._core if isinstance(self._core, RDBMSCore) else None

    @classmethod
    def from_file(cls, path: str | Path, *, backend: Any = None) -> 'BackwardEngine':
        return cls(load_kb(path), backend = backend)

    def reload(self, kb: dict[str, Any] | str | Path):
        self.kb = resolve_spec(kb, validate_backward_kb)
        self._core.reload_backward_engine(self._handle, json.dumps(self.kb))

    def consult(
        self, facts: dict[str, Any] | None = None, *,
        goals: list[str] | tuple[str, ...] | None = None,
        interactive: bool = False, measurement_units: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        norm_facts, _ = normalize_backward_facts(
            facts, unit_specs = validate_unit_specs(self.kb.get('units')),
            measurement_units = measurement_units,
        )
        raw_out = self._core.backward_consult_json(
            self._handle, json.dumps(norm_facts), json.dumps(list(default(goals, ()))), bool(interactive),
        )
        return json.loads(raw_out)

    def start_session(
        self, initial_facts: dict[str, Any] | None = None, *,
        goals: list[str] | tuple[str, ...] | None = None,
        measurement_units: dict[str, str] | None = None,
    ) -> 'BackwardSession':
        return BackwardSession(
            self, initial_facts = initial_facts, goals = goals, measurement_units = measurement_units,
        )

    def kb_fingerprint(self) -> str:
        return kb_fingerprint(self.kb)

    def explain_how(self, result: dict[str, Any], target: str | None = None) -> str:
        return format_how_trace(
            result.get('how_trace', []), target, blocked_goals = result.get('blocked_goals'),
        )

class BackwardSession:
    def __init__(
        self, engine: BackwardEngine, *, initial_facts: dict[str, Any] | None = None,
        goals: list[str] | tuple[str, ...] | None = None,
        measurement_units: dict[str, str] | None = None,
    ):
        self.engine = engine
        self.goals = tuple(default(goals, ()))
        self.measurement_units = dict(default(measurement_units, {}))
        us = validate_unit_specs(engine.kb.get('units'))
        init_raw = dict(default(initial_facts, {}))
        self.raw_facts = {
            k: _stamp_raw(k, v, us, self.measurement_units, backward = True) for k, v in init_raw.items()
        }
        self.facts, _ = normalize_backward_facts(
            init_raw, unit_specs = us, measurement_units = self.measurement_units or None,
        )
        self.last_result = engine.consult(self.facts, goals = self.goals, interactive = True)

    @property
    def is_concluded(self) -> bool:
        return self.last_result['status'] in ('concluded', 'undetermined')

    @property
    def has_conclusions(self) -> bool:
        return self.last_result['status'] == 'concluded'

    def next_question(self) -> dict[str, Any] | None:
        return self.last_result.get('next_question')

    def why(self) -> list[dict[str, Any]]:
        return list((self.next_question() or {}).get('why_chain', []))

    def explain_why(self) -> str:
        return format_why_chain(self.next_question())

    def how(self, target: str | None = None) -> list[dict[str, Any]]:
        return proof_for(self.last_result.get('how_trace', []), target)

    def explain_how(self, target: str | None = None) -> str:
        return format_how_trace(
            self.last_result.get('how_trace', []), target,
            blocked_goals = self.last_result.get('blocked_goals'),
        )

    def blocked_goals(self) -> dict[str, list[dict[str, Any]]]:
        return dict(self.last_result.get('blocked_goals', {}))

    def findings(self) -> dict[str, list[dict[str, Any]]]:
        return dict(self.last_result.get('goal_findings', {}))

    def answer(self, key: str, value: Any, *, cf: float = CF_MAX, unit: str | None = None) -> dict[str, Any]:
        us = validate_unit_specs(self.engine.kb.get('units'))
        if not exists(value) or (isinstance(value, str) and value.strip().lower() == 'unknown'):
            raw_entry: Any = None
        elif exists(unit):
            raw_entry = compact_dict(value = value, unit = unit, cf = float(cf) if cf != CF_MAX else None)
        elif cf != CF_MAX:
            if isinstance(value, dict) and 'value' in value:
                raw_entry = {**value, 'cf': float(cf)}
            else:
                raw_entry = dict(value = value, cf = float(cf))
        else:
            raw_entry = value

        self.raw_facts[key] = _stamp_raw(key, raw_entry, us, self.measurement_units, backward = True)
        norm_single, _ = normalize_backward_facts(
            {key: raw_entry}, unit_specs = us, measurement_units = self.measurement_units or None,
        )
        self.facts[key] = norm_single[key]
        self.last_result = self.engine.consult(self.facts, goals = self.goals, interactive = True)
        return self.last_result

    def retract_fact(self, key: str) -> dict[str, Any]:
        self.facts.pop(key, None)
        self.raw_facts.pop(key, None)
        self.last_result = self.engine.consult(self.facts, goals = self.goals, interactive = True)
        return self.last_result

    def snapshot(self) -> dict[str, Any]:
        return dict(
            kind = 'backward_session', schema_version = STATE_SCHEMA_VERSION,
            kb_fingerprint = self.engine.kb_fingerprint(), facts = copy.deepcopy(self.facts),
            raw_facts = copy.deepcopy(self.raw_facts), goals = list(self.goals),
            measurement_units = dict(self.measurement_units), last_result = copy.deepcopy(self.last_result),
        )

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        fp_match = _check_snapshot_header(
            state, 'backward_session', self.engine.kb_fingerprint(), strict = strict, recompute = recompute,
        )
        self.facts = copy.deepcopy(dict(state.get('facts') or {}))
        self.raw_facts = copy.deepcopy(dict(state.get('raw_facts') or self.facts))
        self.goals = tuple(state.get('goals') or ())
        self.measurement_units = dict(state.get('measurement_units') or {})

        if not recompute and fp_match and isinstance(state.get('last_result'), dict):
            self.last_result = copy.deepcopy(state['last_result'])
            return self.last_result

        us = validate_unit_specs(self.engine.kb.get('units'))
        self.facts, _ = _re_normalize_raw(self.raw_facts, self.facts, us, backward = True)
        self.last_result = self.engine.consult(self.facts, goals = self.goals, interactive = True)
        return self.last_result

    @classmethod
    def from_dict(
        cls, engine: BackwardEngine, state: dict[str, Any], *, strict: bool = True, recompute: bool = False,
    ) -> 'BackwardSession':
        sess = cls.__new__(cls)
        sess.engine = engine
        sess.restore(state, strict = strict, recompute = recompute)
        return sess

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls, engine: BackwardEngine, path: str | Path, *, strict: bool = True, recompute: bool = False,
    ) -> 'BackwardSession':
        return cls.from_dict(engine, load_state_file(path), strict = strict, recompute = recompute)

class HypothesisEngine:
    def __init__(self, kb: dict[str, Any] | str | Path, *, backend: Any = None):
        self._core, self.backend_name = resolve_engine_core(backend)
        self.backend = self._core if isinstance(self._core, RDBMSCore) else self.backend_name
        self.kb = resolve_spec(kb, validate_hypothesis_kb)
        self._handle = int(self._core.create_hypothesis_engine(json.dumps(self.kb)))
        self._refresh_kb_caches()

    def _refresh_kb_caches(self):
        self._unit_specs = validate_unit_specs(self.kb.get('units'))
        self._declared_findings = {fid for fid, _ in _iter_keyed(self.kb.get('findings', {}))}
        self._declared_hypotheses = {hid for hid, _ in _iter_keyed(self.kb.get('hypotheses', {}))}
        self._tmap_key: int | None = None
        self._tmap_cache: dict[str, list[str]] = {}

    @property
    def rdbms(self) -> RDBMSCore | None:
        return self._core if isinstance(self._core, RDBMSCore) else None

    @classmethod
    def from_file(cls, path: str | Path, *, backend: Any = None) -> 'HypothesisEngine':
        return cls(load_kb(path), backend = backend)

    def reload(self, kb: dict[str, Any] | str | Path):
        self.kb = resolve_spec(kb, validate_hypothesis_kb)
        self._core.reload_hypothesis_engine(self._handle, json.dumps(self.kb))
        self._refresh_kb_caches()

    def stats(self) -> dict[str, Any]:
        return json.loads(self._core.hypothesis_stats_json(self._handle))

    @staticmethod
    def _pack_case(present, absent, present_cfs, measurements, hypothesis_cfs) -> str:
        return json.dumps(dict(
            present = list(present), absent = list(absent), present_cfs = dict(default(present_cfs, {})),
            measurements = dict(default(measurements, {})),
            hypothesis_cfs = dict(default(hypothesis_cfs, {})),
        ))

    def _temporal_source_map(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for s in self.kb.get('temporal') or ():
            if isinstance(s, dict) and s.get('id'):
                srcs = list(dict.fromkeys(s[k] for k in _TEMPORAL_SOURCE_KEYS if s.get(k)))
                if srcs:
                    out[s['id']] = srcs
        return out

    def _resolve_temporal_missing(self, res: dict[str, Any]):
        t_raw = self.kb.get('temporal')
        if not t_raw:
            return
        t_key = id(t_raw)
        if self._tmap_key != t_key:
            self._tmap_cache = self._temporal_source_map()
            self._tmap_key = t_key
        tmap = self._tmap_cache
        if not tmap:
            return

        if 'recommended_measurements' in res:
            merged: dict[str, dict[str, Any]] = {}
            for item in res['recommended_measurements']:
                mid = item['measurement_id']
                for tgt in tmap.get(mid, [mid]):
                    if tgt not in merged:
                        merged[tgt] = dict(
                            measurement_id = tgt, utility = item['utility'],
                            target_hypotheses = list(item['target_hypotheses']),
                            via_derived = list(item.get('via_derived', ())),
                            via_temporal = [mid] if mid in tmap else [],
                        )
                    else:
                        entry = merged[tgt]
                        entry['utility'] = max(entry['utility'], item['utility'])
                        entry['target_hypotheses'] = list(
                            dict.fromkeys([*entry['target_hypotheses'], *item['target_hypotheses']])
                        )
                        entry['via_derived'] = list(
                            dict.fromkeys([*entry['via_derived'], *item.get('via_derived', ())])
                        )
                        if mid in tmap and mid not in entry['via_temporal']:
                            entry['via_temporal'].append(mid)

            ordered = sorted(merged.values(), key = lambda x: (-x['utility'], x['measurement_id']))
            for x in ordered:
                if not x['via_temporal']:
                    del x['via_temporal']
            res['recommended_measurements'] = ordered

        for item in res.get('comorbidity_screening', ()):
            item['missing_inputs'] = sorted({
                tgt for m in item.get('missing_inputs', ()) for tgt in tmap.get(m, [m])
            })

    def infer(
        self, *, present: list[str] | tuple[str, ...] = (), absent: list[str] | tuple[str, ...] = (),
        present_cfs: dict[str, float] | None = None, measurements: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None, series: dict[str, list[Any]] | None = None,
        events: dict[str, list[Any]] | None = None, now: float | str | None = None,
        hypothesis_cfs: dict[str, float] | None = None, config: dict[str, Any] | None = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS, max_cost: int = DEFAULT_MAX_COST,
    ) -> dict[str, Any]:
        us = self._unit_specs
        norm_meas, conv_log = normalize_measurements(
            measurements, unit_specs = us, measurement_units = measurement_units,
        )
        pres_list = list(present)
        t_sum = None

        if exists(series) or exists(events):
            t_meas, t_find, _, t_sum, t_conv = evaluate_temporal_features(
                self.kb.get('temporal'), series = series, events = events, now = now,
                unit_specs = us, measurement_units = measurement_units,
            )
            conv_log.extend(t_conv)
            for src in (t_sum['latest_series'], t_meas):
                for k, v in src.items():
                    norm_meas.setdefault(k, v)
            for fid in t_find:
                if fid not in pres_list:
                    pres_list.append(fid)

        if isinstance(self._core, RDBMSCore):
            case_dict = dict(
                present = pres_list, absent = list(absent), present_cfs = dict(default(present_cfs, {})),
                measurements = norm_meas, hypothesis_cfs = dict(default(hypothesis_cfs, {})),
            )
            res = self._core.hypothesis_infer_dict(
                self._handle, case_dict, config if exists(config) else None,
                int(top_k_questions), int(max_cost),
            )
        else:
            raw_out = self._core.hypothesis_infer_json(
                self._handle,
                self._pack_case(pres_list, absent, present_cfs, norm_meas, hypothesis_cfs),
                json.dumps(config) if exists(config) else '', int(top_k_questions), int(max_cost),
            )
            res = json.loads(raw_out)
        self._resolve_temporal_missing(res)
        if conv_log:
            res['unit_conversions'] = conv_log
        if exists(t_sum) and (t_sum['features'] or t_sum['latest_series']):
            res['temporal'] = t_sum
        return res

    def backward_chain(
        self, goal_id: str, *, present: list[str] | tuple[str, ...] = (),
        absent: list[str] | tuple[str, ...] = (), present_cfs: dict[str, float] | None = None,
        measurements: dict[str, float] | None = None, hypothesis_cfs: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        case_json = self._pack_case(present, absent, present_cfs, measurements, hypothesis_cfs)
        res = json.loads(self._core.hypothesis_backward_chain_json(self._handle, goal_id, case_json))
        tmap = self._temporal_source_map()
        if tmap and 'missing_inputs' in res:
            res['missing_inputs'] = sorted({tgt for m in res['missing_inputs'] for tgt in tmap.get(m, [m])})
        return res

    def explain_backward_chain(self, bc: dict[str, Any]) -> str:
        return format_backward_chain(bc)

def _prepare_reactive_spec_for_core(spec: dict[str, Any]) -> dict[str, Any]:
    """Materialize active supersedes_if_present targets into supersedes before compiling into Nim/RDBMS."""
    rules = spec.get('rules') or ()
    if not any(isinstance(r, dict) and r.get('supersedes_if_present') for r in rules):
        return spec
    present_ids = {str(r['id']) for r in rules if isinstance(r, dict) and r.get('id')}
    compiled_rules = []
    for r in rules:
        if not isinstance(r, dict) or not r.get('supersedes_if_present'):
            compiled_rules.append(r)
            continue
        cr = {k: v for k, v in r.items() if k != 'supersedes_if_present'}
        merged_sup = list(dict.fromkeys([
            *(str(s) for s in (r.get('supersedes') or ())),
            *(str(s) for s in (r.get('supersedes_if_present') or ()) if str(s) in present_ids),
        ]))
        if merged_sup:
            cr['supersedes'] = merged_sup
        compiled_rules.append(cr)
    return {**spec, 'rules': compiled_rules}

class ReactiveEngine:
    def __init__(self, spec: dict[str, Any] | str | Path, *, backend: Any = None):
        self._core, self.backend_name = resolve_engine_core(backend)
        self.backend = self._core if isinstance(self._core, RDBMSCore) else self.backend_name
        self.spec = resolve_spec(spec, validate_reactive_spec)
        self._spec_json = json.dumps(_prepare_reactive_spec_for_core(self.spec))
        try:
            self._handle = int(self._core.create_reactive_engine(self._spec_json))
        except Exception as err:
            if type(err).__name__ == 'ValueError' and not isinstance(err, ValueError):
                raise ValueError(str(err)) from err
            raise
        self._unit_specs = validate_unit_specs(self.spec.get('units'))
        self._missing_index_cache: dict[tuple[Any, ...], Any] = {}
        self._raw_measurements: dict[str, dict[str, Any]] = {}

    def clone_session(self) -> 'ReactiveEngine':
        """Create a fresh isolated reactive/TMS session sharing this compiled KB (0ms reopen on RDBMS)."""
        clone = object.__new__(ReactiveEngine)
        clone._core = self._core
        clone.backend_name = self.backend_name
        clone.backend = self.backend
        clone.spec = self.spec
        clone._spec_json = self._spec_json
        clone._unit_specs = self._unit_specs
        clone._missing_index_cache = self._missing_index_cache
        clone._raw_measurements = {}
        if isinstance(self._core, RDBMSCore):
            clone._handle = int(self._core.open_reactive_session(self._core.reactive_kb_id(self._handle)))
        else:
            clone._handle = int(self._core.create_reactive_engine(self._spec_json))
        return clone

    @property
    def rdbms(self) -> RDBMSCore | None:
        return self._core if isinstance(self._core, RDBMSCore) else None

    @classmethod
    def from_file(cls, path: str | Path, *, backend: Any = None) -> 'ReactiveEngine':
        return cls(load_kb(path), backend = backend)

    def reset(self):
        self._core.reactive_reset(self._handle)
        self._raw_measurements.clear()

    def update(
        self, *, assert_facts: list[str] | dict[str, Any] | None = None,
        retract_facts: list[str] | tuple[str, ...] | None = None,
        measurements: dict[str, Any] | None = None,
        retract_measurements: list[str] | tuple[str, ...] | None = None,
        measurement_units: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        us = self._unit_specs if exists(measurements) else {}
        norm_meas = None
        if exists(measurements):
            norm_meas, _ = normalize_measurements(
                measurements, unit_specs = us, measurement_units = measurement_units,
            )

        if isinstance(self._core, RDBMSCore):
            res = self._core.reactive_update_dict(
                self._handle,
                assert_facts if exists(assert_facts) else None,
                list(retract_facts) if exists(retract_facts) else None,
                norm_meas if exists(norm_meas) else None,
                list(retract_measurements) if exists(retract_measurements) else None,
            )
        else:
            res = json.loads(self._core.reactive_update_json(
                self._handle,
                json.dumps(assert_facts) if exists(assert_facts) else '',
                json.dumps(list(retract_facts)) if exists(retract_facts) else '',
                json.dumps(norm_meas) if exists(norm_meas) else '',
                json.dumps(list(retract_measurements)) if exists(retract_measurements) else '',
            ))
        if exists(measurements) and exists(norm_meas):
            for mk, raw_v in measurements.items():
                if mk in norm_meas:
                    self._raw_measurements[mk] = _stamp_raw(mk, raw_v, us, measurement_units)
        for mk in retract_measurements or ():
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
        if isinstance(self._core, RDBMSCore):
            return self._core.reactive_state_dict(self._handle)
        return json.loads(self._core.reactive_state_json(self._handle))

    def kb_fingerprint(self) -> str:
        return kb_fingerprint(self.spec)

    def snapshot(self) -> dict[str, Any]:
        snap = json.loads(self._core.reactive_snapshot_json(self._handle))
        us = validate_unit_specs(self.spec.get('units'))
        raw_meas: dict[str, Any] = {}
        for mk, mv in (snap.get('measurements') or {}).items():
            if mk in self._raw_measurements:
                raw_meas[mk] = copy.deepcopy(self._raw_measurements[mk])
            else:
                raw_meas[mk] = _stamp_raw(mk, mv, us, None)
        snap.update(kind = 'reactive_engine', kb_fingerprint = self.kb_fingerprint(), raw_measurements = raw_meas)
        return snap

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        _check_snapshot_header(
            state, 'reactive_engine', self.kb_fingerprint(), strict = strict, recompute = recompute,
            default_kind = 'reactive_engine', default_ver = STATE_SCHEMA_VERSION,
        )
        raw_m = copy.deepcopy(dict(state.get('raw_measurements') or {}))
        us = validate_unit_specs(self.spec.get('units'))
        if recompute and raw_m:
            renorm_m, _ = _re_normalize_raw(raw_m, state.get('measurements') or {}, us)
            payload = {**state, 'measurements': renorm_m}
        else:
            payload = state

        try:
            res = json.loads(self._core.reactive_restore_json(self._handle, json.dumps(payload), bool(recompute)))
        except Exception as err:
            if type(err).__name__ == 'ValueError' and not isinstance(err, ValueError):
                raise ValueError(str(err)) from err
            raise

        self._raw_measurements = raw_m if raw_m else {
            mk: _stamp_raw(mk, mv, us, None) for mk, mv in (state.get('measurements') or {}).items()
        }
        return res

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    def load_state(self, path: str | Path, *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        return self.restore(load_state_file(path), strict = strict, recompute = recompute)

# cross-engine bridging helpers

def _apply_intervention_event(
    ledger: dict[str, dict[str, Any]], item: dict[str, Any], default_t: float, *,
    strict: bool = True, allow_overrides: bool = False,
):
    name = slugify_label(item['name'])
    if not name:
        if strict:
            raise ValueError(f'invalid intervention name: {item!r}')
        return

    act = str(item.get('action', 'start')).strip().lower()
    t_ev = _parse_time_val(item['at_time']) if exists(item.get('at_time')) else default_t
    rec = ledger.setdefault(name, dict(
        name = name, active = False, dose = None, rate = None,
        unit = str(item.get('unit', '')), route = str(item.get('route', '')),
        started_at = t_ev, last_given_at = t_ev, last_updated_at = t_ev, stopped_at = None,
        cumulative_dose = 0., bolus_count = 0, total_active_hours = 0.,
    ))
    if item.get('unit'):
        rec['unit'] = str(item['unit'])
    if item.get('route'):
        rec['route'] = str(item['route'])

    if act == 'bolus':
        dose = float(item.get('dose', 0.) or 0.)
        rec.update(
            dose = dose, cumulative_dose = round(float(rec['cumulative_dose']) + dose, DEFAULT_SCORE_DIGITS),
            bolus_count = int(rec['bolus_count']) + 1, last_given_at = t_ev, last_updated_at = t_ev,
        )
    elif act in ('start', 'adjust', 'resume'):
        if not rec['active']:
            rec['started_at'] = t_ev
        rec.update(active = True, stopped_at = None, last_given_at = t_ev, last_updated_at = t_ev)
        if exists(item.get('rate')):
            rec['rate'] = float(item['rate'])
        if exists(item.get('dose')):
            dose = float(item['dose'])
            rec['dose'] = dose
            if act == 'start' and not exists(item.get('rate')):
                rec['cumulative_dose'] = round(float(rec['cumulative_dose']) + dose, DEFAULT_SCORE_DIGITS)
    elif act in ('stop', 'hold', 'discontinue'):
        rec.update(active = False, rate = 0., stopped_at = t_ev, last_updated_at = t_ev)
    elif strict:
        raise ValueError(f'unknown intervention action {act!r} for {name!r}')

    if allow_overrides:
        for fk in ('total_active_hours', 'cumulative_dose'):
            if exists(item.get(fk)):
                rec[fk] = float(item[fk])

def _project_interventions(
    ledger: dict[str, dict[str, Any]], now_h: float | None,
) -> tuple[dict[str, float], dict[str, str]]:
    im: dict[str, float] = {}
    ifacts: dict[str, str] = {}
    for name, rec in ledger.items():
        ifacts[f'intervention_given:{name}'] = 'true'
        if rec.get('active'):
            ifacts[f'active_intervention:{name}'] = 'true'
            if exists(rec.get('rate')):
                im[f'rate_{name}'] = round(float(rec['rate']), DEFAULT_SCORE_DIGITS)
        else:
            im[f'rate_{name}'] = 0.
        im[f'cumulative_{name}'] = round(float(rec.get('cumulative_dose', 0.)), DEFAULT_SCORE_DIGITS)
        im[f'hours_on_{name}'] = round(float(rec.get('total_active_hours', 0.)), DEFAULT_SCORE_DIGITS)
        if exists(now_h) and exists(rec.get('last_given_at')):
            im[f'hours_since_{name}'] = round(max(0., now_h - float(rec['last_given_at'])), DEFAULT_SCORE_DIGITS)
    return im, ifacts

def _bridge_calculators(
    calc_out: dict[str, dict[str, Any]], meas: dict[str, float],
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    bf: dict[str, Any] = {}
    rf: dict[str, str] = {}
    hc: list[str] = []
    for cname, entry in calc_out.items():
        if 'score' in entry:
            score = float(entry['score'])
            meas[f'calc_{cname}_score'] = score
            bf[f'calc.{cname}_score'] = score
        for attr, val in entry.items():
            if attr == 'score' or not exists(val):
                continue
            if is_finite_number(val):
                num_val = float(val)
                meas[f'calc_{cname}_{attr}'] = num_val
                bf[f'calc.{cname}_{attr}'] = num_val
            else:
                sval = str(val)
                slug = slugify_label(val)
                bf[f'calc.{cname}_{attr}'] = sval
                rf[f'calc:{cname}:{attr}'] = sval
                if slug:
                    rf[f'calc:{cname}:{attr}:{slug}'] = 'true'
                    hc.extend((f'calc_{cname}_{attr}_{slug}', f'calc_{cname}_{slug}'))
    return bf, rf, hc

def _build_auto_backward_facts(
    b_eng: BackwardEngine, h_eng: HypothesisEngine | None, calc_bf: dict[str, Any],
    meas: dict[str, float], present, absent, rfact_keys: set[str],
) -> tuple[dict[str, Any], set[str]]:
    b_params = b_eng.kb.get('parameters', [])
    b_keys = {f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}" for p in b_params}
    auto_bf = dict(calc_bf)

    m_prev: dict[str, Any] = {}
    if exists(h_eng) and meas:
        metric_ids = {m['id'] for m in h_eng.kb.get('computed_metrics', [])}
        if any(p['name'] in metric_ids for p in b_params):
            m_prev = h_eng.infer(measurements = meas, top_k_questions = 0).get('computed_metrics', {})

    avail = {**m_prev, **meas}
    pres_s = set(present)
    abs_s = set(absent)
    for p in b_params:
        pn = p['name']
        pk = f"{p.get('context', p.get('context_name', 'root'))}.{pn}"
        if pk in auto_bf:
            continue
        if pn in avail:
            auto_bf[pk] = avail[pn]
        elif str(p.get('kind', '')).lower() == 'bool':
            if pn in pres_s or pn in rfact_keys:
                auto_bf[pk] = True
            elif pn in abs_s:
                auto_bf[pk] = False
    return auto_bf, b_keys

def _infer_hypotheses_bridged(
    h_eng: HypothesisEngine, *, present, absent, present_cfs, meas, calc_hc,
    backward_out, config, top_k_questions, max_cost,
) -> tuple[dict[str, Any], list[str]]:
    dec_f = h_eng._declared_findings
    dec_h = h_eng._declared_hypotheses
    hp = list(dict.fromkeys([*present, *(c for c in calc_hc if c in dec_f)]))
    hpc = dict(default(present_cfs, {}))
    ext_h: dict[str, float] = {}

    if exists(backward_out):
        for gk, vals in backward_out['goal_findings'].items():
            for item in vals:
                icf = float(item['cf'])
                if icf <= CF_CUTOFF:
                    continue
                vs = str(item['value'])
                gs = slugify_label(gk)
                vsl = slugify_label(item['value'])
                for cf_k in (f'{gk}:{vs}', f'{gs}_{vsl}', vs):
                    if cf_k in dec_f and cf_k not in hpc:
                        hpc[cf_k] = icf
                for ch in (vs, f'{gs}_{vsl}'):
                    if ch in dec_h:
                        ext_h[ch] = combine_cf(ext_h.get(ch, 0.), icf)

    out = h_eng.infer(
        present = hp, absent = absent, present_cfs = hpc or None, measurements = meas,
        hypothesis_cfs = ext_h or None, config = config,
        top_k_questions = top_k_questions, max_cost = max_cost,
    )
    return out, hp

def _disconfirmed_hypotheses(hkb: dict[str, Any], hyp_out: dict[str, Any]) -> set[str]:
    rmap = {
        str(r['id']): str(r['target_hypothesis_id'])
        for r in hkb.get('rules', [])
        if isinstance(r, dict) and r.get('id') and r.get('target_hypothesis_id')
    }
    return {
        rmap[str(fr['rule_id'])]
        for fr in hyp_out.get('fired_rules', ())
        if str(fr.get('rule_id', '')) in rmap and float(fr.get('effective_cf', 0.)) < -CF_CUTOFF
    }

def _post_hyp_backward(
    b_eng: BackwardEngine, auto_bf: dict[str, Any], explicit_bf: dict[str, Any],
    active_hids: set[str], ruled_out: set[str], goals, fallback,
) -> dict[str, Any] | None:
    d_params = [
        p for p in b_eng.kb.get('parameters', [])
        if p.get('context', p.get('context_name', 'root')) == 'diagnosis'
    ]
    if not d_params:
        return fallback

    post_bf = dict(auto_bf)
    for p in d_params:
        hid = p['name']
        pk = f'diagnosis.{hid}'
        if pk not in explicit_bf:
            if hid in active_hids:
                post_bf[pk] = True
            elif hid in ruled_out:
                post_bf[pk] = False
    return b_eng.consult(post_bf, goals = goals, interactive = False)

def _build_reactive_payload(
    rspec: dict[str, Any], *, base_facts, temporal_rf, extra_rf, present, absent,
    meas, hyp_out, backward_out, active_diagnoses = None,
) -> tuple[dict[str, str], dict[str, float]]:
    facts = {k: str(v) for k, v in base_facts.items()}
    rmeas = dict(meas)
    binds = {b['name'] for b in rspec.get('binds', [])}

    for k in temporal_rf:
        facts[k] = 'true'
    if isinstance(extra_rf, dict):
        facts.update({k: str(v) for k, v in extra_rf.items()})
    elif isinstance(extra_rf, (list, tuple)):
        facts.update({k: 'true' for k in extra_rf})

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
            rmeas[f'hyp_score_{hid}'] = float(h['total_score'])
            rmeas[f'hyp_cf_{hid}'] = float(h['rule_cf'])
        for h in hyp_out['active_hypotheses']:
            hid = h['hypothesis_id']
            ts = float(h['total_score'])
            ps = float(h['positive_score'])
            rcf = float(h['rule_cf'])
            rmeas[f'hyp_score_{hid}'] = ts
            rmeas[f'hyp_cf_{hid}'] = rcf
            if ts > 0. or rcf > CF_CUTOFF:
                facts[f'active_hypothesis:{hid}'] = 'true'
            if h.get('critical') and (ts > 0. or ps >= 20. or rcf > CF_CUTOFF):
                facts[f'critical_differential:{hid}'] = 'true'
        for df in hyp_out['derived_findings']:
            facts[f"finding:{df['finding_id']}"] = 'true'
        for al in hyp_out.get('alerts', ()):
            facts[f"hyp_alert:{al['rule_id']}"] = 'true'
        for mn, mv in hyp_out.get('computed_metrics', {}).items():
            rmeas[f'metric_{mn}'] = float(mv)
            if mn not in rmeas and mn not in binds:
                rmeas[mn] = float(mv)

    if exists(backward_out):
        for gk, vals in backward_out['goal_findings'].items():
            if not vals:
                continue
            facts[f'backward:{gk}'] = str(vals[0]['value'])
            for idx, item in enumerate(vals):
                icf = float(item['cf'])
                if icf > CF_CUTOFF:
                    vs = str(item['value'])
                    if gk != 'therapy.regimen' or idx == 0:
                        facts[f'{gk}:{vs}'] = 'true'
                    rmeas[f'backward_cf_{slugify_label(gk)}_{slugify_label(vs)}'] = icf

    return facts, rmeas

def _active_reactive_fact_keys(temporal_rf: list[str], reactive_facts: Any) -> set[str]:
    if isinstance(reactive_facts, dict):
        extra = {k for k, v in reactive_facts.items() if str(v).lower() not in ('false', '0', 'no')}
    else:
        extra = set(reactive_facts or ())
    return set(temporal_rf) | extra

_SAFETY_STOP_TOKENS = frozenset({
    'iv', 'po', 'im', 'sc', 'plus', 'or', 'and', 'high', 'dose',
    'std', 'standard', 'renal', 'adj', 'crrt', 'desensitized',
})

def _regimen_drug_tokens(regimen: str, reactive_spec: dict[str, Any]) -> set[str]:
    slug = slugify_label(regimen)
    tokens = {t for t in slug.split('_') if t and t not in _SAFETY_STOP_TOKENS}
    if slug:
        tokens.add(slug)
    reg_fact = f'therapy.regimen:{regimen}'
    reg_pfx_raw = f'regimen_drug:{regimen}:'
    reg_pfx_slug = f'regimen_drug:{slug}:'
    for item in reactive_spec.get('facts', ()):
        fk = item if isinstance(item, str) else (str(item.get('key', '')) if isinstance(item, dict) else '')
        if fk.startswith(reg_pfx_raw):
            tokens.add(fk[len(reg_pfx_raw):])
        elif slug and fk.startswith(reg_pfx_slug):
            tokens.add(fk[len(reg_pfx_slug):])
    for rule in reactive_spec.get('rules', ()):
        conds = (*rule.get('conditions', ()), *rule.get('any_conditions', ()))
        if any(c.get('key') == reg_fact for c in conds):
            for af in rule.get('assert_facts', ()):
                fk = af if isinstance(af, str) else (str(af.get('key', '')) if isinstance(af, dict) else '')
                if ':' in fk:
                    pfx, val = fk.split(':', 1)
                    if pfx == 'drug' or pfx.endswith(('_drug', '_med')):
                        tokens.add(val)
    return tokens

_VETO_EXACT_PREFIXES = frozenset({
    'contraindication', 'boxed_warning', 'lab_contraindication', 'major_ddi', 'amr_resistant',
})
_VETO_SUFFIXES = ('_avoid', '_contraindicated', '_veto')

def _is_veto_prefix(pfx: str) -> bool:
    return pfx in _VETO_EXACT_PREFIXES or pfx.endswith(_VETO_SUFFIXES)

def _match_alert_rule_from_spec(
    alert: str, active: set[str], reactive_spec: dict[str, Any] | None,
) -> str:
    if not exists(reactive_spec):
        return ''
    for r in reactive_spec.get('rules', ()):
        rid = str(r.get('id', ''))
        if not rid:
            continue
        r_alerts = r.get('alerts') or ()
        if not r_alerts:
            continue
        if rid in active and alert in r_alerts:
            return rid
        for tpl in r_alerts:
            if '{' not in str(tpl):
                continue
            pat = '^' + re.sub(r'\\\{[A-Za-z_][A-Za-z0-9_]*\\\}', '[^:]+', re.escape(str(tpl))) + '$'
            if re.match(pat, alert):
                pref = f'{rid}('
                for aid in sorted(active):
                    if aid == rid or aid.startswith(pref):
                        return aid
    return ''

def _veto_alerts_for_drugs(
    reactive_out: dict[str, Any], drug_tokens: set[str],
    reactive_spec: dict[str, Any] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    alerts: list[str] = []
    details: list[dict[str, str]] = []
    prov = reactive_out.get('active_rule_provenance') or {}
    active = set(reactive_out.get('active_rules') or ())

    for alert in reactive_out.get('alerts') or ():
        parts = alert.split(':', 3)
        if len(parts) < 4:
            continue
        pfx, drug, kind, target = parts
        if not _is_veto_prefix(pfx):
            continue
        hits_regimen = (drug in drug_tokens) or (target in drug_tokens and (kind == 'ddi' or pfx == 'pk_avoid'))
        if not hits_regimen:
            continue
        alerts.append(alert)
        matched_rid = _match_alert_rule_from_spec(alert, active, reactive_spec)
        matched_prov: dict[str, str] = prov.get(matched_rid, {}) if matched_rid else {}
        if not matched_rid:
            for rid in sorted(active):
                if pfx == 'pgx_avoid':
                    if rid.startswith(f'CPIC_AVOID_{drug}__') and all(g in rid for g in kind.split('+')):
                        matched_rid, matched_prov = rid, prov.get(rid, {})
                        break
                elif pfx == 'pk_avoid':
                    if rid.startswith(('PK_DDI_', 'PD_SEROTONIN_MAOI_')) and drug in rid and target in rid:
                        matched_rid, matched_prov = rid, prov.get(rid, {})
                        break
                elif pfx == 'amr_resistant':
                    if rid.startswith(('AMR_INTRINSIC_', 'AMR_GENE_', 'AMR_SITE_')) and drug in rid and target in rid:
                        matched_rid, matched_prov = rid, prov.get(rid, {})
                        break
                elif (drug in rid or f'd={drug}' in rid) and (target in rid or kind in ('allergy', 'class_allergy') or pfx.endswith('_avoid')):
                    matched_rid, matched_prov = rid, prov.get(rid, {})
                    break
        if not matched_rid:
            for rid in sorted(active):
                if drug in rid or f'd={drug}' in rid:
                    matched_rid, matched_prov = rid, prov.get(rid, {})
                    break
        details.append(dict(
            alert = alert, drug = drug, kind = kind, target = target, severity = pfx,
            rule_id = matched_rid,
            citation = matched_prov.get('citation', ''), quote = matched_prov.get('quote', ''),
        ))
    return sorted(dict.fromkeys(alerts)), details

def _coerce_backward_val(val: Any) -> Any:
    if isinstance(val, str):
        low = val.strip().lower()
        if low == 'true':
            return True
        if low == 'false':
            return False
    return val

def _eval_backward_premise(prem: dict[str, Any], known_vals: dict[str, Any]) -> tuple[bool, Any]:
    key = f"{prem.get('context', 'root')}.{prem['param']}"
    if key not in known_vals:
        return False, None
    actual = _coerce_backward_val(known_vals[key])
    op = str(prem.get('op', '==')).lower()
    if op in ('in', 'not_in'):
        vals = [_coerce_backward_val(v) for v in prem.get('values', prem.get('value', ()))]
        hit = actual in vals
        return (hit if op == 'in' else not hit), actual
    target = _coerce_backward_val(prem.get('value'))
    if op in ('==', 'eq'):
        return actual == target, actual
    if op in ('!=', 'ne'):
        return actual != target, actual
    if is_finite_number(actual) and is_finite_number(target):
        return _eval_num_cmp(op, float(actual), float(target)), actual
    return False, actual

def _collect_pruned_regimen_rules(
    bkb: dict[str, Any], backward_facts: dict[str, Any], backward_out: dict[str, Any],
) -> list[dict[str, Any]]:
    known = dict(backward_facts)
    fired_ids = set()
    for step in backward_out.get('how_trace', ()):
        fired_ids.add(step['rule_id'])
        if float(step.get('combined_cf', 0.)) >= CF_CUTOFF:
            known[step['target']] = step['value']
    for target, entries in (backward_out.get('goal_findings') or {}).items():
        if entries:
            known[target] = entries[0]['value']

    pruned: list[dict[str, Any]] = []
    context_keys = {'organism.identity', 'resistance.profile'}
    for rule in bkb.get('rules', ()):
        rid = rule.get('id', '')
        if rid in fired_ids:
            continue
        reg_concls = [
            c for c in rule.get('conclusions', ())
            if c.get('context') == 'therapy' and c.get('param') == 'regimen'
        ]
        if not reg_concls:
            continue
        premises = list(rule.get('premises', ()))
        ctx_prems = [p for p in premises if f"{p.get('context', 'root')}.{p['param']}" in context_keys]
        if ctx_prems and not all(_eval_backward_premise(p, known)[0] for p in ctx_prems):
            continue
        failed = []
        for p in premises:
            ok, actual = _eval_backward_premise(p, known)
            if not ok:
                failed.append(dict(
                    param = f"{p.get('context', 'root')}.{p['param']}",
                    op = p.get('op', '=='),
                    expected = p.get('values', p.get('value')),
                    actual = actual,
                ))
        if failed:
            pruned.append(dict(
                rule_id = rid,
                rule_name = rule.get('name', rid),
                regimen = reg_concls[0]['value'],
                failed_premises = failed,
            ))
    return pruned

def _infer_constraint_overrides(
    bkb: dict[str, Any],
    veto_details: list[dict[str, str]],
    derived_facts: dict[str, Any],
    current_bf: dict[str, Any],
) -> dict[str, Any]:
    declared = {
        f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}"
        for p in bkb.get('parameters', ())
    }
    updates: dict[str, Any] = {}

    def _set_if_declared(key: str, val: Any):
        if key in declared and current_bf.get(key) != val:
            updates[key] = val

    for item in veto_details:
        drug = item['drug']
        kind = item['kind']
        target = item['target']
        _set_if_declared(f'patient.{drug}_contraindicated', True)
        if kind in ('allergy', 'class_allergy'):
            _set_if_declared(f'patient.{drug}_allergy', True)
            if target in ('penicillins', 'penicillin', 'beta_lactams', 'beta_lactam_antibiotics', 'cephalosporins'):
                _set_if_declared('patient.penicillin_allergy', True)
                _set_if_declared('patient.severe_betalactam_allergy', True)
        if target in ('qtc_prolonged_gte_500ms', 'long_qt_syndrome'):
            _set_if_declared('toxicity.avoid_fluoroquinolones', True)
        if target == 'severe_renal_impairment_egfr_lt_30' or item.get('severity') in ('renal_avoid', 'nephro_avoid'):
            _set_if_declared('toxicity.avoid_nephrotoxins', True)
        if item.get('severity') == 'hepatic_avoid':
            _set_if_declared('host.hepatic_impairment', True)
        if target:
            _set_if_declared(f'patient.avoid_{target}', True)

    if 'lab_gate:qtc_prolonged_gte_500ms' in derived_facts:
        _set_if_declared('toxicity.avoid_fluoroquinolones', True)
    if 'lab_gate:severe_renal_impairment_egfr_lt_30' in derived_facts:
        _set_if_declared('toxicity.avoid_nephrotoxins', True)
    return updates

def _run_safety_backtrack(
    engine: 'ExpertEngine',
    *,
    auto_bf: dict[str, Any],
    backward_goals,
    backward_out: dict[str, Any],
    base_facts: dict[str, str],
    r_meas: dict[str, float],
    initial_reactive_out: dict[str, Any] | None = None,
    reactive: ReactiveEngine | None = None,
    restore_on_all_vetoed: bool = True,
    max_backtracks: int = 4,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    r_eng = reactive if exists(reactive) else engine.reactive
    if not exists(engine.backward) or not exists(r_eng) or not exists(backward_out):
        return None, initial_reactive_out
    regimens = backward_out.get('goal_findings', {}).get('therapy.regimen') or []
    if not regimens:
        return None, initial_reactive_out

    if not exists(initial_reactive_out):
        r_eng.reset()
        initial_reactive_out = r_eng.update(assert_facts = base_facts, measurements = r_meas)

    initial_reg = str(regimens[0]['value'])
    initial_cf = round(float(regimens[0]['cf']), 4)
    pruned = _collect_pruned_regimen_rules(engine.backward.kb, auto_bf, backward_out)
    initial_tokens = _regimen_drug_tokens(initial_reg, r_eng.spec)
    init_alerts, init_details = _veto_alerts_for_drugs(initial_reactive_out, initial_tokens, r_eng.spec)

    if not init_alerts:
        return dict(
            triggered = False,
            status = 'initial_regimen_cleared',
            initial_regimen = initial_reg,
            selected_regimen = initial_reg,
            selected_cf = initial_cf,
            vetoed_candidates = [],
            injected_constraints = {},
            pruned_backward_rules = pruned,
            backtrack_steps = [],
        ), initial_reactive_out

    def _enrich_veto_lineage(details: list[dict[str, Any]], r_out: dict[str, Any]):
        core = r_eng.rdbms
        if not exists(core):
            return
        r_handle = r_eng._handle
        prov = r_out.get('active_rule_provenance') or {}
        for item in details:
            al_key = f"alert:{item['alert']}"
            lin = core.reactive_session_lineage(r_handle, al_key)
            if lin:
                item['lineage'] = lin
                exact_rid = next((e['rule_id'] for e in reversed(lin) if e['dst_fact'] == al_key), lin[-1]['rule_id'])
                if exact_rid:
                    item['rule_id'] = exact_rid
                    if exact_rid in prov:
                        item['citation'] = prov[exact_rid].get('citation', item.get('citation', ''))
                        item['quote'] = prov[exact_rid].get('quote', item.get('quote', ''))

    _enrich_veto_lineage(init_details, initial_reactive_out)

    vetoed_set: set[str] = {initial_reg}
    vetoed_candidates: list[dict[str, Any]] = [dict(
        regimen = initial_reg, cf = initial_cf,
        vetoed_drugs = sorted({d['drug'] for d in init_details}),
        veto_alerts = init_alerts, veto_details = init_details,
    )]
    injected_all: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    cur_bf = dict(auto_bf)
    cur_details = init_details
    cur_derived = initial_reactive_out.get('derived_facts') or {}

    base_without_regimen = {
        k: v for k, v in base_facts.items()
        if not k.startswith('therapy.regimen:') and k != 'backward:therapy.regimen'
    }

    def _screen_candidate(cand_reg: str) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
        r_eng.reset()
        test_facts = {
            **base_without_regimen,
            'backward:therapy.regimen': cand_reg,
            f'therapy.regimen:{cand_reg}': 'true',
        }
        r_out = r_eng.update(assert_facts = test_facts, measurements = r_meas)
        toks = _regimen_drug_tokens(cand_reg, r_eng.spec)
        v_alerts, v_details = _veto_alerts_for_drugs(r_out, toks, r_eng.spec)
        return r_out, v_alerts, v_details

    # 1. Try remaining lower-CF backward candidates from the initial consult first
    candidate_queue: list[tuple[str, float, str]] = [
        (str(entry['value']), round(float(entry['cf']), 4), 'ranked_alternate')
        for entry in regimens[1:]
    ]

    selected_reg: str | None = None
    selected_cf: float | None = None
    selected_alerts: list[str] = []
    selected_reactive_out: dict[str, Any] | None = None

    for hop in range(max_backtracks):
        if not candidate_queue:
            new_constraints = _infer_constraint_overrides(
                engine.backward.kb, cur_details, cur_derived, cur_bf,
            )
            if not new_constraints:
                break
            cur_bf.update(new_constraints)
            injected_all.update(new_constraints)
            re_out = engine.backward.consult(cur_bf, goals = backward_goals, interactive = False)
            new_regs = re_out.get('goal_findings', {}).get('therapy.regimen') or []
            steps.append(dict(
                hop = hop + 1, action = 'constraint_backtrack',
                injected_constraints = dict(new_constraints),
                proposed_regimens = [str(e['value']) for e in new_regs],
            ))
            for entry in new_regs:
                rval = str(entry['value'])
                if rval not in vetoed_set:
                    candidate_queue.append((rval, round(float(entry['cf']), 4), 'constraint_reconsult'))
            if not candidate_queue:
                break

        cand_reg, cand_cf, source = candidate_queue.pop(0)
        if cand_reg in vetoed_set:
            continue

        r_out, v_alerts, v_details = _screen_candidate(cand_reg)
        if not v_alerts:
            selected_reg = cand_reg
            selected_cf = cand_cf
            selected_alerts = list(r_out.get('alerts') or ())
            selected_reactive_out = r_out
            steps.append(dict(
                hop = hop + 1, action = 'candidate_cleared', source = source,
                regimen = cand_reg, cf = cand_cf, remaining_alerts = selected_alerts,
            ))
            break

        _enrich_veto_lineage(v_details, r_out)
        vetoed_set.add(cand_reg)
        vetoed_candidates.append(dict(
            regimen = cand_reg, cf = cand_cf,
            vetoed_drugs = sorted({d['drug'] for d in v_details}),
            veto_alerts = v_alerts, veto_details = v_details,
        ))
        steps.append(dict(
            hop = hop + 1, action = 'candidate_vetoed', source = source,
            regimen = cand_reg, cf = cand_cf, veto_alerts = v_alerts,
        ))
        cur_details = v_details
        cur_derived = r_out.get('derived_facts') or {}

    if exists(selected_reactive_out):
        # Leave reactive working memory cleanly synced to the selected safe regimen (no ghost vetoed drugs)
        final_reactive_out = selected_reactive_out
    else:
        # All candidates vetoed: restore reactive session to clean Pass-1 state (single top regimen only)
        if restore_on_all_vetoed:
            r_eng.reset()
            r_eng.update(assert_facts = base_facts, measurements = r_meas)
        final_reactive_out = initial_reactive_out

    return dict(
        triggered = True,
        status = 'backtracked_to_safe_alternative' if exists(selected_reg) else 'all_candidates_vetoed',
        initial_regimen = initial_reg,
        selected_regimen = selected_reg,
        selected_cf = selected_cf,
        selected_regimen_alerts = selected_alerts,
        initial_reactive_alerts = list(initial_reactive_out.get('alerts') or ()),
        vetoed_candidates = vetoed_candidates,
        injected_constraints = injected_all,
        pruned_backward_rules = pruned,
        backtrack_steps = steps,
    ), final_reactive_out

_MEAS_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ('sbp', 'systolic_bp'),
    ('dbp', 'diastolic_bp'),
    ('bun', 'bun_mg_dl'),
    ('glucose', 'glucose_mg_dl'),
    ('bicarbonate', 'bicarbonate_meq_l'),
    ('crp', 'crp_mg_l'),
    ('hemoglobin', 'hemoglobin_g_dl'),
    ('wbc', 'wbc_k'),
    ('creatinine', 'serum_creatinine'),
)

def _collect_referenced_meas_keys(reactive_spec: dict[str, Any] | None, hyp_kb: dict[str, Any] | None) -> frozenset[str]:
    keys: set[str] = set()
    if exists(reactive_spec):
        for b in reactive_spec.get('binds') or ():
            keys.update(_extract_math_deps(b))
        for r in reactive_spec.get('rules') or ():
            for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                if str(c.get('op', 'present')).lower() in _NUM_INEQ_OPS and isinstance(c.get('key'), str):
                    keys.add(c['key'])
    if exists(hyp_kb):
        for m in hyp_kb.get('computed_metrics') or ():
            keys.update(_extract_math_deps(m))
        for r in hyp_kb.get('rules') or ():
            for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                if str(c.get('op', 'present')).lower() in _NUM_INEQ_OPS and isinstance(c.get('key'), str):
                    keys.add(c['key'])
    return frozenset(keys)

def _mirror_referenced_meas_synonyms(meas: dict[str, float], ref_keys: frozenset[str]) -> None:
    if not meas or not ref_keys:
        return
    for group in _MEAS_SYNONYM_GROUPS:
        val = None
        for k in group:
            if k in meas:
                val = meas[k]
                break
        if exists(val):
            for k in group:
                if k not in meas and k in ref_keys:
                    meas[k] = val

# unified engine

class ExpertEngine:
    def __init__(
        self, *, backward_kb = None, hypothesis_kb = None, reactive_spec = None,
        calculators: dict[str, Callable[..., Any]] | None = None, label_attrs: tuple[str, ...] = (),
        units: dict[str, Any] | None = None, temporal: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None, backend: Any = None,
        kb_bundles: dict[str, dict[str, Any]] | None = None,
        enabled_kbs: Iterable[str] | None = None,
        compose_options: dict[str, Any] | None = None,
        register_in_db: bool = True,
    ):
        self._shared_core, self.backend_name = resolve_engine_core(backend)
        self.backend = self._shared_core if isinstance(self._shared_core, RDBMSCore) else self.backend_name
        sub_backend = self._shared_core if isinstance(self._shared_core, RDBMSCore) else backend
        self.backward = BackwardEngine(backward_kb, backend = sub_backend) if exists(backward_kb) else None
        self.hypotheses = HypothesisEngine(hypothesis_kb, backend = sub_backend) if exists(hypothesis_kb) else None
        self.reactive = ReactiveEngine(reactive_spec, backend = sub_backend) if exists(reactive_spec) else None
        self.calculators = dict(default(calculators, {}))
        self.label_attrs = tuple(label_attrs)
        self.metadata = dict(default(metadata, {}))

        # Standardized KB slug tracking & runtime toggle state
        self._kb_bundles: dict[str, dict[str, Any]] = {}
        if exists(kb_bundles):
            for k, v in kb_bundles.items():
                sk = slugify_label(k)
                if sk:
                    self._kb_bundles[sk] = v
        if self._kb_bundles:
            self._kb_slugs: tuple[str, ...] = tuple(self._kb_bundles.keys())
        elif isinstance(self.metadata.get('kb_slugs'), (list, tuple)) and self.metadata['kb_slugs']:
            self._kb_slugs = tuple(slugify_label(s) for s in self.metadata['kb_slugs'] if slugify_label(s))
        elif self.metadata.get('slug'):
            self._kb_slugs = (slugify_label(str(self.metadata['slug'])),)
        else:
            self._kb_slugs = ()

        self._compose_options: dict[str, Any] = dict(default(compose_options, {}))
        self._compiled_kbs: tuple[str, ...] = self._kb_slugs
        self._subset_engine_cache: dict[tuple[str, ...], ExpertEngine] = {}
        if exists(enabled_kbs):
            self._enabled_kbs: tuple[str, ...] = self._normalize_active_slugs(enable_kbs = enabled_kbs)
        else:
            self._enabled_kbs = self._kb_slugs

        sub_specs = [
            spec for spec in (
                self.backward.kb if exists(self.backward) else None,
                self.hypotheses.kb if exists(self.hypotheses) else None,
                self.reactive.spec if exists(self.reactive) else None,
            )
            if exists(spec)
        ]

        merged_u: dict[str, dict[str, Any]] = {}
        for skb in sub_specs:
            if 'units' in skb:
                merged_u.update(validate_unit_specs(skb['units']))
        if exists(units):
            merged_u.update(validate_unit_specs(units))
        self.units = merged_u

        if self.units:
            for obj, attr in ((self.backward, 'kb'), (self.hypotheses, 'kb'), (self.reactive, 'spec')):
                if exists(obj):
                    cur = getattr(obj, attr)
                    new_u = {**self.units, **validate_unit_specs(cur.get('units'))}
                    setattr(obj, attr, {**cur, 'units': new_u})
                    if hasattr(obj, '_unit_specs'):
                        obj._unit_specs = new_u

        merged_t: list[dict[str, Any]] = []
        seen_t: set[str] = set()
        for src in (*(s.get('temporal') for s in sub_specs), temporal):
            for sp in validate_temporal_specs(src):
                if sp['id'] not in seen_t:
                    seen_t.add(sp['id'])
                    merged_t.append(sp)
        self.temporal = merged_t
        if self.temporal and exists(self.hypotheses):
            self.hypotheses.kb = {**self.hypotheses.kb, 'temporal': list(self.temporal)}
        self._ref_meas_keys = _collect_referenced_meas_keys(
            self.reactive.spec if exists(self.reactive) else None,
            self.hypotheses.kb if exists(self.hypotheses) else None,
        )

        # Register this KB bundle in RDBMS kb_registry when running on PostgreSQL/SQLite
        if register_in_db and isinstance(self._shared_core, RDBMSCore) and self._kb_slugs:
            bundle_slug = str(self.metadata.get('slug') or '+'.join(self._kb_slugs))
            cat = str((self.metadata.get('kb_meta') or {}).get('category') or ('composed' if len(self._kb_slugs) > 1 else 'custom'))
            tags = tuple((self.metadata.get('kb_meta') or {}).get('tags') or ())
            src_path = str((self.metadata.get('kb_meta') or {}).get('source_path') or '')
            b_id = self._shared_core.backward_kb_id(self.backward._handle) if exists(self.backward) else None
            h_id = self._shared_core.hypothesis_kb_id(self.hypotheses._handle) if exists(self.hypotheses) else None
            r_id = self._shared_core.reactive_kb_id(self.reactive._handle) if exists(self.reactive) else None
            self._shared_core.register_kb(
                bundle_slug,
                self._as_bundle_dict(),
                category = cat,
                tags = tags,
                source_path = src_path,
                b_kb_id = b_id,
                h_kb_id = h_id,
                r_kb_id = r_id,
                ingest_layers = False,
            )

    def _as_bundle_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.metadata)
        if exists(self.backward):
            out['backward'] = self.backward.kb
        if exists(self.hypotheses):
            out['hypotheses'] = self.hypotheses.kb
        if exists(self.reactive):
            out['reactive'] = self.reactive.spec
        if self.units:
            out['units'] = self.units
        if self.temporal:
            out['temporal'] = self.temporal
        return out

    def __enter__(self) -> 'ExpertEngine':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    @property
    def kb_slugs(self) -> tuple[str, ...]:
        """All tracked component KB slugs loaded into this engine."""
        return self._kb_slugs

    @property
    def active_kbs(self) -> tuple[str, ...]:
        """Currently enabled KB slugs."""
        return self._enabled_kbs

    @property
    def disabled_kbs(self) -> tuple[str, ...]:
        """Currently disabled KB slugs."""
        en = set(self._enabled_kbs)
        return tuple(s for s in self._kb_slugs if s not in en)

    def _resolve_local_slug(self, name: str) -> str:
        tok = slugify_label(name)
        if tok in self._kb_slugs:
            return tok
        try:
            from clinical_calculator_tooluse.kb_registry import KB_REGISTRY
            if tok in KB_REGISTRY:
                resolved = KB_REGISTRY.resolve_slug(tok)
                if resolved in self._kb_slugs:
                    return resolved
        except Exception:
            pass
        raise ValueError(
            f'Unknown KB slug {name!r} for this engine. Available slugs: {", ".join(self._kb_slugs) or "(none)"}'
        )

    def _normalize_active_slugs(
        self,
        *,
        base: tuple[str, ...] | None = None,
        enable_kbs: Iterable[str] | str | None = None,
        disable_kbs: Iterable[str] | str = (),
    ) -> tuple[str, ...]:
        if not self._kb_slugs:
            if enable_kbs or disable_kbs:
                raise ValueError('This ExpertEngine has no tracked KB slugs to toggle; construct with ExpertEngine.from_kbs(...) or compose_expert_kbs(...)')
            return ()

        def _expand_arg(val: Iterable[str] | str) -> list[str]:
            items = [x.strip() for x in val.split(',') if x.strip()] if isinstance(val, str) else [str(x) for x in val if x]
            out: list[str] = []
            try:
                from clinical_calculator_tooluse.kb_registry import KB_REGISTRY
                presets = KB_REGISTRY.presets()
            except Exception:
                presets = {}
            for it in items:
                tk = slugify_label(it)
                if tk in presets:
                    for ps in presets[tk]:
                        if ps in self._kb_slugs and ps not in out:
                            out.append(ps)
                else:
                    rs = self._resolve_local_slug(it)
                    if rs not in out:
                        out.append(rs)
            return out

        if exists(enable_kbs):
            active_set = set(_expand_arg(enable_kbs))
        else:
            active_set = set(default(base, self._kb_slugs))

        if disable_kbs:
            active_set -= set(_expand_arg(disable_kbs))

        return tuple(s for s in self._kb_slugs if s in active_set)

    def kb_info(self) -> list[dict[str, Any]]:
        """Inspect every KB slug loaded in this engine along with enabled state and rule/fact/hyp counts."""
        en = set(self._enabled_kbs)
        manifest = self.metadata.get('kb_manifest') or {}
        rows: list[dict[str, Any]] = []
        for s in self._kb_slugs:
            if s in self._kb_bundles:
                b = self._kb_bundles[s]
                r = b.get('reactive') or {}
                h = b.get('hypotheses') or {}
                bk = b.get('backward') or {}
                rows.append(dict(
                    slug = s,
                    enabled = s in en,
                    name = str(b.get('name') or s),
                    version = str(b.get('version') or '1.0.0'),
                    category = str((b.get('kb_meta') or {}).get('category') or 'custom'),
                    num_r_rules = len(r.get('rules') or ()),
                    num_r_facts = len(r.get('facts') or ()),
                    num_h_hyps = len(h.get('hypotheses') or ()),
                    num_b_rules = len(bk.get('rules') or ()),
                ))
            elif s in manifest:
                m = manifest[s]
                rows.append(dict(
                    slug = s,
                    enabled = s in en,
                    name = str(m.get('name') or s),
                    version = str(m.get('version') or '1.0.0'),
                    category = str(m.get('category') or 'custom'),
                    num_r_rules = int(m.get('num_r_rules', 0)),
                    num_r_facts = int(m.get('num_r_facts', 0)),
                    num_h_hyps = int(m.get('num_h_hyps', 0)),
                    num_b_rules = int(m.get('num_b_rules', 0)),
                ))
            else:
                rows.append(dict(
                    slug = s,
                    enabled = s in en,
                    name = str(self.metadata.get('name') or s),
                    version = str(self.metadata.get('version') or '1.0.0'),
                    category = str((self.metadata.get('kb_meta') or {}).get('category') or 'custom'),
                    num_r_rules = len((self.reactive.spec.get('rules') or ()) if exists(self.reactive) else ()),
                    num_r_facts = len((self.reactive.spec.get('facts') or ()) if exists(self.reactive) else ()),
                    num_h_hyps = len((self.hypotheses.kb.get('hypotheses') or ()) if exists(self.hypotheses) else ()),
                    num_b_rules = len((self.backward.kb.get('rules') or ()) if exists(self.backward) else ()),
                ))
        return rows

    def disable_kb(self, *slugs: str) -> 'ExpertEngine':
        """Disable one or more loaded KBs by slug (or alias/preset) on this engine."""
        self._enabled_kbs = self._normalize_active_slugs(base = self._enabled_kbs, disable_kbs = slugs)
        return self

    def enable_kb(self, *slugs: str) -> 'ExpertEngine':
        """Re-enable one or more previously disabled KBs by slug (or alias/preset) on this engine."""
        add = self._normalize_active_slugs(enable_kbs = slugs)
        en_set = set(self._enabled_kbs) | set(add)
        self._enabled_kbs = tuple(s for s in self._kb_slugs if s in en_set)
        return self

    def set_active_kbs(self, slugs: Iterable[str] | str) -> 'ExpertEngine':
        """Set the exact active KB subset on this engine."""
        self._enabled_kbs = self._normalize_active_slugs(enable_kbs = slugs)
        return self

    def reset_kbs(self) -> 'ExpertEngine':
        """Re-enable all KBs loaded in this engine."""
        self._enabled_kbs = self._kb_slugs
        return self

    def _get_subset_engine(self, active_slugs: tuple[str, ...]) -> 'ExpertEngine':
        if active_slugs == self._compiled_kbs:
            return self
        cached = self._subset_engine_cache.get(active_slugs)
        if exists(cached):
            return cached
        if not active_slugs:
            empty_eng = ExpertEngine(
                calculators = self.calculators,
                label_attrs = self.label_attrs,
                units = copy.deepcopy(self.units) if self.units else None,
                temporal = copy.deepcopy(self.temporal) if self.temporal else None,
                metadata = dict(name = f"{self.metadata.get('name', 'clinical_kb')}[empty]", slug = 'empty', kb_slugs = []),
                backend = self.backend,
                register_in_db = False,
            )
            self._subset_engine_cache[active_slugs] = empty_eng
            return empty_eng

        if self._kb_bundles:
            selected_sources = [(s, self._kb_bundles[s]) for s in active_slugs]
            sub_bundle = compose_expert_kbs(
                *selected_sources,
                merge_hypotheses = self._compose_options.get('merge_hypotheses', True),
                merge_backward = self._compose_options.get('merge_backward', True),
                merge_reactive = self._compose_options.get('merge_reactive', True),
            )
            sub_bundles = {s: self._kb_bundles[s] for s in active_slugs}
        else:
            sub_bundle = filter_composed_kb(self._as_bundle_dict(), active_slugs)
            sub_bundles = None

        sub_eng = ExpertEngine.from_dict(
            sub_bundle,
            calculators = self.calculators or None,
            label_attrs = self.label_attrs,
            backend = self.backend,
            kb_bundles = sub_bundles,
            compose_options = self._compose_options,
            register_in_db = False,
        )
        self._subset_engine_cache[active_slugs] = sub_eng
        return sub_eng

    def select_kbs(
        self,
        *,
        enable_kbs: Iterable[str] | str | None = None,
        disable_kbs: Iterable[str] | str = (),
    ) -> 'ExpertEngine':
        """Return a cached ExpertEngine view over the selected active KB subset (does not mutate self)."""
        target = self._normalize_active_slugs(base = self._enabled_kbs, enable_kbs = enable_kbs, disable_kbs = disable_kbs)
        return self._get_subset_engine(target)

    def with_kbs(self, *slugs: str) -> 'ExpertEngine':
        """Return a cached ExpertEngine view restricted to the specified KB slugs."""
        return self.select_kbs(enable_kbs = slugs)

    def without_kbs(self, *slugs: str) -> 'ExpertEngine':
        """Return a cached ExpertEngine view with the specified KB slugs turned off."""
        return self.select_kbs(disable_kbs = slugs)

    @property
    def rdbms(self) -> RDBMSCore | None:
        return self._shared_core if isinstance(self._shared_core, RDBMSCore) else None

    def with_backend(self, backend: Any) -> 'ExpertEngine':
        """Clone this ExpertEngine onto another backend (e.g. 'postgresql', 'nim', PostgreSQLAdapter, RDBMSCore)."""
        return ExpertEngine(
            backward_kb = copy.deepcopy(self.backward.kb) if exists(self.backward) else None,
            hypothesis_kb = copy.deepcopy(self.hypotheses.kb) if exists(self.hypotheses) else None,
            reactive_spec = copy.deepcopy(self.reactive.spec) if exists(self.reactive) else None,
            calculators = self.calculators,
            label_attrs = self.label_attrs,
            units = copy.deepcopy(self.units) if self.units else None,
            temporal = copy.deepcopy(self.temporal) if self.temporal else None,
            metadata = copy.deepcopy(self.metadata),
            backend = backend,
            kb_bundles = dict(self._kb_bundles) if self._kb_bundles else None,
            enabled_kbs = self._enabled_kbs if self._kb_slugs else None,
            compose_options = dict(self._compose_options),
        )

    def compose(
        self,
        *others: 'ExpertEngine | dict[str, Any] | str | Path',
        merge_hypotheses: bool = True,
        merge_backward: bool = True,
        merge_reactive: bool = True,
        name: str | None = None,
        version: str | None = None,
        backend: Any = None,
    ) -> 'ExpertEngine':
        """Compose this engine with one or more additional KBs/engines across backward, hypothesis, reactive, units, and temporal layers."""
        bundle = compose_expert_kbs(
            self, *others,
            merge_hypotheses = merge_hypotheses,
            merge_backward = merge_backward,
            merge_reactive = merge_reactive,
            name = name, version = version,
        )
        merged_calcs = dict(self.calculators)
        merged_bundles: dict[str, dict[str, Any]] = {}
        for idx, src in enumerate((self, *others)):
            if isinstance(src, ExpertEngine):
                if src.calculators:
                    merged_calcs.update(src.calculators)
                if src._kb_bundles:
                    merged_bundles.update(src._kb_bundles)
                else:
                    s = _infer_kb_slug(src, idx)
                    merged_bundles[s] = src._as_bundle_dict()
            elif isinstance(src, tuple) and len(src) == 2 and isinstance(src[0], str):
                sk = slugify_label(src[0])
                val = src[1]
                merged_bundles[sk] = val._as_bundle_dict() if isinstance(val, ExpertEngine) else (load_kb(val) if isinstance(val, (str, Path)) else val)
            else:
                s = _infer_kb_slug(src, idx)
                merged_bundles[s] = load_kb(src) if isinstance(src, (str, Path)) else src

        return ExpertEngine.from_dict(
            bundle,
            calculators = merged_calcs or None,
            label_attrs = self.label_attrs,
            backend = default(backend, self.backend),
            kb_bundles = merged_bundles,
            compose_options = dict(
                merge_hypotheses = merge_hypotheses,
                merge_backward = merge_backward,
                merge_reactive = merge_reactive,
            ),
        )

    def explain_trace(
        self,
        result: dict[str, Any],
        *,
        title: str = '',
        format_text: bool = True,
        max_alerts: int | None = None,
        include_quotes: bool = True,
    ) -> str | dict[str, Any]:
        trace = build_reasoning_trace(result, engine = self, title = title, max_alert_proofs = max_alerts)
        return format_reasoning_trace(trace, max_alerts = max_alerts, include_quotes = include_quotes) if format_text else trace

    def summarize(self, result: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Build a 4-tier clinical triage brief with consolidated per-drug vetoes and evidence-ranked culprits."""
        from clinical_calculator_tooluse.clinical_ux import build_clinical_triage
        if 'reactive_spec' not in kwargs and exists(self.reactive):
            kwargs['reactive_spec'] = self.reactive.spec
        return build_clinical_triage(result, **kwargs)

    def render(self, result: dict[str, Any], **kwargs: Any) -> str:
        """Render a tiered, ANSI-colored terminal clinical consult card."""
        from clinical_calculator_tooluse.clinical_ux import render_clinical_report
        if 'reactive_spec' not in kwargs and exists(self.reactive):
            kwargs['reactive_spec'] = self.reactive.spec
        return render_clinical_report(result, **kwargs)

    def llm_brief(self, result: dict[str, Any], **kwargs: Any) -> str:
        """Render a compact, token-efficient markdown clinical brief for LLM tool-use loops."""
        from clinical_calculator_tooluse.clinical_ux import format_llm_clinical_brief
        if 'reactive_spec' not in kwargs and exists(self.reactive):
            kwargs['reactive_spec'] = self.reactive.spec
        return format_llm_clinical_brief(result, **kwargs)

    def diff(self, before: dict[str, Any], after: dict[str, Any], **kwargs: Any) -> str:
        """Render a longitudinal TMS clinical diff between two consult results or triage summaries."""
        from clinical_calculator_tooluse.clinical_ux import diff_clinical_triage
        tb = before if ('hard_vetoes' in before and 'metrics' in before) else self.summarize(before)
        ta = after if ('hard_vetoes' in after and 'metrics' in after) else self.summarize(after)
        return diff_clinical_triage(tb, ta, **kwargs)

    def backward_trace(self, result: dict[str, Any], *, concise: bool = True) -> list[dict[str, Any]]:
        steps = (result.get('backward') or {}).get('how_trace') or ()
        if not concise:
            return list(steps)
        return [
            dict(
                rule_id = s['rule_id'], hop = s.get('hop', 1), target = s['target'],
                value = s['value'], cf = round(float(s.get('combined_cf', 0.)), 4),
                premises = [p['key'] for p in (s.get('premises') or ()) if p.get('key')],
            )
            for s in steps
        ]

    def as_tool(self, name: str, **kwargs: Any):
        from clinical_calculator_tooluse.tools import make_expert_system_tool
        return make_expert_system_tool(self, name = name, **kwargs)

    @classmethod
    def from_dict(
        cls, cfg: dict[str, Any], *, calculators = None, label_attrs: tuple[str, ...] = (),
        backend: Any = None, kb_bundles: dict[str, dict[str, Any]] | None = None,
        enabled_kbs: Iterable[str] | None = None, compose_options: dict[str, Any] | None = None,
        register_in_db: bool = True,
    ) -> 'ExpertEngine':
        meta_keys = ('slug', 'kb_slugs', 'kb_manifest', 'kb_meta', 'name', 'version', 'source', 'guideline', 'provenance')
        return cls(
            backward_kb = cfg.get('backward'), hypothesis_kb = cfg.get('hypotheses'),
            reactive_spec = cfg.get('reactive'), calculators = calculators, label_attrs = label_attrs,
            units = cfg.get('units'), temporal = cfg.get('temporal'),
            metadata = {k: cfg[k] for k in meta_keys if k in cfg},
            backend = backend,
            kb_bundles = kb_bundles,
            enabled_kbs = enabled_kbs,
            compose_options = compose_options,
            register_in_db = register_in_db,
        )

    @classmethod
    def from_kbs(
        cls,
        kbs: str | Iterable[str] = 'specialty',
        *,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
        enable_kbs: Iterable[str] | str | None = None,
        disable_kbs: Iterable[str] | str = (),
        paths: dict[str, str | Path] | None = None,
        merge_hypotheses: bool = True,
        merge_backward: bool = True,
        merge_reactive: bool = True,
        name: str | None = None,
        version: str | None = None,
        calculators = None,
        label_attrs: tuple[str, ...] = (),
        backend: Any = None,
    ) -> 'ExpertEngine':
        """Load and compose registered KBs by slug/preset with full slug tracking and runtime toggling."""
        from clinical_calculator_tooluse.kb_registry import load_kbs
        bundles = load_kbs(kbs, include = include, exclude = exclude, paths = paths)
        if not bundles:
            raise ValueError('ExpertEngine.from_kbs resolved to an empty KB set')
        composed = compose_expert_kbs(
            *bundles.items(),
            merge_hypotheses = merge_hypotheses,
            merge_backward = merge_backward,
            merge_reactive = merge_reactive,
            name = name,
            version = version,
        )
        eng = cls.from_dict(
            composed,
            calculators = calculators,
            label_attrs = label_attrs,
            backend = backend,
            kb_bundles = bundles,
            compose_options = dict(
                merge_hypotheses = merge_hypotheses,
                merge_backward = merge_backward,
                merge_reactive = merge_reactive,
            ),
        )
        if exists(enable_kbs) or disable_kbs:
            eng._enabled_kbs = eng._normalize_active_slugs(enable_kbs = enable_kbs, disable_kbs = disable_kbs)
        return eng

    @classmethod
    def from_file(
        cls, path: str | Path, *, calculators = None, label_attrs: tuple[str, ...] = (),
        backend: Any = None,
    ) -> 'ExpertEngine':
        p = Path(path)
        cfg = load_kb(p)
        resolved = dict(cfg)
        if not resolved.get('slug'):
            resolved['slug'] = _infer_kb_slug(p, 0)
        for key in ('backward', 'hypotheses', 'reactive'):
            if isinstance(cfg.get(key), str):
                target = Path(cfg[key])
                resolved[key] = target if target.is_absolute() else p.parent / target
        return cls.from_dict(resolved, calculators = calculators, label_attrs = label_attrs, backend = backend)

    def run(
        self, *, calculators = None, backward_facts = None, backward_goals = None, present = (),
        absent = (), present_cfs = None, measurements = None, measurement_units = None, series = None,
        events = None, interventions = None, now = None, reactive_facts = None, patient_profile = None,
        config = None, top_k_questions: int = DEFAULT_TOP_K_QUESTIONS, max_cost: int = DEFAULT_MAX_COST,
        enable_kbs: Iterable[str] | str | None = None, disable_kbs: Iterable[str] | str = (),
    ) -> dict[str, Any]:
        # Runtime KB toggle routing: resolve effective active slugs (per-call overrides engine state without mutating self)
        if self._kb_slugs or exists(enable_kbs) or disable_kbs:
            effective = self._normalize_active_slugs(
                base = self._enabled_kbs,
                enable_kbs = enable_kbs,
                disable_kbs = disable_kbs,
            )
            if effective != self._compiled_kbs:
                sub = self._get_subset_engine(effective)
                if not effective:
                    return dict(
                        calculators = run_calculators(calculators, self.calculators, label_attrs = self.label_attrs) if exists(calculators) else {},
                        backward = None, hypotheses = None,
                        reactive = dict(alerts = [], facts = [], outputs = {}, derived_measurements = {}, active_rule_provenance = {}),
                        safety_backtrack = None, unit_conversions = [], temporal = {},
                        profile_metrics = {}, invalid_measurements = [],
                        active_kbs = [], disabled_kbs = list(self._kb_slugs),
                    )
                res = sub.run(
                    calculators = calculators, backward_facts = backward_facts, backward_goals = backward_goals,
                    present = present, absent = absent, present_cfs = present_cfs, measurements = measurements,
                    measurement_units = measurement_units, series = series, events = events,
                    interventions = interventions, now = now, reactive_facts = reactive_facts,
                    patient_profile = patient_profile, config = config,
                    top_k_questions = top_k_questions, max_cost = max_cost,
                )
                eff_set = set(effective)
                res['active_kbs'] = list(effective)
                res['disabled_kbs'] = [s for s in self._kb_slugs if s not in eff_set]
                return res
        invalid_meas: list[dict[str, Any]] = []
        meas, conv_log = normalize_measurements(
            measurements, unit_specs = self.units, measurement_units = measurement_units,
            invalid_log = invalid_meas,
        )
        explicit_m = set(meas)
        pres_list = list(present)
        t_rf = _specimen_invalid_facts(invalid_meas)
        t_sum: dict[str, Any] = {}

        if exists(series) or exists(events):
            tm, tf, tfs, t_sum, tc = evaluate_temporal_features(
                self.temporal, series = series, events = events, now = now,
                unit_specs = self.units, measurement_units = measurement_units,
            )
            conv_log.extend(tc)
            for src in (t_sum['latest_series'], tm):
                for k, v in src.items():
                    if k not in explicit_m:
                        meas[k] = v
            for fid in tf:
                if fid not in pres_list:
                    pres_list.append(fid)
            t_rf.extend(tfs)

        p_meas, p_facts = derive_patient_profile_metrics(
            patient_profile, meas, unit_specs = self.units, measurement_units = measurement_units,
        )
        for k, v in p_meas.items():
            meas.setdefault(k, v)
        _mirror_referenced_meas_synonyms(meas, self._ref_meas_keys)

        iv_facts: dict[str, str] = {}
        if exists(interventions):
            now_h = _parse_time_val(now) if exists(now) else 0.
            ledger: dict[str, dict[str, Any]] = {}
            for item in interventions:
                _apply_intervention_event(ledger, item, now_h, strict = False, allow_overrides = True)
            iv_m, iv_facts = _project_interventions(ledger, now_h)
            for k, v in iv_m.items():
                meas.setdefault(k, v)

        calc_out = (
            run_calculators(calculators, self.calculators, label_attrs = self.label_attrs)
            if exists(calculators) else {}
        )
        calc_bf, calc_rf, calc_hc = _bridge_calculators(calc_out, meas)

        backward_out = None
        auto_bf: dict[str, Any] = {}
        if exists(self.backward):
            rf_set = _active_reactive_fact_keys(t_rf, reactive_facts)
            auto_bf, b_keys = _build_auto_backward_facts(
                self.backward, self.hypotheses, calc_bf, meas, pres_list, absent, rf_set,
            )
            if exists(backward_facts):
                norm_bf, bf_c = normalize_backward_facts(
                    backward_facts, unit_specs = self.units, measurement_units = measurement_units,
                )
                conv_log.extend(bf_c)
                auto_bf.update(norm_bf)
                backward_out = self.backward.consult(auto_bf, goals = backward_goals, interactive = False)
            elif b_keys & set(auto_bf):
                backward_out = self.backward.consult(auto_bf, goals = backward_goals, interactive = False)

        hyp_out = None
        if exists(self.hypotheses):
            hyp_out, _ = _infer_hypotheses_bridged(
                self.hypotheses, present = pres_list, absent = absent, present_cfs = present_cfs,
                meas = meas, calc_hc = calc_hc, backward_out = backward_out, config = config,
                top_k_questions = top_k_questions, max_cost = max_cost,
            )

        if exists(self.backward) and exists(hyp_out):
            concluded_ids = {c['hypothesis_id'] for c in hyp_out.get('concluded_hypotheses', ())}
            backward_out = _post_hyp_backward(
                self.backward, auto_bf, default(backward_facts, {}), concluded_ids,
                _disconfirmed_hypotheses(self.hypotheses.kb, hyp_out), backward_goals, backward_out,
            )

        reactive_out = None
        safety_backtrack = None
        if exists(self.reactive):
            self.reactive.reset()
            f_assert, r_meas = _build_reactive_payload(
                self.reactive.spec, base_facts = {**p_facts, **iv_facts, **calc_rf},
                temporal_rf = t_rf, extra_rf = reactive_facts, present = pres_list,
                absent = absent, meas = meas, hyp_out = hyp_out, backward_out = backward_out,
            )
            reactive_out = self.reactive.update(assert_facts = f_assert, measurements = r_meas)
            safety_backtrack, reactive_out = _run_safety_backtrack(
                self, auto_bf = auto_bf, backward_goals = backward_goals,
                backward_out = backward_out, base_facts = f_assert, r_meas = r_meas,
                initial_reactive_out = reactive_out,
            )

        out_res = dict(
            calculators = calc_out, backward = backward_out, hypotheses = hyp_out,
            reactive = reactive_out, safety_backtrack = safety_backtrack,
            unit_conversions = conv_log, temporal = t_sum,
            profile_metrics = p_meas, invalid_measurements = invalid_meas,
        )
        if self._kb_slugs:
            en_set = set(self._compiled_kbs)
            out_res['active_kbs'] = list(self._compiled_kbs)
            out_res['disabled_kbs'] = [s for s in self._kb_slugs if s not in en_set]
        return out_res

    def kb_fingerprint(self) -> str:
        return kb_fingerprint(dict(
            backward = self.backward.kb if exists(self.backward) else None,
            hypotheses = self.hypotheses.kb if exists(self.hypotheses) else None,
            reactive = self.reactive.spec if exists(self.reactive) else None,
            units = self.units, temporal = self.temporal,
        ))

    def start_session(
        self,
        *,
        enable_kbs: Iterable[str] | str | None = None,
        disable_kbs: Iterable[str] | str = (),
        **kwargs,
    ) -> 'ExpertSession':
        target = (
            self.select_kbs(enable_kbs = enable_kbs, disable_kbs = disable_kbs)
            if (self._kb_slugs and (exists(enable_kbs) or disable_kbs or self._enabled_kbs != self._compiled_kbs))
            else self
        )
        return ExpertSession(target, **kwargs)

    def restore_session(
        self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False,
    ) -> 'ExpertSession':
        return ExpertSession.from_dict(self, state, strict = strict, recompute = recompute)

    def load_session(
        self, path: str | Path, *, strict: bool = True, recompute: bool = False,
    ) -> 'ExpertSession':
        return ExpertSession.load_state(self, path, strict = strict, recompute = recompute)

# longitudinal session helpers & ExpertSession

def _eval_res_item(c: dict[str, Any], pres: set[str], abs_: set[str], meas: dict[str, float]) -> bool:
    if 'any_of' in c:
        return any(_eval_res_item(s, pres, abs_, meas) for s in c['any_of'])
    if 'all_of' in c:
        return all(_eval_res_item(s, pres, abs_, meas) for s in c['all_of'])
    fid = c['finding_id']
    op = str(c.get('op', 'present')).lower()
    if op == 'present':
        return fid in pres
    if op == 'absent':
        return fid in abs_
    if op in ('not_present', 'neg'):
        return fid not in pres
    return fid in meas and exists(c.get('value')) and _eval_num_cmp(op, float(meas[fid]), float(c['value']))

def _eval_resolution_conditions(
    hdef: dict[str, Any], pres: set[str], abs_: set[str], meas: dict[str, float],
) -> bool:
    conds = hdef.get('resolution_conditions') or ()
    if not conds:
        return False
    need = int(hdef.get('resolution_min_match', 0) or 0) or len(conds)
    return sum(_eval_res_item(c, pres, abs_, meas) for c in conds) >= need

def _collect_hyp_supporting_inputs(
    hkb: dict[str, Any], temporal_specs: list[dict[str, Any]], hid: str,
    hyp_out: dict[str, Any], concluded_entry: dict[str, Any],
) -> set[str]:
    fired_ids = {fr['rule_id'] for fr in hyp_out.get('fired_rules', ())}
    metrics = {m['id']: m for m in hkb.get('computed_metrics', []) if isinstance(m, dict) and 'id' in m}
    t_by_id = {t['id']: t for t in (temporal_specs or ()) if isinstance(t, dict) and 'id' in t}

    t_by_df: dict[str, list[dict[str, Any]]] = {}
    for t in temporal_specs or ():
        if isinstance(t, dict) and t.get('derive_finding'):
            t_by_df.setdefault(t['derive_finding'], []).append(t)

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

    def _exp_var(vn: str):
        if vn in visited:
            return
        visited.add(vn)
        if vn in metrics:
            for dep in _extract_math_deps(metrics[vn]):
                _exp_var(dep)
        elif vn in t_by_id:
            supports.add(vn)
            supports.update(t_by_id[vn][sk] for sk in _TEMPORAL_SOURCE_KEYS if t_by_id[vn].get(sk))
        else:
            supports.add(vn)

    def _exp_find(fid: str):
        if fid in visited:
            return
        visited.add(fid)
        supports.add(fid)
        for ts in t_by_df.get(fid, ()):
            supports.update(ts[sk] for sk in _TEMPORAL_SOURCE_KEYS if ts.get(sk))
        for dr in derive_rules.get(fid, ()):
            _exp_rule(dr)

    def _exp_rule(rule: dict[str, Any]):
        for c in (*rule.get('conditions', []), *rule.get('any_conditions', [])):
            if str(c.get('op', 'present')).lower() in ('present', *_ABSENT_OPS):
                _exp_find(c['finding_id'])
            else:
                _exp_var(c['finding_id'])

    if confirm_rules:
        for cr in confirm_rules:
            _exp_rule(cr)
    else:
        for fid in concluded_entry.get('explained_findings', ()):
            _exp_find(fid)
    return supports

def _build_reactive_missing_index(
    rspec: dict[str, Any], temporal_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    binds = {b['name']: b for b in rspec.get('binds', []) if isinstance(b, dict) and 'name' in b}
    tmap: dict[str, list[str]] = {}
    for ts in temporal_specs or ():
        if isinstance(ts, dict) and ts.get('id'):
            srcs = [ts[k] for k in _TEMPORAL_SOURCE_KEYS if ts.get(k)]
            if srcs:
                tmap[ts['id']] = srcs

    asserted = {
        a if isinstance(a, str) else a['key']
        for r in rspec.get('rules', []) for a in (r.get('assert_facts') or ())
    } | {
        t['assert_fact'] for t in (temporal_specs or ()) if isinstance(t, dict) and t.get('assert_fact')
    }

    raw_deps_cache: dict[str, frozenset[str]] = {}

    def _raw_deps(vn: str, seen: set[str] | None = None) -> frozenset[str]:
        if not exists(seen) and vn in raw_deps_cache:
            return raw_deps_cache[vn]
        s = set() if not exists(seen) else seen
        if vn in s:
            return frozenset()
        s.add(vn)
        if vn not in binds:
            res = frozenset((vn,))
        else:
            acc: set[str] = set()
            for d in _extract_math_deps(binds[vn]):
                acc |= _raw_deps(d, s)
            res = frozenset(acc)
        if not exists(seen):
            raw_deps_cache[vn] = res
        return res

    def _is_ext(k: str) -> bool:
        return k not in asserted and not k.startswith(_BRIDGE_FACT_PREFIXES)

    meas_rules: list[dict[str, Any]] = []
    ext_rules_by_trig: dict[str, list[int]] = {}
    ext_rules: list[dict[str, Any]] = []

    for r in rspec.get('rules', []):
        conds = r.get('conditions') or ()
        any_c = r.get('any_conditions') or ()
        if not conds and not any_c:
            continue

        has_meas_need = (
            any(str(c.get('op', 'present')).lower() in _NUM_INEQ_OPS for c in (*conds, *any_c))
            or any(isinstance(o, dict) and o.get('from_bind') for o in (r.get('outputs') or ()))
        )
        if has_meas_need:
            meas_rules.append(r)

        trig_keys: list[str] = []
        has_ext = False
        for c in (*conds, *any_c):
            if str(c.get('op', 'present')).lower() in ('present', 'eq', '=='):
                k = c['key']
                if _is_ext(k):
                    has_ext = True
                else:
                    trig_keys.append(k)
        if has_ext and trig_keys:
            r_idx = len(ext_rules)
            ext_rules.append(r)
            for tk in set(trig_keys):
                ext_rules_by_trig.setdefault(tk, []).append(r_idx)

    return dict(
        binds = binds, tmap = tmap, asserted = asserted,
        raw_deps = _raw_deps, is_ext = _is_ext,
        meas_rules = meas_rules, ext_rules = ext_rules, ext_rules_by_trig = ext_rules_by_trig,
    )

def _find_missing_reactive_inputs(
    rspec: dict[str, Any] | None, current_facts: dict[str, str],
    current_meas: dict[str, float], temporal_specs: list[dict[str, Any]] | None = None,
    *, _index: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not exists(rspec):
        return [], []

    idx = _index if exists(_index) else _build_reactive_missing_index(rspec, temporal_specs)
    tmap = idx['tmap']
    _raw_deps = idx['raw_deps']
    _is_ext = idx['is_ext']

    def _fact_ok(c: dict[str, Any], allow_act: bool = False) -> bool | None:
        op = str(c.get('op', 'present')).lower()
        if op in _NUM_INEQ_OPS:
            return None
        if op == 'ncc':
            return not all(k in current_facts for k in c.get('keys', ()))
        k = c['key']
        exp = str(c.get('value', ''))
        has = (k in current_facts) and (not exp or current_facts[k] == exp)
        if not has and allow_act and op == 'present' and k.startswith('hypothesis:'):
            hid = k[11:]
            has = (f'active_hypothesis:{hid}' in current_facts) or (
                f'critical_differential:{hid}' in current_facts
            )
        if op in ('present', 'eq', '=='):
            return has
        return (not has) if op in _ABSENT_OPS else None

    miss_m: dict[str, dict[str, Any]] = {}
    miss_f: dict[str, dict[str, Any]] = {}

    # Pass 1: missing measurements (only rules with numeric conditions or from_bind outputs)
    for r in idx['meas_rules']:
        conds = r.get('conditions') or ()
        any_c = r.get('any_conditions') or ()
        sal = int(r.get('salience', 0) or 0)
        rid = str(r.get('id', ''))

        f_ok = True
        exact = True
        for c in conds:
            fc = _fact_ok(c, False)
            if fc is False:
                if _fact_ok(c, True) is True:
                    exact = False
                else:
                    f_ok = False
                    break
        if f_ok and any_c:
            ae = [_fact_ok(c, False) for c in any_c]
            if all(exists(x) for x in ae) and not any(ae):
                if any(_fact_ok(c, True) for c in any_c):
                    exact = False
                else:
                    f_ok = False

        if f_ok:
            falsified = False
            r_miss: set[str] = set()
            for c in conds:
                op = str(c.get('op', 'present')).lower()
                if op not in _NUM_INEQ_OPS:
                    continue
                if '{' in str(c.get('key', '')) or not is_finite_number(c.get('value')):
                    continue
                if c['key'] in current_meas:
                    if not _eval_num_cmp(op, float(current_meas[c['key']]), float(c['value'])):
                        falsified = True
                        break
                else:
                    r_miss |= _raw_deps(c['key'])

            if not falsified:
                for o in r.get('outputs') or ():
                    if isinstance(o, dict) and o.get('from_bind') and o['from_bind'] not in current_meas:
                        r_miss |= _raw_deps(o['from_bind'])
                if any_c:
                    any_true = False
                    any_miss: set[str] = set()
                    for c in any_c:
                        fc = _fact_ok(c)
                        if fc is True:
                            any_true = True
                            break
                        if not exists(fc):
                            if '{' in str(c.get('key', '')) or not is_finite_number(c.get('value')):
                                continue
                            if c['key'] in current_meas:
                                cop = str(c.get('op', 'present')).lower()
                                if _eval_num_cmp(cop, float(current_meas[c['key']]), float(c['value'])):
                                    any_true = True
                                    break
                            else:
                                any_miss |= _raw_deps(c['key'])
                    if not any_true:
                        r_miss |= any_miss

                util = round((25. if exact else 15.) + max(0, sal) * 0.5, DEFAULT_SCORE_DIGITS)
                for rk in r_miss:
                    if (
                        rk in current_meas or rk.startswith(_DERIVED_MEAS_PREFIXES)
                        or rk.endswith(_DERIVED_MEAS_SUFFIXES) or rk in _PROFILE_MEAS_KEYS
                    ):
                        continue
                    for tgt in tmap.get(rk, [rk]):
                        if tgt in current_meas:
                            continue
                        entry = miss_m.setdefault(
                            tgt,
                            dict(measurement_id = tgt, utility = util, target_hypotheses = [], via_reactive = []),
                        )
                        entry['utility'] = max(entry['utility'], util)
                        if rid not in entry['via_reactive']:
                            entry['via_reactive'].append(rid)

    # missing external reactive facts (only rules triggered by a currently present non-external fact)
    ext_rules_by_trig = idx['ext_rules_by_trig']
    if ext_rules_by_trig and current_facts:
        cand_ext_idxs = {ri for fk in current_facts for ri in ext_rules_by_trig.get(fk, ())}
        ext_rules = idx['ext_rules']
        for r_idx in sorted(cand_ext_idxs):
            r = ext_rules[r_idx]
            conds = r.get('conditions') or ()
            any_c = r.get('any_conditions') or ()
            sal = int(r.get('salience', 0) or 0)
            rid = str(r.get('id', ''))

            has_trig = False
            blocked = False
            ext_need: list[str] = []
            for c in conds:
                op = str(c.get('op', 'present')).lower()
                if op in _NUM_INEQ_OPS:
                    continue
                if op == 'ncc':
                    if all(k in current_facts for k in c.get('keys', ())):
                        blocked = True
                        break
                    continue
                k = c['key']
                exp = str(c.get('value', ''))
                pnow = (k in current_facts) and (not exp or current_facts[k] == exp)
                if op in _ABSENT_OPS:
                    if pnow:
                        blocked = True
                        break
                elif op in ('present', 'eq', '=='):
                    if pnow:
                        if not _is_ext(k):
                            has_trig = True
                    elif _is_ext(k):
                        ext_need.append(k)
                    else:
                        blocked = True
                        break

            if not blocked and any_c:
                any_m = False
                any_ext: list[str] = []
                for c in any_c:
                    if str(c.get('op', 'present')).lower() in ('present', 'eq', '=='):
                        k = c['key']
                        exp = str(c.get('value', ''))
                        if (k in current_facts) and (not exp or current_facts[k] == exp):
                            any_m = True
                            if not _is_ext(k):
                                has_trig = True
                        elif _is_ext(k):
                            any_ext.append(k)
                if not any_m:
                    if any_ext and has_trig:
                        ext_need.extend(any_ext)
                    else:
                        blocked = True

            if not blocked and has_trig:
                for fk in ext_need:
                    if fk in current_facts:
                        continue
                    entry = miss_f.setdefault(
                        fk, dict(fact_key = fk, salience = sal, target_rules = [], alerts = []),
                    )
                    entry['salience'] = max(entry['salience'], sal)
                    if rid not in entry['target_rules']:
                        entry['target_rules'].append(rid)
                    for al in r.get('alerts') or ():
                        if al not in entry['alerts']:
                            entry['alerts'].append(al)

    ordered_m = sorted(miss_m.values(), key = lambda x: (-x['utility'], x['measurement_id']))
    ordered_f = sorted(miss_f.values(), key = lambda x: (-x['salience'], x['fact_key']))
    return ordered_m, ordered_f

class ExpertSession:
    _SNAP_COPY_ATTRS = (
        ('session_id', 'session_id'), ('persist_diagnoses', 'persist_diagnoses'), ('config', 'config'),
        ('measurement_units', 'measurement_units'), ('patient_profile', 'patient_profile'),
        ('present', 'present'), ('absent', 'absent'), ('present_cfs', 'present_cfs'),
        ('measurements', 'measurements'), ('raw_measurements', 'raw_measurements'),
        ('invalid_measurements', 'invalid_measurements'), ('series', 'series'), ('events', 'events'),
        ('interventions', 'interventions'), ('calculators', 'calculators'),
        ('backward_facts', 'backward_facts'), ('raw_backward_facts', 'raw_backward_facts'),
        ('reactive_facts', 'reactive_facts'), ('now', 'now'), ('_last_clock_hours', 'last_clock_hours'),
        ('active_diagnoses', 'active_diagnoses'), ('resolved_diagnoses', 'resolved_diagnoses'),
        ('retracted_diagnoses', 'retracted_diagnoses'), ('_meas_step', 'meas_step'),
        ('_series_step', 'series_step'), ('_last_bridged_facts', 'last_bridged_facts'),
        ('_last_reactive_meas', 'last_reactive_meas'), ('step_count', 'step_count'),
        ('history', 'history'), ('last_result', 'last_result'),
    )

    def __init__(
        self, engine: ExpertEngine, *, session_id: str = 'default', persist_diagnoses: bool = True,
        backward_goals: list[str] | tuple[str, ...] | None = None, config: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None, patient_profile: dict[str, Any] | None = None,
    ):
        self.engine = engine
        self.session_id = session_id
        self.persist_diagnoses = bool(persist_diagnoses)
        self.backward_goals = tuple(default(backward_goals, ()))
        self.config = copy.deepcopy(config) if exists(config) else None
        self.measurement_units = dict(default(measurement_units, {}))
        self.patient_profile = copy.deepcopy(dict(default(patient_profile, {})))
        self._reactive = (
            engine.reactive.clone_session()
            if exists(engine.reactive) else None
        )
        self._bt_probe: ReactiveEngine | None = None

        self.present: list[str] = []
        self.absent: list[str] = []
        self.invalid_measurements: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.present_cfs: dict[str, float] = {}
        self.measurements: dict[str, float] = {}
        self.raw_measurements: dict[str, dict[str, Any]] = {}
        self.series: dict[str, list[dict[str, Any]]] = {}
        self.events: dict[str, list[Any]] = {}
        self.interventions: dict[str, dict[str, Any]] = {}
        self.calculators: dict[str, dict[str, Any]] = {}
        self.backward_facts: dict[str, Any] = {}
        self.raw_backward_facts: dict[str, Any] = {}
        self.reactive_facts: dict[str, str] = {}
        self.active_diagnoses: dict[str, dict[str, Any]] = {}
        self.resolved_diagnoses: dict[str, dict[str, Any]] = {}
        self.retracted_diagnoses: dict[str, dict[str, Any]] = {}
        self._meas_step: dict[str, int] = {}
        self._series_step: dict[str, int] = {}
        self._last_bridged_facts: dict[str, str] = {}
        self._last_reactive_meas: dict[str, float] = {}
        self.now: float | str | None = None
        self._last_clock_hours: float | None = None
        self.step_count = 0
        self.last_result: dict[str, Any] = {}

    @property
    def reactive(self) -> ReactiveEngine | None:
        return self._reactive

    def explain_trace(
        self,
        result: dict[str, Any] | None = None,
        *,
        title: str = '',
        format_text: bool = True,
        max_alerts: int | None = None,
        include_quotes: bool = True,
    ) -> str | dict[str, Any]:
        trace = build_reasoning_trace(default(result, self.last_result), engine = self, title = title, max_alert_proofs = max_alerts)
        return format_reasoning_trace(trace, max_alerts = max_alerts, include_quotes = include_quotes) if format_text else trace

    def resolve_diagnosis(self, hypothesis_id: str, *, reason: str = 'manual') -> dict[str, Any]:
        return self.update(resolve_diagnoses = [hypothesis_id], _resolve_reason = reason)

    def retract_specimen(self, specimen_id: str) -> dict[str, Any]:
        return self.update(retract_specimens = [specimen_id])

    def record_intervention(
        self, name: str, *, action: str = 'start', dose: float | None = None,
        rate: float | None = None, unit: str = '', route: str = '',
        at_time: float | str | None = None,
    ) -> dict[str, Any]:
        entry = compact_dict(
            name = name, action = action, unit = unit, route = route,
            dose = float(dose) if exists(dose) else None,
            rate = float(rate) if exists(rate) else None, at_time = at_time,
        )
        entry.setdefault('unit', '')
        entry.setdefault('route', '')
        return self.update(interventions = [entry], now = at_time if exists(at_time) else None)

    def _integrate_interventions_to(self, now_h: float):
        if not exists(self._last_clock_hours):
            self._last_clock_hours = now_h
            return
        if now_h <= self._last_clock_hours + CF_EPS:
            return

        dt = now_h - self._last_clock_hours
        for rec in self.interventions.values():
            if not rec.get('active'):
                continue
            rec['total_active_hours'] = round(
                float(rec.get('total_active_hours', 0.)) + dt, DEFAULT_SCORE_DIGITS,
            )
            if is_finite_number(rec.get('rate')):
                rate_per_h = float(rec['rate']) * rate_time_multiplier_per_hour(str(rec.get('unit', '')))
                rec['cumulative_dose'] = round(
                    float(rec.get('cumulative_dose', 0.)) + rate_per_h * dt, DEFAULT_SCORE_DIGITS,
                )
            rec['last_updated_at'] = now_h
        self._last_clock_hours = now_h

    def _merge_inputs(
        self, *, present, absent, retract_findings, present_cfs, measurements, retract_measurements,
        retract_specimens, series, retract_series, events, retract_events, interventions, calculators,
        backward_facts, retract_backward_facts, reactive_facts, retract_reactive_facts,
        resolve_diagnoses, resolve_reason, step_units,
    ) -> tuple[list[dict[str, Any]], set[str]]:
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
        for fid, cf in (present_cfs or {}).items():
            self.present_cfs[fid] = float(cf)
            if float(cf) > CF_CUTOFF and fid in self.absent:
                self.absent.remove(fid)

        conv_log: list[dict[str, Any]] = []
        step_inv: list[dict[str, Any]] = []
        spec_ret: set[str] = set()

        if exists(measurements):
            norm_m, mc = normalize_measurements(
                measurements, unit_specs = self.engine.units,
                measurement_units = step_units, invalid_log = step_inv,
            )
            conv_log.extend(mc)
            self.measurements.update(norm_m)
            for mk, raw_v in measurements.items():
                if mk not in norm_m:
                    continue
                self._meas_step[mk] = self.step_count
                self.raw_measurements[mk] = _stamp_raw(mk, raw_v, self.engine.units, step_units)
                self.invalid_measurements = [
                    m for m in self.invalid_measurements if not (m.get('key') == mk and not m.get('specimen_id'))
                ]
            self.invalid_measurements.extend(step_inv)

        for mk in retract_measurements:
            self.measurements.pop(mk, None)
            self.raw_measurements.pop(mk, None)
            self._meas_step.pop(mk, None)
            self.invalid_measurements = [
                m for m in self.invalid_measurements if not (m.get('key') == mk and not m.get('specimen_id'))
            ]

        for sid in retract_specimens:
            for mk in list(self.raw_measurements):
                if self.raw_measurements[mk].get('specimen_id') == sid:
                    self.raw_measurements.pop(mk, None)
                    self.measurements.pop(mk, None)
                    self._meas_step.pop(mk, None)
                    spec_ret.add(mk)
            for sk in list(self.series):
                rem_valid = False
                kept = []
                for pt in self.series[sk]:
                    if isinstance(pt, dict) and pt.get('specimen_id') == sid:
                        if _is_valid_specimen_quality(pt.get('quality')):
                            rem_valid = True
                    else:
                        kept.append(pt)
                if len(kept) != len(self.series[sk]):
                    if rem_valid:
                        spec_ret.add(sk)
                    if kept:
                        self.series[sk] = kept
                    else:
                        self.series.pop(sk, None)
                        self._series_step.pop(sk, None)
            self.invalid_measurements = [
                m for m in self.invalid_measurements if m.get('specimen_id') != sid
            ]

        for sk, pts in (series or {}).items():
            self._series_step[sk] = self.step_count
            buf = self.series.setdefault(sk, [])
            default_unit = step_units.get(sk) or _canonical_unit_for(sk, self.engine.units)
            for pt in pts:
                if isinstance(pt, dict):
                    entry = copy.deepcopy(pt)
                    if not exists(entry.get('unit')) and exists(default_unit):
                        entry['unit'] = default_unit
                elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    entry = compact_dict(t = pt[0], value = pt[1], unit = pt[2] if len(pt) >= 3 else default_unit)
                else:
                    raise ValueError(f'invalid series point for {sk!r}: {pt!r}')
                buf.append(entry)

        for sk in retract_series:
            self.series.pop(sk, None)
            self._series_step.pop(sk, None)

        for en, evs in (events or {}).items():
            raw_evs = evs if isinstance(evs, (list, tuple)) else [evs]
            self.events.setdefault(en, []).extend(copy.deepcopy(x) for x in raw_evs)
        for en in retract_events:
            self.events.pop(en, None)

        if exists(interventions):
            cur_t = _parse_time_val(self.now) if exists(self.now) else default(self._last_clock_hours, 0.)
            for iv in interventions:
                _apply_intervention_event(self.interventions, iv, cur_t, strict = True)
            if not exists(self._last_clock_hours):
                self._last_clock_hours = cur_t

        if exists(calculators):
            self.calculators.update(copy.deepcopy(calculators))

        if exists(backward_facts):
            nbf, bfc = normalize_backward_facts(
                backward_facts, unit_specs = self.engine.units, measurement_units = step_units,
            )
            conv_log.extend(bfc)
            self.backward_facts.update(nbf)
            for bk, bv in backward_facts.items():
                self.raw_backward_facts[bk] = _stamp_raw(
                    bk, bv, self.engine.units, step_units, backward = True,
                )
        for bk in retract_backward_facts:
            self.backward_facts.pop(bk, None)
            self.raw_backward_facts.pop(bk, None)

        if isinstance(reactive_facts, dict):
            self.reactive_facts.update({k: str(v) for k, v in reactive_facts.items()})
        elif isinstance(reactive_facts, (list, tuple)):
            self.reactive_facts.update({k: 'true' for k in reactive_facts})
        for k in retract_reactive_facts or ():
            self.reactive_facts.pop(k, None)

        for hid in resolve_diagnoses or ():
            if hid in self.active_diagnoses:
                rec = self.active_diagnoses.pop(hid)
                self.resolved_diagnoses[hid] = dict(
                    hypothesis_id = hid, first_concluded_step = rec['first_concluded_step'],
                    resolved_step = self.step_count, reason = resolve_reason,
                )

        return conv_log, spec_ret

    def _update_diagnosis_lifecycle(
        self, hkb: dict[str, Any], hyp_out: dict[str, Any], hyp_present: list[str],
        meas: dict[str, float], retracted_keys: set[str],
    ) -> set[str]:
        hdefs = {hid: h for hid, h in _iter_keyed(hkb.get('hypotheses', {}))}
        pres_all = set(hyp_present) | {f['finding_id'] for f in hyp_out['derived_findings']}
        abs_all = set(self.absent)
        all_nums = {**meas, **{k: float(v) for k, v in hyp_out.get('computed_metrics', {}).items()}}
        fresh = {c['hypothesis_id']: c for c in hyp_out['concluded_hypotheses']}

        resolved_now: set[str] = set()
        for hid in list(self.active_diagnoses):
            if _eval_resolution_conditions(hdefs.get(hid, {}), pres_all, abs_all, all_nums):
                rec = self.active_diagnoses.pop(hid)
                self.resolved_diagnoses[hid] = dict(
                    hypothesis_id = hid, first_concluded_step = rec['first_concluded_step'],
                    resolved_step = self.step_count, reason = 'resolution_criteria_met',
                )
                resolved_now.add(hid)

        cand_fresh = {
            hid: entry for hid, entry in fresh.items()
            if hid not in resolved_now and not (
                hid in self.resolved_diagnoses
                and _eval_resolution_conditions(hdefs.get(hid, {}), pres_all, abs_all, all_nums)
            )
        }
        superseded = {
            lo for hi in (set(self.active_diagnoses) | set(cand_fresh))
            for lo in (hdefs.get(hi, {}).get('supersedes') or ()) if lo != hi
        }
        for hid, entry in cand_fresh.items():
            if hid in superseded:
                continue
            self.resolved_diagnoses.pop(hid, None)
            self.retracted_diagnoses.pop(hid, None)
            prev = self.active_diagnoses.get(hid)
            supporting = sorted(_collect_hyp_supporting_inputs(hkb, self.engine.temporal, hid, hyp_out, entry))
            self.active_diagnoses[hid] = dict(
                hypothesis_id = hid,
                first_concluded_step = prev['first_concluded_step'] if exists(prev) else self.step_count,
                last_confirmed_step = self.step_count, persisted = False,
                supporting_inputs = supporting, entry = entry,
            )
        for lo in list(self.active_diagnoses):
            if lo in superseded:
                self.active_diagnoses.pop(lo)

        disconfirmed = _disconfirmed_hypotheses(hkb, hyp_out)
        for hid in list(self.active_diagnoses):
            if hid in fresh:
                continue
            rec = self.active_diagnoses[hid]
            supp = set(rec.get('supporting_inputs') or ())
            if hid in disconfirmed:
                self.active_diagnoses.pop(hid)
                self.retracted_diagnoses[hid] = dict(
                    hypothesis_id = hid, first_concluded_step = rec['first_concluded_step'],
                    retracted_step = self.step_count, reason = 'explicitly_ruled_out', retracted_keys = [],
                )
            elif retracted_keys and (not supp or bool(retracted_keys & supp)):
                self.active_diagnoses.pop(hid)
                matched_ret = sorted(retracted_keys & supp) if supp else sorted(retracted_keys)
                self.retracted_diagnoses[hid] = dict(
                    hypothesis_id = hid, first_concluded_step = rec['first_concluded_step'],
                    retracted_step = self.step_count, reason = 'supporting_evidence_retracted',
                    retracted_keys = matched_ret,
                )
            elif self.persist_diagnoses:
                self.active_diagnoses[hid]['persisted'] = True
            else:
                self.active_diagnoses.pop(hid)
                self.resolved_diagnoses[hid] = dict(
                    hypothesis_id = hid, first_concluded_step = rec['first_concluded_step'],
                    resolved_step = self.step_count, reason = 'entry_criteria_no_longer_met',
                )
        return disconfirmed

    def update(
        self, *, calculators = None, backward_facts = None, retract_backward_facts = (),
        backward_goals = None, present = (), absent = (), retract_findings = (), present_cfs = None,
        measurements = None, retract_measurements = (), retract_specimens = (),
        measurement_units = None, series = None, retract_series = (), events = None,
        retract_events = (), interventions = None, patient_profile = None, now = None,
        reactive_facts = None, retract_reactive_facts = (), resolve_diagnoses = (), config = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS, max_cost: int = DEFAULT_MAX_COST,
        _resolve_reason: str = 'manual',
    ) -> dict[str, Any]:
        self.step_count += 1
        if exists(backward_goals):
            self.backward_goals = tuple(backward_goals)
        if exists(config):
            self.config = copy.deepcopy(config)
        if exists(patient_profile):
            prev_b = self.patient_profile.get('baselines')
            self.patient_profile.update(copy.deepcopy(patient_profile))
            if 'baselines' in patient_profile and isinstance(prev_b, dict):
                self.patient_profile['baselines'] = {**prev_b, **dict(patient_profile['baselines'])}
        if exists(now):
            self.now = now
            self._integrate_interventions_to(_parse_time_val(now))

        step_units = {**self.measurement_units, **default(measurement_units, {})}
        if exists(measurement_units):
            self.measurement_units.update(measurement_units)

        conv_log, spec_ret = self._merge_inputs(
            present = present, absent = absent, retract_findings = retract_findings,
            present_cfs = present_cfs, measurements = measurements,
            retract_measurements = retract_measurements, retract_specimens = retract_specimens,
            series = series, retract_series = retract_series, events = events,
            retract_events = retract_events, interventions = interventions, calculators = calculators,
            backward_facts = backward_facts, retract_backward_facts = retract_backward_facts,
            reactive_facts = reactive_facts, retract_reactive_facts = retract_reactive_facts,
            resolve_diagnoses = resolve_diagnoses, resolve_reason = _resolve_reason, step_units = step_units,
        )

        meas = dict(self.measurements)
        pres_eval = list(self.present)
        t_rf = _specimen_invalid_facts(self.invalid_measurements)
        t_sum: dict[str, Any] = {}
        if self.series or self.events:
            tm, tf, tfs, t_sum, tc = evaluate_temporal_features(
                self.engine.temporal, series = self.series, events = self.events, now = self.now,
                unit_specs = self.engine.units, measurement_units = step_units,
            )
            conv_log.extend(tc)
            for k, v in t_sum['latest_series'].items():
                if k not in meas or self._series_step.get(k, 0) > self._meas_step.get(k, 0):
                    meas[k] = v
            meas.update(tm)
            for fid in tf:
                if fid not in pres_eval and fid not in self.absent:
                    pres_eval.append(fid)
            t_rf.extend(tfs)

        p_meas, p_facts = derive_patient_profile_metrics(
            self.patient_profile, meas, unit_specs = self.engine.units, measurement_units = step_units,
        )
        for k, v in p_meas.items():
            meas.setdefault(k, v)
        now_h = _parse_time_val(self.now) if exists(self.now) else self._last_clock_hours
        iv_m, iv_facts = _project_interventions(self.interventions, now_h)
        for k, v in iv_m.items():
            meas.setdefault(k, v)

        calc_out = (
            run_calculators(self.calculators, self.engine.calculators, label_attrs = self.engine.label_attrs)
            if self.calculators else {}
        )
        calc_bf, calc_rf, calc_hc = _bridge_calculators(calc_out, meas)

        backward_out = None
        auto_bf: dict[str, Any] = {}
        if exists(self.engine.backward):
            rf_set = _active_reactive_fact_keys(t_rf, self.reactive_facts)
            auto_bf, b_keys = _build_auto_backward_facts(
                self.engine.backward, self.engine.hypotheses, calc_bf, meas, pres_eval, self.absent, rf_set,
            )
            auto_bf.update(self.backward_facts)
            if self.backward_facts or (b_keys & set(auto_bf)):
                backward_out = self.engine.backward.consult(
                    auto_bf, goals = self.backward_goals or None, interactive = False,
                )

        hyp_out = None
        disconfirmed: set[str] = set()
        if exists(self.engine.hypotheses):
            hyp_out, hyp_present = _infer_hypotheses_bridged(
                self.engine.hypotheses, present = pres_eval, absent = self.absent,
                present_cfs = self.present_cfs, meas = meas, calc_hc = calc_hc,
                backward_out = backward_out, config = self.config,
                top_k_questions = top_k_questions, max_cost = max_cost,
            )
            ret_keys = (
                set(retract_findings) | set(retract_measurements) | set(retract_series)
                | set(retract_events) | set(retract_backward_facts) | spec_ret
            )
            disconfirmed = self._update_diagnosis_lifecycle(
                self.engine.hypotheses.kb, hyp_out, hyp_present, meas, ret_keys,
            )

        if exists(self.engine.backward) and exists(hyp_out):
            ruled = disconfirmed | {
                h for h, rec in self.retracted_diagnoses.items()
                if rec.get('reason') == 'explicitly_ruled_out'
            }
            backward_out = _post_hyp_backward(
                self.engine.backward, auto_bf, self.backward_facts, set(self.active_diagnoses),
                ruled, self.backward_goals or None, backward_out,
            )

        reactive_out = None
        safety_backtrack = None
        miss_rm: list[dict[str, Any]] = []
        miss_rf: list[dict[str, Any]] = []
        if exists(self._reactive):
            nf, rm = _build_reactive_payload(
                self._reactive.spec, base_facts = {**p_facts, **iv_facts, **calc_rf},
                temporal_rf = t_rf, extra_rf = self.reactive_facts, present = pres_eval,
                absent = self.absent, meas = meas, hyp_out = hyp_out, backward_out = backward_out,
                active_diagnoses = set(self.active_diagnoses),
            )
            committed_nf = nf
            has_regimens = bool(
                exists(self.engine.backward)
                and exists(backward_out)
                and (backward_out.get('goal_findings') or {}).get('therapy.regimen')
            )
            if has_regimens:
                if not exists(self._bt_probe):
                    self._bt_probe = self._reactive.clone_session()
                safety_backtrack, _ = _run_safety_backtrack(
                    self.engine,
                    reactive = self._bt_probe,
                    auto_bf = auto_bf,
                    backward_goals = self.backward_goals or None,
                    backward_out = backward_out,
                    base_facts = nf,
                    r_meas = rm,
                    initial_reactive_out = None,
                    restore_on_all_vetoed = False,
                )
                self._bt_probe.reset()
                if (
                    isinstance(safety_backtrack, dict)
                    and safety_backtrack.get('triggered')
                    and exists(safety_backtrack.get('selected_regimen'))
                ):
                    sel_reg = str(safety_backtrack['selected_regimen'])
                    committed_nf = {
                        k: v for k, v in nf.items()
                        if not k.startswith('therapy.regimen:') and k != 'backward:therapy.regimen'
                    }
                    committed_nf['backward:therapy.regimen'] = sel_reg
                    committed_nf[f'therapy.regimen:{sel_reg}'] = 'true'

            ret_f = [k for k in self._last_bridged_facts if k not in committed_nf]
            ass_f = {k: v for k, v in committed_nf.items() if self._last_bridged_facts.get(k) != v}
            ret_m = [k for k in self._last_reactive_meas if k not in rm]
            del_m = {k: v for k, v in rm.items() if self._last_reactive_meas.get(k) != v}
            if ass_f or ret_f or del_m or ret_m or self.step_count == 1:
                reactive_out = self._reactive.update(
                    assert_facts = ass_f or None, retract_facts = ret_f or None,
                    measurements = del_m or None, retract_measurements = ret_m or None,
                )
            else:
                reactive_out = self._reactive.state()
            self._last_bridged_facts = committed_nf
            self._last_reactive_meas = rm
            t_key = id(self.engine.temporal)
            m_idx = self._reactive._missing_index_cache.get(t_key)
            if not exists(m_idx):
                m_idx = _build_reactive_missing_index(self._reactive.spec, self.engine.temporal)
                self._reactive._missing_index_cache[t_key] = m_idx
            miss_rm, miss_rf = _find_missing_reactive_inputs(
                self._reactive.spec, reactive_out.get('facts', {}),
                {**rm, **reactive_out.get('derived_measurements', {})}, self.engine.temporal,
                _index = m_idx,
            )

        result = dict(
            step = self.step_count, active_diagnoses = sorted(self.active_diagnoses),
            persisted_diagnoses = sorted(h for h, r in self.active_diagnoses.items() if r.get('persisted')),
            resolved_diagnoses = sorted(self.resolved_diagnoses),
            retracted_diagnoses = sorted(self.retracted_diagnoses),
            missing_reactive_measurements = miss_rm, missing_reactive_facts = miss_rf,
            profile_metrics = p_meas, interventions = copy.deepcopy(self.interventions),
            invalid_measurements = list(self.invalid_measurements), calculators = calc_out,
            backward = backward_out, hypotheses = hyp_out, reactive = reactive_out,
            safety_backtrack = safety_backtrack, unit_conversions = conv_log, temporal = t_sum,
        )
        self.last_result = result
        hist_outputs = (
            {k: v['value'] for k, v in reactive_out.get('outputs', {}).items()}
            if exists(reactive_out) else {}
        )
        self.history.append(dict(
            step = self.step_count, now = self.now,
            active_diagnoses = list(result['active_diagnoses']),
            resolved_diagnoses = list(result['resolved_diagnoses']),
            alerts = list(reactive_out.get('alerts', ())) if exists(reactive_out) else [],
            outputs = hist_outputs,
        ))
        return result

    def snapshot(self) -> dict[str, Any]:
        out = dict(
            kind = 'expert_session', schema_version = STATE_SCHEMA_VERSION,
            kb_fingerprint = self.engine.kb_fingerprint(), backward_goals = list(self.backward_goals),
            reactive_snapshot = self._reactive.snapshot() if exists(self._reactive) else None,
        )
        for attr, skey in self._SNAP_COPY_ATTRS:
            out[skey] = copy.deepcopy(getattr(self, attr))
        return out

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False) -> dict[str, Any]:
        _check_snapshot_header(
            state, 'expert_session', self.engine.kb_fingerprint(), strict = strict, recompute = recompute,
        )
        self.backward_goals = tuple(state.get('backward_goals') or ())
        for attr, skey in self._SNAP_COPY_ATTRS:
            if skey in state:
                setattr(self, attr, copy.deepcopy(state[skey]))

        self.session_id = str(self.session_id)
        self.persist_diagnoses = bool(self.persist_diagnoses)
        self.step_count = int(self.step_count)
        self.present_cfs = {k: float(v) for k, v in (self.present_cfs or {}).items()}
        self.measurements = {k: float(v) for k, v in (self.measurements or {}).items()}
        if not self.raw_measurements:
            self.raw_measurements = (
                {k: dict(value = v) for k, v in self.measurements.items()} if self.measurements else {}
            )
        if not self.raw_backward_facts:
            self.raw_backward_facts = copy.deepcopy(self.backward_facts)
        self.reactive_facts = {k: str(v) for k, v in (self.reactive_facts or {}).items()}
        self._meas_step = {k: int(v) for k, v in (self._meas_step or {}).items()}
        self._series_step = {k: int(v) for k, v in (self._series_step or {}).items()}
        self._last_bridged_facts = {k: str(v) for k, v in (self._last_bridged_facts or {}).items()}
        self._last_reactive_meas = {k: float(v) for k, v in (self._last_reactive_meas or {}).items()}

        if exists(self._reactive):
            if exists(state.get('reactive_snapshot')) and not recompute:
                self._reactive.restore(state['reactive_snapshot'], strict = strict, recompute = False)
            else:
                self._reactive.reset()

        if recompute:
            if self.raw_measurements:
                self.measurements, _ = _re_normalize_raw(
                    self.raw_measurements, self.measurements, self.engine.units,
                )
            if self.raw_backward_facts:
                self.backward_facts, _ = _re_normalize_raw(
                    self.raw_backward_facts, self.backward_facts, self.engine.units, backward = True,
                )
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

        if isinstance(self.last_result, dict) and self.last_result:
            if exists(self._reactive):
                self.last_result['reactive'] = self._reactive.state()
        else:
            self.last_result = dict(
                step = self.step_count, active_diagnoses = sorted(self.active_diagnoses),
                persisted_diagnoses = sorted(
                    h for h, r in self.active_diagnoses.items() if r.get('persisted')
                ),
                resolved_diagnoses = sorted(self.resolved_diagnoses),
                retracted_diagnoses = sorted(self.retracted_diagnoses),
                reactive = self._reactive.state() if exists(self._reactive) else None,
            )
        return self.last_result

    @classmethod
    def from_dict(
        cls, engine: ExpertEngine, state: dict[str, Any], *, strict: bool = True, recompute: bool = False,
    ) -> 'ExpertSession':
        sess = cls(engine)
        sess.restore(state, strict = strict, recompute = recompute)
        return sess

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls, engine: ExpertEngine, path: str | Path, *, strict: bool = True, recompute: bool = False,
    ) -> 'ExpertSession':
        return cls.from_dict(engine, load_state_file(path), strict = strict, recompute = recompute)

    def summarize(self, result: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        return self.engine.summarize(default(result, self.last_result) or {}, **kwargs)

    def render(self, result: dict[str, Any] | None = None, **kwargs: Any) -> str:
        return self.engine.render(default(result, self.last_result) or {}, **kwargs)

    def llm_brief(self, result: dict[str, Any] | None = None, **kwargs: Any) -> str:
        return self.engine.llm_brief(default(result, self.last_result) or {}, **kwargs)

# static audit, calibration & verification suite

@dataclass(frozen = True)
class AuditIssue:
    severity: str
    code: str
    engine: str
    location: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class AuditReport:
    errors: list[AuditIssue] = field(default_factory = list)
    warnings: list[AuditIssue] = field(default_factory = list)
    stats: dict[str, Any] = field(default_factory = dict)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def add(self, severity: str, code: str, engine: str, location: str, message: str):
        bucket = self.errors if severity == 'error' else self.warnings
        bucket.append(AuditIssue(severity, code, engine, location, message))

    def to_dict(self) -> dict[str, Any]:
        return dict(
            ok = self.ok, errors = [e.to_dict() for e in self.errors],
            warnings = [w.to_dict() for w in self.warnings], stats = self.stats,
        )

    def summary(self) -> str:
        status = 'PASS' if self.ok else 'FAIL'
        lines = [f'Audit: {status} ({len(self.errors)} errors, {len(self.warnings)} warnings)']
        lines.extend(f'  [ERROR:{e.code}] ({e.engine}:{e.location}) {e.message}' for e in self.errors)
        lines.extend(f'  [WARN:{w.code}] ({w.engine}:{w.location}) {w.message}' for w in self.warnings)
        return '\n'.join(lines)

@dataclass
class VerificationCase:
    case_id: str
    tier: str = 'golden'
    description: str = ''
    guideline_quote: str = ''
    citation: str = ''
    calculators: dict[str, dict[str, Any]] | None = None
    backward_facts: dict[str, Any] | None = None
    backward_goals: list[str] | None = None
    present: list[str] = field(default_factory = list)
    absent: list[str] = field(default_factory = list)
    present_cfs: dict[str, float] | None = None
    measurements: dict[str, Any] | None = None
    measurement_units: dict[str, str] | None = None
    series: dict[str, list[Any]] | None = None
    events: dict[str, list[Any]] | None = None
    now: float | str | None = None
    reactive_facts: list[str] | dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = field(default_factory = list)
    persist_diagnoses: bool = True
    exact_concluded: list[str] | None = None
    exact_active_diagnoses: list[str] | None = None
    must_conclude: list[str] = field(default_factory = list)
    must_not_conclude: list[str] = field(default_factory = list)
    must_persist: list[str] = field(default_factory = list)
    must_resolve: list[str] = field(default_factory = list)
    expected_backward: dict[str, Any] = field(default_factory = dict)
    expected_backward_cf: dict[str, tuple[float, float]] = field(default_factory = dict)
    exact_alerts: list[str] | None = None
    must_alert: list[str] = field(default_factory = list)
    must_not_alert: list[str] = field(default_factory = list)
    expected_outputs: dict[str, Any] = field(default_factory = dict)
    must_derive_facts: list[str] = field(default_factory = list)
    must_not_derive_facts: list[str] = field(default_factory = list)
    must_derive_findings: list[str] = field(default_factory = list)
    must_not_derive_findings: list[str] = field(default_factory = list)
    must_fire_rules: list[str] = field(default_factory = list)
    must_not_fire_rules: list[str] = field(default_factory = list)
    forbid_same_salience_conflicts: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'VerificationCase':
        data = dict(d)
        if isinstance(data.get('expected_backward_cf'), dict):
            data['expected_backward_cf'] = {k: tuple(v) for k, v in data['expected_backward_cf'].items()}
        return cls(**data)

@dataclass
class CaseResult:
    case_id: str
    tier: str
    passed: bool
    failures: list[str] = field(default_factory = list)
    fired_rules: list[str] = field(default_factory = list)
    guideline_quote: str = ''
    output: dict[str, Any] = field(default_factory = dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            case_id = self.case_id, tier = self.tier, passed = self.passed,
            failures = self.failures, fired_rules = self.fired_rules, guideline_quote = self.guideline_quote,
        )

@dataclass
class VerificationReport:
    epistemic_status: str
    static_audit: AuditReport
    property_results: list[CaseResult] = field(default_factory = list)
    adversarial_results: list[CaseResult] = field(default_factory = list)
    golden_results: list[CaseResult] = field(default_factory = list)
    rule_coverage: dict[str, Any] = field(default_factory = dict)
    provenance_coverage: dict[str, Any] = field(default_factory = dict)

    @property
    def passed(self) -> bool:
        return self.epistemic_status in ('self_consistent_only', 'golden_verified')

    @property
    def is_clinically_verified(self) -> bool:
        return self.epistemic_status == 'golden_verified'

    def to_dict(self) -> dict[str, Any]:
        return dict(
            epistemic_status = self.epistemic_status, passed = self.passed,
            is_clinically_verified = self.is_clinically_verified,
            static_audit = self.static_audit.to_dict(),
            property_results = [r.to_dict() for r in self.property_results],
            adversarial_results = [r.to_dict() for r in self.adversarial_results],
            golden_results = [r.to_dict() for r in self.golden_results],
            rule_coverage = self.rule_coverage, provenance_coverage = self.provenance_coverage,
        )

    def summary(self) -> str:
        def _rate(rs: list[CaseResult]) -> str:
            return f'{sum(r.passed for r in rs)}/{len(rs)}'

        rc = self.rule_coverage
        pc = self.provenance_coverage
        lines = [
            f'Verification [{self.epistemic_status.upper()}]',
            f'  {self.static_audit.summary().splitlines()[0]}',
            f'  Properties: {_rate(self.property_results)} | '
            f'Adversarial: {_rate(self.adversarial_results)} | Golden: {_rate(self.golden_results)}',
            f"  Rule coverage: {rc.get('fired_count', 0)}/{rc.get('total_rules', 0)} "
            f"({rc.get('coverage_pct', 0.):.1f}%)",
            f"  Provenance: {pc.get('cited_rules', 0)}/{pc.get('total_rules', 0)} cited, "
            f"{pc.get('quoted_rules', 0)}/{pc.get('total_rules', 0)} quoted",
        ]
        for bucket in (self.property_results, self.adversarial_results, self.golden_results):
            for r in bucket:
                if not r.passed:
                    lines.append(f'  [FAIL:{r.tier}:{r.case_id}] ' + '; '.join(r.failures))
        return '\n'.join(lines)

def _has_provenance(rule: dict[str, Any]) -> tuple[bool, bool]:
    src = rule.get('source') if isinstance(rule.get('source'), dict) else {}
    has_cite = bool(
        rule.get('citation') or src.get('citation') or src.get('guideline') or src.get('section')
    )
    return has_cite, bool(rule.get('quote') or src.get('quote'))

def _check_threshold_boundaries(
    var_thresholds: dict[str, list[tuple[str, float, str]]], engine_name: str, report: AuditReport,
):
    for vn, entries in sorted(var_thresholds.items()):
        by_val: dict[float, list[tuple[str, str]]] = {}
        lt_v: list[tuple[float, str, str]] = []
        gt_v: list[tuple[float, str, str]] = []
        for op, thr, rid in entries:
            nop = _NORM_INEQ.get(op.lower(), op.lower())
            by_val.setdefault(thr, []).append((nop, rid))
            if nop in ('lt', 'lte'):
                lt_v.append((thr, nop, rid))
            elif nop in ('gt', 'gte'):
                gt_v.append((thr, nop, rid))

        for thr, pairs in sorted(by_val.items()):
            ops = {o for o, _ in pairs}
            rids = sorted({r for _, r in pairs})
            if {'lt', 'gt'} <= ops and not ({'lte', 'gte'} & ops):
                report.add(
                    'warning', 'boundary_point_uncovered', engine_name, vn,
                    f'variable {vn!r} uses strict < and > at {thr} (rules {rids}) leaving == {thr} uncovered',
                )
            if {'lte', 'gte'} <= ops:
                report.add(
                    'warning', 'boundary_point_overlap', engine_name, vn,
                    f'variable {vn!r} uses both <= and >= at {thr} (rules {rids})',
                )

        if lt_v and gt_v:
            ml = max(lt_v, key = lambda x: x[0])
            mh = min(gt_v, key = lambda x: x[0])
            if ml[2] != mh[2] and ml[0] < mh[0] - 1e-9:
                mid = 0.5 * (ml[0] + mh[0])
                if not any(_eval_num_cmp(o, mid, t) for o, t, _ in entries):
                    report.add(
                        'warning', 'threshold_interval_gap', engine_name, vn,
                        f'variable {vn!r} has uncovered interval between {ml[0]} ({ml[2]}) and {mh[0]} ({mh[2]})',
                    )

def _reactive_rules_mutually_exclusive(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
    r1_sup = exists(r1.get('id')) and (r1['id'] in (r2.get('supersedes') or ()) or r1['id'] in (r2.get('supersedes_if_present') or ()))
    r2_sup = exists(r2.get('id')) and (r2['id'] in (r1.get('supersedes') or ()) or r2['id'] in (r1.get('supersedes_if_present') or ()))
    if r1_sup or r2_sup:
        return True

    c1 = r1.get('conditions', [])
    c2 = r2.get('conditions', [])
    if not c1 or not c2:
        return False

    def _index_conds(conds):
        pres: set[str] = set()
        negs: set[str] = set()
        eqs: dict[str, str] = {}
        nums: dict[str, list[tuple[str, float]]] = {}
        for c in conds:
            op = str(c.get('op', 'present')).lower()
            k = c.get('key')
            if not exists(k):
                continue
            if op == 'present':
                pres.add(k)
            elif op in _ABSENT_OPS:
                negs.add(k)
            elif op in ('eq', '=='):
                eqs[k] = str(c.get('value', ''))
            elif op in _NUM_INEQ_OPS and is_finite_number(c.get('value')):
                nums.setdefault(k, []).append((_NORM_INEQ.get(op, op), float(c['value'])))
        return pres, negs, eqs, nums

    def _ineq_disjoint(o1: str, v1: float, o2: str, v2: float) -> bool:
        return (o1 == 'lt' and o2 in ('gt', 'gte') and v1 <= v2) or (o1 == 'lte' and o2 == 'gt' and v1 <= v2)

    p1, n1, e1, m1 = _index_conds(c1)
    p2, n2, e2, m2 = _index_conds(c2)
    if (p1 & n2) or (p2 & n1) or any(e1[k] != e2[k] for k in set(e1) & set(e2)):
        return True

    for k in set(m1) & set(m2):
        for o1, v1 in m1[k]:
            for o2, v2 in m2[k]:
                if _ineq_disjoint(o1, v1, o2, v2) or _ineq_disjoint(o2, v2, o1, v1):
                    return True
    return False

def _satisfy_hyp_rule_inputs(
    kb: dict[str, Any], rule: dict[str, Any],
) -> tuple[list[str], list[str], dict[str, float], bool]:
    findings = {fid: f for fid, f in _iter_keyed(kb.get('findings', {}))}
    derive_rules: dict[str, list[dict[str, Any]]] = {}
    for r in kb.get('rules', []):
        if exists(r.get('derive_finding')):
            derive_rules.setdefault(r['derive_finding'], []).append(r)

    metrics = {m['id'] for m in kb.get('computed_metrics', [])}
    present: list[str] = []
    absent: list[str] = []
    m_bounds: dict[str, list[tuple[str, float]]] = {}
    solvable = True

    def _cond_rank(c: dict[str, Any]) -> int:
        op = str(c.get('op', 'present')).lower()
        if op in _ABSENT_OPS:
            return 0
        if op == 'present':
            return 1 if not findings.get(c['finding_id'], {}).get('derived_only') else 2
        return 0 if c['finding_id'] not in metrics else 3

    def _sat_cond(c: dict[str, Any], depth: int):
        nonlocal solvable
        fid = c['finding_id']
        op = str(c.get('op', 'present')).lower()
        if op == 'present':
            if depth > 10 or fid in present:
                return
            if not findings.get(fid, {}).get('derived_only'):
                present.append(fid)
                return
            cands = derive_rules.get(fid, [])
            if not cands:
                solvable = False
                return
            best = min(cands, key = lambda r: len(r.get('conditions') or ()) + int(bool(r.get('any_conditions'))))
            _sat_rule(best, depth + 1)
        elif op in _ABSENT_OPS:
            if fid not in absent and fid not in present:
                absent.append(fid)
        elif fid in metrics:
            solvable = False
        else:
            m_bounds.setdefault(fid, []).append((op, float(c['value'])))

    def _sat_rule(r: dict[str, Any], depth: int):
        conds = r.get('conditions') or []
        need = int(r.get('min_match', 0) or 0)
        for c in (conds[:need] if need > 0 else conds):
            _sat_cond(c, depth)
        any_c = r.get('any_conditions') or []
        if any_c:
            _sat_cond(min(any_c, key = _cond_rank), depth)

    _sat_rule(rule, 0)

    meas: dict[str, float] = {}
    for mk, bounds in m_bounds.items():
        lo = -math.inf
        hi = math.inf
        ls = False
        hs = False
        for op, v in bounds:
            if op in ('gt', '>') and (v > lo or (v == lo and not ls)):
                lo = v
                ls = True
            elif op in ('gte', '>=') and v > lo:
                lo = v
                ls = False
            elif op in ('lt', '<') and (v < hi or (v == hi and not hs)):
                hi = v
                hs = True
            elif op in ('lte', '<=') and v < hi:
                hi = v
                hs = False
        if lo > hi or (lo == hi and (ls or hs)):
            solvable = False
            continue
        if math.isfinite(lo) and math.isfinite(hi):
            meas[mk] = 0.5 * (lo + hi)
        elif math.isfinite(lo):
            meas[mk] = lo + float(ls)
        else:
            meas[mk] = hi - float(hs)

    return present, absent, meas, solvable

def analyze_hypothesis_calibration(kb: dict[str, Any], *, backend: Any = None) -> dict[str, Any]:
    eng = HypothesisEngine(kb, backend = backend)
    findings = {fid: f for fid, f in _iter_keyed(kb.get('findings', {}))}
    hyps = {hid: h for hid, h in _iter_keyed(kb.get('hypotheses', {}))}
    per_hyp: dict[str, Any] = {}

    for hid, h in hyps.items():
        pfids = [pe['finding_id'] for pe in h.get('profile') or ()]
        raw_p = [f for f in pfids if not findings.get(f, {}).get('derived_only')]
        res_full = eng.infer(present = pfids)
        res_raw = eng.infer(present = raw_p) if raw_p else dict(concluded_hypotheses = [])

        rule_checks: list[dict[str, Any]] = []
        any_concl = False
        for r in kb.get('rules', []):
            if r.get('target_hypothesis_id') != hid or float(r.get('cf', 0.)) <= CF_CUTOFF:
                continue
            pres, abs_, meas, ok = _satisfy_hyp_rule_inputs(kb, r)
            if not ok:
                rule_checks.append(dict(rule_id = r['id'], status = 'skipped_computed_metric'))
                continue
            rr = eng.infer(present = pres, absent = abs_, measurements = meas)
            fired = r['id'] in {fr['rule_id'] for fr in rr['fired_rules']}
            concl_ok = hid in {c['hypothesis_id'] for c in rr['concluded_hypotheses']}
            any_concl |= concl_ok
            status = 'ok' if concl_ok else ('not_fired' if not fired else 'fired_but_unconcluded')
            diag = next((d for d in rr.get('conclusion_diagnostics', ()) if d['hypothesis_id'] == hid), None)
            rule_checks.append(dict(
                rule_id = r['id'], status = status, fired = fired, concluded = concl_ok, diagnostic = diag,
            ))

        full_diag = next(
            (d for d in res_full.get('conclusion_diagnostics', ()) if d['hypothesis_id'] == hid), None,
        )
        per_hyp[hid] = dict(
            profile_full_concludes = hid in {c['hypothesis_id'] for c in res_full['concluded_hypotheses']},
            profile_raw_concludes = hid in {c['hypothesis_id'] for c in res_raw['concluded_hypotheses']},
            any_confirming_rule_concludes = any_concl,
            profile_full_diagnostic = full_diag, rule_checks = rule_checks,
        )
    return per_hyp

def _infer_kb_slug(src: Any, idx: int = 0) -> str:
    """Derive a canonical slug from a KB dict, ExpertEngine, (slug, kb) tuple, or file path."""
    if isinstance(src, tuple) and len(src) == 2 and isinstance(src[0], str):
        return slugify_label(src[0]) or f'kb_{idx}'
    if isinstance(src, ExpertEngine):
        if src.metadata.get('slug'):
            return slugify_label(str(src.metadata['slug']))
        if src.metadata.get('name'):
            return slugify_label(str(src.metadata['name']))
        return f'kb_{idx}'
    if isinstance(src, (str, Path)):
        name = Path(src).name
        for suf in ('.json.gz', '.json', '.yaml', '.yml'):
            if name.endswith(suf):
                name = name[:-len(suf)]
                break
        if name.endswith('_clinical'):
            name = name[:-len('_clinical')]
        return slugify_label(name) or f'kb_{idx}'
    if isinstance(src, dict):
        if src.get('slug'):
            return slugify_label(str(src['slug']))
        if isinstance(src.get('kb_meta'), dict) and src['kb_meta'].get('slug'):
            return slugify_label(str(src['kb_meta']['slug']))
        if src.get('name'):
            return slugify_label(str(src['name']))
    return f'kb_{idx}'


def filter_composed_kb(bundle: dict[str, Any], active_slugs: Sequence[str]) -> dict[str, Any]:
    """Filter a flat composed KB bundle down to `active_slugs` using its embedded `kb_manifest`."""
    manifest = bundle.get('kb_manifest')
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Cannot filter flat bundle without kb_manifest; compose with compose_expert_kbs(...) or ExpertEngine.from_kbs(...)')

    keep = [slugify_label(s) for s in active_slugs if slugify_label(s) in manifest]
    out: dict[str, Any] = dict(
        slug = '+'.join(keep) if keep else 'empty',
        kb_slugs = keep,
        kb_manifest = {s: copy.deepcopy(manifest[s]) for s in keep},
        name = '+'.join(str(manifest[s].get('name') or s) for s in keep) or 'empty_clinical_kb',
        version = str(bundle.get('version') or '1.0.0'),
    )
    if bundle.get('units'):
        out['units'] = copy.deepcopy(bundle['units'])
    if bundle.get('temporal'):
        out['temporal'] = copy.deepcopy(bundle['temporal'])

    keep_b_rules = {rid for s in keep for rid in (manifest[s].get('b_rule_ids') or ())}
    keep_h_hyps = {hid for s in keep for hid in (manifest[s].get('h_hyp_ids') or ())}
    keep_h_rules = {rid for s in keep for rid in (manifest[s].get('h_rule_ids') or ())}
    keep_r_rules = {rid for s in keep for rid in (manifest[s].get('r_rule_ids') or ())}
    keep_r_binds = {bn for s in keep for bn in (manifest[s].get('r_bind_names') or ())}

    if isinstance(bundle.get('backward'), dict) and keep_b_rules:
        bk = copy.deepcopy(bundle['backward'])
        bk['rules'] = [r for r in (bk.get('rules') or ()) if str(r.get('id', '')) in keep_b_rules]
        if bk['rules']:
            out['backward'] = bk
    if isinstance(bundle.get('hypotheses'), dict) and (keep_h_hyps or keep_h_rules):
        hk = copy.deepcopy(bundle['hypotheses'])
        if isinstance(hk.get('hypotheses'), dict):
            hk['hypotheses'] = {k: v for k, v in hk['hypotheses'].items() if k in keep_h_hyps}
        elif isinstance(hk.get('hypotheses'), list):
            hk['hypotheses'] = [h for h in hk['hypotheses'] if str(h.get('id', '')) in keep_h_hyps]
        hk['rules'] = [r for r in (hk.get('rules') or ()) if str(r.get('id', '')) in keep_h_rules]
        if hk.get('hypotheses') or hk.get('rules'):
            out['hypotheses'] = hk
    if isinstance(bundle.get('reactive'), dict) and (keep_r_rules or keep_r_binds):
        rk = copy.deepcopy(bundle['reactive'])
        rk['rules'] = [r for r in (rk.get('rules') or ()) if str(r.get('id', '')) in keep_r_rules]
        if rk.get('binds'):
            rk['binds'] = [b for b in rk['binds'] if str(b.get('name', '')) in keep_r_binds]
        if rk['rules'] or rk.get('binds'):
            out['reactive'] = rk
    return out


def compose_expert_kbs(
    *sources: ExpertEngine | dict[str, Any] | str | Path | tuple[str, Any],
    merge_hypotheses: bool = True,
    merge_backward: bool = True,
    merge_reactive: bool = True,
    name: str | None = None,
    version: str | None = None,
    slug: str | None = None,
) -> dict[str, Any]:
    """Losslessly compose multiple clinical KBs/engines across backward, hypothesis, reactive, units, and temporal layers."""
    if not sources:
        raise ValueError('compose_expert_kbs requires at least one KB source')

    merged_units: dict[str, dict[str, Any]] = {}
    merged_temporal: list[dict[str, Any]] = []
    seen_temporal: set[str] = set()

    b_ctxs: dict[str, dict[str, list[str]]] = {}
    b_ctx_order: list[str] = []
    b_params: dict[str, dict[str, Any]] = {}
    b_rules: list[dict[str, Any]] = []
    b_rule_ids: set[str] = set()
    b_opts: dict[str, Any] = {}
    has_b = False

    h_findings: dict[str, dict[str, Any]] = {}
    h_metrics: list[dict[str, Any]] = []
    h_metric_ids: set[str] = set()
    h_hyps: dict[str, dict[str, Any]] = {}
    h_rules: list[dict[str, Any]] = []
    h_rule_ids: set[str] = set()
    h_config: dict[str, Any] = {}
    has_h = False

    r_binds: list[dict[str, Any]] = []
    r_bind_names: set[str] = set()
    r_facts: dict[str, dict[str, Any]] = {}
    r_rules: list[dict[str, Any]] = []
    r_rule_ids: set[str] = set()
    has_r = False

    names: list[str] = []
    prov_list: list[Any] = []
    kb_manifest: dict[str, dict[str, Any]] = {}

    for idx, raw_src in enumerate(sources):
        explicit_slug: str | None = None
        if isinstance(raw_src, tuple) and len(raw_src) == 2 and isinstance(raw_src[0], str):
            explicit_slug, src = slugify_label(raw_src[0]), raw_src[1]
        else:
            src = raw_src

        bkb, hkb, rspec, u, t = _extract_bundle_parts(src)
        src_slug = explicit_slug or _infer_kb_slug(src, idx)
        if src_slug in kb_manifest:
            n = 2
            while f'{src_slug}_{n}' in kb_manifest:
                n += 1
            src_slug = f'{src_slug}_{n}'

        src_name = src_slug
        src_ver = '1.0.0'
        src_cat = 'custom'
        if isinstance(src, ExpertEngine):
            src_name = str(src.metadata.get('name') or src_slug)
            src_ver = str(src.metadata.get('version') or '1.0.0')
            src_cat = str((src.metadata.get('kb_meta') or {}).get('category') or 'custom')
            if src.metadata.get('name'):
                names.append(str(src.metadata['name']))
            if src.metadata.get('provenance'):
                prov_list.append(copy.deepcopy(src.metadata['provenance']))
        elif isinstance(src, dict):
            src_name = str(src.get('name') or src_slug)
            src_ver = str(src.get('version') or '1.0.0')
            src_cat = str((src.get('kb_meta') or {}).get('category') or 'custom')
            if src.get('name'):
                names.append(str(src['name']))
            if src.get('provenance'):
                prov_list.append(copy.deepcopy(src['provenance']))

        src_b_ids: list[str] = []
        src_h_hyps: list[str] = []
        src_h_rules: list[str] = []
        src_r_binds: list[str] = []
        src_r_rules: list[str] = []
        src_r_facts_n = 0

        for u_src in (
            u,
            bkb.get('units') if isinstance(bkb, dict) else None,
            hkb.get('units') if isinstance(hkb, dict) else None,
            rspec.get('units') if isinstance(rspec, dict) else None,
        ):
            if isinstance(u_src, dict):
                merged_units.update(validate_unit_specs(u_src))

        for t_src in (
            t,
            bkb.get('temporal') if isinstance(bkb, dict) else None,
            hkb.get('temporal') if isinstance(hkb, dict) else None,
            rspec.get('temporal') if isinstance(rspec, dict) else None,
        ):
            for sp in validate_temporal_specs(t_src):
                if sp['id'] not in seen_temporal:
                    seen_temporal.add(sp['id'])
                    merged_temporal.append(copy.deepcopy(sp))

        if exists(bkb) and (idx == 0 or merge_backward):
            has_b = True
            for k in ('optimize_premise_order', 'stop_on_concluded_goal'):
                if k in bkb:
                    b_opts[k] = bkb[k]
            for ctx in bkb.get('contexts') or ():
                cn = str(ctx['name'])
                if cn not in b_ctxs:
                    b_ctx_order.append(cn)
                    b_ctxs[cn] = dict(initial_data = [], goals = [])
                for field in ('initial_data', 'goals'):
                    for pn in ctx.get(field) or ():
                        pns = str(pn)
                        if pns not in b_ctxs[cn][field]:
                            b_ctxs[cn][field].append(pns)
            for p in bkb.get('parameters') or ():
                pk = f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}"
                if pk not in b_params:
                    b_params[pk] = copy.deepcopy(p)
                else:
                    prev_v = b_params[pk].get('valid')
                    new_v = p.get('valid')
                    if prev_v and new_v:
                        b_params[pk]['valid'] = list(dict.fromkeys([*prev_v, *new_v]))
            for r in bkb.get('rules') or ():
                rid = str(r.get('id', f'B_{len(b_rules)}'))
                src_b_ids.append(rid)
                if rid not in b_rule_ids:
                    b_rule_ids.add(rid)
                    b_rules.append(copy.deepcopy(r))

        if exists(hkb) and (idx == 0 or merge_hypotheses):
            has_h = True
            if isinstance(hkb.get('config'), dict):
                h_config.update(copy.deepcopy(hkb['config']))
            for fid, fdef in _iter_keyed(hkb.get('findings') or {}):
                if fid not in h_findings:
                    h_findings[fid] = copy.deepcopy(fdef)
                else:
                    for rel in ('implies', 'excludes', 'requires'):
                        if fdef.get(rel):
                            cur_rel = list(h_findings[fid].get(rel) or ())
                            for tid in fdef[rel]:
                                if tid not in cur_rel and tid != fid:
                                    cur_rel.append(tid)
                            h_findings[fid][rel] = cur_rel
            for m in hkb.get('computed_metrics') or ():
                mid = str(m['id'])
                if mid not in h_metric_ids:
                    h_metric_ids.add(mid)
                    h_metrics.append(copy.deepcopy(m))
            for hid, hdef in _iter_keyed(hkb.get('hypotheses') or {}):
                src_h_hyps.append(hid)
                if hid not in h_hyps:
                    h_hyps[hid] = copy.deepcopy(hdef)
            for r in hkb.get('rules') or ():
                rid = str(r['id'])
                src_h_rules.append(rid)
                if rid not in h_rule_ids:
                    h_rule_ids.add(rid)
                    h_rules.append(copy.deepcopy(r))

        if exists(rspec) and (idx == 0 or merge_reactive):
            has_r = True
            for b in rspec.get('binds') or ():
                bn = str(b['name'])
                src_r_binds.append(bn)
                if bn not in r_bind_names:
                    r_bind_names.add(bn)
                    r_binds.append(copy.deepcopy(b))
            for item in rspec.get('facts') or ():
                src_r_facts_n += 1
                if isinstance(item, str):
                    fk, fobj = item, dict(key = item, value = 'true')
                else:
                    fk, fobj = str(item['key']), copy.deepcopy(item)
                if fk not in r_facts:
                    r_facts[fk] = fobj
                else:
                    for pk in ('citation', 'quote'):
                        if not r_facts[fk].get(pk) and fobj.get(pk):
                            r_facts[fk][pk] = fobj[pk]
            for r in rspec.get('rules') or ():
                rid = str(r['id'])
                src_r_rules.append(rid)
                if rid not in r_rule_ids:
                    r_rule_ids.add(rid)
                    r_rules.append(copy.deepcopy(r))

        # Preserve nested manifest entries when composing an already-composed bundle
        if isinstance(src, dict) and isinstance(src.get('kb_manifest'), dict) and src['kb_manifest']:
            for mslug, mval in src['kb_manifest'].items():
                if mslug not in kb_manifest:
                    kb_manifest[mslug] = copy.deepcopy(mval)
        elif isinstance(src, ExpertEngine) and isinstance(src.metadata.get('kb_manifest'), dict) and src.metadata['kb_manifest']:
            for mslug, mval in src.metadata['kb_manifest'].items():
                if mslug not in kb_manifest:
                    kb_manifest[mslug] = copy.deepcopy(mval)
        else:
            kb_manifest[src_slug] = dict(
                slug = src_slug,
                name = src_name,
                version = src_ver,
                category = src_cat,
                fingerprint = kb_fingerprint(dict(backward = bkb, hypotheses = hkb, reactive = rspec)),
                num_b_rules = len(src_b_ids),
                num_h_hyps = len(src_h_hyps),
                num_r_rules = len(src_r_rules),
                num_r_facts = src_r_facts_n,
                b_rule_ids = src_b_ids,
                h_hyp_ids = src_h_hyps,
                h_rule_ids = src_h_rules,
                r_bind_names = src_r_binds,
                r_rule_ids = src_r_rules,
            )

    manifest_slugs = list(kb_manifest.keys())
    out: dict[str, Any] = dict(
        slug = slugify_label(slug) if exists(slug) else '+'.join(manifest_slugs),
        kb_slugs = manifest_slugs,
        kb_manifest = kb_manifest,
        name = name or ('+'.join(dict.fromkeys(names)) if names else 'composed_clinical_kb'),
        version = version or '1.0.0',
    )
    if merged_units:
        out['units'] = merged_units
    if merged_temporal:
        out['temporal'] = merged_temporal
    if has_b:
        b_out: dict[str, Any] = dict(
            name = f"{out['name']}_backward",
            version = out['version'],
            contexts = [dict(name = cn, **b_ctxs[cn]) for cn in b_ctx_order],
            parameters = list(b_params.values()),
            rules = b_rules,
            **b_opts,
        )
        out['backward'] = b_out
    if has_h:
        h_out: dict[str, Any] = dict(
            name = f"{out['name']}_hypotheses",
            version = out['version'],
            findings = h_findings,
            hypotheses = h_hyps,
            rules = h_rules,
        )
        if h_metrics:
            h_out['computed_metrics'] = h_metrics
        if h_config:
            h_out['config'] = h_config
        out['hypotheses'] = h_out
    if has_r:
        r_out: dict[str, Any] = dict(rules = r_rules)
        if r_binds:
            r_out['binds'] = r_binds
        if r_facts:
            r_out['facts'] = list(r_facts.values())
        out['reactive'] = r_out
    if prov_list:
        out['provenance'] = dict(composed_from = names, sources = prov_list)
    return out

def _extract_bundle_parts(src: ExpertEngine | dict[str, Any] | str | Path):
    if isinstance(src, ExpertEngine):
        return (
            src.backward.kb if exists(src.backward) else None,
            src.hypotheses.kb if exists(src.hypotheses) else None,
            src.reactive.spec if exists(src.reactive) else None,
            dict(src.units), list(src.temporal),
        )

    base_dir: Path | None = None
    if isinstance(src, (str, Path)):
        p = Path(src)
        base_dir = p.parent
        cfg = load_kb(p)
    else:
        cfg = src

    is_bundle = any(k in cfg for k in ('backward', 'hypotheses', 'reactive')) and not (
        'findings' in cfg and 'rules' in cfg
    )
    if is_bundle:
        def _resolve_part(entry):
            if exists(base_dir) and isinstance(entry, str):
                target = Path(entry)
                return load_kb(target if target.is_absolute() else base_dir / target)
            return entry
        return (
            _resolve_part(cfg.get('backward')), _resolve_part(cfg.get('hypotheses')),
            _resolve_part(cfg.get('reactive')), dict(cfg.get('units') or {}), list(cfg.get('temporal') or []),
        )

    units = dict(cfg.get('units') or {})
    temporal = list(cfg.get('temporal') or [])
    if 'findings' in cfg or ('hypotheses' in cfg and 'rules' in cfg):
        return None, cfg, None, units, temporal
    if 'parameters' in cfg or 'contexts' in cfg:
        return cfg, None, None, units, temporal
    return None, None, cfg, units, temporal

def audit_expert_kb(
    bundle_or_engine: ExpertEngine | dict[str, Any] | str | Path, *,
    calculators = None, require_provenance: bool = False, check_calibration: bool = True,
) -> AuditReport:
    report = AuditReport()
    bkb, hkb, rspec, top_u, top_t = _extract_bundle_parts(bundle_or_engine)
    if isinstance(bundle_or_engine, ExpertEngine) and not exists(calculators):
        calculators = bundle_or_engine.calculators

    for fn, arg, code, loc in (
        (validate_unit_specs, top_u, 'invalid_units', 'units'),
        (validate_temporal_specs, top_t, 'invalid_temporal', 'temporal'),
    ):
        try:
            fn(arg)
        except ValueError as err:
            report.add('error', code, 'bridge', loc, str(err))

    t_df = {s['derive_finding'] for s in top_t if isinstance(s, dict) and s.get('derive_finding')}
    t_af = {s['assert_fact'] for s in top_t if isinstance(s, dict) and s.get('assert_fact')}
    all_rids: list[str] = []
    cited = 0
    quoted = 0
    h_findings: set[str] = set()
    h_hyps: set[str] = set()
    cal_stats: dict[str, Any] = {}

    def _track_prov(r: dict[str, Any], eng_name: str, rid: str):
        nonlocal cited, quoted
        all_rids.append(f'{eng_name}:{rid}')
        c_ok, q_ok = _has_provenance(r)
        cited += int(c_ok)
        quoted += int(q_ok)
        if require_provenance and not (c_ok and q_ok):
            report.add(
                'error', 'missing_provenance', 'provenance', f'{eng_name}:{rid}',
                f'rule {rid} missing citation or guideline quote',
            )

    def _report_cycles(graph: dict[str, list[str]], severity: str, code: str, eng_name: str, label: str):
        for cyc in _find_cycles(graph):
            cyc_path = ' -> '.join(cyc)
            report.add(severity, code, eng_name, '->'.join(cyc), f'{label}: {cyc_path}')

    def _check_calc_score_ref(var_name: str, loc: str):
        if exists(calculators) and var_name.startswith('calc_') and var_name.endswith('_score'):
            calc_name = var_name[5:-6]
            if calc_name not in calculators:
                report.add(
                    'error', 'broken_bridge_calculator', 'bridge', loc,
                    f'unregistered calculator {calc_name!r}',
                )

    # backward audit

    if exists(bkb):
        try:
            validate_backward_kb(bkb)
        except ValueError as err:
            report.add('error', 'schema_invalid', 'backward', 'kb', str(err))

        pdefs = {
            f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}": p
            for p in bkb.get('parameters', [])
        }
        cmap: dict[str, list[str]] = {}
        dgraph: dict[str, list[str]] = {}
        b_thr: dict[str, list[tuple[str, float, str]]] = {}

        for i, r in enumerate(bkb.get('rules', [])):
            rid = r.get('id', f'rule[{i}]')
            _track_prov(r, 'backward', rid)
            if abs(float(r.get('cf', 1.))) <= CF_CUTOFF:
                report.add('error', 'dead_rule_cf', 'backward', rid, f'rule {rid} has |cf| <= {CF_CUTOFF}')
            pks: list[str] = []
            for pr in r.get('premises', []):
                pk = f"{pr.get('context', 'root')}.{pr['param']}"
                op = pr.get('op', '==')
                pks.append(pk)
                if op in _NUM_INEQ_OPS and is_finite_number(pr.get('value')):
                    b_thr.setdefault(pk, []).append((op, float(pr['value']), rid))
            for co in r.get('conclusions', []):
                ck = f"{co.get('context', 'root')}.{co['param']}"
                cmap.setdefault(ck, []).append(rid)
                dgraph.setdefault(ck, []).extend(pks)

        _report_cycles(dgraph, 'warning', 'backward_cycle', 'backward', 'cyclic backward derivation')
        for ctx in bkb.get('contexts', []):
            for g in ctx.get('goals', []):
                gk = f"{ctx['name']}.{g}"
                if gk not in cmap and not pdefs.get(gk, {}).get('askable', False):
                    report.add(
                        'error', 'unreachable_goal', 'backward', gk,
                        f'goal {gk!r} has no concluding rule and is not askable',
                    )
        _check_threshold_boundaries(b_thr, 'backward', report)

    # hypothesis audit

    if exists(hkb):
        h_valid = True
        try:
            validate_hypothesis_kb(hkb)
        except ValueError as err:
            h_valid = False
            report.add('error', 'schema_invalid', 'hypotheses', 'kb', str(err))

        fmap = {fid: f for fid, f in _iter_keyed(hkb.get('findings', {}))}
        hmap = {hid: h for hid, h in _iter_keyed(hkb.get('hypotheses', {}))}
        h_findings = set(fmap)
        h_hyps = set(hmap)
        t_df |= {
            s['derive_finding'] for s in (hkb.get('temporal') or ())
            if isinstance(s, dict) and s.get('derive_finding')
        }
        _report_cycles(
            {m['id']: _extract_math_deps(m) for m in hkb.get('computed_metrics', []) if 'id' in m},
            'error', 'metric_cycle', 'hypotheses', 'cyclic computed_metrics',
        )
        _report_cycles(
            {hid: list(h.get('supersedes') or ()) for hid, h in hmap.items() if h.get('supersedes')},
            'error', 'supersedes_cycle', 'hypotheses', 'cyclic supersedes',
        )

        deriv = set(t_df) | {imp for f in fmap.values() for imp in (f.get('implies') or ())}
        refs: set[str] = set()

        def _walk_rc(hid: str, rc: dict[str, Any]):
            for grp in ('any_of', 'all_of'):
                if grp in rc:
                    for sub in rc[grp]:
                        _walk_rc(hid, sub)
                    return
            rfid = rc['finding_id']
            if str(rc.get('op', 'present')).lower() in ('present', *_ABSENT_OPS):
                refs.add(rfid)
            else:
                _check_calc_score_ref(rfid, f'hypotheses:{hid}:resolution')

        for hid, h in hmap.items():
            refs.update(pe['finding_id'] for pe in h.get('profile') or ())
            if h.get('persist_until_resolved') and not h.get('resolution_conditions'):
                report.add(
                    'warning', 'missing_resolution_conditions', 'hypotheses', hid,
                    f'hypothesis {hid!r} sets persist_until_resolved without resolution_conditions',
                )
            for rc in h.get('resolution_conditions') or ():
                _walk_rc(hid, rc)

        for fid, f in fmap.items():
            for rel in ('implies', 'excludes', 'requires'):
                for tid in f.get(rel) or ():
                    refs.update((fid, tid))

        f_dep: dict[str, list[str]] = {}
        h_thr: dict[str, list[tuple[str, float, str]]] = {}
        for i, r in enumerate(hkb.get('rules', [])):
            rid = r.get('id', f'rule[{i}]')
            df = r.get('derive_finding')
            th = r.get('target_hypothesis_id')
            _track_prov(r, 'hypotheses', rid)
            if not exists(df) and not exists(th) and r.get('alert_level', 'none') == 'none':
                report.add(
                    'error', 'noop_rule', 'hypotheses', rid,
                    f'rule {rid} has no derive_finding, target_hypothesis_id, or alert_level',
                )
            if exists(th) and abs(float(r.get('cf', 0.))) <= CF_CUTOFF:
                report.add(
                    'error', 'dead_rule_cf', 'hypotheses', rid,
                    f'rule {rid} targets {th!r} with |cf| <= {CF_CUTOFF}',
                )
            if exists(df):
                deriv.add(df)
                refs.add(df)

            cfids: list[str] = []
            for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
                fid = c['finding_id']
                op = str(c.get('op', 'present')).lower()
                if op in ('present', *_ABSENT_OPS):
                    refs.add(fid)
                    cfids.append(fid)
                else:
                    if is_finite_number(c.get('value')):
                        h_thr.setdefault(fid, []).append((op, float(c['value']), rid))
                    _check_calc_score_ref(fid, f'hypotheses:{rid}')
            if exists(df):
                f_dep.setdefault(df, []).extend(cfids)

        _report_cycles(f_dep, 'warning', 'finding_derivation_cycle', 'hypotheses', 'cyclic finding derivation')
        for fid, f in fmap.items():
            if f.get('derived_only') and fid not in deriv:
                report.add(
                    'error', 'underivable_finding', 'hypotheses', fid,
                    f'derived_only finding {fid!r} cannot be derived',
                )
            if fid not in refs:
                report.add('warning', 'orphan_finding', 'hypotheses', fid, f'finding {fid!r} is never referenced')
        _check_threshold_boundaries(h_thr, 'hypotheses', report)

        if h_valid and check_calibration and hmap:
            audit_backend = bundle_or_engine.backend if isinstance(bundle_or_engine, ExpertEngine) else None
            cal_stats = analyze_hypothesis_calibration(hkb, backend = audit_backend)
            for hid, cal in cal_stats.items():
                has_skipped = any(rc['status'] == 'skipped_computed_metric' for rc in cal['rule_checks'])
                unconcludable = (
                    not cal['profile_full_concludes']
                    and not cal['any_confirming_rule_concludes']
                    and not has_skipped
                )
                if unconcludable:
                    report.add(
                        'error', 'unconcludable_hypothesis', 'hypotheses', hid,
                        f'hypothesis {hid!r} cannot conclude',
                    )
                for rc in cal['rule_checks']:
                    if rc['status'] == 'fired_but_unconcluded':
                        rc_id = rc['rule_id']
                        report.add(
                            'warning', 'calibration_rule_fails_to_conclude', 'hypotheses', f'{hid}:{rc_id}',
                            f'rule {rc_id} fires for {hid!r} but fails to conclude',
                        )

    # reactive audit & cross-engine resolution check

    if exists(rspec):
        try:
            validate_reactive_spec(rspec)
        except ValueError as err:
            report.add('error', 'schema_invalid', 'reactive', 'spec', str(err))

        _report_cycles(
            {b['name']: _extract_math_deps(b) for b in rspec.get('binds', []) if 'name' in b},
            'error', 'bind_cycle', 'reactive', 'cyclic bind',
        )
        r_ids_set = {r['id'] for r in rspec.get('rules', []) if 'id' in r}
        _report_cycles(
            {
                r['id']: list(dict.fromkeys([
                    *(r.get('supersedes') or ()),
                    *(s for s in (r.get('supersedes_if_present') or ()) if s in r_ids_set),
                ]))
                for r in rspec.get('rules', []) if 'id' in r
            },
            'error', 'supersedes_cycle', 'reactive', 'cyclic supersedes',
        )

        r_assert = set(t_af) | {
            a if isinstance(a, str) else a['key']
            for r in rspec.get('rules', []) for a in (r.get('assert_facts') or ())
        }
        r_thr: dict[str, list[tuple[str, float, str]]] = {}
        outs_by_name: dict[str, list[tuple[int, str, str]]] = {}
        bridge_checks = (
            ('hypothesis:', h_hyps, 'broken_bridge_hypothesis'),
            ('active_hypothesis:', h_hyps, 'broken_bridge_hypothesis'),
            ('critical_differential:', h_hyps, 'broken_bridge_hypothesis'),
            ('finding:', h_findings, 'broken_bridge_finding'),
            ('absent_finding:', h_findings, 'broken_bridge_finding'),
        )

        for i, r in enumerate(rspec.get('rules', [])):
            rid = r.get('id', f'rule[{i}]')
            sal = int(r.get('salience', 0) or 0)
            _track_prov(r, 'reactive', rid)

            for o in r.get('outputs') or ():
                if isinstance(o, str):
                    oname = o
                    oval = 'active'
                else:
                    oname = o['name']
                    oval = f"bind:{o['from_bind']}" if o.get('from_bind') else str(o.get('value', ''))
                if '{' not in oname:
                    outs_by_name.setdefault(oname, []).append((sal, rid, oval))

            for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
                op = str(c.get('op', 'present')).lower()
                keys = list(c.get('keys', ())) if op == 'ncc' else [c['key']]
                if op in _NUM_INEQ_OPS and is_finite_number(c.get('value')):
                    r_thr.setdefault(keys[0], []).append((op, float(c['value']), rid))
                for k in keys:
                    if exists(hkb):
                        for pfx, target_set, code in bridge_checks:
                            tail = k[len(pfx):] if k.startswith(pfx) else ''
                            if k.startswith(pfx) and '{' not in tail and tail not in target_set and k not in r_assert:
                                report.add(
                                    'error', code, 'bridge', f'reactive:{rid}',
                                    f'rule {rid} references undeclared {k!r}',
                                )
                    if exists(calculators):
                        cn = None
                        if k.startswith('calc_') and k.endswith('_score'):
                            cn = k[5:-6]
                        elif k.startswith('calc:') and ':' in k:
                            cn = k.split(':')[1]
                        if exists(cn) and cn not in calculators:
                            report.add(
                                'error', 'broken_bridge_calculator', 'bridge', f'reactive:{rid}',
                                f'unregistered calculator {cn!r}',
                            )

        r_by_id = {r.get('id', f'rule[{i}]'): r for i, r in enumerate(rspec.get('rules', []))}
        for oname, writers in outs_by_name.items():
            by_s: dict[int, list[tuple[str, str]]] = {}
            for sal, rid, ov in writers:
                by_s.setdefault(sal, []).append((rid, ov))
            for sal, pairs in by_s.items():
                crids: set[str] = set()
                for a in range(len(pairs)):
                    for b in range(a + 1, len(pairs)):
                        if pairs[a][1] != pairs[b][1] and not _reactive_rules_mutually_exclusive(
                            r_by_id[pairs[a][0]], r_by_id[pairs[b][0]],
                        ):
                            crids.update((pairs[a][0], pairs[b][0]))
                if crids:
                    report.add(
                        'warning', 'same_salience_output_collision', 'reactive', oname,
                        f'output {oname!r} collision at salience={sal}: {sorted(crids)}',
                    )
        _check_threshold_boundaries(r_thr, 'reactive', report)

        if exists(hkb):
            hmap_x = {hid: h for hid, h in _iter_keyed(hkb.get('hypotheses', {}))}
            d_nums: dict[str, list[tuple[str, str, float]]] = {}
            for r in hkb.get('rules', []):
                df = r.get('derive_finding')
                if exists(df):
                    for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                        op = str(c.get('op', 'present')).lower()
                        if op in _NUM_INEQ_OPS and is_finite_number(c.get('value')):
                            norm_op = _NORM_INEQ.get(op, op)
                            d_nums.setdefault(df, []).append((c['finding_id'], norm_op, float(c['value'])))

            h_nums: dict[str, list[tuple[str, str, float]]] = {}
            for r in hkb.get('rules', []):
                th = r.get('target_hypothesis_id')
                if exists(th) and float(r.get('cf', 0.)) > CF_CUTOFF:
                    for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                        op = str(c.get('op', 'present')).lower()
                        if op == 'present' and c['finding_id'] in d_nums:
                            h_nums.setdefault(th, []).extend(d_nums[c['finding_id']])
                        elif op in _NUM_INEQ_OPS and is_finite_number(c.get('value')):
                            norm_op = _NORM_INEQ.get(op, op)
                            h_nums.setdefault(th, []).append((c['finding_id'], norm_op, float(c['value'])))

            h_trigs = {hid: {f'hypothesis:{hid}'} for hid in hmap_x}
            for rr in rspec.get('rules', []):
                rks = {c.get('key', '') for c in (*rr.get('conditions', []), *rr.get('any_conditions', []))}
                rass = {a if isinstance(a, str) else a['key'] for a in (rr.get('assert_facts') or ())}
                for hid in hmap_x:
                    if f'hypothesis:{hid}' in rks:
                        h_trigs[hid].update(rass)

            flagged = {w.location for w in report.warnings if w.code == 'missing_resolution_conditions'}
            for hid, hdef in hmap_x.items():
                if (
                    hid in flagged or hdef.get('resolution_conditions')
                    or hdef.get('persist_until_resolved') is False or not h_nums.get(hid)
                ):
                    continue
                for rr in rspec.get('rules', []):
                    rconds = list(rr.get('conditions', []))
                    present_keys = {
                        c.get('key', '') for c in rconds
                        if str(c.get('op', 'present')).lower() == 'present'
                    }
                    if not (present_keys & h_trigs[hid]):
                        continue
                    for rc in rconds:
                        op = str(rc.get('op', 'present')).lower()
                        if op in _NUM_INEQ_OPS and is_finite_number(rc.get('value')):
                            rn = _NORM_INEQ.get(op, op)
                            has_opp = any(
                                ev == rc['key'] and (
                                    (eo in ('gt', 'gte') and rn in ('lt', 'lte'))
                                    or (eo in ('lt', 'lte') and rn in ('gt', 'gte'))
                                )
                                for ev, eo, _ in h_nums[hid]
                            )
                            if has_opp:
                                report.add(
                                    'warning', 'missing_resolution_conditions', 'bridge', hid,
                                    f'hypothesis {hid!r} entry/reactive opposite threshold '
                                    'without resolution_conditions',
                                )
                                flagged.add(hid)
                                break
                    if hid in flagged:
                        break

    tot = len(all_rids)
    report.stats = dict(
        total_rules = tot, all_rule_ids = all_rids, calibration = cal_stats,
        provenance = dict(
            total_rules = tot, cited_rules = cited, quoted_rules = quoted,
            citation_pct = round(100. * cited / tot, 1) if tot else 100.,
            quote_pct = round(100. * quoted / tot, 1) if tot else 100.,
        ),
    )
    return report

# case evaluation, property checks & verification gate

def _collect_fired_rules(out: dict[str, Any]) -> list[str]:
    fired: list[str] = []
    sources = (
        ('backward', [s['rule_id'] for s in (out.get('backward') or {}).get('how_trace', ())]),
        ('hypotheses', [f['rule_id'] for f in (out.get('hypotheses') or {}).get('fired_rules', ())]),
        ('reactive', (out.get('reactive') or {}).get('active_rules', ())),
    )
    for pfx, items in sources:
        for r in items:
            rid = f'{pfx}:{r}'
            if rid not in fired:
                fired.append(rid)
    return fired

def _check_case_assertions(
    out: dict[str, Any], fired_full: list[str], spec: dict[str, Any], *,
    prefix: str = '', is_longitudinal: bool = False,
) -> list[str]:
    fails: list[str] = []
    fired_bare = {r.split(':', 1)[1] for r in fired_full} | set(fired_full)
    hyp_out = out.get('hypotheses') or {}
    r_out = out.get('reactive') or {}
    b_goals = (out.get('backward') or {}).get('goal_findings', {})

    if is_longitudinal and 'active_diagnoses' in out:
        concl = set(out['active_diagnoses'])
    else:
        concl = {c['hypothesis_id'] for c in hyp_out.get('concluded_hypotheses', ())}

    act_dx = set(out.get('active_diagnoses') or concl)
    pers = set(out.get('persisted_diagnoses') or ())
    resv = set(out.get('resolved_diagnoses') or ())
    dfind = {f['finding_id'] for f in hyp_out.get('derived_findings', ())}
    alerts = set(r_out.get('alerts', ()))
    outputs = r_out.get('outputs', {})
    dfacts = r_out.get('derived_facts', {})

    for key, actual, label in (
        ('exact_concluded', concl, 'concluded_hypotheses'),
        ('exact_active_diagnoses', act_dx, 'active_diagnoses'),
        ('exact_alerts', alerts, 'alerts'),
    ):
        if exists(spec.get(key)) and actual != set(spec[key]):
            fails.append(f'{prefix}{label}={sorted(actual)}, expected exact {sorted(spec[key])}')

    membership_checks = (
        ('must_conclude', concl, True, 'concluded hypothesis'),
        ('must_not_conclude', concl, False, 'concluded hypothesis'),
        ('must_persist', pers, True, 'persisted diagnosis'),
        ('must_resolve', resv, True, 'resolved diagnosis'),
        ('must_derive_findings', dfind, True, 'derived finding'),
        ('must_not_derive_findings', dfind, False, 'derived finding'),
        ('must_alert', alerts, True, 'alert'),
        ('must_not_alert', alerts, False, 'alert'),
        ('must_derive_facts', dfacts, True, 'derived fact'),
        ('must_not_derive_facts', dfacts, False, 'derived fact'),
        ('must_fire_rules', fired_bare, True, 'rule'),
        ('must_not_fire_rules', fired_bare, False, 'rule'),
    )
    for key, actual, present_req, label in membership_checks:
        verb = 'missing expected' if present_req else 'unexpected'
        for item in spec.get(key) or ():
            if (item in actual) != present_req:
                fails.append(f'{prefix}{verb} {label} {item!r}')

    for gk, exp in (spec.get('expected_backward') or {}).items():
        vals = b_goals.get(gk, [])
        got_val = vals[0]['value'] if vals else None
        if not exists(exp):
            if vals:
                fails.append(f'{prefix}backward {gk} expected empty, got {vals}')
        elif got_val != exp:
            fails.append(f'{prefix}backward {gk}={got_val!r}, expected {exp!r}')

    for gk, (lo, hi) in (spec.get('expected_backward_cf') or {}).items():
        cf = float(b_goals[gk][0]['cf']) if b_goals.get(gk) else None
        if not exists(cf) or not (lo <= cf <= hi):
            fails.append(f'{prefix}backward {gk} cf={cf!r}, expected in [{lo}, {hi}]')

    for oname, exp in (spec.get('expected_outputs') or {}).items():
        if not exists(exp):
            if oname in outputs:
                fails.append(f'{prefix}output {oname!r} expected absent, got {outputs[oname]}')
        elif oname not in outputs:
            fails.append(f'{prefix}missing expected output {oname!r}')
        else:
            gv = outputs[oname]['value']
            if isinstance(exp, dict) and 'approx' in exp:
                tol = float(exp.get('tol', APPROX_DEFAULT_TOL))
                target_val = exp['approx']
                if not is_finite_number(gv) or abs(float(gv) - float(target_val)) > tol:
                    fails.append(f'{prefix}output {oname!r}={gv!r}, expected {target_val} ± {tol}')
            elif is_finite_number(exp):
                if not is_finite_number(gv) or abs(float(gv) - float(exp)) > APPROX_DEFAULT_TOL:
                    fails.append(f'{prefix}output {oname!r}={gv!r}, expected {exp!r}')
            elif gv != exp:
                fails.append(f'{prefix}output {oname!r}={gv!r}, expected {exp!r}')

    if spec.get('forbid_same_salience_conflicts', True):
        for ckey, kname in (('output_conflicts', 'output'), ('fact_conflicts', 'fact')):
            for c in r_out.get(ckey, ()):
                if c.get('same_salience'):
                    winner = c['winner_rule_id']
                    overridden = c['overridden_rule_id']
                    fails.append(
                        f'{prefix}same-salience {kname} conflict on {c[kname]!r}: {winner} vs {overridden}'
                    )
    return fails

def evaluate_verification_case(engine: ExpertEngine, case: VerificationCase) -> CaseResult:
    try:
        if case.steps:
            sess = engine.start_session(
                session_id = case.case_id, persist_diagnoses = case.persist_diagnoses,
                backward_goals = case.backward_goals, config = case.config,
                measurement_units = case.measurement_units,
            )
            step_fails: list[str] = []
            fired_full: list[str] = []
            out: dict[str, Any] = {}
            for i, st in enumerate(case.steps):
                out = sess.update(
                    calculators = st.get('calculators', case.calculators if i == 0 else None),
                    backward_facts = st.get('backward_facts'),
                    retract_backward_facts = st.get('retract_backward_facts') or (),
                    backward_goals = st.get('backward_goals'), present = st.get('present') or (),
                    absent = st.get('absent') or (), retract_findings = st.get('retract_findings') or (),
                    present_cfs = st.get('present_cfs'), measurements = st.get('measurements'),
                    retract_measurements = st.get('retract_measurements') or (),
                    measurement_units = st.get('measurement_units'), series = st.get('series'),
                    retract_series = st.get('retract_series') or (), events = st.get('events'),
                    retract_events = st.get('retract_events') or (), now = st.get('now'),
                    reactive_facts = st.get('reactive_facts'),
                    retract_reactive_facts = st.get('retract_reactive_facts') or (),
                    resolve_diagnoses = st.get('resolve_diagnoses') or (), config = st.get('config'),
                )
                sf = _collect_fired_rules(out)
                fired_full.extend(r for r in sf if r not in fired_full)
                step_fails.extend(
                    _check_case_assertions(out, sf, st, prefix = f'[step {i}] ', is_longitudinal = True)
                )
            fails = step_fails + _check_case_assertions(out, fired_full, case.to_dict(), is_longitudinal = True)
            return CaseResult(case.case_id, case.tier, not fails, fails, fired_full, case.guideline_quote, out)

        out = engine.run(
            calculators = case.calculators, backward_facts = case.backward_facts,
            backward_goals = case.backward_goals, present = case.present, absent = case.absent,
            present_cfs = case.present_cfs, measurements = case.measurements,
            measurement_units = case.measurement_units, series = case.series, events = case.events,
            now = case.now, reactive_facts = case.reactive_facts, config = case.config,
        )
    except Exception as err:
        return CaseResult(
            case.case_id, case.tier, False, [f'execution raised {type(err).__name__}: {err}'],
            guideline_quote = case.guideline_quote,
        )

    fired_full = _collect_fired_rules(out)
    fails = _check_case_assertions(out, fired_full, case.to_dict(), is_longitudinal = False)
    return CaseResult(case.case_id, case.tier, not fails, fails, fired_full, case.guideline_quote, out)

def run_property_checks(engine: ExpertEngine, *, boundary_eps: float = BOUNDARY_EPS) -> list[CaseResult]:
    results: list[CaseResult] = []
    if exists(engine.reactive):
        spec = engine.reactive.spec
        gkeys: list[str] = []
        mprobes: dict[str, float] = {}
        for r in spec.get('rules', []):
            for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
                op = str(c.get('op', 'present')).lower()
                if op == 'ncc':
                    for k in c.get('keys', ()):
                        if k not in gkeys:
                            gkeys.append(k)
                elif op in ('present', *_ABSENT_OPS, 'eq', '=='):
                    if '{' not in c['key'] and c['key'] not in gkeys:
                        gkeys.append(c['key'])
                elif op in _NUM_INEQ_OPS and is_finite_number(c.get('value')):
                    if '{' not in c['key']:
                        mprobes.setdefault(c['key'], float(c['value']))
        for b in spec.get('binds', []):
            for dep in _extract_math_deps(b):
                mprobes.setdefault(dep, 10.)

        tfails: list[str] = []
        fseen: set[str] = set()
        fact_fields = ('facts', 'derived_facts', 'active_rules', 'alerts', 'outputs')
        for gk in gkeys:
            engine.reactive.reset()
            base = engine.reactive.update(assert_facts = [])
            fseen.update(f'reactive:{r}' for r in engine.reactive.assert_fact(gk).get('active_rules', ()))
            s_off = engine.reactive.retract_fact(gk)
            if any(s_off[fn] != base[fn] for fn in fact_fields):
                tfails.append(f'TMS rollback mismatch on {gk!r}')
        engine.reactive.reset()
        results.append(CaseResult('prop:tms_rollback_invariance', 'property', not tfails, tfails, sorted(fseen)))

        if mprobes:
            mfails: list[str] = []
            mfired: set[str] = set()
            meas_fields = ('facts', 'derived_facts', 'derived_measurements', 'active_rules', 'alerts', 'outputs')
            for mk, pv in sorted(mprobes.items()):
                engine.reactive.reset()
                base = engine.reactive.update(assert_facts = [])
                after_set = engine.reactive.set_measurements({mk: pv})
                mfired.update(f'reactive:{r}' for r in after_set.get('active_rules', ()))
                s_off = engine.reactive.retract_measurement(mk)
                if any(s_off[fn] != base[fn] for fn in meas_fields):
                    mfails.append(f'TMS measurement retract mismatch on {mk!r}')
            engine.reactive.reset()
            results.append(CaseResult(
                'prop:tms_measurement_retract_invariance', 'property', not mfails, mfails, sorted(mfired),
            ))

    thresholds: dict[str, set[float]] = {}
    for src, key_name in (
        (engine.hypotheses.kb if exists(engine.hypotheses) else None, 'finding_id'),
        (engine.reactive.spec if exists(engine.reactive) else None, 'key'),
    ):
        if not exists(src):
            continue
        for r in src.get('rules', []):
            for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                if str(c.get('op', 'present')).lower() in _NUM_INEQ_OPS and is_finite_number(c.get('value')):
                    thresholds.setdefault(c[key_name], set()).add(float(c['value']))

    if thresholds:
        sfails: list[str] = []
        fseen = set()
        for mk, vals in sorted(thresholds.items()):
            for thr in sorted(vals):
                for pv in (thr - boundary_eps, thr, thr + boundary_eps):
                    try:
                        fseen.update(_collect_fired_rules(engine.run(measurements = {mk: pv})))
                    except Exception as err:
                        sfails.append(f'boundary probe {mk}={pv} raised {type(err).__name__}: {err}')
        results.append(CaseResult('prop:numeric_boundary_sweep', 'property', not sfails, sfails, sorted(fseen)))
    return results

def load_verification_suite(path: str | Path) -> list[VerificationCase]:
    p = Path(path)
    raw = p.read_text(encoding = 'utf-8')
    data = yaml.safe_load(raw) if p.suffix.lower() in ('.yml', '.yaml') else json.loads(raw)
    items = data.get('cases', data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f'verification suite {p} must contain a list of cases or a dict with "cases"')
    return [VerificationCase.from_dict(item) for item in items]

def save_verification_suite(cases: list[VerificationCase], path: str | Path):
    p = Path(path)
    p.parent.mkdir(parents = True, exist_ok = True)
    payload = dict(cases = [c.to_dict() for c in cases])
    if p.suffix.lower() in ('.yml', '.yaml'):
        text = yaml.safe_dump(payload, sort_keys = False)
    else:
        text = json.dumps(payload, indent = 2)
    p.write_text(text, encoding = 'utf-8')

def verify_expert_kb(
    engine: ExpertEngine, *, golden_cases = None, adversarial_cases = None,
    run_properties: bool = True, require_provenance: bool = False, check_calibration: bool = True,
) -> VerificationReport:
    audit = audit_expert_kb(
        engine, require_provenance = require_provenance, check_calibration = check_calibration,
    )
    prop_res = run_property_checks(engine) if run_properties else []

    def _load_cases(cases) -> list[VerificationCase]:
        if isinstance(cases, (str, Path)):
            return load_verification_suite(cases)
        return list(default(cases, ()))

    adv_res = [evaluate_verification_case(engine, c) for c in _load_cases(adversarial_cases)]
    gold_res = [evaluate_verification_case(engine, c) for c in _load_cases(golden_cases)]

    all_rules = set(audit.stats.get('all_rule_ids', ()))
    fired = {rid for b in (prop_res, adv_res, gold_res) for r in b for rid in r.fired_rules}
    tot = len(all_rules)
    rcov = dict(
        total_rules = tot, fired_count = len(all_rules & fired),
        uncovered_rules = sorted(all_rules - fired),
        coverage_pct = round(100. * len(all_rules & fired) / tot, 1) if tot else 100.,
    )

    failed = (not audit.ok) or any(not r.passed for b in (prop_res, adv_res, gold_res) for r in b)
    if failed:
        status = 'failed'
    elif gold_res:
        status = 'golden_verified'
    elif adv_res or prop_res:
        status = 'self_consistent_only'
    else:
        status = 'unverified'
    return VerificationReport(status, audit, prop_res, adv_res, gold_res, rcov, audit.stats.get('provenance', {}))
