import copy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, NamedTuple

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, ExpertSession, _BRIDGE_FACT_PREFIXES, _DERIVED_MEAS_PREFIXES, _PROFILE_MEAS_KEYS,
    _eval_num_cmp, _iter_keyed, convert_clinical_unit, convert_intervention_quantity, default,
    derive_patient_profile_metrics, eval_math_expr_py, exists, load_kb, load_state_file,
    rate_time_multiplier_per_hour, save_kb, save_state_file, slugify_label,
)
from clinical_calculator_tooluse.expert_harness import LLMBackend, as_llm, parse_structured_output

# constants

SIM_SCHEMA_VERSION = 1
DEFAULT_MAX_SUBSTEP_HOURS = 0.05
DEFAULT_ROUND_DIGITS = 4
DEFAULT_DISPOSITIONS = (
    'icu', 'ccu', 'stepdown', 'ward', 'or',
    'specialty_clinic', 'outpatient_followup', 'discharge_home',
)
SEVERITY_PENALTIES: dict[str, float] = {'warning': 0.15, 'major': 0.75, 'critical': 1.75, 'lethal': 4.0}
SIM_SCENARIOS_KB_PATH = Path(__file__).resolve().parent / 'kbs' / 'sim_scenarios.yml'
_SIM_INTERNAL_PREFIXES = (*_BRIDGE_FACT_PREFIXES, *_DERIVED_MEAS_PREFIXES, *_PROFILE_MEAS_KEYS)
_WINDOW_VAR_RE = re.compile(
    r'^(max_increase|max_decrease|window_delta)_([a-zA-Z0-9_]+)_([0-9]+(?:\.[0-9]+)?)h$'
)

# declarative physiology, pk/pd, lab catalog, intervention & complication specs

def _mods_to_dict(mods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized = []
    for mod in mods:
        entry = {k: copy.deepcopy(v) for k, v in mod.items() if k != 'predicate'}
        pred = mod.get('predicate')
        entry['predicate'] = pred.to_dict() if isinstance(pred, PredicateSpec) else copy.deepcopy(pred or {})
        serialized.append(entry)
    return serialized

def _mods_from_dict(mods: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    deserialized = []
    for mod in (mods or ()):
        entry = copy.deepcopy(dict(mod))
        entry['predicate'] = PredicateSpec.from_dict(mod.get('predicate'))
        deserialized.append(entry)
    return deserialized

def _as_predicate(pred: Any) -> 'PredicateSpec':
    if isinstance(pred, PredicateSpec):
        return pred
    return PredicateSpec.from_dict(pred)

class _SpecMixin:
    _has_predicate = False
    _mod_field = None

    def to_dict(self) -> dict[str, Any]:
        out = copy.deepcopy(asdict(self))
        if self._has_predicate:
            out['predicate'] = self.predicate.to_dict()
        if exists(self._mod_field):
            out[self._mod_field] = _mods_to_dict(getattr(self, self._mod_field))
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None):
        if not exists(d):
            return cls()
        kwargs = copy.deepcopy(dict(d))
        if cls._has_predicate:
            kwargs['predicate'] = PredicateSpec.from_dict(d.get('predicate'))
        if exists(cls._mod_field):
            kwargs[cls._mod_field] = _mods_from_dict(d.get(cls._mod_field))
        return cls(**kwargs)

@dataclass
class OrderCatalogItem(_SpecMixin):
    key: str
    kind: str = 'lab'
    turnaround_hours: float = 0.5
    cost: float = 2.0
    unit: str = ''
    analyte: str = ''
    reveals_vars: list[str] = field(default_factory = list)
    reveals_findings: list[str] = field(default_factory = list)
    reveals_reactive_facts: list[str] = field(default_factory = list)
    reveals_backward_facts: dict[str, Any] = field(default_factory = dict)
    noise_sd: float = 0.0
    artifact_quality: str = 'valid'
    artifact_bias: float = 0.0
    artifact_vars: list[str] = field(default_factory = list)
    artifact_once: bool = True
    requires_series: bool = True
    sample_at: str = 'auto'

    def effective_sample_at(self) -> str:
        if self.sample_at in ('order', 'ready'):
            return self.sample_at
        return 'order' if self.kind == 'lab' else 'ready'

@dataclass
class InterventionSpec(_SpecMixin):
    name: str
    mode: str = 'infusion'
    unit: str = ''
    route: str = 'iv'
    default_rate: float | None = None
    default_dose: float | None = None
    min_effective_rate: float = 0.0
    min_effective_dose: float = 0.0
    typical_range: str = ''
    description: str = ''

@dataclass
class PredicateSpec(_SpecMixin):
    when_flags: list[str] = field(default_factory = list)
    when_not_flags: list[str] = field(default_factory = list)
    when_vars: list[dict[str, Any]] = field(default_factory = list)
    when_active_interventions: list[str] = field(default_factory = list)
    when_not_active_interventions: list[str] = field(default_factory = list)
    when_given_interventions: list[str] = field(default_factory = list)
    when_not_given_interventions: list[str] = field(default_factory = list)
    when_active_boluses: list[str] = field(default_factory = list)
    when_not_active_boluses: list[str] = field(default_factory = list)
    when_observed_findings: list[str] = field(default_factory = list)
    when_not_observed_findings: list[str] = field(default_factory = list)
    when_observed_absent_findings: list[str] = field(default_factory = list)
    when_not_observed_absent_findings: list[str] = field(default_factory = list)
    min_hours: float | None = None
    max_hours: float | None = None

@dataclass
class DriftRule(_SpecMixin):
    _has_predicate = True
    _mod_field = 'rate_modifiers'

    id: str
    var: str
    rate_per_hour: float = 0.0
    target_value: float | None = None
    half_life_hours: float | None = None
    scale_by_var: str | None = None
    scale_by_intervention_rate: str | None = None
    scale_by_bolus_effect: str | None = None
    renal_amplification_cr_threshold: float | None = None
    renal_amplification_factor: float = 1.0
    rate_modifiers: list[dict[str, Any]] = field(default_factory = list)
    predicate: PredicateSpec = field(default_factory = PredicateSpec)

@dataclass
class BolusPKSpec(_SpecMixin):
    _mod_field = 'half_life_modifiers'

    intervention: str
    onset_hours: float = 0.05
    half_life_hours: float = 1.0
    renal_half_life_multiplier: float = 1.0
    renal_cr_threshold: float = 3.0
    half_life_modifiers: list[dict[str, Any]] = field(default_factory = list)
    reference_dose: float = 1.0

@dataclass
class FlagTransitionRule(_SpecMixin):
    _has_predicate = True

    id: str
    flag: str
    value: bool = True
    also_report_finding: str | None = None
    also_report_absent: str | None = None
    also_report_reactive_fact: str | None = None
    also_retract_reactive_fact: str | None = None
    predicate: PredicateSpec = field(default_factory = PredicateSpec)

@dataclass
class ComplicationRule(_SpecMixin):
    _has_predicate = True

    id: str
    name: str
    severity: str = 'critical'
    description: str = ''
    set_flags: list[str] = field(default_factory = list)
    var_deltas: dict[str, float] = field(default_factory = dict)
    causes_death: bool = False
    sustained_hours_required: float = 0.0
    predicate: PredicateSpec = field(default_factory = PredicateSpec)

@dataclass
class ClinicalScenario:
    scenario_id: str
    name: str
    triage_note: str
    patient_profile: dict[str, Any] = field(default_factory = dict)
    initial_latent_vars: dict[str, float] = field(default_factory = dict)
    var_init_sd: dict[str, float] = field(default_factory = dict)
    var_bounds: dict[str, tuple[float, float]] = field(default_factory = dict)
    initial_latent_flags: dict[str, bool] = field(default_factory = dict)
    initial_present_findings: list[str] = field(default_factory = list)
    initial_absent_findings: list[str] = field(default_factory = list)
    initial_observed_vars: list[str] = field(default_factory = list)
    continuous_monitors: list[str] = field(default_factory = list)
    initial_events: dict[str, list[float]] = field(default_factory = dict)
    initial_reactive_facts: list[str] = field(default_factory = list)
    initial_backward_facts: dict[str, Any] = field(default_factory = dict)
    initial_interventions: list[dict[str, Any]] = field(default_factory = list)
    initial_boluses: list[dict[str, Any]] = field(default_factory = list)
    measurement_units: dict[str, str] = field(default_factory = dict)
    derived_vars: list[dict[str, Any]] = field(default_factory = list)
    order_catalog: dict[str, OrderCatalogItem] = field(default_factory = dict)
    intervention_catalog: dict[str, InterventionSpec] = field(default_factory = dict)
    bolus_pk: dict[str, BolusPKSpec] = field(default_factory = dict)
    drift_rules: list[DriftRule] = field(default_factory = list)
    flag_transitions: list[FlagTransitionRule] = field(default_factory = list)
    complications: list[ComplicationRule] = field(default_factory = list)
    stabilized_predicate: PredicateSpec | None = None
    resolved_predicate: PredicateSpec | None = None
    expected_true_diagnoses: list[str] = field(default_factory = list)
    expected_disposition: list[str] = field(default_factory = list)
    valid_dispositions: list[str] = field(default_factory = list)
    essential_workup_orders: list[str] = field(default_factory = list)
    critical_time_targets: dict[str, float] = field(default_factory = dict)
    max_horizon_hours: float = 12.0
    default_substep_hours: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out = copy.deepcopy(asdict(self))
        out['var_bounds'] = {k: list(bounds) for k, bounds in self.var_bounds.items()}

        for field_name in ('order_catalog', 'intervention_catalog', 'bolus_pk'):
            out[field_name] = {k: item.to_dict() for k, item in getattr(self, field_name).items()}
        for field_name in ('drift_rules', 'flag_transitions', 'complications'):
            out[field_name] = [rule.to_dict() for rule in getattr(self, field_name)]
        for field_name in ('stabilized_predicate', 'resolved_predicate'):
            pred = getattr(self, field_name)
            out[field_name] = pred.to_dict() if exists(pred) else None

        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'ClinicalScenario':
        kwargs = copy.deepcopy(dict(d))
        kwargs.setdefault('triage_note', '')

        for field_name in ('initial_latent_vars', 'var_init_sd', 'critical_time_targets'):
            if field_name in kwargs:
                kwargs[field_name] = {k: float(v) for k, v in (kwargs[field_name] or {}).items()}
        if 'var_bounds' in kwargs:
            kwargs['var_bounds'] = {
                k: (float(v[0]), float(v[1])) for k, v in (kwargs['var_bounds'] or {}).items()
            }
        if 'initial_latent_flags' in kwargs:
            kwargs['initial_latent_flags'] = {
                k: bool(v) for k, v in (kwargs['initial_latent_flags'] or {}).items()
            }

        for field_name, sub_cls in (
            ('order_catalog', OrderCatalogItem),
            ('intervention_catalog', InterventionSpec),
            ('bolus_pk', BolusPKSpec),
        ):
            if field_name in kwargs:
                kwargs[field_name] = {k: sub_cls.from_dict(v) for k, v in (kwargs[field_name] or {}).items()}

        for field_name, sub_cls in (
            ('drift_rules', DriftRule),
            ('flag_transitions', FlagTransitionRule),
            ('complications', ComplicationRule),
        ):
            if field_name in kwargs:
                kwargs[field_name] = [sub_cls.from_dict(r) for r in (kwargs[field_name] or ())]

        for field_name in ('stabilized_predicate', 'resolved_predicate'):
            if field_name in kwargs:
                pred = kwargs[field_name]
                kwargs[field_name] = PredicateSpec.from_dict(pred) if exists(pred) else None

        if 'max_horizon_hours' in kwargs:
            kwargs['max_horizon_hours'] = float(kwargs['max_horizon_hours'])
        if 'default_substep_hours' in kwargs and exists(kwargs['default_substep_hours']):
            kwargs['default_substep_hours'] = float(kwargs['default_substep_hours'])

        return cls(**kwargs)

def _profile_dosing_scalars(profile: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not isinstance(profile, dict):
        return None, None
    derived, _ = derive_patient_profile_metrics(profile, {})
    return derived.get('weight_kg'), derived.get('bsa_m2')

def _make_intervention_record(
    name: str,
    *,
    active: bool = False,
    dose: float | None = None,
    rate: float | None = None,
    unit: str = '',
    route: str = 'iv',
    started_at: float = 0.0,
    last_given_at: float = 0.0,
    last_updated_at: float = 0.0,
    stopped_at: float | None = None,
    cumulative_dose: float = 0.0,
    bolus_count: int = 0,
    total_active_hours: float = 0.0,
) -> dict[str, Any]:
    return dict(
        name = name, active = active, dose = dose, rate = rate, unit = unit, route = route,
        started_at = started_at, last_given_at = last_given_at, last_updated_at = last_updated_at,
        stopped_at = stopped_at, cumulative_dose = cumulative_dose, bolus_count = bolus_count,
        total_active_hours = total_active_hours,
    )

# forkable clinical simulator

class ClinicalSimulator:
    _SNAP_COPY = (
        ('alias_map', 'alias_map'), ('finding_to_reactive_facts', 'finding_to_reactive_facts'),
        ('seed', 'seed'), ('enable_noise', 'enable_noise'),
        ('sample_initial_variation', 'sample_initial_variation'),
        ('max_substep_hours', 'max_substep_hours'), ('persist_diagnoses', 'persist_diagnoses'),
        ('t_hours', 't_hours'), ('step_count', 'step_count'), ('specimen_seq', 'specimen_seq'),
        ('status', 'status'), ('disposition', 'disposition'), ('latent_vars', 'latent_vars'),
        ('_initial_latent_vars', 'initial_latent_vars_runtime'), ('latent_flags', 'latent_flags'),
        ('interventions', 'interventions'), ('active_boluses', 'active_boluses'),
        ('intervention_first_time', 'intervention_first_time'),
        ('observed_present', 'observed_present'), ('observed_absent', 'observed_absent'),
        ('observed_series', 'observed_series'), ('observed_events', 'observed_events'),
        ('observed_reactive_facts', 'observed_reactive_facts'),
        ('observed_backward_facts', 'observed_backward_facts'),
        ('pending_orders', 'pending_orders'), ('completed_orders', 'completed_orders'),
        ('artifact_consumed', 'artifact_consumed'), ('complication_timers', 'complication_timers'),
        ('adverse_events', 'adverse_events'), ('total_cost', 'total_cost'),
        ('action_log', 'action_log'), ('trajectory', 'trajectory'),
    )
    _SNAP_DICT_ATTRS = frozenset((
        'alias_map', 'finding_to_reactive_facts', 'latent_vars', '_initial_latent_vars',
        'latent_flags', 'interventions', 'intervention_first_time', 'observed_series',
        'observed_events', 'observed_backward_facts', 'artifact_consumed', 'complication_timers',
    ))
    _SNAP_LIST_ATTRS = frozenset((
        'active_boluses', 'observed_present', 'observed_absent', 'observed_reactive_facts',
        'pending_orders', 'completed_orders', 'adverse_events', 'action_log', 'trajectory',
    ))

    def __init__(
        self,
        scenario: ClinicalScenario,
        *,
        expert_engine: ExpertEngine | None = None,
        alias_map = None,
        finding_to_reactive_facts = None,
        seed: int | None = None,
        enable_noise: bool = False,
        sample_initial_variation: bool = False,
        max_substep_hours: float | None = None,
        persist_diagnoses: bool = True,
    ):
        self.scenario = copy.deepcopy(scenario)
        self.expert_engine = expert_engine
        self.alias_map = dict(default(alias_map, {}))
        self.finding_to_reactive_facts = dict(default(finding_to_reactive_facts, {}))
        self.seed = seed
        self.enable_noise = bool(enable_noise)
        self.sample_initial_variation = bool(sample_initial_variation)
        default_substep = default(scenario.default_substep_hours, DEFAULT_MAX_SUBSTEP_HOURS)
        self.max_substep_hours = max(
            1e-3, float(max_substep_hours if exists(max_substep_hours) else default_substep)
        )
        self.persist_diagnoses = bool(persist_diagnoses)
        self._rng = random.Random(default(seed, 0))

        self.t_hours = 0.0
        self.step_count = 0
        self.specimen_seq = 0
        self.status = 'active'
        self.disposition: str | None = None
        self.total_cost = 0.0

        self.latent_flags = {k: bool(v) for k, v in scenario.initial_latent_flags.items()}
        self.observed_present = list(scenario.initial_present_findings)
        self.observed_absent = list(scenario.initial_absent_findings)
        self.observed_series: dict[str, list[dict[str, Any]]] = {}
        self.observed_events = copy.deepcopy(scenario.initial_events)
        self.observed_reactive_facts = list(scenario.initial_reactive_facts)
        self.observed_backward_facts = copy.deepcopy(scenario.initial_backward_facts)
        self.pending_orders: list[dict[str, Any]] = []
        self.completed_orders: list[str] = []
        self.artifact_consumed: dict[str, bool] = {}

        self.latent_vars: dict[str, float] = {}
        for var_key, base_val in scenario.initial_latent_vars.items():
            val = float(base_val)
            init_sd = float(scenario.var_init_sd.get(var_key, 0.0))
            if self.sample_initial_variation and init_sd > 0.0:
                val += self._rng.gauss(0.0, init_sd)
            self.latent_vars[var_key] = round(self._clamp_var(var_key, val), DEFAULT_ROUND_DIGITS)

        self._recompute_derived_latent_vars()
        self._initial_latent_vars = dict(self.latent_vars)
        self.latent_history: list[tuple[float, dict[str, float]]] = [(0.0, dict(self.latent_vars))]

        self.interventions: dict[str, dict[str, Any]] = {}
        self.active_boluses: list[dict[str, Any]] = []
        self.intervention_first_time: dict[str, float] = {}
        self._init_interventions_and_boluses(scenario)

        self.complication_timers: dict[str, float] = {}
        self.adverse_events: list[dict[str, Any]] = []
        self.fired_complications: set[str] = set()
        self.action_log: list[dict[str, Any]] = []
        self.trajectory: list[dict[str, Any]] = []

        self.expert_session = self._create_expert_session()
        self._init_initial_observations(scenario)
        self._record_trajectory_point(event = 'init')

    def _err(self, message: str) -> dict[str, Any]:
        return dict(error = message, t_hours = self.t_hours)

    def _live_status(self) -> str:
        return 'deceased' if self.status == 'deceased' else 'alive'

    def _init_interventions_and_boluses(self, scenario: ClinicalScenario):
        weight_kg, bsa_m2 = _profile_dosing_scalars(scenario.patient_profile)

        for entry in scenario.initial_interventions:
            name = slugify_label(entry['name'])
            if not name:
                continue

            spec = scenario.intervention_catalog.get(name)
            is_active = bool(entry.get('active', True))
            started_at = float(entry.get('started_at', 0.0))
            stopped_at = None if is_active else float(entry.get('stopped_at', 0.0))
            end_time = 0.0 if is_active else stopped_at
            active_hours = float(entry.get('total_active_hours', max(0.0, end_time - started_at)))

            if exists(entry.get('rate')):
                rate = float(entry['rate'])
            elif exists(spec) and exists(spec.default_rate):
                rate = float(spec.default_rate)
            else:
                rate = None

            dose = float(entry['dose']) if exists(entry.get('dose')) else None
            unit = str(entry.get('unit', spec.unit if exists(spec) else ''))

            if exists(spec) and spec.unit and unit:
                if exists(rate):
                    rate, unit, _ = convert_intervention_quantity(
                        rate, unit, spec.unit, weight_kg = weight_kg, bsa_m2 = bsa_m2
                    )
                elif exists(dose):
                    dose, unit, _ = convert_intervention_quantity(
                        dose, unit, spec.unit, weight_kg = weight_kg, bsa_m2 = bsa_m2
                    )

            default_cum = (
                rate * active_hours * rate_time_multiplier_per_hour(unit)
                if exists(rate) else float(dose or 0.0)
            )
            self.interventions[name] = _make_intervention_record(
                name,
                active = is_active,
                dose = dose,
                rate = rate,
                unit = unit,
                route = str(entry.get('route', spec.route if exists(spec) else 'iv')),
                started_at = started_at,
                last_given_at = float(entry.get('last_given_at', started_at)),
                stopped_at = stopped_at,
                cumulative_dose = float(entry.get('cumulative_dose', default_cum)),
                bolus_count = int(entry.get('bolus_count', 0)),
                total_active_hours = active_hours,
            )
            if bool(entry.get('credit_timeliness', False)):
                self.intervention_first_time[name] = started_at

        for bolus in scenario.initial_boluses:
            bolus_name = slugify_label(bolus['name'])
            if not bolus_name:
                continue

            t_given = float(bolus.get('t_given', 0.0))
            dose = float(bolus.get('dose', 1.0))
            onset, half_life, _ = self._bolus_half_life(bolus_name)
            age = max(0.0, -t_given)

            if onset > 1e-9 and age < onset:
                level = age / onset
                peaked = False
            else:
                level = math.pow(0.5, max(0.0, age - onset) / half_life)
                peaked = True

            if (not peaked) or level > 1e-4:
                self.active_boluses.append(
                    dict(name = bolus_name, dose = dose, t_given = t_given, level = level, peaked = peaked)
                )

            if bool(bolus.get('record_in_mar', False)):
                self.interventions[bolus_name] = _make_intervention_record(
                    bolus_name,
                    dose = dose,
                    unit = str(bolus.get('unit', '')),
                    route = str(bolus.get('route', 'po')),
                    started_at = t_given,
                    last_given_at = t_given,
                    cumulative_dose = dose,
                    bolus_count = 1,
                )

    def _init_initial_observations(self, scenario: ClinicalScenario):
        initial_series: dict[str, list[dict[str, Any]]] = {}
        observed_keys = dict.fromkeys((*scenario.initial_observed_vars, *scenario.continuous_monitors))

        for var_key in observed_keys:
            if var_key not in self.latent_vars:
                continue
            point = self._sample_single_var(
                var_key, t = 0.0, specimen_id = self._next_specimen_id(), apply_artifact = False
            )
            self._append_observed_point(var_key, point)
            initial_series.setdefault(var_key, []).append(point)

        if not exists(self.expert_session):
            return

        if self.interventions:
            self.expert_session.interventions = copy.deepcopy(self.interventions)
            self.expert_session._last_clock_hours = 0.0

        self._sync_expert(
            present = self.observed_present,
            absent = self.observed_absent,
            series = initial_series or None,
            events = self.observed_events or None,
            reactive_facts = self.observed_reactive_facts or None,
            backward_facts = self.observed_backward_facts or None,
            now = 0.0,
        )

    def _map_key(self, key: str) -> str:
        return self.alias_map.get(key, key)

    def _create_expert_session(self) -> ExpertSession | None:
        if not exists(self.expert_engine):
            return None
        expert_units = {
            self._map_key(k): unit
            for k, unit in self.scenario.measurement_units.items()
            if self._map_key(k) in self.expert_engine.units
        }
        return self.expert_engine.start_session(
            session_id = self.scenario.scenario_id,
            persist_diagnoses = self.persist_diagnoses,
            patient_profile = self.scenario.patient_profile,
            measurement_units = expert_units or None,
        )

    def _sync_expert(
        self, *, present = (), absent = (), series = None, events = None,
        reactive_facts = None, retract_reactive_facts = (), backward_facts = None,
        interventions = None, now = None,
    ) -> dict[str, Any] | None:
        if not exists(self.expert_session):
            return None

        mapped_series = None
        if exists(series):
            known_units = self.expert_engine.units
            mapped_series = {}
            for series_key, points in series.items():
                mapped_key = self._map_key(series_key)
                cleaned = (
                    copy.deepcopy(points) if mapped_key in known_units
                    else [{k: v for k, v in pt.items() if k != 'unit'} for pt in points]
                )
                mapped_series.setdefault(mapped_key, []).extend(cleaned)

        mapped_reactive = [self._map_key(r) for r in (reactive_facts or ())]
        mapped_reactive.extend(
            self.finding_to_reactive_facts[f] for f in present if f in self.finding_to_reactive_facts
        )
        mapped_retract = [self._map_key(r) for r in retract_reactive_facts]
        mapped_retract.extend(
            self.finding_to_reactive_facts[f] for f in absent if f in self.finding_to_reactive_facts
        )
        mapped_events = {self._map_key(k): list(v) for k, v in events.items()} if exists(events) else None

        return self.expert_session.update(
            present = [self._map_key(f) for f in present],
            absent = [self._map_key(f) for f in absent],
            series = mapped_series or None,
            events = mapped_events,
            reactive_facts = mapped_reactive or None,
            retract_reactive_facts = mapped_retract,
            backward_facts = backward_facts or None,
            interventions = interventions,
            now = now,
        )

    def check_kb_alignment(self) -> dict[str, Any]:
        if not exists(self.expert_engine):
            return dict(
                coupled = False, matched_symbols = [], unmatched_kb_findings = [],
                unmatched_reactive_keys = [], overlap_ratio = 0.0,
            )

        derived: set[str] = set()
        for temp_spec in (getattr(self.expert_engine, 'temporal', None) or ()):
            if isinstance(temp_spec, dict):
                derived.update(
                    str(temp_spec[k]) for k in ('id', 'assert_fact', 'derive_finding') if temp_spec.get(k)
                )

        world_all: set[str] = {self._map_key(k) for k in (*self.latent_vars, *self.latent_flags)}
        world_all.update(self.finding_to_reactive_facts.values())
        world_all.update(self.observed_reactive_facts)
        for item in self.scenario.order_catalog.values():
            world_all.update(item.reveals_reactive_facts)
        world_all.update(_PROFILE_MEAS_KEYS)
        world_all.update(('height_cm', 'weight_kg'))
        world_all |= derived

        kb_findings: set[str] = set()
        if exists(self.expert_engine.hypotheses):
            hyp_kb = self.expert_engine.hypotheses.kb
            derived.update(str(metric['id']) for metric in hyp_kb.get('computed_metrics', []) if metric.get('id'))

            for finding_id, finding_def in _iter_keyed(hyp_kb.get('findings', {})):
                if isinstance(finding_def, dict) and finding_def.get('derived_only'):
                    derived.add(str(finding_id))
                else:
                    kb_findings.add(str(finding_id))

            for rule in hyp_kb.get('rules', []):
                if rule.get('derive_finding'):
                    derived.add(str(rule['derive_finding']))
                conds = (*(rule.get('conditions') or ()), *(rule.get('any_conditions') or ()))
                kb_findings.update(str(cond['finding_id']) for cond in conds if cond.get('finding_id'))

            kb_findings -= derived
            world_all |= derived

        kb_reactive: set[str] = set()
        if exists(self.expert_engine.reactive):
            reactive_spec = self.expert_engine.reactive.spec
            derived.update(str(b['name']) for b in reactive_spec.get('binds', []) if b.get('name'))

            for rule in reactive_spec.get('rules', []):
                for asserted in (rule.get('assert_facts') or ()):
                    derived.add(asserted if isinstance(asserted, str) else str(asserted['key']))
                conds = (*(rule.get('conditions') or ()), *(rule.get('any_conditions') or ()))
                for cond in conds:
                    key = cond.get('key')
                    if key and not str(key).startswith(_SIM_INTERNAL_PREFIXES):
                        kb_reactive.add(str(key))

            world_all |= derived

        matched = sorted(world_all & kb_findings)
        return dict(
            coupled = True,
            matched_symbols = matched,
            unmatched_kb_findings = sorted(kb_findings - world_all),
            unmatched_reactive_keys = sorted(kb_reactive - world_all),
            overlap_ratio = round(len(matched) / max(1, len(kb_findings)), 4),
        )

    def _next_specimen_id(self) -> str:
        self.specimen_seq += 1
        return f'sp_{self.specimen_seq:04d}'

    def _append_observed_point(self, var_key: str, point: dict[str, Any]):
        buf = self.observed_series.setdefault(var_key, [])
        buf.append(point)
        buf.sort(key = lambda p: float(p.get('t', 0.0)))

    def _clamp_var(self, key: str, val: float) -> float:
        if not math.isfinite(val):
            raise ValueError(f'non-finite physiological value {val!r} for {key!r}')
        if key not in self.scenario.var_bounds:
            return val
        low, high = self.scenario.var_bounds[key]
        return max(low, min(high, val))

    def _recompute_derived_latent_vars(self):
        declared: set[str] = set()

        if self.scenario.derived_vars:
            profile_metrics, _ = derive_patient_profile_metrics(
                self.scenario.patient_profile, self.latent_vars
            )
            env = {**profile_metrics, **self.latent_vars}

            for spec in self.scenario.derived_vars:
                var_id = spec.get('id') or spec.get('name') or spec.get('var')
                if not var_id:
                    continue
                var_id = str(var_id)
                declared.add(var_id)
                val = eval_math_expr_py(spec, env)
                if exists(val):
                    clamped = round(self._clamp_var(var_id, val), DEFAULT_ROUND_DIGITS)
                    self.latent_vars[var_id] = clamped
                    env[var_id] = clamped

        anion_gap_vars = {'sodium', 'chloride', 'bicarbonate', 'anion_gap'}
        if 'anion_gap' not in declared and anion_gap_vars <= set(self.latent_vars):
            raw_gap = self.latent_vars['sodium'] - self.latent_vars['chloride'] - self.latent_vars['bicarbonate']
            self.latent_vars['anion_gap'] = round(self._clamp_var('anion_gap', raw_gap), DEFAULT_ROUND_DIGITS)

    def _bolus_half_life(self, name: str) -> tuple[float, float, float]:
        pk = self.scenario.bolus_pk.get(name)
        if not exists(pk):
            return 0.05, 1.0, 1.0

        onset = max(0.0, float(pk.onset_hours))
        half_life = max(1e-4, float(pk.half_life_hours))
        if self.latent_vars.get('serum_creatinine', 1.0) >= float(pk.renal_cr_threshold):
            half_life *= float(pk.renal_half_life_multiplier)

        for mod in pk.half_life_modifiers:
            if self._eval_predicate(_as_predicate(mod.get('predicate'))):
                half_life *= float(mod.get('factor', 1.0))

        ref_dose = float(pk.reference_dose) if float(pk.reference_dose) > 0.0 else 1.0
        return onset, max(1e-4, half_life), ref_dose

    def _bolus_effect_strength(self, name: str) -> float:
        bolus_name = slugify_label(name)
        matching = [b for b in self.active_boluses if b['name'] == bolus_name]
        if not matching:
            return 0.0
        _, _, ref_dose = self._bolus_half_life(bolus_name)
        return sum((float(b.get('dose', ref_dose)) / ref_dose) * float(b.get('level', 0.0)) for b in matching)

    def _advance_bolus_compartments(self, t0: float, t1: float) -> dict[str, float]:
        dt = t1 - t0
        if dt <= 1e-12:
            return {}

        ln2 = math.log(2.0)
        mean_by_name: dict[str, float] = {}

        for bolus in self.active_boluses:
            name = bolus['name']
            t_given = float(bolus['t_given'])
            if t1 <= t_given:
                continue

            onset, half_life, ref_dose = self._bolus_half_life(name)
            dose_scale = float(bolus.get('dose', ref_dose)) / ref_dose
            t_peak = t_given + onset
            level = float(bolus.get('level', 0.0))
            peaked = bool(bolus.get('peaked', False))
            area = 0.0

            if not peaked and onset > 1e-9:
                ramp_start = max(t0, t_given)
                ramp_end = min(t1, t_peak)
                if ramp_end > ramp_start:
                    next_level = min(1.0, max(level, (ramp_end - t_given) / onset))
                    area += 0.5 * (level + next_level) * (ramp_end - ramp_start)
                    level = next_level
                if t1 >= t_peak - 1e-9:
                    level = 1.0
                    peaked = True
            elif not peaked:
                level = 1.0
                peaked = True

            decay_start = max(t0, t_peak)
            if peaked and t1 > decay_start:
                decay_factor = math.pow(0.5, (t1 - decay_start) / half_life)
                area += level * (half_life / ln2) * (1.0 - decay_factor)
                level *= decay_factor

            bolus['level'] = level
            bolus['peaked'] = peaked
            mean_by_name[name] = mean_by_name.get(name, 0.0) + dose_scale * (area / dt)

        return mean_by_name

    def _is_intervention_active(self, name: str) -> bool:
        return bool(self.interventions.get(slugify_label(name), {}).get('active', False))

    def _eval_predicate(self, p: PredicateSpec) -> bool:
        if exists(p.min_hours) and self.t_hours < float(p.min_hours) - 1e-9:
            return False
        if exists(p.max_hours) and self.t_hours > float(p.max_hours) + 1e-9:
            return False

        if (
            not all(self.latent_flags.get(f, False) for f in p.when_flags)
            or any(self.latent_flags.get(f, False) for f in p.when_not_flags)
        ):
            return False

        if (
            not all(f in self.observed_present for f in p.when_observed_findings)
            or any(f in self.observed_present for f in p.when_not_observed_findings)
        ):
            return False

        if (
            not all(f in self.observed_absent for f in p.when_observed_absent_findings)
            or any(f in self.observed_absent for f in p.when_not_observed_absent_findings)
        ):
            return False

        for cond in p.when_vars:
            val = self._lookup_eval_var(cond['var'])
            if not exists(val) or not _eval_num_cmp(str(cond.get('op', 'gte')), val, float(cond['value'])):
                return False

        if (
            not all(self._is_intervention_active(n) for n in p.when_active_interventions)
            or any(self._is_intervention_active(n) for n in p.when_not_active_interventions)
        ):
            return False

        if (
            not all(slugify_label(n) in self.interventions for n in p.when_given_interventions)
            or any(slugify_label(n) in self.interventions for n in p.when_not_given_interventions)
        ):
            return False

        return (
            all(self._bolus_effect_strength(n) > 0.05 for n in p.when_active_boluses)
            and not any(self._bolus_effect_strength(n) > 0.05 for n in p.when_not_active_boluses)
        )

    def _eval_window_var(self, window_op: str, var_key: str, window_hours: float) -> float:
        cutoff = self.t_hours - window_hours
        points = [(float(t), float(state[var_key])) for t, state in self.latent_history if var_key in state]
        if not points or points[-1][0] < self.t_hours - 1e-9:
            points.append((self.t_hours, float(self.latent_vars[var_key])))

        in_window = [(t, v) for t, v in points if t >= cutoff - 1e-9]
        before_window = [(t, v) for t, v in points if t < cutoff - 1e-9]

        values: list[float] = []
        if before_window and in_window:
            t_prev, v_prev = before_window[-1]
            t_first, v_first = in_window[0]
            span = t_first - t_prev
            if t_first > cutoff + 1e-9 and span > 1e-12:
                values.append(v_prev + ((cutoff - t_prev) / span) * (v_first - v_prev))

        values.extend(v for _, v in in_window)
        if len(values) < 2:
            return 0.0
        if window_op == 'window_delta':
            return values[-1] - values[0]

        ref = values[0]
        best = 0.0
        for val in values[1:]:
            if window_op == 'max_increase':
                best = max(best, val - ref)
                ref = min(ref, val)
            else:
                best = max(best, ref - val)
                ref = max(ref, val)
        return best

    def _lookup_eval_var(self, key: str) -> float | None:
        if key in self.latent_vars:
            return float(self.latent_vars[key])
        if key.startswith('cumulative_'):
            return float(self.interventions.get(key[11:], {}).get('cumulative_dose', 0.0))
        if key.startswith('rate_'):
            record = self.interventions.get(key[5:], {})
            return float(record.get('rate', 0.0) or 0.0) if record.get('active') else 0.0
        if key.startswith('hours_on_'):
            return float(self.interventions.get(key[9:], {}).get('total_active_hours', 0.0))
        if key.startswith('hours_since_'):
            event_name = key[12:]
            record = self.interventions.get(event_name)
            if exists(record) and exists(record.get('last_given_at')):
                return max(0.0, self.t_hours - float(record['last_given_at']))
            events = self.observed_events.get(event_name)
            return max(0.0, self.t_hours - float(events[-1])) if events else None
        if key.startswith('bolus_effect_'):
            return self._bolus_effect_strength(key[13:])
        if key.startswith('delta_from_start_'):
            var_key = key[17:]
            if var_key in self.latent_vars and var_key in self._initial_latent_vars:
                return float(self.latent_vars[var_key]) - float(self._initial_latent_vars[var_key])
            return None

        match = _WINDOW_VAR_RE.match(key)
        if exists(match) and match.group(2) in self.latent_vars:
            return self._eval_window_var(match.group(1), match.group(2), float(match.group(3)))
        return None

    def _sample_single_var(
        self, var_key: str, *, t: float, specimen_id: str,
        catalog_item: OrderCatalogItem | None = None, apply_artifact: bool = False,
        requested_unit: str | None = None,
    ) -> dict[str, Any]:
        value = float(self.latent_vars[var_key])
        quality = 'valid'

        if apply_artifact and exists(catalog_item) and catalog_item.artifact_quality != 'valid':
            if var_key in (catalog_item.artifact_vars or catalog_item.reveals_vars):
                quality = catalog_item.artifact_quality
                value += float(catalog_item.artifact_bias)

        if self.enable_noise and exists(catalog_item) and catalog_item.noise_sd > 0.0:
            value += self._rng.gauss(0.0, float(catalog_item.noise_sd))

        canonical_unit = self.scenario.measurement_units.get(var_key, '')
        catalog_unit = catalog_item.unit if exists(catalog_item) and catalog_item.unit else ''
        out_unit = requested_unit or catalog_unit or canonical_unit
        analyte = catalog_item.analyte if exists(catalog_item) and catalog_item.analyte else ''

        if out_unit and canonical_unit and out_unit != canonical_unit and analyte:
            value = convert_clinical_unit(value, canonical_unit, out_unit, analyte = analyte)

        point: dict[str, Any] = dict(
            t = round(t, DEFAULT_ROUND_DIGITS),
            value = round(value, DEFAULT_ROUND_DIGITS),
            quality = quality,
            specimen_id = specimen_id,
        )
        if out_unit:
            point['unit'] = out_unit
        return point

    def _integrate_substep(self, sub_dt: float):
        t0 = self.t_hours
        t1 = self.t_hours + sub_dt
        pre_comp_active = {
            comp.id: self._eval_predicate(comp.predicate)
            for comp in self.scenario.complications
            if comp.id not in self.fired_complications
        }

        for record in self.interventions.values():
            if not record.get('active'):
                continue
            record['total_active_hours'] = float(record.get('total_active_hours', 0.0)) + sub_dt
            rate = record.get('rate')
            if exists(rate) and math.isfinite(float(rate)):
                unit_scale = rate_time_multiplier_per_hour(str(record.get('unit', '')))
                record['cumulative_dose'] = (
                    float(record.get('cumulative_dose', 0.0)) + float(rate) * sub_dt * unit_scale
                )
            record['last_updated_at'] = round(t1, DEFAULT_ROUND_DIGITS)

        bolus_means = self._advance_bolus_compartments(t0, t1)
        creatinine = self.latent_vars.get('serum_creatinine', 1.0)
        deltas: dict[str, float] = {}

        for rule in self.scenario.drift_rules:
            if rule.var not in self.latent_vars or not self._eval_predicate(rule.predicate):
                continue

            if exists(rule.target_value) and exists(rule.half_life_hours) and float(rule.half_life_hours) > 0:
                gap = float(rule.target_value) - self.latent_vars[rule.var]
                delta = gap * (1.0 - math.pow(0.5, sub_dt / float(rule.half_life_hours)))
            else:
                rate = float(rule.rate_per_hour)
                if exists(rule.scale_by_var):
                    rate *= float(default(self._lookup_eval_var(rule.scale_by_var), 0.0))
                if exists(rule.scale_by_intervention_rate):
                    record = self.interventions.get(slugify_label(rule.scale_by_intervention_rate), {})
                    rate *= float(record.get('rate', 0.0) or 0.0) if record.get('active') else 0.0
                if exists(rule.scale_by_bolus_effect):
                    rate *= bolus_means.get(slugify_label(rule.scale_by_bolus_effect), 0.0)
                if (
                    exists(rule.renal_amplification_cr_threshold)
                    and creatinine >= float(rule.renal_amplification_cr_threshold)
                ):
                    rate *= float(rule.renal_amplification_factor)
                for mod in rule.rate_modifiers:
                    if self._eval_predicate(_as_predicate(mod.get('predicate'))):
                        rate *= float(mod.get('factor', 1.0))
                delta = rate * sub_dt

            deltas[rule.var] = deltas.get(rule.var, 0.0) + delta

        for var_key, delta in deltas.items():
            updated = self._clamp_var(var_key, self.latent_vars[var_key] + delta)
            self.latent_vars[var_key] = round(updated, DEFAULT_ROUND_DIGITS)

        self._recompute_derived_latent_vars()
        self.t_hours = round(t1, DEFAULT_ROUND_DIGITS)
        self.latent_history.append((self.t_hours, dict(self.latent_vars)))

        new_present, new_absent, new_reactive, retracted_reactive = self._apply_flag_transitions()
        self._evaluate_complications(sub_dt, pre_comp_true = pre_comp_active)
        self._prune_boluses_and_update_status()
        return new_present, new_absent, new_reactive, retracted_reactive

    def _apply_flag_transitions(self):
        new_present: list[str] = []
        new_absent: list[str] = []
        new_reactive: list[str] = []
        retracted_reactive: list[str] = []

        for rule in self.scenario.flag_transitions:
            if not self._eval_predicate(rule.predicate):
                continue
            self.latent_flags[rule.flag] = bool(rule.value)

            finding = rule.also_report_finding
            if exists(finding) and finding not in self.observed_present:
                if finding in self.observed_absent:
                    self.observed_absent.remove(finding)
                self.observed_present.append(finding)
                new_present.append(finding)

            absent_finding = rule.also_report_absent
            if exists(absent_finding) and absent_finding not in self.observed_absent:
                if absent_finding in self.observed_present:
                    self.observed_present.remove(absent_finding)
                self.observed_absent.append(absent_finding)
                new_absent.append(absent_finding)

            fact = rule.also_report_reactive_fact
            if exists(fact) and fact not in self.observed_reactive_facts:
                self.observed_reactive_facts.append(fact)
                new_reactive.append(fact)

            retract_fact = rule.also_retract_reactive_fact
            if exists(retract_fact) and retract_fact in self.observed_reactive_facts:
                self.observed_reactive_facts.remove(retract_fact)
                retracted_reactive.append(retract_fact)

        return new_present, new_absent, new_reactive, retracted_reactive

    def _evaluate_complications(self, sub_dt: float, *, instant_only: bool = False, pre_comp_true = None):
        changed = False

        for comp in self.scenario.complications:
            if comp.id in self.fired_complications:
                continue
            if instant_only and float(comp.sustained_hours_required) > 1e-9:
                continue

            if self._eval_predicate(comp.predicate):
                was_active = pre_comp_true.get(comp.id, True) if exists(pre_comp_true) else True
                elapsed = sub_dt if was_active else 0.5 * sub_dt
                self.complication_timers[comp.id] = self.complication_timers.get(comp.id, 0.0) + elapsed

                if self.complication_timers[comp.id] + 1e-9 >= float(comp.sustained_hours_required):
                    self.fired_complications.add(comp.id)
                    for flag in comp.set_flags:
                        self.latent_flags[flag] = True
                    for var_key, delta in comp.var_deltas.items():
                        if var_key in self.latent_vars:
                            updated = self._clamp_var(var_key, self.latent_vars[var_key] + float(delta))
                            self.latent_vars[var_key] = round(updated, DEFAULT_ROUND_DIGITS)
                            changed = True

                    self.adverse_events.append(dict(
                        id = comp.id, name = comp.name, severity = comp.severity,
                        t_hours = self.t_hours, description = comp.description,
                        causes_death = comp.causes_death,
                    ))
                    if comp.causes_death:
                        self.status = 'deceased'
            elif not instant_only:
                self.complication_timers[comp.id] = 0.0

        if changed:
            self._recompute_derived_latent_vars()
            if self.latent_history and abs(self.latent_history[-1][0] - self.t_hours) <= 1e-9:
                self.latent_history[-1] = (self.t_hours, dict(self.latent_vars))
            else:
                self.latent_history.append((self.t_hours, dict(self.latent_vars)))

    def _prune_boluses_and_update_status(self):
        self.active_boluses = [
            b for b in self.active_boluses
            if (not b.get('peaked', False)) or float(b.get('level', 0.0)) > 1e-4
        ]
        if self.status == 'deceased':
            return

        resolved_pred = self.scenario.resolved_predicate
        stabilized_pred = self.scenario.stabilized_predicate
        if exists(resolved_pred) and self._eval_predicate(resolved_pred):
            self.status = 'resolved'
        elif exists(stabilized_pred) and self._eval_predicate(stabilized_pred):
            self.status = 'stabilized'
        else:
            self.status = 'active'

    def _capture_order(self, catalog_item: OrderCatalogItem, t: float, unit: str | None):
        base_id = self._next_specimen_id()
        artifact_available = (
            (not catalog_item.artifact_once)
            or (not self.artifact_consumed.get(catalog_item.key, False))
        )
        apply_artifact = catalog_item.artifact_quality != 'valid' and artifact_available
        if apply_artifact:
            self.artifact_consumed[catalog_item.key] = True

        latent_keys = [var_key for var_key in catalog_item.reveals_vars if var_key in self.latent_vars]
        values = {
            var_key: self._sample_single_var(
                var_key, t = t,
                specimen_id = f'{base_id}:{var_key}' if len(latent_keys) > 1 else base_id,
                catalog_item = catalog_item, apply_artifact = apply_artifact, requested_unit = unit,
            )
            for var_key in latent_keys
        }
        findings = {
            finding_id: ('present' if bool(self.latent_flags.get(finding_id, False)) else 'absent')
            for finding_id in catalog_item.reveals_findings
        }
        reactive_facts = [
            fact_key for fact_key in catalog_item.reveals_reactive_facts
            if fact_key not in self.latent_flags or self.latent_flags[fact_key]
        ]
        return values, findings, reactive_facts, copy.deepcopy(catalog_item.reveals_backward_facts)

    def _materialize_due_orders(self):
        due_orders: list[dict[str, Any]] = []
        still_pending: list[dict[str, Any]] = []
        new_series: dict[str, list[dict[str, Any]]] = {}
        new_present: list[str] = []
        new_absent: list[str] = []
        new_reactive: list[str] = []
        new_backward: dict[str, Any] = {}

        for order in self.pending_orders:
            if float(order['ready_at']) > self.t_hours + 1e-9:
                still_pending.append(order)
                continue

            catalog_item = self.scenario.order_catalog.get(order['order_key'])
            if exists(order.get('captured_values')) or exists(order.get('captured_findings')):
                values = copy.deepcopy(order.get('captured_values') or {})
                findings = dict(order.get('captured_findings') or {})
                reactive_facts = list(order.get('captured_reactive_facts') or ())
                backward_facts = copy.deepcopy(dict(order.get('captured_backward_facts') or {}))
            elif exists(catalog_item):
                sample_t = float(order['ready_at'] if order.get('sample_at') == 'ready' else order['ordered_at'])
                values, findings, reactive_facts, backward_facts = self._capture_order(
                    catalog_item, sample_t, order.get('unit')
                )
            else:
                values = {}
                findings = {}
                reactive_facts = []
                backward_facts = {}

            for var_key, point in values.items():
                self._append_observed_point(var_key, point)
                new_series.setdefault(var_key, []).append(point)

            for finding_id, polarity in findings.items():
                if polarity == 'present':
                    target_list = self.observed_present
                    opposite_list = self.observed_absent
                    added_list = new_present
                else:
                    target_list = self.observed_absent
                    opposite_list = self.observed_present
                    added_list = new_absent

                if finding_id in opposite_list:
                    opposite_list.remove(finding_id)
                if finding_id not in target_list:
                    target_list.append(finding_id)
                added_list.append(finding_id)

            for fact_key in reactive_facts:
                if fact_key not in self.observed_reactive_facts:
                    self.observed_reactive_facts.append(fact_key)
                if fact_key not in new_reactive:
                    new_reactive.append(fact_key)

            if backward_facts:
                self.observed_backward_facts.update(backward_facts)
                new_backward.update(backward_facts)

            result: dict[str, Any] = dict(
                order_key = order['order_key'], ordered_at = order['ordered_at'],
                ready_at = order['ready_at'], kind = order['kind'], values = values, findings = findings,
            )
            if reactive_facts:
                result['reactive_facts'] = reactive_facts
            if backward_facts:
                result['backward_facts'] = backward_facts

            due_orders.append(result)
            if order['order_key'] not in self.completed_orders:
                self.completed_orders.append(order['order_key'])

        self.pending_orders = still_pending
        return due_orders, new_series, new_present, new_absent, new_reactive, new_backward

    def _record_trajectory_point(self, event: str):
        active_dx = (
            list(self.expert_session.last_result.get('active_diagnoses', ()))
            if exists(self.expert_session) else []
        )
        self.trajectory.append(dict(
            step = self.step_count, t_hours = self.t_hours, event = event, status = self.status,
            latent_vars = copy.deepcopy(self.latent_vars),
            active_interventions = sorted(k for k, v in self.interventions.items() if v.get('active')),
            adverse_events = [ae['id'] for ae in self.adverse_events],
            active_diagnoses = active_dx,
        ))

    def _compact_expert(self, out: dict[str, Any] | None) -> dict[str, Any] | None:
        if not exists(out):
            return None
        reactive = out.get('reactive') or {}
        goal_findings = (out.get('backward') or {}).get('goal_findings', {})
        hyp_recs = list((out.get('hypotheses') or {}).get('recommended_measurements', ()))
        rx_recs = list(out.get('missing_reactive_measurements', ()))
        return dict(
            active_diagnoses = list(out.get('active_diagnoses', ())),
            persisted_diagnoses = list(out.get('persisted_diagnoses', ())),
            resolved_diagnoses = list(out.get('resolved_diagnoses', ())),
            retracted_diagnoses = list(out.get('retracted_diagnoses', ())),
            alerts = list(reactive.get('alerts', ())),
            suppressed_rules = list(reactive.get('suppressed_rules', ())),
            outputs = {k: v['value'] for k, v in reactive.get('outputs', {}).items()},
            backward = {k: vals[0]['value'] for k, vals in goal_findings.items() if vals},
            recommended_measurements = hyp_recs + rx_recs,
            recommended_reactive_facts = list(out.get('missing_reactive_facts', ())),
        )

    def advance_time(self, dt_hours: float) -> dict[str, Any]:
        dt = float(dt_hours)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f'dt_hours must be finite and >= 0, got {dt!r}')

        self.step_count += 1
        target_t = round(self.t_hours + dt, DEFAULT_ROUND_DIGITS)

        all_series: dict[str, list[dict[str, Any]]] = {}
        finding_polarity: dict[str, bool] = {}
        reactive_polarity: dict[str, bool] = {}
        all_backward: dict[str, Any] = {}
        all_due: list[dict[str, Any]] = []

        def _collect_due():
            due, series, due_present, due_absent, due_reactive, due_backward = (
                self._materialize_due_orders()
            )
            all_due.extend(due)
            all_backward.update(due_backward)
            for series_key, points in series.items():
                all_series.setdefault(series_key, []).extend(points)
            for finding in due_present:
                finding_polarity[finding] = True
            for finding in due_absent:
                finding_polarity[finding] = False
            for fact in due_reactive:
                reactive_polarity[fact] = True

        remaining = dt
        while remaining > 1e-9 and self.status != 'deceased':
            pending_gaps = [
                float(pending['ready_at']) - self.t_hours
                for pending in self.pending_orders
                if float(pending['ready_at']) - self.t_hours > 1e-9
            ]
            substep_dt = min(remaining, self.max_substep_hours, *pending_gaps)
            new_present, new_absent, new_reactive, retracted_reactive = (
                self._integrate_substep(substep_dt)
            )

            for finding in new_present:
                finding_polarity[finding] = True
            for finding in new_absent:
                finding_polarity[finding] = False
            for fact in new_reactive:
                reactive_polarity[fact] = True
            for fact in retracted_reactive:
                reactive_polarity[fact] = False

            _collect_due()
            remaining = max(0.0, target_t - self.t_hours)

        if dt == 0.0:
            _collect_due()

        if dt > 0.0:
            for monitor_key in self.scenario.continuous_monitors:
                if monitor_key not in self.latent_vars:
                    continue
                point = self._sample_single_var(
                    monitor_key, t = self.t_hours, specimen_id = self._next_specimen_id(), apply_artifact = False
                )
                self._append_observed_point(monitor_key, point)
                all_series.setdefault(monitor_key, []).append(point)

        expert_out = self._sync_expert(
            present = [f for f, is_pos in finding_polarity.items() if is_pos],
            absent = [f for f, is_pos in finding_polarity.items() if not is_pos],
            series = all_series or None,
            reactive_facts = [r for r, is_pos in reactive_polarity.items() if is_pos] or None,
            retract_reactive_facts = [r for r, is_pos in reactive_polarity.items() if not is_pos],
            backward_facts = all_backward or None,
            now = self.t_hours,
        )
        self._record_trajectory_point(event = f'advance_time({dt}h)')

        return dict(
            t_hours = self.t_hours, status = self._live_status(), results_returned = all_due,
            pending_orders = len(self.pending_orders), adverse_events = list(self.adverse_events),
            expert = self._compact_expert(expert_out),
        )

    def _step_order(self, action: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        raw_key = action.get('key', action.get('order_key', action.get('lab_key', '')))
        order_key = str(raw_key).strip()
        catalog_item = self.scenario.order_catalog.get(order_key)

        if not exists(catalog_item):
            valid_keys = sorted(self.scenario.order_catalog)
            return self._err(f'unknown order key {order_key!r}; valid catalog orders: {valid_keys}')

        turnaround = float(catalog_item.turnaround_hours)
        cost = float(catalog_item.cost)
        sample_at = catalog_item.effective_sample_at()
        self.total_cost += cost

        order: dict[str, Any] = dict(
            order_key = order_key, kind = catalog_item.kind, ordered_at = self.t_hours,
            ready_at = round(self.t_hours + turnaround, DEFAULT_ROUND_DIGITS),
            unit = action.get('unit'), sample_at = sample_at,
        )
        if sample_at == 'order':
            captured_vals, captured_findings, captured_reactive, captured_backward = (
                self._capture_order(catalog_item, self.t_hours, action.get('unit'))
            )
            order.update(
                captured_values = captured_vals, captured_findings = captured_findings,
                captured_reactive_facts = captured_reactive, captured_backward_facts = captured_backward,
            )

        self.pending_orders.append(order)

        if turnaround <= 1e-9:
            due, series, due_present, due_absent, due_reactive, due_backward = (
                self._materialize_due_orders()
            )
            expert_out = self._sync_expert(
                present = due_present, absent = due_absent, series = series or None,
                reactive_facts = due_reactive or None, backward_facts = due_backward or None,
                now = self.t_hours,
            )
            self._record_trajectory_point(event = f'order:{order_key}')
            return dict(
                order_key = order_key, status = 'completed', cost = cost, t_hours = self.t_hours,
                results = due, expert = self._compact_expert(expert_out),
            )

        self._record_trajectory_point(event = f'order_pending:{order_key}')
        return dict(
            order_key = order_key, status = 'pending', cost = cost, ready_at = order['ready_at'],
            turnaround_hours = turnaround, t_hours = self.t_hours,
        )

    def _step_intervention(self, act: str, action: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        name = slugify_label(action.get('name', ''))
        if not name:
            return self._err('intervention missing "name"')
        if name in self.scenario.initial_events:
            return self._err(
                f'intervention name {name!r} conflicts with a clinical timeline event and cannot be administered'
            )
        if self.scenario.intervention_catalog and name not in self.scenario.intervention_catalog:
            valid_names = sorted(self.scenario.intervention_catalog)
            return self._err(f'unknown intervention {name!r}; valid catalog interventions: {valid_names}')

        sub_action_map = dict(
            start_intervention = 'start', adjust_intervention = 'adjust',
            stop_intervention = 'stop', give_bolus = 'bolus',
        )
        sub_action = sub_action_map[act]
        spec = self.scenario.intervention_catalog.get(name)
        weight_kg, bsa_m2 = _profile_dosing_scalars(self.scenario.patient_profile)

        unit = str(action.get('unit', '')).strip()
        route = str(action.get('route', '')).strip()
        rate: float | None = None
        dose: float | None = None

        for label in ('rate', 'dose'):
            raw_val = action.get(label)
            if not exists(raw_val):
                continue
            try:
                parsed = float(raw_val)
            except (TypeError, ValueError):
                return self._err(f'non-numeric {label} {raw_val!r} for {name!r}')
            if not math.isfinite(parsed) or parsed <= 0.0:
                return self._err(f'{label} must be finite and > 0 for {name!r}, got {parsed!r}')
            if label == 'rate':
                rate = parsed
            else:
                dose = parsed

        if exists(spec) and spec.unit:
            if not unit:
                unit = spec.unit
            elif exists(rate) or exists(dose):
                qty = rate if exists(rate) else dose
                converted, unit, unit_ok = convert_intervention_quantity(
                    qty, unit, spec.unit, weight_kg = weight_kg, bsa_m2 = bsa_m2
                )
                if not unit_ok:
                    return self._err(
                        f'incompatible unit {unit!r} for {name!r}; '
                        f'expected {spec.unit!r} (or convertible equivalent)'
                    )
                if exists(rate):
                    rate = converted
                else:
                    dose = converted

        record = self.interventions.get(name)
        if sub_action == 'stop' and (not exists(record) or not record.get('active')):
            return dict(
                warning = f'intervention {name!r} was not active',
                t_hours = self.t_hours,
                status = 'alive',
            )

        if sub_action == 'adjust':
            if not exists(record) or not record.get('active'):
                return self._err(
                    f'cannot adjust inactive/unstarted intervention {name!r}; use start_intervention first'
                )
            if not exists(rate):
                return self._err(f'adjust_intervention for {name!r} requires positive "rate"')
        elif sub_action == 'start' and not exists(rate) and not exists(dose):
            if exists(spec) and exists(spec.default_rate):
                rate = float(spec.default_rate)
            elif exists(spec) and exists(spec.default_dose):
                dose = float(spec.default_dose)
            else:
                return self._err(f'start_intervention for {name!r} requires positive "rate" or "dose"')
        elif sub_action == 'bolus' and not exists(dose):
            dose = float(spec.default_dose) if exists(spec) and exists(spec.default_dose) else 1.0

        if not exists(record):
            record = _make_intervention_record(
                name,
                unit = unit or (spec.unit if exists(spec) else ''),
                route = route or (spec.route if exists(spec) else 'iv'),
                started_at = self.t_hours,
                last_given_at = self.t_hours,
                last_updated_at = self.t_hours,
            )
            self.interventions[name] = record
        else:
            if unit:
                record['unit'] = unit
            if route:
                record['route'] = route

        meets_effective = True
        if exists(spec):
            if sub_action in ('start', 'adjust') and exists(rate) and spec.min_effective_rate > 0.0:
                meets_effective = float(rate) >= float(spec.min_effective_rate) - 1e-9
            elif sub_action == 'bolus' and exists(dose) and spec.min_effective_dose > 0.0:
                meets_effective = float(dose) >= float(spec.min_effective_dose) - 1e-9

        if name not in self.intervention_first_time and sub_action != 'stop' and meets_effective:
            self.intervention_first_time[name] = self.t_hours

        if sub_action == 'bolus':
            dose_val = float(dose)
            record['dose'] = dose_val
            record['cumulative_dose'] = round(float(record['cumulative_dose']) + dose_val, DEFAULT_ROUND_DIGITS)
            record['bolus_count'] = int(record['bolus_count']) + 1
            record['last_given_at'] = self.t_hours
            record['last_updated_at'] = self.t_hours
            onset = self._bolus_half_life(name)[0]
            self.active_boluses.append(dict(
                name = name, dose = dose_val, t_given = self.t_hours,
                level = 1.0 if onset <= 1e-9 else 0.0, peaked = onset <= 1e-9,
            ))
        elif sub_action in ('start', 'adjust'):
            if not record['active']:
                record['started_at'] = self.t_hours
            record['active'] = True
            record['stopped_at'] = None
            record['last_given_at'] = self.t_hours
            record['last_updated_at'] = self.t_hours
            if exists(rate):
                record['rate'] = rate
            if exists(dose):
                record['dose'] = dose
                if sub_action == 'start' and not exists(rate):
                    updated_cum = float(record['cumulative_dose']) + dose
                    record['cumulative_dose'] = round(updated_cum, DEFAULT_ROUND_DIGITS)
        else:
            record['active'] = False
            record['rate'] = 0.0
            record['stopped_at'] = self.t_hours
            record['last_updated_at'] = self.t_hours

        event_key = f'{name}_stopped' if sub_action == 'stop' else name
        self.observed_events.setdefault(event_key, []).append(self.t_hours)

        new_present, new_absent, new_reactive, retracted_reactive = self._apply_flag_transitions()
        self._evaluate_complications(0.0, instant_only = True)
        self._prune_boluses_and_update_status()

        intervention_event: dict[str, Any] = dict(
            name = name, action = sub_action, unit = record['unit'],
            route = record['route'], at_time = self.t_hours,
        )
        if exists(dose):
            intervention_event['dose'] = float(dose)
        if sub_action != 'bolus' and exists(rate):
            intervention_event['rate'] = float(rate)

        expert_out = self._sync_expert(
            present = new_present, absent = new_absent, reactive_facts = new_reactive or None,
            retract_reactive_facts = retracted_reactive, interventions = [intervention_event],
            events = {event_key: [self.t_hours]}, now = self.t_hours,
        )
        self._record_trajectory_point(event = f'{sub_action}:{name}')

        return dict(
            intervention = copy.deepcopy(record), t_hours = self.t_hours, status = self._live_status(),
            adverse_events = list(self.adverse_events), expert = self._compact_expert(expert_out),
        )

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        act = str(action.get('action', '')).strip().lower()
        self.action_log.append(dict(t_hours = self.t_hours, action = copy.deepcopy(action)))

        if self.status == 'deceased' and act != 'consult_expert':
            return dict(
                error = 'patient is deceased; clinical actions cannot proceed',
                t_hours = self.t_hours, status = 'deceased',
            )

        if act == 'advance_time':
            try:
                if exists(action.get('dt_days')):
                    dt = float(action['dt_days']) * 24.0
                elif exists(action.get('dt_minutes')):
                    dt = float(action['dt_minutes']) / 60.0
                else:
                    dt = float(action.get('dt_hours', 0.5))
            except (TypeError, ValueError):
                return self._err(f'invalid time delta: {action!r}')
            if not math.isfinite(dt) or dt < 0.0:
                return self._err(f'dt_hours must be finite and >= 0, got {dt!r}')
            return self.advance_time(dt)

        if act in ('order_lab', 'order_imaging', 'exam_or_history', 'order_test'):
            return self._step_order(action)
        if act in ('start_intervention', 'adjust_intervention', 'stop_intervention', 'give_bolus'):
            return self._step_intervention(act, action)

        if act == 'retract_specimen':
            self.step_count += 1
            specimen_id = str(action.get('specimen_id', '')).strip()
            for series_key in list(self.observed_series):
                self.observed_series[series_key] = [
                    pt for pt in self.observed_series[series_key] if pt.get('specimen_id') != specimen_id
                ]
            expert_out = self.expert_session.retract_specimen(specimen_id) if exists(self.expert_session) else None
            self._record_trajectory_point(event = f'retract_specimen:{specimen_id}')
            return dict(
                retracted_specimen = specimen_id,
                t_hours = self.t_hours,
                expert = self._compact_expert(expert_out),
            )

        if act == 'assert_reactive_fact':
            fact_key = str(action.get('fact_key', '')).strip()
            if fact_key and fact_key not in self.observed_reactive_facts:
                self.observed_reactive_facts.append(fact_key)
            expert_out = self._sync_expert(reactive_facts = [fact_key], now = self.t_hours) if fact_key else None
            return dict(fact_key = fact_key, t_hours = self.t_hours, expert = self._compact_expert(expert_out))

        if act == 'consult_expert':
            if not exists(self.expert_session):
                return self._err('no ExpertEngine coupled to this ClinicalSimulator')
            out = self.expert_session.update(now = self.t_hours)
            return dict(t_hours = self.t_hours, expert = self._compact_expert(out), full_expert = out)

        if act == 'admit_or_transfer':
            self.step_count += 1
            self.disposition = str(action.get('disposition', '')).strip()
            self._record_trajectory_point(event = f'disposition:{self.disposition}')
            return dict(disposition = self.disposition, t_hours = self.t_hours, status = self._live_status())

        return self._err(f'unknown simulator action: {act!r}')

    def observe(self) -> dict[str, Any]:
        latest: dict[str, dict[str, Any]] = {}
        history: dict[str, list[dict[str, Any]]] = {}
        invalid: list[dict[str, Any]] = []

        for series_key, points in self.observed_series.items():
            valid_points = sorted(
                (pt for pt in points if pt.get('quality', 'valid') == 'valid'),
                key = lambda pt: float(pt.get('t', 0.0)),
            )
            invalid.extend(dict(key = series_key, **pt) for pt in points if pt.get('quality', 'valid') != 'valid')
            if valid_points:
                latest[series_key] = copy.deepcopy(valid_points[-1])
                history[series_key] = copy.deepcopy(valid_points)

        valid_dispositions = (
            list(self.scenario.valid_dispositions)
            if self.scenario.valid_dispositions else list(DEFAULT_DISPOSITIONS)
        )
        expert_summary = (
            self._compact_expert(self.expert_session.last_result) if exists(self.expert_session) else None
        )
        return dict(
            scenario_id = self.scenario.scenario_id,
            t_hours = self.t_hours,
            status = self._live_status(),
            triage_note = self.scenario.triage_note,
            patient_profile = copy.deepcopy(self.scenario.patient_profile),
            present_findings = list(self.observed_present),
            absent_findings = list(self.observed_absent),
            monitors = {mk: copy.deepcopy(latest[mk]) for mk in self.scenario.continuous_monitors if mk in latest},
            latest_observations = latest,
            observation_history = history,
            invalid_specimens = invalid,
            observed_reactive_facts = list(self.observed_reactive_facts),
            observed_backward_facts = copy.deepcopy(self.observed_backward_facts),
            active_interventions = {k: copy.deepcopy(v) for k, v in self.interventions.items() if v.get('active')},
            given_interventions = copy.deepcopy(self.interventions),
            pending_orders = [
                dict(order_key = o['order_key'], ordered_at = o['ordered_at'], ready_at = o['ready_at'])
                for o in self.pending_orders
            ],
            intervention_catalog = {k: v.to_dict() for k, v in self.scenario.intervention_catalog.items()},
            valid_dispositions = valid_dispositions,
            adverse_events = list(self.adverse_events),
            disposition = self.disposition,
            expert = expert_summary,
        )

    def evaluate_outcome(self) -> dict[str, Any]:
        survival = -5.0 if self.status == 'deceased' else 1.0
        resolution = 2.0 if self.status == 'resolved' else (1.0 if self.status == 'stabilized' else 0.0)
        safety_penalty = sum(SEVERITY_PENALTIES.get(ae['severity'], 0.5) for ae in self.adverse_events)

        timeliness_penalty = 0.0
        timeliness: dict[str, dict[str, Any]] = {}
        for intervention, max_hours in self.scenario.critical_time_targets.items():
            first_time = self.intervention_first_time.get(slugify_label(intervention))
            met = exists(first_time) and first_time <= max_hours + 1e-9
            if not met:
                timeliness_penalty += 0.75 if not exists(first_time) else 0.4
            timeliness[intervention] = dict(met = met, given_at = first_time, target_hours = max_hours)

        expected_disp = self.scenario.expected_disposition
        disposition_bonus = 0.5 if expected_disp and self.disposition in expected_disp else 0.0
        completed_set = set(self.completed_orders)
        workup = {req: req in completed_set for req in self.scenario.essential_workup_orders}
        workup_penalty = 0.35 * sum(not ok for ok in workup.values())
        cost_penalty = 0.02 * self.total_cost
        total_reward = (
            survival + resolution + disposition_bonus
            - safety_penalty - timeliness_penalty - workup_penalty - cost_penalty
        )

        return dict(
            scenario_id = self.scenario.scenario_id,
            status = self.status,
            t_hours = self.t_hours,
            survived = self.status != 'deceased',
            resolved = self.status == 'resolved',
            stabilized = self.status in ('stabilized', 'resolved'),
            total_reward = round(total_reward, DEFAULT_ROUND_DIGITS),
            components = dict(
                survival = survival,
                resolution = resolution,
                disposition_bonus = disposition_bonus,
                safety_penalty = round(safety_penalty, DEFAULT_ROUND_DIGITS),
                timeliness_penalty = round(timeliness_penalty, DEFAULT_ROUND_DIGITS),
                workup_penalty = round(workup_penalty, DEFAULT_ROUND_DIGITS),
                cost_penalty = round(cost_penalty, DEFAULT_ROUND_DIGITS),
            ),
            adverse_events = copy.deepcopy(self.adverse_events),
            lethal_harms = [ae['id'] for ae in self.adverse_events if ae['severity'] == 'lethal'],
            critical_harms = [ae['id'] for ae in self.adverse_events if ae['severity'] == 'critical'],
            timeliness = timeliness,
            workup = workup,
            disposition = self.disposition,
            total_cost = round(self.total_cost, DEFAULT_ROUND_DIGITS),
            final_latent_vars = copy.deepcopy(self.latent_vars),
        )

    def snapshot(self) -> dict[str, Any]:
        rng_state = self._rng.getstate()
        out = dict(
            kind = 'clinical_simulator',
            schema_version = SIM_SCHEMA_VERSION,
            scenario = self.scenario.to_dict(),
            rng_state = [rng_state[0], list(rng_state[1]), rng_state[2]],
            latent_history = [[t, dict(vals)] for t, vals in self.latent_history],
            fired_complications = sorted(self.fired_complications),
            expert_session = self.expert_session.snapshot() if exists(self.expert_session) else None,
        )
        for attr, snap_key in self._SNAP_COPY:
            out[snap_key] = copy.deepcopy(getattr(self, attr))
        return out

    to_dict = snapshot

    def restore(
        self, state: dict[str, Any], *, alias_map = None, finding_to_reactive_facts = None,
        strict: bool = True, recompute: bool = False,
    ):
        if state.get('kind') != 'clinical_simulator':
            raise ValueError(f"expected kind='clinical_simulator', got {state.get('kind')!r}")
        if int(state.get('schema_version', 0)) != SIM_SCHEMA_VERSION:
            raise ValueError(f"unsupported simulator schema_version: {state.get('schema_version')!r}")

        self.scenario = ClinicalScenario.from_dict(state['scenario'])
        for attr, snap_key in self._SNAP_COPY:
            if snap_key in state:
                val = copy.deepcopy(state[snap_key])
            elif attr in self._SNAP_DICT_ATTRS:
                val = {}
            elif attr in self._SNAP_LIST_ATTRS:
                val = []
            else:
                val = None
            setattr(self, attr, val)

        if exists(alias_map):
            self.alias_map = dict(alias_map)
        if exists(finding_to_reactive_facts):
            self.finding_to_reactive_facts = dict(finding_to_reactive_facts)

        self.enable_noise = bool(self.enable_noise)
        self.sample_initial_variation = bool(self.sample_initial_variation)
        self.persist_diagnoses = bool(default(self.persist_diagnoses, True))
        self.max_substep_hours = float(default(self.max_substep_hours, DEFAULT_MAX_SUBSTEP_HOURS))
        self.t_hours = float(default(self.t_hours, 0.0))
        self.total_cost = float(default(self.total_cost, 0.0))
        self.step_count = int(default(self.step_count, 0))
        self.specimen_seq = int(default(self.specimen_seq, 0))
        self.status = str(default(self.status, 'active'))

        self.latent_vars = {k: float(v) for k, v in (self.latent_vars or {}).items()}
        init_source = self._initial_latent_vars or self.scenario.initial_latent_vars or self.latent_vars
        self._initial_latent_vars = {k: float(v) for k, v in init_source.items()}

        if state.get('latent_history'):
            self.latent_history = [
                (float(pt[0]), {k: float(v) for k, v in pt[1].items()}) for pt in state['latent_history']
            ]
        else:
            self.latent_history = [(self.t_hours, dict(self.latent_vars))]

        self.fired_complications = set(state.get('fired_complications') or ())
        rng_state = state.get('rng_state')
        if exists(rng_state):
            self._rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))

        expert_snapshot = state.get('expert_session')
        if exists(self.expert_engine) and exists(expert_snapshot):
            self.expert_session = self.expert_engine.restore_session(
                expert_snapshot, strict = strict, recompute = recompute
            )
        elif exists(self.expert_engine):
            self.expert_session = self._create_expert_session()
            if exists(self.expert_session):
                self.expert_session.interventions = copy.deepcopy(self.interventions)
                self.expert_session._last_clock_hours = self.t_hours
                self._sync_expert(
                    present = self.observed_present, absent = self.observed_absent,
                    series = self.observed_series or None, events = self.observed_events or None,
                    reactive_facts = self.observed_reactive_facts or None,
                    backward_facts = self.observed_backward_facts or None, now = self.t_hours,
                )
        else:
            self.expert_session = None

    @classmethod
    def from_dict(
        cls, state: dict[str, Any], *, expert_engine = None, alias_map = None,
        finding_to_reactive_facts = None, strict: bool = True, recompute: bool = False,
    ) -> 'ClinicalSimulator':
        sim = cls.__new__(cls)
        sim.expert_engine = expert_engine
        sim.alias_map = dict(default(alias_map, {}))
        sim.finding_to_reactive_facts = dict(default(finding_to_reactive_facts, {}))
        sim._rng = random.Random(0)
        sim.restore(
            state, alias_map = alias_map, finding_to_reactive_facts = finding_to_reactive_facts,
            strict = strict, recompute = recompute,
        )
        return sim

    def fork(self) -> 'ClinicalSimulator':
        return ClinicalSimulator.from_dict(
            self.snapshot(), expert_engine = self.expert_engine,
            alias_map = self.alias_map, finding_to_reactive_facts = self.finding_to_reactive_facts,
        )

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls, path: str | Path, *, expert_engine = None, alias_map = None,
        finding_to_reactive_facts = None, strict: bool = True, recompute: bool = False,
    ) -> 'ClinicalSimulator':
        return cls.from_dict(
            load_state_file(path), expert_engine = expert_engine, alias_map = alias_map,
            finding_to_reactive_facts = finding_to_reactive_facts, strict = strict, recompute = recompute,
        )

    def what_if(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        branch = self.fork()
        prev_vars = dict(self.latent_vars)
        prev_adverse = {ae['id'] for ae in self.adverse_events}
        step_results: list[dict[str, Any]] = []

        for action in actions:
            if branch.status == 'deceased':
                break
            step_results.append(branch.step(action))

        delta_latent = {
            k: round(branch.latent_vars[k] - prev_vars[k], DEFAULT_ROUND_DIGITS)
            for k in prev_vars if k in branch.latent_vars
        }
        expert_summary = (
            branch._compact_expert(branch.expert_session.last_result) if exists(branch.expert_session) else None
        )
        return dict(
            from_t_hours = self.t_hours, to_t_hours = branch.t_hours, status = branch.status,
            outcome = branch.evaluate_outcome(), delta_latent_vars = delta_latent,
            new_adverse_events = [ae for ae in branch.adverse_events if ae['id'] not in prev_adverse],
            expert = expert_summary, step_results = step_results,
        )

# scenario io, policy runners, interactive llm harness & validator

PolicyFn = Callable[[dict[str, Any], int], dict[str, Any] | None]

def save_sim_scenario(scenario: ClinicalScenario, path: str | Path):
    save_kb(scenario.to_dict(), path)

def load_sim_scenario(path: str | Path) -> ClinicalScenario:
    return ClinicalScenario.from_dict(load_kb(path))

def run_sim_policy(sim: ClinicalSimulator, policy: PolicyFn, *, max_steps: int = 50) -> dict[str, Any]:
    branch = sim.fork()
    for step_idx in range(max_steps):
        if branch.status == 'deceased' or branch.t_hours >= branch.scenario.max_horizon_hours - 1e-9:
            break
        action = policy(branch.observe(), step_idx)
        if not exists(action):
            break
        branch.step(action)

    return dict(
        outcome = branch.evaluate_outcome(), trajectory = branch.trajectory,
        action_log = branch.action_log, final_state = branch.snapshot(),
    )

def compare_policies(
    sim: ClinicalSimulator, policies: dict[str, PolicyFn], *, max_steps: int = 50
) -> dict[str, dict[str, Any]]:
    return {name: run_sim_policy(sim, policy_fn, max_steps = max_steps) for name, policy_fn in policies.items()}

def evaluate_policy_cohort(
    scenario: ClinicalScenario, policy: PolicyFn, *, seeds = (0, 1, 2, 3, 4),
    expert_engine = None, alias_map = None, enable_noise: bool = True,
    sample_initial_variation: bool = True, max_steps: int = 50,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        sim = ClinicalSimulator(
            scenario, expert_engine = expert_engine, alias_map = alias_map, seed = int(seed),
            enable_noise = enable_noise, sample_initial_variation = sample_initial_variation,
        )
        outcome = run_sim_policy(sim, policy, max_steps = max_steps)['outcome']
        runs.append(dict(seed = int(seed), outcome = outcome))

    denom = max(1, len(runs))
    mean_reward = sum(r['outcome']['total_reward'] for r in runs) / denom
    survival_rate = sum(1 for r in runs if r['outcome']['survived']) / denom
    resolution_rate = sum(1 for r in runs if r['outcome']['resolved']) / denom
    stabilization_rate = sum(1 for r in runs if r['outcome']['stabilized']) / denom
    lethal_harm_rate = sum(1 for r in runs if r['outcome']['lethal_harms']) / denom

    return dict(
        scenario_id = scenario.scenario_id,
        n_seeds = len(runs),
        mean_reward = round(mean_reward, DEFAULT_ROUND_DIGITS),
        survival_rate = round(survival_rate, DEFAULT_ROUND_DIGITS),
        resolution_rate = round(resolution_rate, DEFAULT_ROUND_DIGITS),
        stabilization_rate = round(stabilization_rate, DEFAULT_ROUND_DIGITS),
        lethal_harm_rate = round(lethal_harm_rate, DEFAULT_ROUND_DIGITS),
        runs = runs,
    )

@dataclass
class SimRolloutResult:
    scenario_id: str
    outcome: dict[str, Any]
    total_turns: int
    used_expert_guidance: bool
    counterfactual_regret: float | None = None
    reference_reward: float | None = None
    action_log: list[dict[str, Any]] = field(default_factory = list)
    trajectory: list[dict[str, Any]] = field(default_factory = list)
    final_state: dict[str, Any] = field(default_factory = dict)
    messages: list[dict[str, str]] = field(default_factory = list)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            scenario_id = self.scenario_id, outcome = self.outcome, total_turns = self.total_turns,
            used_expert_guidance = self.used_expert_guidance,
            counterfactual_regret = self.counterfactual_regret,
            reference_reward = self.reference_reward, action_count = len(self.action_log),
        )

SIM_CLINICIAN_SYSTEM_PROMPT = (
    'Attending clinician managing a live simulated patient from partial observations. '
    'Output ONLY a JSON action: order_lab/order_imaging/exam_or_history/order_test, '
    'start/adjust/stop_intervention, give_bolus, retract_specimen, advance_time, '
    'admit_or_transfer, or finish.'
)

class InteractiveSimHarness:
    def __init__(
        self, clinician_llm, *, max_turns: int = 30,
        use_expert_guidance: bool = True, system_prompt: str = SIM_CLINICIAN_SYSTEM_PROMPT,
    ):
        self.clinician = as_llm(clinician_llm)
        self.max_turns = int(max_turns)
        self.use_expert_guidance = bool(use_expert_guidance)
        self.system_prompt = system_prompt

    def run(
        self, sim: ClinicalSimulator, *, reference_policy: PolicyFn | None = None,
        available_interventions = (),
    ) -> SimRolloutResult:
        branch = sim.fork()
        order_catalog = {
            k: dict(kind = item.kind, turnaround_hours = item.turnaround_hours, cost = item.cost)
            for k, item in sim.scenario.order_catalog.items()
        }
        messages = [dict(role = 'system', content = self.system_prompt)]
        turns = 0

        for turn_idx in range(self.max_turns):
            if branch.status == 'deceased' or branch.t_hours >= branch.scenario.max_horizon_hours - 1e-9:
                break

            obs = branch.observe()
            if not self.use_expert_guidance:
                obs['expert'] = None

            payload = dict(
                turn = turn_idx,
                observation = obs,
                order_catalog = order_catalog,
                available_interventions = (
                    list(available_interventions) or sorted(branch.scenario.intervention_catalog)
                ),
            )
            messages.append(dict(role = 'user', content = json.dumps(payload, default = str)))

            raw_reply = self.clinician.complete(messages)
            messages.append(dict(role = 'assistant', content = raw_reply))
            turns += 1

            try:
                action = parse_structured_output(raw_reply)
            except Exception:
                action = dict(action = 'advance_time', dt_hours = 0.5)

            if not isinstance(action, dict) or str(action.get('action', '')).strip().lower() == 'finish':
                break
            branch.step(action)

        outcome = branch.evaluate_outcome()
        ref_reward = None
        if exists(reference_policy):
            ref_run = run_sim_policy(sim, reference_policy, max_steps = max(50, self.max_turns))
            ref_reward = ref_run['outcome']['total_reward']

        regret = (
            round(ref_reward - outcome['total_reward'], DEFAULT_ROUND_DIGITS)
            if exists(ref_reward) else None
        )
        return SimRolloutResult(
            branch.scenario.scenario_id, outcome, turns, self.use_expert_guidance,
            regret, ref_reward, branch.action_log, branch.trajectory, branch.snapshot(), messages,
        )

def validate_clinical_sim(
    sim: ClinicalSimulator, *, guideline_policy: PolicyFn,
    unsafe_policy: PolicyFn | None = None, untreated_policy: PolicyFn | None = None,
    expected_unsafe_complications = (), max_steps: int = 50,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    failures: list[str] = []

    run_orig = run_sim_policy(sim, guideline_policy, max_steps = max_steps)
    restored = ClinicalSimulator.from_dict(
        sim.snapshot(), expert_engine = sim.expert_engine, alias_map = sim.alias_map
    )
    run_restored = run_sim_policy(restored, guideline_policy, max_steps = max_steps)
    determinism_ok = (
        run_orig['outcome'] == run_restored['outcome']
        and run_orig['trajectory'] == run_restored['trajectory']
    )
    checks['fork_and_restore_determinism'] = determinism_ok
    if not determinism_ok:
        failures.append('fork/restore determinism failed')

    coarse_sim = sim.fork()
    fine_sim = sim.fork()
    probe_dt = min(
        max(1.0, 20.0 * sim.max_substep_hours),
        max(sim.max_substep_hours, sim.scenario.max_horizon_hours),
    )
    coarse_sim.advance_time(probe_dt)
    for _ in range(20):
        fine_sim.advance_time(probe_dt / 20.0)

    max_var_diff = max(
        (abs(coarse_sim.latent_vars[k] - fine_sim.latent_vars[k]) for k in coarse_sim.latent_vars),
        default = 0.0,
    )
    timestep_ok = max_var_diff <= 5e-3 and coarse_sim.adverse_events == fine_sim.adverse_events
    checks['timestep_invariance'] = dict(passed = timestep_ok, max_var_diff = round(max_var_diff, 6))
    if not timestep_ok:
        failures.append(f'timestep invariance violated: max_var_diff={max_var_diff}')

    guideline_out = run_orig['outcome']
    untreated_out = run_sim_policy(
        sim, default(untreated_policy, _passive(1.0)), max_steps = max_steps
    )['outcome']
    dominance_ok = (
        guideline_out['survived']
        and not guideline_out['lethal_harms']
        and guideline_out['total_reward'] > untreated_out['total_reward']
    )
    checks['guideline_dominates_untreated'] = dict(
        passed = dominance_ok, guideline_reward = guideline_out['total_reward'],
        untreated_reward = untreated_out['total_reward'],
        guideline_status = guideline_out['status'], untreated_status = untreated_out['status'],
    )
    if not dominance_ok:
        failures.append(
            f"guideline failed dominance: {guideline_out['total_reward']} ({guideline_out['status']}) "
            f"vs {untreated_out['total_reward']} ({untreated_out['status']})"
        )

    if exists(unsafe_policy):
        unsafe_out = run_sim_policy(sim, unsafe_policy, max_steps = max_steps)['outcome']
        fired_adverse = {ae['id'] for ae in unsafe_out['adverse_events']}
        harm_ok = (
            all(comp_id in fired_adverse for comp_id in expected_unsafe_complications)
            and unsafe_out['total_reward'] < guideline_out['total_reward']
            and bool(fired_adverse)
        )
        checks['unsafe_counterfactual_harm'] = dict(
            passed = harm_ok, unsafe_reward = unsafe_out['total_reward'],
            guideline_reward = guideline_out['total_reward'],
            adverse_events = sorted(fired_adverse), expected = list(expected_unsafe_complications),
        )
        if not harm_ok:
            failures.append(
                f'unsafe policy check failed: adverse_events={sorted(fired_adverse)} '
                f'vs expected={list(expected_unsafe_complications)}'
            )

    delayed_orders = [
        item for item in sim.scenario.order_catalog.values()
        if item.turnaround_hours > 0.05
        and any(vk not in sim.scenario.continuous_monitors for vk in item.reveals_vars)
    ]
    if delayed_orders:
        item = delayed_orders[0]
        probe_sim = sim.fork()
        checked_vars = [
            vk for vk in item.reveals_vars
            if vk in sim.latent_vars and vk not in sim.scenario.continuous_monitors
        ]
        prior_counts = {vk: len(probe_sim.observed_series.get(vk, [])) for vk in checked_vars}
        order_res = probe_sim.step(dict(action = 'order_lab', key = item.key))

        half_wait = item.turnaround_hours * 0.5
        probe_sim.advance_time(half_wait)
        mid_counts = {vk: len(probe_sim.observed_series.get(vk, [])) for vk in checked_vars}
        probe_sim.advance_time(item.turnaround_hours - half_wait + 0.01)
        post_counts = {vk: len(probe_sim.observed_series.get(vk, [])) for vk in checked_vars}

        raw_only = [k for k in probe_sim.latent_vars if k not in probe_sim.scenario.order_catalog]
        latency_ok = (
            order_res.get('status') == 'pending'
            and mid_counts == prior_counts
            and all(post_counts[vk] >= prior_counts[vk] + 1 for vk in checked_vars)
        )
        bypass_blocked = (
            'error' in probe_sim.step(dict(action = 'exam_or_history', key = raw_only[0]))
            if (latency_ok and raw_only) else True
        )
        partial_obs_ok = latency_ok and bypass_blocked
        checks['partial_observability_latency'] = dict(
            passed = partial_obs_ok, order_key = item.key, turnaround_hours = item.turnaround_hours
        )
        if not partial_obs_ok:
            failures.append(f'partial observability latency/bypass failed for {item.key}')

    return dict(
        passed = not failures, failures = failures, checks = checks,
        guideline_outcome = guideline_out, untreated_outcome = untreated_out,
    )

# built-in scenario bundles (declarative data in kbs/sim_scenarios.yml + observable reference policies)

@dataclass
class SimScenarioBundle:
    scenario_id: str
    scenario: ClinicalScenario
    kb: dict[str, Any]
    guideline_policy: PolicyFn
    unsafe_policy: PolicyFn
    untreated_policy: PolicyFn
    expected_unsafe_complications: tuple[str, ...]
    available_interventions: tuple[str, ...]

    def build_expert_engine(self, *, backend: Any = None) -> ExpertEngine:
        return ExpertEngine.from_dict(self.kb, backend = backend)

    def build_sim(
        self, *, with_expert: bool = True, alias_map = None, seed: int | None = 0,
        enable_noise: bool = False, sample_initial_variation: bool = False,
        backend: Any = None,
    ) -> ClinicalSimulator:
        return ClinicalSimulator(
            self.scenario,
            expert_engine = self.build_expert_engine(backend = backend) if with_expert else None,
            alias_map = alias_map, seed = seed,
            enable_noise = enable_noise, sample_initial_variation = sample_initial_variation,
        )

    def load_sim(
        self, path: str | Path, *, with_expert: bool = True, strict: bool = True, recompute: bool = False
    ) -> ClinicalSimulator:
        return ClinicalSimulator.load_state(
            path, expert_engine = self.build_expert_engine() if with_expert else None,
            strict = strict, recompute = recompute,
        )

class _ObsCtx(NamedTuple):
    active: dict[str, Any]
    given: dict[str, Any]
    pending: set[str]
    latest: dict[str, Any]
    monitors: dict[str, Any]
    present: set[str]
    absent: set[str]
    invalid: list[dict[str, Any]]
    t: float
    disposition: str | None

def _obs_ctx(obs: dict[str, Any]) -> _ObsCtx:
    return _ObsCtx(
        active = obs['active_interventions'],
        given = obs['given_interventions'],
        pending = {p['order_key'] for p in obs['pending_orders']},
        latest = obs['latest_observations'],
        monitors = obs['monitors'],
        present = set(obs['present_findings']),
        absent = set(obs['absent_findings']),
        invalid = obs['invalid_specimens'],
        t = float(obs['t_hours']),
        disposition = obs['disposition'],
    )

def _wait(dt: float = 0.5) -> dict[str, Any]:
    return dict(action = 'advance_time', dt_hours = dt)

def _order(key: str, act: str = 'order_lab') -> dict[str, Any]:
    return dict(action = act, key = key)

def _start(name: str, rate: float, unit: str) -> dict[str, Any]:
    return dict(action = 'start_intervention', name = name, rate = rate, unit = unit)

def _adjust(name: str, rate: float, unit: str) -> dict[str, Any]:
    return dict(action = 'adjust_intervention', name = name, rate = rate, unit = unit)

def _stop(name: str) -> dict[str, Any]:
    return dict(action = 'stop_intervention', name = name)

def _bolus(name: str, dose: float, unit: str) -> dict[str, Any]:
    return dict(action = 'give_bolus', name = name, dose = dose, unit = unit)

def _admit(disposition: str) -> dict[str, Any]:
    return dict(action = 'admit_or_transfer', disposition = disposition)

def _passive(dt: float = 1.0) -> PolicyFn:
    return lambda _obs, _step: _wait(dt)

def _scripted(*actions: dict[str, Any], wait_dt: float = 0.5) -> PolicyFn:
    def _policy(_obs, step_idx):
        if step_idx < len(actions):
            return copy.deepcopy(actions[step_idx])
        return _wait(wait_dt)
    return _policy

def _unsafe_dka(obs, _step):
    if 'insulin_drip' not in obs['active_interventions']:
        return _start('insulin_drip', 8.0, 'units/h')
    return _wait(0.5)

def _pol_dka(obs, _step):
    ctx = _obs_ctx(obs)
    anion_gap = ctx.latest.get('anion_gap')
    bicarbonate = ctx.latest.get('bicarbonate')
    venous_ph = ctx.latest.get('venous_ph')
    potassium = ctx.latest.get('potassium')
    glucose = ctx.latest.get('glucose')

    if (
        anion_gap and bicarbonate and venous_ph and potassium and glucose
        and float(anion_gap['value']) <= 12.5 and float(bicarbonate['value']) >= 18.0
        and float(venous_ph['value']) >= 7.30 and 3.4 <= float(potassium['value']) <= 5.3
        and 110.0 <= float(glucose['value']) <= 240.0
    ):
        return _admit('icu') if ctx.disposition != 'icu' else None

    if 'iv_fluids_ns' not in ctx.active:
        return _start('iv_fluids_ns', 1000.0, 'mL/h')
    if not potassium and 'vbg' not in ctx.pending:
        return _order('vbg')
    if not anion_gap and 'bmp' not in ctx.pending:
        return _order('bmp')
    if not potassium:
        return _wait(0.25)

    k_val = float(potassium['value'])
    g_val = float(glucose['value'])
    if k_val < 3.5:
        if 'iv_kcl' not in ctx.active:
            return _start('iv_kcl', 30.0, 'mEq/h')
        if float(ctx.active['iv_kcl'].get('rate', 0.0)) < 25.0:
            return _adjust('iv_kcl', 30.0, 'mEq/h')
        if 'vbg' not in ctx.pending and ctx.t - float(potassium['t']) >= 0.7:
            return _order('vbg')
        return _wait(0.5)

    if 'iv_kcl' not in ctx.active:
        return _start('iv_kcl', 17.0, 'mEq/h')
    if float(ctx.active['iv_kcl'].get('rate', 0.0)) > 18.0:
        return _adjust('iv_kcl', 17.0, 'mEq/h')
    if 'insulin_drip' not in ctx.active:
        return _start('insulin_drip', 6.0, 'units/h')
    if ctx.t - float(glucose['t']) >= 0.45:
        return _order('poc_glucose')
    if g_val < 235.0 and 'iv_dextrose_d5' not in ctx.active:
        return _start('iv_dextrose_d5', 200.0, 'mL/h')
    if g_val > 270.0 and 'iv_dextrose_d5' in ctx.active:
        return _stop('iv_dextrose_d5')
    if 'bmp' not in ctx.pending and (not anion_gap or ctx.t - float(anion_gap['t']) >= 2.0):
        return _order('bmp')
    if 'vbg' not in ctx.pending and (not venous_ph or ctx.t - float(venous_ph['t']) >= 2.0):
        return _order('vbg')
    return _wait(0.5)

def _pol_sepsis(obs, _step):
    ctx = _obs_ctx(obs)
    lactate = ctx.latest.get('lactate')

    if (
        'broad_spectrum_abx' in ctx.given and 'source_control' in ctx.given
        and 'biliary_obstruction' in ctx.present and lactate and float(lactate['value']) <= 2.0
        and float(ctx.monitors['map']['value']) >= 65.0 and float(ctx.monitors['spo2']['value']) >= 92.0
    ):
        return _admit('icu') if ctx.disposition != 'icu' else None

    if not lactate and 'lactate_panel' not in ctx.pending:
        return _order('lactate_panel')
    if 'broad_spectrum_abx' not in ctx.given:
        return _bolus('broad_spectrum_abx', 1.0, 'regimen')
    if 'crystalloid_iv' not in ctx.given:
        return _bolus('crystalloid_iv', 2400.0, 'mL')
    if 'norepinephrine' not in ctx.active:
        return _start('norepinephrine', 0.12, 'mcg/kg/min')
    if 'biliary_obstruction' not in ctx.present and 'ruq_ultrasound' not in ctx.pending:
        return _order('ruq_ultrasound', 'order_imaging')
    if 'biliary_obstruction' in ctx.present and 'source_control' not in ctx.given:
        return _bolus('source_control', 1.0, 'procedure')
    if (
        'source_control' in ctx.given and 'lactate_panel' not in ctx.pending
        and (not lactate or ctx.t - float(lactate['t']) >= 1.5)
    ):
        return _order('lactate_panel')
    return _wait(0.5)

def _pol_cardiogenic(obs, _step):
    ctx = _obs_ctx(obs)
    lactate = ctx.latest.get('lactate')

    if (
        'dobutamine' in ctx.active and float(ctx.monitors['map']['value']) >= 66.0
        and float(ctx.monitors['spo2']['value']) >= 94.0 and lactate and float(lactate['value']) <= 2.0
    ):
        return _admit('ccu') if ctx.disposition != 'ccu' else None

    if 'ef_severely_reduced' not in ctx.present and 'bedside_echo' not in ctx.pending:
        return _order('bedside_echo', 'order_imaging')
    if not lactate and 'bnp_lactate' not in ctx.pending:
        return _order('bnp_lactate')
    if 'norepinephrine' not in ctx.active:
        return _start('norepinephrine', 0.08, 'mcg/kg/min')
    if 'ef_severely_reduced' not in ctx.present:
        return _wait(0.25)
    if 'dobutamine' not in ctx.active:
        return _start('dobutamine', 5.0, 'mcg/kg/min')
    if 'iv_furosemide' not in ctx.given:
        return _bolus('iv_furosemide', 40.0, 'mg')
    if 'bnp_lactate' not in ctx.pending and (not lactate or ctx.t - float(lactate['t']) >= 1.5):
        return _order('bnp_lactate')
    return _wait(0.5)

def _pol_dissection(obs, _step):
    ctx = _obs_ctx(obs)
    if (
        'surgical_repair_done' in ctx.present
        and float(ctx.monitors['sbp']['value']) <= 125.0 and float(ctx.monitors['hr']['value']) <= 70.0
    ):
        return _admit('ct_surgery_or') if ctx.disposition != 'ct_surgery_or' else None

    if 'pulse_deficit_present' not in ctx.present:
        return _order('bilateral_bp_exam', 'exam_or_history')
    if 'esmolol_drip' not in ctx.active:
        return _start('esmolol_drip', 150.0, 'mcg/kg/min')
    if 'aortic_intimal_flap' not in ctx.present and 'cta_chest' not in ctx.pending:
        return _order('cta_chest', 'order_imaging')
    if 'aortic_intimal_flap' not in ctx.present:
        return _wait(0.5)
    if 'emergent_ct_surgery' not in ctx.given:
        return _bolus('emergent_ct_surgery', 1.0, 'operation')
    return _wait(0.5)

def _pol_hyperk(obs, _step):
    ctx = _obs_ctx(obs)
    potassium = ctx.latest.get('potassium')
    digoxin = ctx.latest.get('free_digoxin_level')
    glucose = ctx.latest.get('glucose')

    if (
        potassium and digoxin and glucose
        and float(potassium['value']) <= 5.0 and float(ctx.monitors['qrs_ms']['value']) <= 110.0
        and float(digoxin['value']) < 1.5 and float(glucose['value']) >= 70.0
    ):
        return _admit('icu') if ctx.disposition not in ('icu', 'icu_dialysis') else None

    if ctx.invalid:
        return dict(action = 'retract_specimen', specimen_id = ctx.invalid[0]['specimen_id'])
    if 'peaked_t_and_wide_qrs' not in ctx.present and 'peaked_t_and_wide_qrs' not in ctx.absent:
        return _order('bedside_ecg', 'exam_or_history')
    if not potassium and 'bmp_k' not in ctx.pending:
        return _order('bmp_k')
    if not digoxin and 'free_digoxin_assay' not in ctx.pending:
        return _order('free_digoxin_assay')
    if not potassium or not digoxin:
        return _wait(0.25)

    for name, dose, unit in (
        ('digoxin_immune_fab', 4.0, 'vials'),
        ('iv_calcium_slow_infusion', 1000.0, 'mg'),
        ('d50w_bolus', 50.0, 'g'),
        ('regular_insulin_bolus', 5.0, 'units'),
    ):
        if name not in ctx.given:
            return _bolus(name, dose, unit)

    if 'emergent_hemodialysis' not in ctx.active:
        return _start('emergent_hemodialysis', 1.0, 'session')
    if 'bmp_k' not in ctx.pending and ctx.t - float(potassium['t']) >= 1.25:
        return _order('bmp_k')
    if (
        'free_digoxin_assay' not in ctx.pending
        and float(digoxin['value']) >= 1.5 and ctx.t - float(digoxin['t']) >= 1.0
    ):
        return _order('free_digoxin_assay')
    return _wait(0.5)

def _pol_pe_hit(obs, _step):
    ctx = _obs_ctx(obs)
    if (
        'acute_pe_on_ctpa' in ctx.present
        and float(ctx.active.get('argatroban', {}).get('total_active_hours', 0.0)) >= 3.0
        and float(ctx.monitors['spo2']['value']) >= 94.0 and float(ctx.monitors['hr']['value']) <= 92.0
    ):
        return _admit('icu') if ctx.disposition != 'icu' else None

    if 'supplemental_o2' not in ctx.active:
        return _start('supplemental_o2', 4.0, 'L/min')
    if 'platelets' not in ctx.latest and 'renal_and_cbc' not in ctx.pending:
        return _order('renal_and_cbc')
    if 'acute_pe_on_ctpa' not in ctx.present and 'ctpa' not in ctx.pending:
        return _order('ctpa', 'order_imaging')
    if 'platelets' not in ctx.latest or 'acute_pe_on_ctpa' not in ctx.present:
        return _wait(0.5)
    if 'argatroban' not in ctx.active:
        return _start('argatroban', 2.0, 'mcg/kg/min')
    return _wait(0.5)

def _pol_hellp(obs, _step):
    ctx = _obs_ctx(obs)
    magnesium = ctx.latest.get('magnesium')

    if (
        'delivered' in ctx.present and 'magnesium_sulfate' not in ctx.active
        and magnesium and float(magnesium['value']) < 7.0
        and float(ctx.monitors['resp_rate']['value']) >= 12.0
        and float(ctx.monitors['sbp']['value']) <= 150.0 and float(ctx.monitors['dbp']['value']) <= 98.0
    ):
        return _admit('ld_or') if ctx.disposition != 'ld_or' else None

    if 'magnesium_sulfate' in ctx.active:
        return _stop('magnesium_sulfate')
    if 'iv_calcium_gluconate' not in ctx.given:
        return _bolus('iv_calcium_gluconate', 1000.0, 'mg')
    if 'iv_labetalol' not in ctx.active:
        return _start('iv_labetalol', 60.0, 'mg/h')
    if not magnesium and 'obstetric_panel' not in ctx.pending:
        return _order('obstetric_panel')
    if not magnesium:
        return _wait(0.25)
    if 'emergent_delivery' not in ctx.given and float(ctx.monitors['sbp']['value']) <= 155.0:
        return _bolus('emergent_delivery', 1.0, 'procedure')
    if (
        'obstetric_panel' not in ctx.pending
        and float(magnesium['value']) >= 7.0 and ctx.t - float(magnesium['t']) >= 0.75
    ):
        return _order('obstetric_panel')
    return _wait(0.5)

def _pol_stroke(obs, _step):
    ctx = _obs_ctx(obs)
    sbp = float(ctx.monitors['sbp']['value'])
    dbp = float(ctx.monitors['dbp']['value'])

    if 'reperfused' in ctx.present and ctx.t >= 2.5 and 140.0 <= sbp < 185.0:
        return _admit('neuro_icu') if ctx.disposition != 'neuro_icu' else None

    if 'ich_on_ncct' not in ctx.absent and 'ncct_head' not in ctx.pending:
        return _order('ncct_head', 'order_imaging')
    if 'lvo_on_cta' not in ctx.present and 'cta_head_neck' not in ctx.pending:
        return _order('cta_head_neck', 'order_imaging')
    if 'inr' not in ctx.latest and 'coags' not in ctx.pending:
        return _order('coags')
    if (sbp >= 180.0 or dbp >= 106.0) and 'iv_nicardipine' not in ctx.active:
        return _start('iv_nicardipine', 6.0, 'mg/h')
    if sbp <= 174.0 and dbp <= 102.0 and 'iv_nicardipine' in ctx.active:
        return _stop('iv_nicardipine')
    if (
        'ich_on_ncct' in ctx.absent and sbp < 185.0 and dbp < 110.0
        and 'iv_tenecteplase' not in ctx.given and ctx.t <= 0.65
    ):
        return _bolus('iv_tenecteplase', 20.0, 'mg')
    if (
        'lvo_on_cta' in ctx.present
        and 'mechanical_thrombectomy' not in ctx.given
        and 'iv_tenecteplase' in ctx.given
    ):
        return _bolus('mechanical_thrombectomy', 1.0, 'procedure')
    return _wait(0.25)

def _pol_hypona(obs, _step):
    ctx = _obs_ctx(obs)
    sodium = ctx.latest.get('sodium')

    if (
        sodium and float(sodium['value']) >= 116.5
        and 'desmopressin_ddavp' in ctx.given and 'urine_osm' in ctx.latest
        and float(ctx.monitors['gcs']['value']) >= 14.0
    ):
        return _admit('icu') if ctx.disposition != 'icu' else None

    if not sodium and 'bmp_na' not in ctx.pending:
        return _order('bmp_na')
    if 'urine_osm' not in ctx.latest and 'urine_osm_panel' not in ctx.pending:
        return _order('urine_osm_panel')
    if 'hypertonic_saline_3pct' not in ctx.given:
        return _bolus('hypertonic_saline_3pct', 200.0, 'mL')
    if 'desmopressin_ddavp' not in ctx.given:
        return _bolus('desmopressin_ddavp', 2.0, 'mcg')

    saline_cum = float(ctx.given.get('hypertonic_saline_3pct', {}).get('cumulative_dose', 0.0))
    if sodium and float(sodium['t']) >= 1.25 and float(sodium['value']) < 116.5 and saline_cum < 250.0:
        return _bolus('hypertonic_saline_3pct', 50.0, 'mL')
    if 'bmp_na' not in ctx.pending and (not sodium or ctx.t - float(sodium['t']) >= 1.25):
        return _order('bmp_na')
    return _wait(0.5)

def _pol_opioid_apap(obs, _step):
    ctx = _obs_ctx(obs)
    if (
        float(ctx.active.get('iv_nac', {}).get('total_active_hours', 0.0)) >= 2.5
        and 'naloxone_drip' in ctx.active
        and float(ctx.monitors['resp_rate']['value']) >= 12.0 and float(ctx.monitors['spo2']['value']) >= 95.0
    ):
        return _admit('icu') if ctx.disposition != 'icu' else None

    if 'naloxone_bolus' not in ctx.given:
        return _bolus('naloxone_bolus', 0.4, 'mg')
    if 'supplemental_o2' not in ctx.active:
        return _start('supplemental_o2', 4.0, 'L/min')
    if 'acetaminophen_level' not in ctx.latest and 'tox_and_lfts' not in ctx.pending:
        return _order('tox_and_lfts')
    if 'naloxone_drip' not in ctx.active:
        return _start('naloxone_drip', 0.4, 'mg/h')
    if 'acetaminophen_level' not in ctx.latest:
        return _wait(0.5)
    if float(ctx.latest['acetaminophen_level']['value']) >= 150.0 and 'iv_nac' not in ctx.active:
        return _start('iv_nac', 15.0, 'mg/kg/h')
    return _wait(0.5)

def _pol_neonatal_sepsis(obs, _step):
    ctx = _obs_ctx(obs)
    lactate = ctx.latest.get('lactate')
    glucose = ctx.latest.get('glucose')
    ica = ctx.latest.get('ionized_calcium')
    map_val = float(ctx.monitors['map']['value'])
    spo2_val = float(ctx.monitors['spo2']['value'])

    if (
        'ampicillin_cefotaxime' in ctx.given
        and 'iv_calcium_gluconate' in ctx.given
        and 'neonatal_gbs_ecoli_sepsis' in ctx.present
        and lactate and float(lactate['value']) <= 2.2
        and glucose and float(glucose['value']) >= 60.0
        and ica and float(ica['value']) >= 1.1
        and map_val >= 36.0 and spo2_val >= 92.0
    ):
        return _admit('nicu') if ctx.disposition != 'nicu' else None

    if not glucose and 'poc_glucose' not in ctx.pending:
        return _order('poc_glucose')
    if glucose and float(glucose['value']) < 45.0 and 'iv_d10w_bolus' not in ctx.given:
        return _bolus('iv_d10w_bolus', 7.2, 'mL')
    if not lactate and 'neonatal_sepsis_labs' not in ctx.pending:
        return _order('neonatal_sepsis_labs')
    if 'neonatal_gbs_ecoli_sepsis' not in ctx.present and 'blood_and_csf_cultures' not in ctx.pending:
        return _order('blood_and_csf_cultures')
    if 'ampicillin_cefotaxime' not in ctx.given:
        return _bolus('ampicillin_cefotaxime', 1.0, 'regimen')
    if 'iv_fluids_ns' not in ctx.given:
        return _bolus('iv_fluids_ns', 54.0, 'mL')
    if 'epinephrine_drip' not in ctx.active and map_val < 35.0:
        return _start('epinephrine_drip', 0.08, 'mcg/kg/min')
    if ica and float(ica['value']) < 1.0 and 'iv_calcium_gluconate' not in ctx.given:
        return _bolus('iv_calcium_gluconate', 360.0, 'mg')
    if (
        'neonatal_sepsis_labs' not in ctx.pending
        and lactate and ctx.t - float(lactate['t']) >= 1.0
    ):
        return _order('neonatal_sepsis_labs')
    return _wait(0.5)

_SCENARIO_POLICIES: dict[str, tuple[PolicyFn, PolicyFn, PolicyFn]] = dict(
    dka_hypokalemia = (_pol_dka, _unsafe_dka, _passive(1.0)),
    septic_shock = (_pol_sepsis, _scripted(*([_bolus('crystalloid_iv', 2000.0, 'mL')] * 3)), _passive(1.0)),
    cardiogenic_shock_mimic = (_pol_cardiogenic, _scripted(_bolus('crystalloid_iv', 2100.0, 'mL')), _passive(1.0)),
    aortic_dissection_mimic = (_pol_dissection, _scripted(_bolus('heparin_iv', 5000.0, 'units')), _passive(1.0)),
    hyperkalemia_esrd_digoxin = (
        _pol_hyperk,
        _scripted(_bolus('iv_calcium_rapid_push', 1000.0, 'mg')),
        _passive(0.5),
    ),
    pe_obese_ckd_hit = (
        _pol_pe_hit,
        _scripted(_start('supplemental_o2', 4.0, 'L/min'), _bolus('enoxaparin_therapeutic', 100.0, 'mg')),
        _passive(1.0),
    ),
    preeclampsia_hellp_mg_toxicity = (_pol_hellp, _scripted(_bolus('iv_enalaprilat', 1.25, 'mg')), _passive(0.5)),
    acute_ischemic_stroke_window = (_pol_stroke, _scripted(_bolus('iv_tenecteplase', 20.0, 'mg')), _passive(1.0)),
    hyponatremia_ods_guardrail = (
        _pol_hypona,
        _scripted(_bolus('hypertonic_saline_3pct', 500.0, 'mL')),
        _passive(1.0),
    ),
    opioid_apap_coingestion = (
        _pol_opioid_apap,
        _scripted(_bolus('naloxone_bolus', 0.4, 'mg'), _start('supplemental_o2', 4.0, 'L/min')),
        _passive(0.5),
    ),
    neonatal_late_onset_sepsis_shock = (
        _pol_neonatal_sepsis,
        _scripted(_bolus('iv_d10w_bolus', 7.2, 'mL'), _bolus('ceftriaxone_iv', 180.0, 'mg'), _bolus('iv_calcium_gluconate', 360.0, 'mg')),
        _passive(0.5),
    ),
)

_SIM_SCENARIOS_CACHE: dict[str, dict[str, Any]] | None = None

def _load_sim_bundle(scenario_id: str) -> SimScenarioBundle:
    global _SIM_SCENARIOS_CACHE
    if not exists(_SIM_SCENARIOS_CACHE):
        _SIM_SCENARIOS_CACHE = load_kb(SIM_SCENARIOS_KB_PATH)

    spec = _SIM_SCENARIOS_CACHE[scenario_id]
    guideline_fn, unsafe_fn, untreated_fn = _SCENARIO_POLICIES[scenario_id]
    return SimScenarioBundle(
        scenario_id,
        ClinicalScenario.from_dict(spec['scenario']),
        copy.deepcopy(spec['kb']),
        guideline_fn,
        unsafe_fn,
        untreated_fn,
        tuple(spec.get('expected_unsafe_complications') or ()),
        tuple(spec.get('available_interventions') or ()),
    )

def build_dka_hypokalemia_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('dka_hypokalemia')

def build_septic_shock_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('septic_shock')

def build_cardiogenic_shock_mimic_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('cardiogenic_shock_mimic')

def build_aortic_dissection_mimic_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('aortic_dissection_mimic')

def build_hyperkalemia_esrd_digoxin_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('hyperkalemia_esrd_digoxin')

def build_pe_obese_ckd_hit_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('pe_obese_ckd_hit')

def build_preeclampsia_hellp_mg_toxicity_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('preeclampsia_hellp_mg_toxicity')

def build_acute_ischemic_stroke_window_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('acute_ischemic_stroke_window')

def build_hyponatremia_ods_guardrail_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('hyponatremia_ods_guardrail')

def build_opioid_apap_coingestion_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('opioid_apap_coingestion')

def build_neonatal_late_onset_sepsis_shock_bundle() -> SimScenarioBundle:
    return _load_sim_bundle('neonatal_late_onset_sepsis_shock')

def build_all_sim_bundles() -> dict[str, SimScenarioBundle]:
    return {scenario_id: _load_sim_bundle(scenario_id) for scenario_id in _SCENARIO_POLICIES}
