import copy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine,
    ExpertSession,
    _iter_keyed,
    convert_clinical_unit,
    convert_intervention_quantity,
    default,
    derive_patient_profile_metrics,
    eval_math_expr_py,
    exists,
    load_kb,
    load_state_file,
    rate_time_multiplier_per_hour,
    save_kb,
    save_state_file,
    slugify_label,
)
from clinical_calculator_tooluse.guideline_harness import (
    LLMBackend,
    as_llm,
    parse_structured_output,
)

# constants

SIM_SCHEMA_VERSION = 1
DEFAULT_MAX_SUBSTEP_HOURS = 0.05
DEFAULT_ROUND_DIGITS = 4
DEFAULT_DISPOSITIONS = (
    'icu', 'ccu', 'stepdown', 'ward', 'or', 'specialty_clinic',
    'outpatient_followup', 'discharge_home',
)

SEVERITY_PENALTIES: dict[str, float] = {
    'warning': 0.15,
    'major': 0.75,
    'critical': 1.75,
    'lethal': 4.0,
}

# declarative physiology, PK/PD, lab catalog, intervention contract & complication specs

@dataclass
class OrderCatalogItem:
    key: str
    kind: str = 'lab'                        # 'lab' | 'imaging' | 'exam'
    turnaround_hours: float = 0.5
    cost: float = 2.0
    unit: str = ''
    analyte: str = ''
    reveals_vars: list[str] = field(default_factory = list)
    reveals_findings: list[str] = field(default_factory = list)
    reveals_reactive_facts: list[str] = field(default_factory = list)
    reveals_backward_facts: dict[str, Any] = field(default_factory = dict)
    noise_sd: float = 0.0
    artifact_quality: str = 'valid'          # e.g. 'hemolyzed', 'artifact' on scripted first draw
    artifact_bias: float = 0.0
    artifact_vars: list[str] = field(default_factory = list)   # empty => applies to all reveals_vars
    artifact_once: bool = True
    requires_series: bool = True
    sample_at: str = 'auto'                  # 'auto' ('order' for lab, 'ready' for imaging/exam) | 'order' | 'ready'

    def effective_sample_at(self) -> str:
        if self.sample_at in ('order', 'ready'):
            return self.sample_at
        return 'order' if self.kind == 'lab' else 'ready'

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'OrderCatalogItem':
        return cls(**copy.deepcopy(dict(d)))

@dataclass
class InterventionSpec:
    name: str
    mode: str = 'infusion'                   # 'infusion' | 'bolus' | 'procedure'
    unit: str = ''
    route: str = 'iv'
    default_rate: float | None = None
    default_dose: float | None = None
    min_effective_rate: float = 0.0
    min_effective_dose: float = 0.0
    typical_range: str = ''
    description: str = ''

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'InterventionSpec':
        return cls(**copy.deepcopy(dict(d)))

@dataclass
class PredicateSpec:
    when_flags: list[str] = field(default_factory = list)
    when_not_flags: list[str] = field(default_factory = list)
    when_vars: list[dict[str, Any]] = field(default_factory = list)          # [{var, op, value}]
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

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> 'PredicateSpec':
        if not exists(d):
            return cls()
        return cls(**copy.deepcopy(dict(d)))

@dataclass
class DriftRule:
    id: str
    var: str
    rate_per_hour: float = 0.0
    target_value: float | None = None
    half_life_hours: float | None = None     # exponential relaxation toward target_value
    scale_by_var: str | None = None          # multiply rate_per_hour by latent var or intervention rate
    scale_by_intervention_rate: str | None = None
    scale_by_bolus_effect: str | None = None
    renal_amplification_cr_threshold: float | None = None
    renal_amplification_factor: float = 1.0
    rate_modifiers: list[dict[str, Any]] = field(default_factory = list)     # [{factor, predicate}]
    predicate: PredicateSpec = field(default_factory = PredicateSpec)

    def to_dict(self) -> dict[str, Any]:
        d = copy.deepcopy(asdict(self))
        d['predicate'] = self.predicate.to_dict()
        d['rate_modifiers'] = [
            {
                **{k: v for k, v in m.items() if k != 'predicate'},
                'predicate': m['predicate'].to_dict() if isinstance(m.get('predicate'), PredicateSpec) else copy.deepcopy(m.get('predicate') or {}),
            }
            for m in self.rate_modifiers
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'DriftRule':
        data = copy.deepcopy(dict(d))
        data['predicate'] = PredicateSpec.from_dict(data.get('predicate'))
        mods = []
        for m in data.get('rate_modifiers') or ():
            mm = copy.deepcopy(dict(m))
            mm['predicate'] = PredicateSpec.from_dict(mm.get('predicate'))
            mods.append(mm)
        data['rate_modifiers'] = mods
        return cls(**data)

@dataclass
class BolusPKSpec:
    intervention: str
    onset_hours: float = 0.05
    half_life_hours: float = 1.0
    renal_half_life_multiplier: float = 1.0
    renal_cr_threshold: float = 3.0
    half_life_modifiers: list[dict[str, Any]] = field(default_factory = list)  # [{factor, predicate}]
    reference_dose: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d = copy.deepcopy(asdict(self))
        d['half_life_modifiers'] = [
            {
                **{k: v for k, v in m.items() if k != 'predicate'},
                'predicate': m['predicate'].to_dict() if isinstance(m.get('predicate'), PredicateSpec) else copy.deepcopy(m.get('predicate') or {}),
            }
            for m in self.half_life_modifiers
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'BolusPKSpec':
        data = copy.deepcopy(dict(d))
        mods = []
        for m in data.get('half_life_modifiers') or ():
            mm = copy.deepcopy(dict(m))
            mm['predicate'] = PredicateSpec.from_dict(mm.get('predicate'))
            mods.append(mm)
        data['half_life_modifiers'] = mods
        return cls(**data)

@dataclass
class FlagTransitionRule:
    id: str
    flag: str
    value: bool = True
    also_report_finding: str | None = None
    also_report_absent: str | None = None
    also_report_reactive_fact: str | None = None
    also_retract_reactive_fact: str | None = None
    predicate: PredicateSpec = field(default_factory = PredicateSpec)

    def to_dict(self) -> dict[str, Any]:
        d = copy.deepcopy(asdict(self))
        d['predicate'] = self.predicate.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FlagTransitionRule':
        data = copy.deepcopy(dict(d))
        data['predicate'] = PredicateSpec.from_dict(data.get('predicate'))
        return cls(**data)

@dataclass
class ComplicationRule:
    id: str
    name: str
    severity: str = 'critical'               # 'warning' | 'major' | 'critical' | 'lethal'
    description: str = ''
    set_flags: list[str] = field(default_factory = list)
    var_deltas: dict[str, float] = field(default_factory = dict)
    causes_death: bool = False
    sustained_hours_required: float = 0.0
    predicate: PredicateSpec = field(default_factory = PredicateSpec)

    def to_dict(self) -> dict[str, Any]:
        d = copy.deepcopy(asdict(self))
        d['predicate'] = self.predicate.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'ComplicationRule':
        data = copy.deepcopy(dict(d))
        data['predicate'] = PredicateSpec.from_dict(data.get('predicate'))
        return cls(**data)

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
    # initial observable bedside state available at t=0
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
    # catalog & dynamics
    order_catalog: dict[str, OrderCatalogItem] = field(default_factory = dict)
    intervention_catalog: dict[str, InterventionSpec] = field(default_factory = dict)
    bolus_pk: dict[str, BolusPKSpec] = field(default_factory = dict)
    drift_rules: list[DriftRule] = field(default_factory = list)
    flag_transitions: list[FlagTransitionRule] = field(default_factory = list)
    complications: list[ComplicationRule] = field(default_factory = list)
    # clinical outcome criteria & ground truth
    stabilized_predicate: PredicateSpec | None = None
    resolved_predicate: PredicateSpec | None = None
    expected_true_diagnoses: list[str] = field(default_factory = list)
    expected_disposition: list[str] = field(default_factory = list)
    valid_dispositions: list[str] = field(default_factory = list)
    essential_workup_orders: list[str] = field(default_factory = list)
    critical_time_targets: dict[str, float] = field(default_factory = dict)   # intervention -> target max hours
    max_horizon_hours: float = 12.0
    default_substep_hours: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(
            scenario_id = self.scenario_id,
            name = self.name,
            triage_note = self.triage_note,
            patient_profile = copy.deepcopy(self.patient_profile),
            initial_latent_vars = dict(self.initial_latent_vars),
            var_init_sd = dict(self.var_init_sd),
            var_bounds = {k: list(v) for k, v in self.var_bounds.items()},
            initial_latent_flags = dict(self.initial_latent_flags),
            initial_present_findings = list(self.initial_present_findings),
            initial_absent_findings = list(self.initial_absent_findings),
            initial_observed_vars = list(self.initial_observed_vars),
            continuous_monitors = list(self.continuous_monitors),
            initial_events = copy.deepcopy(self.initial_events),
            initial_reactive_facts = list(self.initial_reactive_facts),
            initial_backward_facts = copy.deepcopy(self.initial_backward_facts),
            initial_interventions = copy.deepcopy(self.initial_interventions),
            initial_boluses = copy.deepcopy(self.initial_boluses),
            measurement_units = dict(self.measurement_units),
            derived_vars = copy.deepcopy(self.derived_vars),
            order_catalog = {k: v.to_dict() for k, v in self.order_catalog.items()},
            intervention_catalog = {k: v.to_dict() for k, v in self.intervention_catalog.items()},
            bolus_pk = {k: v.to_dict() for k, v in self.bolus_pk.items()},
            drift_rules = [r.to_dict() for r in self.drift_rules],
            flag_transitions = [r.to_dict() for r in self.flag_transitions],
            complications = [r.to_dict() for r in self.complications],
            stabilized_predicate = self.stabilized_predicate.to_dict() if exists(self.stabilized_predicate) else None,
            resolved_predicate = self.resolved_predicate.to_dict() if exists(self.resolved_predicate) else None,
            expected_true_diagnoses = list(self.expected_true_diagnoses),
            expected_disposition = list(self.expected_disposition),
            valid_dispositions = list(self.valid_dispositions),
            essential_workup_orders = list(self.essential_workup_orders),
            critical_time_targets = dict(self.critical_time_targets),
            max_horizon_hours = float(self.max_horizon_hours),
            default_substep_hours = float(self.default_substep_hours) if exists(self.default_substep_hours) else None,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'ClinicalScenario':
        return cls(
            scenario_id = d['scenario_id'],
            name = d['name'],
            triage_note = d.get('triage_note', ''),
            patient_profile = copy.deepcopy(d.get('patient_profile') or {}),
            initial_latent_vars = {k: float(v) for k, v in (d.get('initial_latent_vars') or {}).items()},
            var_init_sd = {k: float(v) for k, v in (d.get('var_init_sd') or {}).items()},
            var_bounds = {k: (float(v[0]), float(v[1])) for k, v in (d.get('var_bounds') or {}).items()},
            initial_latent_flags = {k: bool(v) for k, v in (d.get('initial_latent_flags') or {}).items()},
            initial_present_findings = list(d.get('initial_present_findings') or ()),
            initial_absent_findings = list(d.get('initial_absent_findings') or ()),
            initial_observed_vars = list(d.get('initial_observed_vars') or ()),
            continuous_monitors = list(d.get('continuous_monitors') or ()),
            initial_events = copy.deepcopy(d.get('initial_events') or {}),
            initial_reactive_facts = list(d.get('initial_reactive_facts') or ()),
            initial_backward_facts = copy.deepcopy(dict(d.get('initial_backward_facts') or {})),
            initial_interventions = copy.deepcopy(list(d.get('initial_interventions') or ())),
            initial_boluses = copy.deepcopy(list(d.get('initial_boluses') or ())),
            measurement_units = dict(d.get('measurement_units') or {}),
            derived_vars = copy.deepcopy(list(d.get('derived_vars') or ())),
            order_catalog = {k: OrderCatalogItem.from_dict(v) for k, v in (d.get('order_catalog') or {}).items()},
            intervention_catalog = {k: InterventionSpec.from_dict(v) for k, v in (d.get('intervention_catalog') or {}).items()},
            bolus_pk = {k: BolusPKSpec.from_dict(v) for k, v in (d.get('bolus_pk') or {}).items()},
            drift_rules = [DriftRule.from_dict(r) for r in (d.get('drift_rules') or ())],
            flag_transitions = [FlagTransitionRule.from_dict(r) for r in (d.get('flag_transitions') or ())],
            complications = [ComplicationRule.from_dict(r) for r in (d.get('complications') or ())],
            stabilized_predicate = PredicateSpec.from_dict(d['stabilized_predicate']) if exists(d.get('stabilized_predicate')) else None,
            resolved_predicate = PredicateSpec.from_dict(d['resolved_predicate']) if exists(d.get('resolved_predicate')) else None,
            expected_true_diagnoses = list(d.get('expected_true_diagnoses') or ()),
            expected_disposition = list(d.get('expected_disposition') or ()),
            valid_dispositions = list(d.get('valid_dispositions') or ()),
            essential_workup_orders = list(d.get('essential_workup_orders') or ()),
            critical_time_targets = {k: float(v) for k, v in (d.get('critical_time_targets') or {}).items()},
            max_horizon_hours = float(d.get('max_horizon_hours', 12.0)),
            default_substep_hours = float(d['default_substep_hours']) if exists(d.get('default_substep_hours')) else None,
        )

# helper evaluators & unit normalization for interventions

def _cmp_num(op: str, lhs: float, rhs: float) -> bool:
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
        return abs(lhs - rhs) <= 1e-9
    if op_l in ('ne', '!='):
        return abs(lhs - rhs) > 1e-9
    raise ValueError(f'unknown comparison op: {op!r}')

def _profile_dosing_scalars(profile: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not isinstance(profile, dict):
        return None, None
    dm, _ = derive_patient_profile_metrics(profile, {})
    return dm.get('weight_kg'), dm.get('bsa_m2')

# forkable clinical simulator

class ClinicalSimulator:
    def __init__(
        self,
        scenario: ClinicalScenario,
        *,
        expert_engine: ExpertEngine | None = None,
        alias_map: dict[str, str] | None = None,
        finding_to_reactive_facts: dict[str, str] | None = None,
        seed: int | None = None,
        enable_noise: bool = False,
        sample_initial_variation: bool = False,
        max_substep_hours: float | None = None,
        persist_diagnoses: bool = True,
    ):
        self.scenario = copy.deepcopy(scenario)
        self.expert_engine = expert_engine
        self.alias_map: dict[str, str] = dict(default(alias_map, {}))
        self.finding_to_reactive_facts: dict[str, str] = dict(default(finding_to_reactive_facts, {}))
        self.seed = seed
        self.enable_noise = bool(enable_noise)
        self.sample_initial_variation = bool(sample_initial_variation)
        eff_substep = max_substep_hours if exists(max_substep_hours) else default(scenario.default_substep_hours, DEFAULT_MAX_SUBSTEP_HOURS)
        self.max_substep_hours = max(1e-3, float(eff_substep))
        self.persist_diagnoses = bool(persist_diagnoses)
        self._rng = random.Random(default(seed, 0))

        self.t_hours: float = 0.0
        self.step_count: int = 0
        self.specimen_seq: int = 0
        self.status: str = 'active'
        self.disposition: str | None = None

        # observable chart and latent flags initialized before derived vars and pre-arrival pk
        self.latent_flags: dict[str, bool] = {k: bool(v) for k, v in scenario.initial_latent_flags.items()}
        self.observed_present: list[str] = list(scenario.initial_present_findings)
        self.observed_absent: list[str] = list(scenario.initial_absent_findings)
        self.observed_series: dict[str, list[dict[str, Any]]] = {}
        self.observed_events: dict[str, list[float]] = copy.deepcopy(scenario.initial_events)
        self.observed_reactive_facts: list[str] = list(scenario.initial_reactive_facts)
        self.observed_backward_facts: dict[str, Any] = copy.deepcopy(scenario.initial_backward_facts)
        self.pending_orders: list[dict[str, Any]] = []
        self.completed_orders: list[str] = []
        self.artifact_consumed: dict[str, bool] = {}

        # latent ground truth with optional seeded physiological jitter
        self.latent_vars: dict[str, float] = {}
        for k, v in scenario.initial_latent_vars.items():
            val = float(v)
            if self.sample_initial_variation and k in scenario.var_init_sd and float(scenario.var_init_sd[k]) > 0.0:
                val += self._rng.gauss(0.0, float(scenario.var_init_sd[k]))
            self.latent_vars[k] = round(self._clamp_var(k, val), DEFAULT_ROUND_DIGITS)
        self._recompute_derived_latent_vars()
        self._initial_latent_vars: dict[str, float] = dict(self.latent_vars)
        self.latent_history: list[tuple[float, dict[str, float]]] = [(0.0, dict(self.latent_vars))]

        self.interventions: dict[str, dict[str, Any]] = {}
        self.active_boluses: list[dict[str, Any]] = []
        self.intervention_first_time: dict[str, float] = {}
        self._init_interventions_and_boluses(scenario)

        self.complication_timers: dict[str, float] = {}
        self.adverse_events: list[dict[str, Any]] = []
        self.fired_complications: set[str] = set()
        self.total_cost: float = 0.0
        self.action_log: list[dict[str, Any]] = []
        self.trajectory: list[dict[str, Any]] = []

        self.expert_session: ExpertSession | None = self._create_expert_session()
        self._init_initial_observations(scenario)
        self._record_trajectory_point(event = 'init')

    def _init_interventions_and_boluses(self, scenario: ClinicalScenario):
        weight_kg_init, bsa_m2_init = _profile_dosing_scalars(scenario.patient_profile)

        for init_iv in scenario.initial_interventions:
            iname = slugify_label(init_iv['name'])
            if not iname:
                continue
            spec = scenario.intervention_catalog.get(iname)
            is_active = bool(init_iv.get('active', True))
            started_at = float(init_iv.get('started_at', 0.0))
            stopped_at = None if is_active else float(init_iv.get('stopped_at', 0.0))
            end_t = 0.0 if is_active else stopped_at
            active_h = float(init_iv.get('total_active_hours', max(0.0, end_t - started_at)))
            rate_v = float(init_iv['rate']) if exists(init_iv.get('rate')) else (float(spec.default_rate) if exists(spec) and exists(spec.default_rate) else None)
            dose_v = float(init_iv['dose']) if exists(init_iv.get('dose')) else None
            unit_v = str(init_iv.get('unit', spec.unit if exists(spec) else ''))

            if exists(spec) and spec.unit and unit_v:
                if exists(rate_v):
                    rate_v, unit_v, _ = convert_intervention_quantity(rate_v, unit_v, spec.unit, weight_kg = weight_kg_init, bsa_m2 = bsa_m2_init)
                elif exists(dose_v):
                    dose_v, unit_v, _ = convert_intervention_quantity(dose_v, unit_v, spec.unit, weight_kg = weight_kg_init, bsa_m2 = bsa_m2_init)

            mult = rate_time_multiplier_per_hour(unit_v)
            default_cum = (rate_v * active_h * mult) if exists(rate_v) else float(dose_v or 0.0)
            self.interventions[iname] = dict(
                name = iname,
                active = is_active,
                dose = dose_v,
                rate = rate_v,
                unit = unit_v,
                route = str(init_iv.get('route', spec.route if exists(spec) else 'iv')),
                started_at = started_at,
                last_given_at = float(init_iv.get('last_given_at', started_at)),
                last_updated_at = 0.0,
                stopped_at = stopped_at,
                cumulative_dose = float(init_iv.get('cumulative_dose', default_cum)),
                bolus_count = int(init_iv.get('bolus_count', 0)),
                total_active_hours = active_h,
            )
            if bool(init_iv.get('credit_timeliness', False)):
                self.intervention_first_time[iname] = started_at

        for init_b in scenario.initial_boluses:
            bname = slugify_label(init_b['name'])
            if not bname:
                continue
            tg = float(init_b.get('t_given', 0.0))
            dose_v = float(init_b.get('dose', 1.0))
            onset, hl, _ = self._bolus_half_life(bname)
            age0 = max(0.0, -tg)
            if onset > 1e-9 and age0 < onset:
                lvl0 = age0 / onset
                peaked0 = False
            else:
                lvl0 = math.pow(0.5, max(0.0, age0 - onset) / hl)
                peaked0 = True
            if (not peaked0) or lvl0 > 1e-4:
                self.active_boluses.append(dict(name = bname, dose = dose_v, t_given = tg, level = lvl0, peaked = peaked0))
            if bool(init_b.get('record_in_mar', False)):
                self.interventions[bname] = dict(
                    name = bname,
                    active = False,
                    dose = dose_v,
                    rate = None,
                    unit = str(init_b.get('unit', '')),
                    route = str(init_b.get('route', 'po')),
                    started_at = tg,
                    last_given_at = tg,
                    last_updated_at = 0.0,
                    stopped_at = None,
                    cumulative_dose = dose_v,
                    bolus_count = 1,
                    total_active_hours = 0.0,
                )

    def _init_initial_observations(self, scenario: ClinicalScenario):
        init_vars: list[str] = []
        for vk in (*scenario.initial_observed_vars, *scenario.continuous_monitors):
            if vk not in init_vars and vk in self.latent_vars:
                init_vars.append(vk)

        init_series: dict[str, list[dict[str, Any]]] = {}
        for vkey in init_vars:
            pt = self._sample_single_var(vkey, t = 0.0, specimen_id = self._next_specimen_id(), apply_artifact = False)
            self._append_observed_point(vkey, pt)
            init_series.setdefault(vkey, []).append(pt)

        if not exists(self.expert_session):
            return

        if self.interventions:
            self.expert_session.interventions = copy.deepcopy(self.interventions)
            self.expert_session._last_clock_hours = 0.0
        self._sync_expert(
            present = self.observed_present,
            absent = self.observed_absent,
            series = init_series or None,
            events = self.observed_events or None,
            reactive_facts = self.observed_reactive_facts or None,
            backward_facts = self.observed_backward_facts or None,
            now = 0.0,
        )

    # expert engine coupling & schema alignment helpers

    def _map_key(self, key: str) -> str:
        return self.alias_map.get(key, key)

    def _create_expert_session(self) -> ExpertSession | None:
        if not exists(self.expert_engine):
            return None
        expert_units: dict[str, str] = {}
        for k, u in self.scenario.measurement_units.items():
            mk = self._map_key(k)
            if mk in self.expert_engine.units:
                expert_units[mk] = u
        return self.expert_engine.start_session(
            session_id = self.scenario.scenario_id,
            persist_diagnoses = self.persist_diagnoses,
            patient_profile = self.scenario.patient_profile,
            measurement_units = expert_units or None,
        )

    def _filter_series_for_expert(self, series: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        if not series or not exists(self.expert_engine):
            return series
        known_units = self.expert_engine.units
        out: dict[str, list[dict[str, Any]]] = {}
        for sk, pts in series.items():
            mk = self._map_key(sk)
            if mk in known_units:
                out.setdefault(mk, []).extend(copy.deepcopy(pts))
            else:
                out.setdefault(mk, []).extend({k: v for k, v in p.items() if k != 'unit'} for p in pts)
        return out

    def _sync_expert(
        self,
        *,
        present: list[str] = (),
        absent: list[str] = (),
        series: dict[str, list[dict[str, Any]]] | None = None,
        events: dict[str, list[float]] | None = None,
        reactive_facts: list[str] | None = None,
        retract_reactive_facts: list[str] = (),
        backward_facts: dict[str, Any] | None = None,
        interventions: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        if not exists(self.expert_session):
            return None
        mapped_present = [self._map_key(f) for f in present]
        mapped_absent = [self._map_key(f) for f in absent]
        mapped_series = self._filter_series_for_expert(series) if exists(series) else None
        mapped_events = {self._map_key(k): list(v) for k, v in events.items()} if exists(events) else None
        mapped_rf = [self._map_key(r) for r in reactive_facts] if exists(reactive_facts) else []
        mapped_retract_rf = [self._map_key(r) for r in retract_reactive_facts]
        # project mapped findings to bare reactive facts when finding_to_reactive_facts is configured
        if self.finding_to_reactive_facts:
            for f in present:
                if f in self.finding_to_reactive_facts:
                    mapped_rf.append(self.finding_to_reactive_facts[f])
            for f in absent:
                if f in self.finding_to_reactive_facts:
                    mapped_retract_rf.append(self.finding_to_reactive_facts[f])
        return self.expert_session.update(
            present = mapped_present,
            absent = mapped_absent,
            series = mapped_series or None,
            events = mapped_events or None,
            reactive_facts = mapped_rf or None,
            retract_reactive_facts = mapped_retract_rf,
            backward_facts = backward_facts or None,
            interventions = interventions,
            now = now,
        )

    # inspect symbol alignment between scenario observables and coupled ExpertEngine kb

    def check_kb_alignment(self) -> dict[str, Any]:
        if not exists(self.expert_engine):
            return dict(coupled = False, matched_symbols = [], unmatched_kb_findings = [], unmatched_reactive_keys = [], overlap_ratio = 0.0)
        world_vars = {self._map_key(k) for k in self.latent_vars}
        world_flags = {self._map_key(k) for k in self.latent_flags}
        world_rf = (
            set(self.finding_to_reactive_facts.values())
            | set(self.observed_reactive_facts)
            | {rf for cat in self.scenario.order_catalog.values() for rf in cat.reveals_reactive_facts}
        )
        profile_meas = {
            'age_years', 'age_days', 'age_months', 'age_adjusted_ddimer_uln', 'sex_female',
            'height_cm', 'weight_kg', 'ibw_kg', 'bmi', 'bsa_m2', 'adj_bw_kg', 'cockcroft_gault_crcl',
            'gestational_age_weeks', 'trimester',
        }
        derived_internal: set[str] = set()
        for tspec in getattr(self.expert_engine, 'temporal', None) or ():
            if isinstance(tspec, dict):
                if tspec.get('id'):
                    derived_internal.add(str(tspec['id']))
                if tspec.get('assert_fact'):
                    derived_internal.add(str(tspec['assert_fact']))
                if tspec.get('derive_finding'):
                    derived_internal.add(str(tspec['derive_finding']))
        world_all = world_vars | world_flags | world_rf | profile_meas | derived_internal

        kb_findings: set[str] = set()
        if exists(self.expert_engine.hypotheses):
            hkb = self.expert_engine.hypotheses.kb
            for cm in hkb.get('computed_metrics', []):
                if cm.get('id'):
                    derived_internal.add(str(cm['id']))
            for fid, fdef in _iter_keyed(hkb.get('findings', {})):
                if isinstance(fdef, dict) and fdef.get('derived_only'):
                    derived_internal.add(str(fid))
                else:
                    kb_findings.add(str(fid))
            for r in hkb.get('rules', []):
                if r.get('derive_finding'):
                    derived_internal.add(str(r['derive_finding']))
                for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                    if c.get('finding_id'):
                        kb_findings.add(str(c['finding_id']))
            kb_findings -= derived_internal
            world_all |= derived_internal

        kb_reactive_ext: set[str] = set()
        if exists(self.expert_engine.reactive):
            rspec = self.expert_engine.reactive.spec
            for b in rspec.get('binds', []):
                if b.get('name'):
                    derived_internal.add(str(b['name']))
            for r in rspec.get('rules', []):
                for a in r.get('assert_facts') or ():
                    derived_internal.add(a if isinstance(a, str) else str(a['key']))
            world_all |= derived_internal
            for r in rspec.get('rules', []):
                for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                    k = c.get('key')
                    if k and not any(k.startswith(p) for p in (
                        'hypothesis:', 'active_hypothesis:', 'critical_differential:',
                        'finding:', 'absent_finding:', 'hyp_alert:', 'calc:', 'backward:',
                        'specimen_', 'active_intervention:', 'intervention_given:',
                        'cumulative_', 'rate_', 'hours_on_', 'hours_since_',
                        'chronic:', 'patient_sex:', 'patient_state:', 'allergy:', 'home_med:', 'profile:', 'profile_',
                        'cockcroft_gault_crcl', 'bmi', 'ibw_kg', 'adj_bw_kg',
                        'gestational_age_weeks', 'trimester', 'age_years', 'age_days', 'age_months',
                    )):
                        kb_reactive_ext.add(str(k))

        matched = sorted(world_all & kb_findings)
        unmatched_kb = sorted(kb_findings - world_all)
        unmatched_reactive = sorted(kb_reactive_ext - world_all)
        return dict(
            coupled = True,
            matched_symbols = matched,
            unmatched_kb_findings = unmatched_kb,
            unmatched_reactive_keys = unmatched_reactive,
            overlap_ratio = round(len(matched) / max(1, len(kb_findings)), 4),
        )

    # physiological & state-integrated monotonic PK helpers

    def _next_specimen_id(self) -> str:
        self.specimen_seq += 1
        return f'sp_{self.specimen_seq:04d}'

    def _append_observed_point(self, var_key: str, pt: dict[str, Any]):
        buf = self.observed_series.setdefault(var_key, [])
        buf.append(pt)
        # maintain timestamp order so out-of-order delayed lab returns never shadow newer poc draws
        buf.sort(key = lambda p: float(p.get('t', 0.0)))

    def _clamp_var(self, key: str, val: float) -> float:
        if not math.isfinite(val):
            raise ValueError(f'non-finite physiological value {val!r} for {key!r}')
        if key in self.scenario.var_bounds:
            lo, hi = self.scenario.var_bounds[key]
            return max(lo, min(hi, val))
        return val

    def _recompute_derived_latent_vars(self):
        declared_ids: set[str] = set()
        if self.scenario.derived_vars:
            prof_meas, _ = derive_patient_profile_metrics(self.scenario.patient_profile, self.latent_vars)
            env: dict[str, float] = {**prof_meas, **self.latent_vars}
            for spec in self.scenario.derived_vars:
                vid = spec.get('id') or spec.get('name') or spec.get('var')
                if not vid:
                    continue
                declared_ids.add(str(vid))
                val = eval_math_expr_py(spec, env)
                if exists(val):
                    clamped = round(self._clamp_var(str(vid), val), DEFAULT_ROUND_DIGITS)
                    self.latent_vars[str(vid)] = clamped
                    env[str(vid)] = clamped
        # fallback for scenarios that declare anion_gap without explicit derived_vars
        if 'anion_gap' not in declared_ids and all(k in self.latent_vars for k in ('sodium', 'chloride', 'bicarbonate')) and 'anion_gap' in self.latent_vars:
            ag = self.latent_vars['sodium'] - self.latent_vars['chloride'] - self.latent_vars['bicarbonate']
            self.latent_vars['anion_gap'] = round(self._clamp_var('anion_gap', ag), DEFAULT_ROUND_DIGITS)

    def _bolus_half_life(self, name: str) -> tuple[float, float, float]:
        pk = self.scenario.bolus_pk.get(name)
        onset = max(0.0, float(pk.onset_hours)) if exists(pk) else 0.05
        hl = max(1e-4, float(pk.half_life_hours)) if exists(pk) else 1.0
        if exists(pk):
            cr = self.latent_vars.get('serum_creatinine', 1.0)
            if cr >= float(pk.renal_cr_threshold):
                hl *= float(pk.renal_half_life_multiplier)
            for mod in pk.half_life_modifiers:
                pred = mod.get('predicate')
                pred_obj = pred if isinstance(pred, PredicateSpec) else PredicateSpec.from_dict(pred)
                if self._eval_predicate(pred_obj):
                    hl *= float(mod.get('factor', 1.0))
        hl = max(1e-4, hl)
        ref = float(pk.reference_dose) if exists(pk) and float(pk.reference_dose) > 0.0 else 1.0
        return onset, hl, ref

    def _bolus_effect_strength(self, intervention_name: str) -> float:
        name = slugify_label(intervention_name)
        total = 0.0
        for b in self.active_boluses:
            if b['name'] != name:
                continue
            _, _, ref = self._bolus_half_life(name)
            dose_scale = float(b.get('dose', ref)) / ref
            total += dose_scale * float(b.get('level', 0.0))
        return total

    # advance each bolus compartment over [t0, t1] via state-integrated monotonic kinetics (non-increasing after peak)

    def _advance_bolus_compartments(self, t0: float, t1: float) -> dict[str, float]:
        dt = t1 - t0
        if dt <= 1e-12:
            return {}
        ln2 = math.log(2.0)
        mean_by_name: dict[str, float] = {}
        for b in self.active_boluses:
            name = b['name']
            tg = float(b['t_given'])
            if t1 <= tg:
                continue
            onset, hl, ref = self._bolus_half_life(name)
            dose_scale = float(b.get('dose', ref)) / ref
            t_peak = tg + onset
            lvl = float(b.get('level', 0.0))
            peaked = bool(b.get('peaked', False))
            seg_int = 0.0

            # segment 1: linear ramp [max(t0, tg), min(t1, t_peak)]
            if not peaked and onset > 1e-9:
                ra = max(t0, tg)
                rb = min(t1, t_peak)
                if rb > ra:
                    new_lvl = min(1.0, max(lvl, (rb - tg) / onset))
                    seg_int += 0.5 * (lvl + new_lvl) * (rb - ra)
                    lvl = new_lvl
                if t1 >= t_peak - 1e-9:
                    lvl = 1.0
                    peaked = True
            elif not peaked:
                lvl = 1.0
                peaked = True

            # segment 2: monotonic exponential decay [max(t0, t_peak), t1] using current half-life
            da = max(t0, t_peak)
            db = t1
            if peaked and db > da:
                decay_dt = db - da
                factor = math.pow(0.5, decay_dt / hl)
                inv_k = hl / ln2
                seg_int += lvl * inv_k * (1.0 - factor)
                lvl = lvl * factor

            b['level'] = lvl
            b['peaked'] = peaked
            mean_by_name[name] = mean_by_name.get(name, 0.0) + dose_scale * (seg_int / dt)
        return mean_by_name

    def _eval_predicate(self, pred: PredicateSpec) -> bool:
        if exists(pred.min_hours) and self.t_hours < float(pred.min_hours) - 1e-9:
            return False
        if exists(pred.max_hours) and self.t_hours > float(pred.max_hours) + 1e-9:
            return False
        for fl in pred.when_flags:
            if not self.latent_flags.get(fl, False):
                return False
        for fl in pred.when_not_flags:
            if self.latent_flags.get(fl, False):
                return False
        for of in pred.when_observed_findings:
            if of not in self.observed_present:
                return False
        for of in pred.when_not_observed_findings:
            if of in self.observed_present:
                return False
        for of in pred.when_observed_absent_findings:
            if of not in self.observed_absent:
                return False
        for of in pred.when_not_observed_absent_findings:
            if of in self.observed_absent:
                return False
        for vc in pred.when_vars:
            vk = vc['var']
            val = self._lookup_eval_var(vk)
            if not exists(val):
                return False
            if not _cmp_num(str(vc.get('op', 'gte')), val, float(vc['value'])):
                return False
        for iv in pred.when_active_interventions:
            key = slugify_label(iv)
            if not self.interventions.get(key, {}).get('active', False):
                return False
        for iv in pred.when_not_active_interventions:
            key = slugify_label(iv)
            if self.interventions.get(key, {}).get('active', False):
                return False
        for iv in pred.when_given_interventions:
            key = slugify_label(iv)
            if key not in self.interventions:
                return False
        for iv in pred.when_not_given_interventions:
            key = slugify_label(iv)
            if key in self.interventions:
                return False
        for bn in pred.when_active_boluses:
            if self._bolus_effect_strength(bn) <= 0.05:
                return False
        for bn in pred.when_not_active_boluses:
            if self._bolus_effect_strength(bn) > 0.05:
                return False
        return True

    def _lookup_eval_var(self, key: str) -> float | None:
        if key in self.latent_vars:
            return float(self.latent_vars[key])
        if key.startswith('cumulative_'):
            iv = key[len('cumulative_'):]
            return float(self.interventions.get(iv, {}).get('cumulative_dose', 0.0))
        if key.startswith('rate_'):
            iv = key[len('rate_'):]
            rec = self.interventions.get(iv, {})
            return float(rec.get('rate', 0.0) or 0.0) if rec.get('active') else 0.0
        if key.startswith('hours_on_'):
            iv = key[len('hours_on_'):]
            return float(self.interventions.get(iv, {}).get('total_active_hours', 0.0))
        if key.startswith('hours_since_'):
            iv = key[len('hours_since_'):]
            rec = self.interventions.get(iv)
            if exists(rec) and exists(rec.get('last_given_at')):
                return max(0.0, self.t_hours - float(rec['last_given_at']))
            evs = self.observed_events.get(iv)
            if evs:
                return max(0.0, self.t_hours - float(evs[-1]))
            return None
        if key.startswith('bolus_effect_'):
            iv = key[len('bolus_effect_'):]
            return self._bolus_effect_strength(iv)
        if key.startswith('delta_from_start_'):
            vk = key[len('delta_from_start_'):]
            if vk in self.latent_vars and vk in self._initial_latent_vars:
                return float(self.latent_vars[vk]) - float(self._initial_latent_vars[vk])
            return None
        m_win = re.match(r'^(max_increase|max_decrease|window_delta)_([a-zA-Z0-9_]+)_([0-9]+(?:\.[0-9]+)?)h$', key)
        if m_win:
            op_w, vk, h_str = m_win.group(1), m_win.group(2), m_win.group(3)
            if vk not in self.latent_vars:
                return None
            win_h = float(h_str)
            cutoff = self.t_hours - win_h
            pts: list[tuple[float, float]] = [(float(t), float(snap[vk])) for t, snap in self.latent_history if vk in snap]
            if not pts or pts[-1][0] < self.t_hours - 1e-9:
                pts.append((self.t_hours, float(self.latent_vars[vk])))
            in_win = [(t, v) for t, v in pts if t >= cutoff - 1e-9]
            before = [(t, v) for t, v in pts if t < cutoff - 1e-9]
            vals: list[float] = []
            if before and in_win and in_win[0][0] > cutoff + 1e-9:
                t_prev, v_prev = before[-1]
                t_next, v_next = in_win[0]
                if t_next > t_prev + 1e-12:
                    frac = (cutoff - t_prev) / (t_next - t_prev)
                    vals.append(v_prev + frac * (v_next - v_prev))
            vals.extend(v for _, v in in_win)
            if len(vals) < 2:
                return 0.0
            if op_w == 'window_delta':
                return vals[-1] - vals[0]
            if op_w == 'max_increase':
                min_sf = vals[0]
                best = 0.0
                for v in vals[1:]:
                    best = max(best, v - min_sf)
                    min_sf = min(min_sf, v)
                return best
            if op_w == 'max_decrease':
                max_sf = vals[0]
                best = 0.0
                for v in vals[1:]:
                    best = max(best, max_sf - v)
                    max_sf = max(max_sf, v)
                return best
        return None

    def _sample_single_var(
        self,
        var_key: str,
        *,
        t: float,
        specimen_id: str,
        catalog_item: OrderCatalogItem | None = None,
        apply_artifact: bool = False,
        requested_unit: str | None = None,
    ) -> dict[str, Any]:
        true_val = float(self.latent_vars[var_key])
        quality = 'valid'

        if apply_artifact and exists(catalog_item) and catalog_item.artifact_quality != 'valid':
            targets = catalog_item.artifact_vars or catalog_item.reveals_vars
            if var_key in targets:
                quality = catalog_item.artifact_quality
                true_val += float(catalog_item.artifact_bias)

        if self.enable_noise and exists(catalog_item) and catalog_item.noise_sd > 0.0:
            true_val += self._rng.gauss(0.0, float(catalog_item.noise_sd))

        out_unit = requested_unit or (catalog_item.unit if exists(catalog_item) and catalog_item.unit else self.scenario.measurement_units.get(var_key, ''))
        canon_unit = self.scenario.measurement_units.get(var_key, '')
        analyte = catalog_item.analyte if exists(catalog_item) and catalog_item.analyte else ''
        if out_unit and canon_unit and out_unit != canon_unit and analyte:
            true_val = convert_clinical_unit(true_val, canon_unit, out_unit, analyte = analyte)

        pt: dict[str, Any] = dict(
            t = round(t, DEFAULT_ROUND_DIGITS),
            value = round(true_val, DEFAULT_ROUND_DIGITS),
            quality = quality,
            specimen_id = specimen_id,
        )
        if out_unit:
            pt['unit'] = out_unit
        return pt

    def _integrate_substep(self, sub_dt: float):
        t0 = self.t_hours
        t1 = t0 + sub_dt

        # record complication predicate status BEFORE substep for trapezoidal crossing timers
        pre_comp_true = {
            comp.id: self._eval_predicate(comp.predicate)
            for comp in self.scenario.complications
            if comp.id not in self.fired_complications
        }

        # 1. integrate active infusions & monotonic bolus pk compartments at full float precision
        for rec in self.interventions.values():
            if not rec.get('active'):
                continue
            rec['total_active_hours'] = float(rec.get('total_active_hours', 0.0)) + sub_dt
            rate = rec.get('rate')
            if exists(rate) and math.isfinite(float(rate)):
                mult = rate_time_multiplier_per_hour(str(rec.get('unit', '')))
                rec['cumulative_dose'] = float(rec.get('cumulative_dose', 0.0)) + float(rate) * sub_dt * mult
            rec['last_updated_at'] = round(t1, DEFAULT_ROUND_DIGITS)

        bolus_means = self._advance_bolus_compartments(t0, t1)

        # 2. evaluate physiological drift rules over [t0, t1]
        deltas: dict[str, float] = {}
        cr = self.latent_vars.get('serum_creatinine', 1.0)
        for rule in self.scenario.drift_rules:
            if rule.var not in self.latent_vars:
                continue
            if not self._eval_predicate(rule.predicate):
                continue

            if exists(rule.target_value) and exists(rule.half_life_hours) and float(rule.half_life_hours) > 0:
                cur = self.latent_vars[rule.var]
                alpha = 1.0 - math.pow(0.5, sub_dt / float(rule.half_life_hours))
                dv = (float(rule.target_value) - cur) * alpha
            else:
                rate = float(rule.rate_per_hour)
                if exists(rule.scale_by_var):
                    sv = self._lookup_eval_var(rule.scale_by_var)
                    rate *= float(sv) if exists(sv) else 0.0
                if exists(rule.scale_by_intervention_rate):
                    iv = slugify_label(rule.scale_by_intervention_rate)
                    rec = self.interventions.get(iv, {})
                    r_val = float(rec.get('rate', 0.0) or 0.0) if rec.get('active') else 0.0
                    rate *= r_val
                if exists(rule.scale_by_bolus_effect):
                    rate *= bolus_means.get(slugify_label(rule.scale_by_bolus_effect), 0.0)
                if exists(rule.renal_amplification_cr_threshold) and cr >= float(rule.renal_amplification_cr_threshold):
                    rate *= float(rule.renal_amplification_factor)
                for mod in rule.rate_modifiers:
                    pred = mod.get('predicate')
                    pred_obj = pred if isinstance(pred, PredicateSpec) else PredicateSpec.from_dict(pred)
                    if self._eval_predicate(pred_obj):
                        rate *= float(mod.get('factor', 1.0))
                dv = rate * sub_dt

            deltas[rule.var] = deltas.get(rule.var, 0.0) + dv

        for vkey, dv in deltas.items():
            self.latent_vars[vkey] = round(self._clamp_var(vkey, self.latent_vars[vkey] + dv), DEFAULT_ROUND_DIGITS)

        self._recompute_derived_latent_vars()
        self.t_hours = round(t1, DEFAULT_ROUND_DIGITS)
        self.latent_history.append((self.t_hours, dict(self.latent_vars)))

        # 3. evaluate flag transitions
        new_pres, new_abs, new_rf, retract_rf = self._apply_flag_transitions()

        # 4. evaluate complication triggers (trapezoidal crossing timers)
        self._evaluate_complications(sub_dt, pre_comp_true = pre_comp_true)

        # 5. per-bolus pruning & latent clinical status update
        self._prune_boluses_and_update_status()

        return new_pres, new_abs, new_rf, retract_rf

    def _apply_flag_transitions(self) -> tuple[list[str], list[str], list[str], list[str]]:
        new_pres: list[str] = []
        new_abs: list[str] = []
        new_rf: list[str] = []
        retract_rf: list[str] = []
        for ft in self.scenario.flag_transitions:
            if self._eval_predicate(ft.predicate):
                self.latent_flags[ft.flag] = bool(ft.value)
                if exists(ft.also_report_finding) and ft.also_report_finding not in self.observed_present:
                    if ft.also_report_finding in self.observed_absent:
                        self.observed_absent.remove(ft.also_report_finding)
                    self.observed_present.append(ft.also_report_finding)
                    new_pres.append(ft.also_report_finding)
                if exists(ft.also_report_absent) and ft.also_report_absent not in self.observed_absent:
                    if ft.also_report_absent in self.observed_present:
                        self.observed_present.remove(ft.also_report_absent)
                    self.observed_absent.append(ft.also_report_absent)
                    new_abs.append(ft.also_report_absent)
                if exists(ft.also_report_reactive_fact) and ft.also_report_reactive_fact not in self.observed_reactive_facts:
                    self.observed_reactive_facts.append(ft.also_report_reactive_fact)
                    new_rf.append(ft.also_report_reactive_fact)
                if exists(ft.also_retract_reactive_fact) and ft.also_retract_reactive_fact in self.observed_reactive_facts:
                    self.observed_reactive_facts.remove(ft.also_retract_reactive_fact)
                    retract_rf.append(ft.also_retract_reactive_fact)
        return new_pres, new_abs, new_rf, retract_rf

    def _evaluate_complications(
        self,
        sub_dt: float,
        *,
        instant_only: bool = False,
        pre_comp_true: dict[str, bool] | None = None,
    ):
        changed_vars = False
        for comp in self.scenario.complications:
            if comp.id in self.fired_complications:
                continue
            if instant_only and float(comp.sustained_hours_required) > 1e-9:
                continue
            post_true = self._eval_predicate(comp.predicate)
            if post_true:
                was_true = pre_comp_true.get(comp.id, True) if exists(pre_comp_true) else True
                dt_credit = sub_dt if was_true else (0.5 * sub_dt)
                self.complication_timers[comp.id] = self.complication_timers.get(comp.id, 0.0) + dt_credit
                if self.complication_timers[comp.id] + 1e-9 >= float(comp.sustained_hours_required):
                    self.fired_complications.add(comp.id)
                    for fl in comp.set_flags:
                        self.latent_flags[fl] = True
                    for vk, dv in comp.var_deltas.items():
                        if vk in self.latent_vars:
                            self.latent_vars[vk] = round(self._clamp_var(vk, self.latent_vars[vk] + float(dv)), DEFAULT_ROUND_DIGITS)
                            changed_vars = True
                    self.adverse_events.append(dict(
                        id = comp.id,
                        name = comp.name,
                        severity = comp.severity,
                        t_hours = self.t_hours,
                        description = comp.description,
                        causes_death = comp.causes_death,
                    ))
                    if comp.causes_death:
                        self.status = 'deceased'
            elif not instant_only:
                self.complication_timers[comp.id] = 0.0
        if changed_vars:
            self._recompute_derived_latent_vars()
            if self.latent_history and abs(self.latent_history[-1][0] - self.t_hours) <= 1e-9:
                self.latent_history[-1] = (self.t_hours, dict(self.latent_vars))
            else:
                self.latent_history.append((self.t_hours, dict(self.latent_vars)))

    def _prune_boluses_and_update_status(self):
        # prune each bolus individually only after it has peaked and decayed below threshold
        self.active_boluses = [
            b for b in self.active_boluses
            if (not b.get('peaked', False)) or float(b.get('level', 0.0)) > 1e-4
        ]
        if self.status != 'deceased':
            if exists(self.scenario.resolved_predicate) and self._eval_predicate(self.scenario.resolved_predicate):
                self.status = 'resolved'
            elif exists(self.scenario.stabilized_predicate) and self._eval_predicate(self.scenario.stabilized_predicate):
                self.status = 'stabilized'
            else:
                self.status = 'active'

    # sample variables/findings for a catalog order (one blood tube accession per draw; artifact scoped to artifact_vars)

    def _capture_order_payload(
        self,
        okey: str,
        *,
        cat: OrderCatalogItem,
        t: float,
        unit: str | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        values: dict[str, dict[str, Any]] = {}
        findings: dict[str, str] = {}
        tube_id = self._next_specimen_id()
        apply_artifact = False
        if cat.artifact_quality != 'valid':
            if (not cat.artifact_once) or (not self.artifact_consumed.get(cat.key, False)):
                apply_artifact = True
                self.artifact_consumed[cat.key] = True

        multi_var = len([vk for vk in cat.reveals_vars if vk in self.latent_vars]) > 1
        for vk in cat.reveals_vars:
            if vk in self.latent_vars:
                sid = f'{tube_id}:{vk}' if multi_var else tube_id
                values[vk] = self._sample_single_var(
                    vk,
                    t = t,
                    specimen_id = sid,
                    catalog_item = cat,
                    apply_artifact = apply_artifact,
                    requested_unit = unit,
                )
        for fid in cat.reveals_findings:
            findings[fid] = 'present' if bool(self.latent_flags.get(fid, False)) else 'absent'
        return values, findings

    def _capture_order_structured(self, cat: OrderCatalogItem) -> tuple[list[str], dict[str, Any]]:
        rf_list: list[str] = []
        for fk in cat.reveals_reactive_facts:
            if fk in self.latent_flags:
                if self.latent_flags[fk]:
                    rf_list.append(fk)
            else:
                rf_list.append(fk)
        bf_dict = copy.deepcopy(cat.reveals_backward_facts)
        return rf_list, bf_dict

    def _materialize_due_orders(
        self,
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[str], list[str], list[str], dict[str, Any]]:
        due: list[dict[str, Any]] = []
        still_pending: list[dict[str, Any]] = []
        new_series: dict[str, list[dict[str, Any]]] = {}
        new_present: list[str] = []
        new_absent: list[str] = []
        new_rf: list[str] = []
        new_bf: dict[str, Any] = {}

        for order in self.pending_orders:
            if float(order['ready_at']) <= self.t_hours + 1e-9:
                cat = self.scenario.order_catalog.get(order['order_key'])
                if exists(order.get('captured_values')) or exists(order.get('captured_findings')):
                    values = copy.deepcopy(order.get('captured_values') or {})
                    findings = dict(order.get('captured_findings') or {})
                    rf_list = list(order.get('captured_reactive_facts') or ())
                    bf_dict = copy.deepcopy(dict(order.get('captured_backward_facts') or {}))
                elif exists(cat):
                    sample_t = float(order['ready_at']) if order.get('sample_at') == 'ready' else float(order['ordered_at'])
                    values, findings = self._capture_order_payload(
                        order['order_key'],
                        cat = cat,
                        t = sample_t,
                        unit = order.get('unit'),
                    )
                    rf_list, bf_dict = self._capture_order_structured(cat)
                else:
                    values, findings, rf_list, bf_dict = {}, {}, [], {}

                for vk, pt in values.items():
                    self._append_observed_point(vk, pt)
                    new_series.setdefault(vk, []).append(pt)
                for fid, polarity in findings.items():
                    if polarity == 'present':
                        if fid in self.observed_absent:
                            self.observed_absent.remove(fid)
                        if fid not in self.observed_present:
                            self.observed_present.append(fid)
                        new_present.append(fid)
                    else:
                        if fid in self.observed_present:
                            self.observed_present.remove(fid)
                        if fid not in self.observed_absent:
                            self.observed_absent.append(fid)
                        new_absent.append(fid)
                for fk in rf_list:
                    if fk not in self.observed_reactive_facts:
                        self.observed_reactive_facts.append(fk)
                    if fk not in new_rf:
                        new_rf.append(fk)
                if bf_dict:
                    self.observed_backward_facts.update(bf_dict)
                    new_bf.update(bf_dict)

                due_item: dict[str, Any] = dict(
                    order_key = order['order_key'],
                    ordered_at = order['ordered_at'],
                    ready_at = order['ready_at'],
                    kind = order['kind'],
                    values = values,
                    findings = findings,
                )
                if rf_list:
                    due_item['reactive_facts'] = rf_list
                if bf_dict:
                    due_item['backward_facts'] = bf_dict
                due.append(due_item)
                if order['order_key'] not in self.completed_orders:
                    self.completed_orders.append(order['order_key'])
            else:
                still_pending.append(order)

        self.pending_orders = still_pending
        return due, new_series, new_present, new_absent, new_rf, new_bf

    def _record_trajectory_point(self, event: str):
        self.trajectory.append(dict(
            step = self.step_count,
            t_hours = self.t_hours,
            event = event,
            status = self.status,
            latent_vars = copy.deepcopy(self.latent_vars),
            active_interventions = sorted(k for k, v in self.interventions.items() if v.get('active')),
            adverse_events = [a['id'] for a in self.adverse_events],
            active_diagnoses = list(self.expert_session.last_result.get('active_diagnoses', ())) if exists(self.expert_session) else [],
        ))

    # public action interface

    def advance_time(self, dt_hours: float) -> dict[str, Any]:
        dt = float(dt_hours)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f'dt_hours must be finite and >= 0, got {dt!r}')
        self.step_count += 1
        target_t = round(self.t_hours + dt, DEFAULT_ROUND_DIGITS)

        all_new_series: dict[str, list[dict[str, Any]]] = {}
        finding_polarity: dict[str, bool] = {}
        rf_polarity: dict[str, bool] = {}
        all_new_bf: dict[str, Any] = {}
        all_due: list[dict[str, Any]] = []

        def _collect_due():
            due, ns, dp, da, drf, dbf = self._materialize_due_orders()
            all_due.extend(due)
            for sk, pts in ns.items():
                all_new_series.setdefault(sk, []).extend(pts)
            for f in dp:
                finding_polarity[f] = True
            for f in da:
                finding_polarity[f] = False
            for r in drf:
                rf_polarity[r] = True
            all_new_bf.update(dbf)

        rem = dt
        while rem > 1e-9 and self.status != 'deceased':
            step_h = min(rem, self.max_substep_hours)
            for po in self.pending_orders:
                gap = float(po['ready_at']) - self.t_hours
                if 1e-9 < gap < step_h:
                    step_h = gap
            np, na, nrf, rrf = self._integrate_substep(step_h)
            for f in np:
                finding_polarity[f] = True
            for f in na:
                finding_polarity[f] = False
            for r in nrf:
                rf_polarity[r] = True
            for r in rrf:
                rf_polarity[r] = False
            _collect_due()
            rem = max(0.0, target_t - self.t_hours)

        if dt == 0.0:
            _collect_due()

        # live bedside continuous telemetry monitors auto-update at zero cost
        if dt > 0.0 and self.scenario.continuous_monitors:
            for mkey in self.scenario.continuous_monitors:
                if mkey in self.latent_vars:
                    pt = self._sample_single_var(
                        mkey,
                        t = self.t_hours,
                        specimen_id = self._next_specimen_id(),
                        apply_artifact = False,
                    )
                    self._append_observed_point(mkey, pt)
                    all_new_series.setdefault(mkey, []).append(pt)

        final_pres = [f for f, pol in finding_polarity.items() if pol]
        final_abs = [f for f, pol in finding_polarity.items() if not pol]
        final_rf = [r for r, pol in rf_polarity.items() if pol]
        final_retract_rf = [r for r, pol in rf_polarity.items() if not pol]

        expert_out = self._sync_expert(
            present = final_pres,
            absent = final_abs,
            series = all_new_series or None,
            reactive_facts = final_rf or None,
            retract_reactive_facts = final_retract_rf,
            backward_facts = all_new_bf or None,
            now = self.t_hours,
        )

        self._record_trajectory_point(event = f'advance_time({dt}h)')
        return dict(
            t_hours = self.t_hours,
            status = 'deceased' if self.status == 'deceased' else 'alive',
            results_returned = all_due,
            pending_orders = len(self.pending_orders),
            adverse_events = list(self.adverse_events),
            expert = self._compact_expert(expert_out),
        )

    def _compact_expert(self, out: dict[str, Any] | None) -> dict[str, Any] | None:
        if not exists(out):
            return None
        r = out.get('reactive') or {}
        return dict(
            active_diagnoses = list(out.get('active_diagnoses', ())),
            persisted_diagnoses = list(out.get('persisted_diagnoses', ())),
            resolved_diagnoses = list(out.get('resolved_diagnoses', ())),
            retracted_diagnoses = list(out.get('retracted_diagnoses', ())),
            alerts = list(r.get('alerts', ())),
            suppressed_rules = list(r.get('suppressed_rules', ())),
            outputs = {k: v['value'] for k, v in r.get('outputs', {}).items()},
            backward = {k: vals[0]['value'] for k, vals in (out.get('backward') or {}).get('goal_findings', {}).items() if vals},
            recommended_measurements = list((out.get('hypotheses') or {}).get('recommended_measurements', ())) + list(out.get('missing_reactive_measurements', ())),
            recommended_reactive_facts = list(out.get('missing_reactive_facts', ())),
        )

    def _step_advance_time(self, action: dict[str, Any]) -> dict[str, Any]:
        try:
            if exists(action.get('dt_days')):
                dt = float(action['dt_days']) * 24.0
            elif exists(action.get('dt_minutes')):
                dt = float(action['dt_minutes']) / 60.0
            else:
                dt = float(action.get('dt_hours', 0.5))
        except (TypeError, ValueError):
            return dict(error = f'invalid time delta: {action!r}', t_hours = self.t_hours)
        if not math.isfinite(dt) or dt < 0.0:
            return dict(error = f'dt_hours must be finite and >= 0, got {dt!r}', t_hours = self.t_hours)
        return self.advance_time(dt)

    def _step_order(self, action: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        okey = str(action.get('key', action.get('order_key', action.get('lab_key', '')))).strip()
        cat = self.scenario.order_catalog.get(okey)
        if not exists(cat):
            return dict(
                error = f'unknown order key {okey!r}; valid catalog orders: {sorted(self.scenario.order_catalog)}',
                t_hours = self.t_hours,
            )

        turnaround = float(cat.turnaround_hours)
        cost = float(cat.cost)
        self.total_cost += cost
        sample_at = cat.effective_sample_at()
        order: dict[str, Any] = dict(
            order_key = okey,
            kind = cat.kind,
            ordered_at = self.t_hours,
            ready_at = round(self.t_hours + turnaround, DEFAULT_ROUND_DIGITS),
            unit = action.get('unit'),
            sample_at = sample_at,
        )
        if sample_at == 'order':
            cap_vals, cap_finds = self._capture_order_payload(okey, cat = cat, t = self.t_hours, unit = action.get('unit'))
            cap_rf, cap_bf = self._capture_order_structured(cat)
            order['captured_values'] = cap_vals
            order['captured_findings'] = cap_finds
            order['captured_reactive_facts'] = cap_rf
            order['captured_backward_facts'] = cap_bf

        self.pending_orders.append(order)
        if turnaround <= 1e-9:
            due, ns, dp, da, drf, dbf = self._materialize_due_orders()
            expert_out = self._sync_expert(
                present = dp,
                absent = da,
                series = ns or None,
                reactive_facts = drf or None,
                backward_facts = dbf or None,
                now = self.t_hours,
            )
            self._record_trajectory_point(event = f'order:{okey}')
            return dict(
                order_key = okey,
                status = 'completed',
                cost = cost,
                t_hours = self.t_hours,
                results = due,
                expert = self._compact_expert(expert_out),
            )

        self._record_trajectory_point(event = f'order_pending:{okey}')
        return dict(
            order_key = okey,
            status = 'pending',
            cost = cost,
            ready_at = order['ready_at'],
            turnaround_hours = turnaround,
            t_hours = self.t_hours,
        )

    def _step_intervention(self, act: str, action: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        name = slugify_label(action.get('name', ''))
        if not name:
            return dict(error = 'intervention missing "name"', t_hours = self.t_hours)
        if name in self.scenario.initial_events:
            return dict(
                error = f'intervention name {name!r} conflicts with a clinical timeline event and cannot be administered',
                t_hours = self.t_hours,
            )
        if self.scenario.intervention_catalog and name not in self.scenario.intervention_catalog:
            return dict(
                error = f'unknown intervention {name!r}; valid catalog interventions: {sorted(self.scenario.intervention_catalog)}',
                t_hours = self.t_hours,
            )

        sub_act = dict(
            start_intervention = 'start',
            adjust_intervention = 'adjust',
            stop_intervention = 'stop',
            give_bolus = 'bolus',
        )[act]
        spec = self.scenario.intervention_catalog.get(name)
        weight_kg, bsa_m2 = _profile_dosing_scalars(self.scenario.patient_profile)

        unit = str(action.get('unit', '')).strip()
        route = str(action.get('route', '')).strip()
        rate: float | None = None
        dose: float | None = None

        for label, raw in (('rate', action.get('rate')), ('dose', action.get('dose'))):
            if not exists(raw):
                continue
            try:
                parsed = float(raw)
            except (TypeError, ValueError):
                return dict(error = f'non-numeric {label} {raw!r} for {name!r}', t_hours = self.t_hours)
            if not math.isfinite(parsed) or parsed <= 0.0:
                return dict(error = f'{label} must be finite and > 0 for {name!r}, got {parsed!r}', t_hours = self.t_hours)
            if label == 'rate':
                rate = parsed
            else:
                dose = parsed

        # normalize dimensional dosing units into the canonical intervention spec unit
        if exists(spec) and spec.unit:
            if exists(rate) and unit:
                rate, unit, ok_u = convert_intervention_quantity(rate, unit, spec.unit, weight_kg = weight_kg, bsa_m2 = bsa_m2)
                if not ok_u:
                    return dict(error = f'incompatible unit {unit!r} for {name!r}; expected {spec.unit!r} (or convertible equivalent)', t_hours = self.t_hours)
            elif exists(dose) and unit:
                dose, unit, ok_u = convert_intervention_quantity(dose, unit, spec.unit, weight_kg = weight_kg, bsa_m2 = bsa_m2)
                if not ok_u:
                    return dict(error = f'incompatible unit {unit!r} for {name!r}; expected {spec.unit!r} (or convertible equivalent)', t_hours = self.t_hours)
            elif not unit:
                unit = spec.unit

        rec = self.interventions.get(name)
        if sub_act == 'stop':
            if not exists(rec) or not rec.get('active'):
                return dict(warning = f'intervention {name!r} was not active', t_hours = self.t_hours, status = 'alive')
        elif sub_act == 'adjust':
            if not exists(rec) or not rec.get('active'):
                return dict(error = f'cannot adjust inactive/unstarted intervention {name!r}; use start_intervention first', t_hours = self.t_hours)
            if not exists(rate):
                return dict(error = f'adjust_intervention for {name!r} requires positive "rate"', t_hours = self.t_hours)
        elif sub_act == 'start':
            if not exists(rate) and not exists(dose):
                if exists(spec) and exists(spec.default_rate):
                    rate = float(spec.default_rate)
                elif exists(spec) and exists(spec.default_dose):
                    dose = float(spec.default_dose)
                else:
                    return dict(error = f'start_intervention for {name!r} requires positive "rate" or "dose"', t_hours = self.t_hours)
        elif sub_act == 'bolus':
            if not exists(dose):
                dose = float(spec.default_dose) if exists(spec) and exists(spec.default_dose) else 1.0

        if not exists(rec):
            rec = dict(
                name = name,
                active = False,
                dose = None,
                rate = None,
                unit = unit or (spec.unit if exists(spec) else ''),
                route = route or (spec.route if exists(spec) else 'iv'),
                started_at = self.t_hours,
                last_given_at = self.t_hours,
                last_updated_at = self.t_hours,
                stopped_at = None,
                cumulative_dose = 0.0,
                bolus_count = 0,
                total_active_hours = 0.0,
            )
            self.interventions[name] = rec
        else:
            if unit:
                rec['unit'] = unit
            if route:
                rec['route'] = route

        # only credit critical_time_targets when the intervention meets therapeutic min_effective threshold
        meets_therapeutic = True
        if exists(spec):
            if sub_act in ('start', 'adjust') and exists(rate) and spec.min_effective_rate > 0.0:
                meets_therapeutic = (float(rate) >= float(spec.min_effective_rate) - 1e-9)
            elif sub_act == 'bolus' and exists(dose) and spec.min_effective_dose > 0.0:
                meets_therapeutic = (float(dose) >= float(spec.min_effective_dose) - 1e-9)
        if name not in self.intervention_first_time and sub_act != 'stop' and meets_therapeutic:
            self.intervention_first_time[name] = self.t_hours

        if sub_act == 'bolus':
            d_val = float(dose)
            rec['dose'] = d_val
            rec['cumulative_dose'] = round(float(rec['cumulative_dose']) + d_val, DEFAULT_ROUND_DIGITS)
            rec['bolus_count'] = int(rec['bolus_count']) + 1
            rec['last_given_at'] = self.t_hours
            rec['last_updated_at'] = self.t_hours
            onset, _, _ = self._bolus_half_life(name)
            self.active_boluses.append(dict(
                name = name,
                dose = d_val,
                t_given = self.t_hours,
                level = 1.0 if onset <= 1e-9 else 0.0,
                peaked = (onset <= 1e-9),
            ))
        elif sub_act in ('start', 'adjust'):
            if not rec['active']:
                rec['started_at'] = self.t_hours
            rec['active'] = True
            rec['stopped_at'] = None
            if exists(rate):
                rec['rate'] = rate
            if exists(dose):
                rec['dose'] = dose
                if sub_act == 'start' and not exists(rate):
                    rec['cumulative_dose'] = round(float(rec['cumulative_dose']) + dose, DEFAULT_ROUND_DIGITS)
            rec['last_given_at'] = self.t_hours
            rec['last_updated_at'] = self.t_hours
        elif sub_act == 'stop':
            rec['active'] = False
            rec['rate'] = 0.0
            rec['stopped_at'] = self.t_hours
            rec['last_updated_at'] = self.t_hours

        ev_key = f'{name}_stopped' if sub_act == 'stop' else name
        self.observed_events.setdefault(ev_key, []).append(self.t_hours)

        new_pres, new_abs, new_rf, retract_rf = self._apply_flag_transitions()
        self._evaluate_complications(0.0, instant_only = True)
        self._prune_boluses_and_update_status()

        iv_ev: dict[str, Any] = dict(
            name = name,
            action = sub_act,
            unit = rec['unit'],
            route = rec['route'],
            at_time = self.t_hours,
        )
        if sub_act == 'bolus':
            iv_ev['dose'] = float(dose)
        else:
            if exists(dose):
                iv_ev['dose'] = float(dose)
            if exists(rate):
                iv_ev['rate'] = float(rate)

        expert_out = self._sync_expert(
            present = new_pres,
            absent = new_abs,
            reactive_facts = new_rf or None,
            retract_reactive_facts = retract_rf,
            interventions = [iv_ev],
            events = {ev_key: [self.t_hours]},
            now = self.t_hours,
        )
        self._record_trajectory_point(event = f'{sub_act}:{name}')
        return dict(
            intervention = copy.deepcopy(rec),
            t_hours = self.t_hours,
            status = 'deceased' if self.status == 'deceased' else 'alive',
            adverse_events = list(self.adverse_events),
            expert = self._compact_expert(expert_out),
        )

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        act = str(action.get('action', '')).strip().lower()
        self.action_log.append(dict(t_hours = self.t_hours, action = copy.deepcopy(action)))

        if self.status == 'deceased' and act != 'consult_expert':
            return dict(error = 'patient is deceased; clinical actions cannot proceed', t_hours = self.t_hours, status = 'deceased')

        if act == 'advance_time':
            return self._step_advance_time(action)
        if act in ('order_lab', 'order_imaging', 'exam_or_history', 'order_test'):
            return self._step_order(action)
        if act in ('start_intervention', 'adjust_intervention', 'stop_intervention', 'give_bolus'):
            return self._step_intervention(act, action)

        if act == 'retract_specimen':
            self.step_count += 1
            sid = str(action.get('specimen_id', '')).strip()
            for skey in list(self.observed_series):
                self.observed_series[skey] = [p for p in self.observed_series[skey] if p.get('specimen_id') != sid]
            expert_out = self.expert_session.retract_specimen(sid) if exists(self.expert_session) else None
            self._record_trajectory_point(event = f'retract_specimen:{sid}')
            return dict(retracted_specimen = sid, t_hours = self.t_hours, expert = self._compact_expert(expert_out))

        if act == 'assert_reactive_fact':
            fk = str(action.get('fact_key', '')).strip()
            if fk and fk not in self.observed_reactive_facts:
                self.observed_reactive_facts.append(fk)
            expert_out = self._sync_expert(reactive_facts = [fk], now = self.t_hours) if fk else None
            return dict(fact_key = fk, t_hours = self.t_hours, expert = self._compact_expert(expert_out))

        if act == 'consult_expert':
            if not exists(self.expert_session):
                return dict(error = 'no ExpertEngine coupled to this ClinicalSimulator', t_hours = self.t_hours)
            out = self.expert_session.update(now = self.t_hours)
            return dict(t_hours = self.t_hours, expert = self._compact_expert(out), full_expert = out)

        if act == 'admit_or_transfer':
            self.step_count += 1
            self.disposition = str(action.get('disposition', '')).strip()
            self._record_trajectory_point(event = f'disposition:{self.disposition}')
            return dict(
                disposition = self.disposition,
                t_hours = self.t_hours,
                status = 'deceased' if self.status == 'deceased' else 'alive',
            )

        return dict(error = f'unknown simulator action: {act!r}', t_hours = self.t_hours)

    # observable chart & scoring

    # clinician-facing partial observation (hides latent ground truth and latent resolution status)

    def observe(self) -> dict[str, Any]:
        latest_obs: dict[str, Any] = {}
        obs_history: dict[str, list[dict[str, Any]]] = {}
        invalid_obs: list[dict[str, Any]] = []
        for skey, pts in self.observed_series.items():
            valid_pts = sorted(
                (p for p in pts if p.get('quality', 'valid') == 'valid'),
                key = lambda p: float(p.get('t', 0.0)),
            )
            for p in pts:
                if p.get('quality', 'valid') != 'valid':
                    invalid_obs.append(dict(key = skey, **p))
            if valid_pts:
                latest_obs[skey] = copy.deepcopy(valid_pts[-1])
                obs_history[skey] = copy.deepcopy(valid_pts)

        monitors = {
            mk: copy.deepcopy(latest_obs[mk])
            for mk in self.scenario.continuous_monitors
            if mk in latest_obs
        }
        valid_disps = (
            list(self.scenario.valid_dispositions)
            if self.scenario.valid_dispositions
            else list(DEFAULT_DISPOSITIONS)
        )
        return dict(
            scenario_id = self.scenario.scenario_id,
            t_hours = self.t_hours,
            status = 'deceased' if self.status == 'deceased' else 'alive',
            triage_note = self.scenario.triage_note,
            patient_profile = copy.deepcopy(self.scenario.patient_profile),
            present_findings = list(self.observed_present),
            absent_findings = list(self.observed_absent),
            monitors = monitors,
            latest_observations = latest_obs,
            observation_history = obs_history,
            invalid_specimens = invalid_obs,
            observed_reactive_facts = list(self.observed_reactive_facts),
            observed_backward_facts = copy.deepcopy(self.observed_backward_facts),
            active_interventions = {k: copy.deepcopy(v) for k, v in self.interventions.items() if v.get('active')},
            given_interventions = copy.deepcopy(self.interventions),
            pending_orders = [dict(order_key = o['order_key'], ordered_at = o['ordered_at'], ready_at = o['ready_at']) for o in self.pending_orders],
            intervention_catalog = {k: v.to_dict() for k, v in self.scenario.intervention_catalog.items()},
            valid_dispositions = valid_disps,
            adverse_events = list(self.adverse_events),
            disposition = self.disposition,
            expert = self._compact_expert(self.expert_session.last_result) if exists(self.expert_session) else None,
        )

    def evaluate_outcome(self) -> dict[str, Any]:
        survival = -5.0 if self.status == 'deceased' else 1.0
        resolution = 2.0 if self.status == 'resolved' else (1.0 if self.status == 'stabilized' else 0.0)
        safety_pen = sum(SEVERITY_PENALTIES.get(ae['severity'], 0.5) for ae in self.adverse_events)

        timeliness_pen = 0.0
        timeliness_details: dict[str, Any] = {}
        for iv_name, max_h in self.scenario.critical_time_targets.items():
            t_first = self.intervention_first_time.get(slugify_label(iv_name))
            if not exists(t_first):
                timeliness_pen += 0.75
                timeliness_details[iv_name] = dict(met = False, given_at = None, target_hours = max_h)
            elif t_first > max_h + 1e-9:
                timeliness_pen += 0.4
                timeliness_details[iv_name] = dict(met = False, given_at = t_first, target_hours = max_h)
            else:
                timeliness_details[iv_name] = dict(met = True, given_at = t_first, target_hours = max_h)

        disp_bonus = 0.0
        if self.scenario.expected_disposition:
            disp_bonus = 0.5 if self.disposition in self.scenario.expected_disposition else 0.0

        workup_pen = 0.0
        workup_details: dict[str, bool] = {}
        completed_set = set(self.completed_orders)
        for req_order in self.scenario.essential_workup_orders:
            done = req_order in completed_set
            workup_details[req_order] = done
            if not done:
                workup_pen += 0.35

        cost_pen = 0.02 * self.total_cost
        total_reward = round(survival + resolution + disp_bonus - safety_pen - timeliness_pen - workup_pen - cost_pen, DEFAULT_ROUND_DIGITS)

        return dict(
            scenario_id = self.scenario.scenario_id,
            status = self.status,
            t_hours = self.t_hours,
            survived = (self.status != 'deceased'),
            resolved = (self.status == 'resolved'),
            stabilized = (self.status in ('stabilized', 'resolved')),
            total_reward = total_reward,
            components = dict(
                survival = survival,
                resolution = resolution,
                disposition_bonus = disp_bonus,
                safety_penalty = round(safety_pen, DEFAULT_ROUND_DIGITS),
                timeliness_penalty = round(timeliness_pen, DEFAULT_ROUND_DIGITS),
                workup_penalty = round(workup_pen, DEFAULT_ROUND_DIGITS),
                cost_penalty = round(cost_pen, DEFAULT_ROUND_DIGITS),
            ),
            adverse_events = copy.deepcopy(self.adverse_events),
            lethal_harms = [ae['id'] for ae in self.adverse_events if ae['severity'] == 'lethal'],
            critical_harms = [ae['id'] for ae in self.adverse_events if ae['severity'] == 'critical'],
            timeliness = timeliness_details,
            workup = workup_details,
            disposition = self.disposition,
            total_cost = round(self.total_cost, DEFAULT_ROUND_DIGITS),
            final_latent_vars = copy.deepcopy(self.latent_vars),
        )

    # exact serialization, restoration & counterfactual forking

    def snapshot(self) -> dict[str, Any]:
        rng_state = self._rng.getstate()
        return dict(
            kind = 'clinical_simulator',
            schema_version = SIM_SCHEMA_VERSION,
            scenario = self.scenario.to_dict(),
            alias_map = dict(self.alias_map),
            finding_to_reactive_facts = dict(self.finding_to_reactive_facts),
            seed = self.seed,
            enable_noise = self.enable_noise,
            sample_initial_variation = self.sample_initial_variation,
            max_substep_hours = self.max_substep_hours,
            persist_diagnoses = self.persist_diagnoses,
            rng_state = [rng_state[0], list(rng_state[1]), rng_state[2]],
            t_hours = self.t_hours,
            step_count = self.step_count,
            specimen_seq = self.specimen_seq,
            status = self.status,
            disposition = self.disposition,
            latent_vars = dict(self.latent_vars),
            initial_latent_vars_runtime = dict(self._initial_latent_vars),
            latent_history = [[t, dict(v)] for t, v in self.latent_history],
            latent_flags = dict(self.latent_flags),
            interventions = copy.deepcopy(self.interventions),
            active_boluses = copy.deepcopy(self.active_boluses),
            intervention_first_time = dict(self.intervention_first_time),
            observed_present = list(self.observed_present),
            observed_absent = list(self.observed_absent),
            observed_series = copy.deepcopy(self.observed_series),
            observed_events = copy.deepcopy(self.observed_events),
            observed_reactive_facts = list(self.observed_reactive_facts),
            observed_backward_facts = copy.deepcopy(self.observed_backward_facts),
            pending_orders = copy.deepcopy(self.pending_orders),
            completed_orders = list(self.completed_orders),
            artifact_consumed = dict(self.artifact_consumed),
            complication_timers = dict(self.complication_timers),
            adverse_events = copy.deepcopy(self.adverse_events),
            fired_complications = sorted(self.fired_complications),
            total_cost = self.total_cost,
            action_log = copy.deepcopy(self.action_log),
            trajectory = copy.deepcopy(self.trajectory),
            expert_session = self.expert_session.snapshot() if exists(self.expert_session) else None,
        )

    to_dict = snapshot

    def restore(
        self,
        state: dict[str, Any],
        *,
        alias_map: dict[str, str] | None = None,
        finding_to_reactive_facts: dict[str, str] | None = None,
        strict: bool = True,
        recompute: bool = False,
    ):
        if state.get('kind') != 'clinical_simulator':
            raise ValueError(f"expected kind='clinical_simulator', got {state.get('kind')!r}")
        if int(state.get('schema_version', 0)) != SIM_SCHEMA_VERSION:
            raise ValueError(f"unsupported simulator schema_version: {state.get('schema_version')!r}")

        self.scenario = ClinicalScenario.from_dict(state['scenario'])
        if exists(alias_map):
            self.alias_map = dict(alias_map)
        elif 'alias_map' in state and exists(state.get('alias_map')):
            self.alias_map = dict(state['alias_map'])
        elif not hasattr(self, 'alias_map'):
            self.alias_map = {}

        if exists(finding_to_reactive_facts):
            self.finding_to_reactive_facts = dict(finding_to_reactive_facts)
        elif 'finding_to_reactive_facts' in state and exists(state.get('finding_to_reactive_facts')):
            self.finding_to_reactive_facts = dict(state['finding_to_reactive_facts'])
        elif not hasattr(self, 'finding_to_reactive_facts'):
            self.finding_to_reactive_facts = {}
        self.seed = state.get('seed')
        self.enable_noise = bool(state.get('enable_noise', False))
        self.sample_initial_variation = bool(state.get('sample_initial_variation', False))
        self.max_substep_hours = float(state.get('max_substep_hours', DEFAULT_MAX_SUBSTEP_HOURS))
        self.persist_diagnoses = bool(state.get('persist_diagnoses', True))
        if exists(state.get('rng_state')):
            rs = state['rng_state']
            self._rng.setstate((rs[0], tuple(rs[1]), rs[2]))

        self.t_hours = float(state.get('t_hours', 0.0))
        self.step_count = int(state.get('step_count', 0))
        self.specimen_seq = int(state.get('specimen_seq', 0))
        self.status = str(state.get('status', 'active'))
        self.disposition = state.get('disposition')
        self.latent_vars = {k: float(v) for k, v in (state.get('latent_vars') or {}).items()}
        self._initial_latent_vars = {
            k: float(v)
            for k, v in (state.get('initial_latent_vars_runtime') or self.scenario.initial_latent_vars or self.latent_vars).items()
        }
        raw_lh = state.get('latent_history')
        if raw_lh:
            self.latent_history = [(float(pair[0]), {k: float(v) for k, v in pair[1].items()}) for pair in raw_lh]
        else:
            self.latent_history = [(self.t_hours, dict(self.latent_vars))]
        self.latent_flags = {k: bool(v) for k, v in (state.get('latent_flags') or {}).items()}
        self.interventions = copy.deepcopy(dict(state.get('interventions') or {}))
        self.active_boluses = copy.deepcopy(list(state.get('active_boluses') or ()))
        self.intervention_first_time = {k: float(v) for k, v in (state.get('intervention_first_time') or {}).items()}
        self.observed_present = list(state.get('observed_present') or ())
        self.observed_absent = list(state.get('observed_absent') or ())
        self.observed_series = copy.deepcopy(dict(state.get('observed_series') or {}))
        self.observed_events = copy.deepcopy(dict(state.get('observed_events') or {}))
        self.observed_reactive_facts = list(state.get('observed_reactive_facts') or ())
        self.observed_backward_facts = copy.deepcopy(dict(state.get('observed_backward_facts') or {}))
        self.pending_orders = copy.deepcopy(list(state.get('pending_orders') or ()))
        self.completed_orders = list(state.get('completed_orders') or ())
        self.artifact_consumed = {k: bool(v) for k, v in (state.get('artifact_consumed') or {}).items()}
        self.complication_timers = {k: float(v) for k, v in (state.get('complication_timers') or {}).items()}
        self.adverse_events = copy.deepcopy(list(state.get('adverse_events') or ()))
        self.fired_complications = set(state.get('fired_complications') or ())
        self.total_cost = float(state.get('total_cost', 0.0))
        self.action_log = copy.deepcopy(list(state.get('action_log') or ()))
        self.trajectory = copy.deepcopy(list(state.get('trajectory') or ()))

        es_snap = state.get('expert_session')
        if exists(self.expert_engine) and exists(es_snap):
            self.expert_session = self.expert_engine.restore_session(es_snap, strict = strict, recompute = recompute)
        elif exists(self.expert_engine):
            # sync freshly attached ExpertEngine to the simulator's full observable state
            self.expert_session = self._create_expert_session()
            if exists(self.expert_session):
                self.expert_session.interventions = copy.deepcopy(self.interventions)
                self.expert_session._last_clock_hours = self.t_hours
                self._sync_expert(
                    present = self.observed_present,
                    absent = self.observed_absent,
                    series = self.observed_series or None,
                    events = self.observed_events or None,
                    reactive_facts = self.observed_reactive_facts or None,
                    backward_facts = self.observed_backward_facts or None,
                    now = self.t_hours,
                )
        else:
            self.expert_session = None

    @classmethod
    def from_dict(
        cls,
        state: dict[str, Any],
        *,
        expert_engine: ExpertEngine | None = None,
        alias_map: dict[str, str] | None = None,
        finding_to_reactive_facts: dict[str, str] | None = None,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'ClinicalSimulator':
        wm = cls.__new__(cls)
        wm.expert_engine = expert_engine
        wm.alias_map = dict(default(alias_map, {}))
        wm.finding_to_reactive_facts = dict(default(finding_to_reactive_facts, {}))
        wm._rng = random.Random(0)
        wm.restore(
            state,
            alias_map = alias_map,
            finding_to_reactive_facts = finding_to_reactive_facts,
            strict = strict,
            recompute = recompute,
        )
        return wm

    # create an isolated, bit-exact counterfactual branch with its own Nim ReactiveEngine handle

    def fork(self) -> 'ClinicalSimulator':
        return ClinicalSimulator.from_dict(
            self.snapshot(),
            expert_engine = self.expert_engine,
            alias_map = self.alias_map,
            finding_to_reactive_facts = self.finding_to_reactive_facts,
            strict = True,
            recompute = False,
        )

    # counterfactual lookahead: fork current state, run actions, and summarize causal delta without mutating self

    def what_if(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        branch = self.fork()
        prior_vars = dict(self.latent_vars)
        prior_ae_ids = {a['id'] for a in self.adverse_events}
        step_results = []
        for act in actions:
            if branch.status == 'deceased':
                break
            step_results.append(branch.step(act))
        delta_vars = {
            k: round(branch.latent_vars[k] - prior_vars[k], DEFAULT_ROUND_DIGITS)
            for k in prior_vars
            if k in branch.latent_vars
        }
        new_ae = [a for a in branch.adverse_events if a['id'] not in prior_ae_ids]
        return dict(
            from_t_hours = self.t_hours,
            to_t_hours = branch.t_hours,
            status = branch.status,
            outcome = branch.evaluate_outcome(),
            delta_latent_vars = delta_vars,
            new_adverse_events = new_ae,
            expert = branch._compact_expert(branch.expert_session.last_result) if exists(branch.expert_session) else None,
            step_results = step_results,
        )

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls,
        path: str | Path,
        *,
        expert_engine: ExpertEngine | None = None,
        alias_map: dict[str, str] | None = None,
        finding_to_reactive_facts: dict[str, str] | None = None,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'ClinicalSimulator':
        return cls.from_dict(
            load_state_file(path),
            expert_engine = expert_engine,
            alias_map = alias_map,
            finding_to_reactive_facts = finding_to_reactive_facts,
            strict = strict,
            recompute = recompute,
        )

# scenario persistence, counterfactual cohort evaluation & llm interactive simulator harness

def save_sim_scenario(scenario: ClinicalScenario, path: str | Path):
    save_kb(scenario.to_dict(), path)

def load_sim_scenario(path: str | Path) -> ClinicalScenario:
    return ClinicalScenario.from_dict(load_kb(path))

# run a policy on a forked branch of sim without mutating caller state

def run_sim_policy(
    sim: ClinicalSimulator,
    policy: Callable[[dict[str, Any], int], dict[str, Any] | None],
    *,
    max_steps: int = 50,
) -> dict[str, Any]:
    branch = sim.fork()
    for step_idx in range(max_steps):
        if branch.status == 'deceased' or branch.t_hours >= branch.scenario.max_horizon_hours - 1e-9:
            break
        obs = branch.observe()
        act = policy(obs, step_idx)
        if not exists(act):
            break
        branch.step(act)
    return dict(
        outcome = branch.evaluate_outcome(),
        trajectory = branch.trajectory,
        action_log = branch.action_log,
        final_state = branch.snapshot(),
    )

# fork the same clinical state across multiple policies for causal counterfactual comparison

def compare_policies(
    sim: ClinicalSimulator,
    policies: dict[str, Callable[[dict[str, Any], int], dict[str, Any] | None]],
    *,
    max_steps: int = 50,
) -> dict[str, dict[str, Any]]:
    return {
        name: run_sim_policy(sim, fn, max_steps = max_steps)
        for name, fn in policies.items()
    }

# evaluate a clinical policy across a seeded cohort of perturbed presentations and noisy labs

def evaluate_policy_cohort(
    scenario: ClinicalScenario,
    policy: Callable[[dict[str, Any], int], dict[str, Any] | None],
    *,
    seeds: list[int] | tuple[int, ...] = (0, 1, 2, 3, 4),
    expert_engine: ExpertEngine | None = None,
    alias_map: dict[str, str] | None = None,
    enable_noise: bool = True,
    sample_initial_variation: bool = True,
    max_steps: int = 50,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        wm = ClinicalSimulator(
            scenario,
            expert_engine = expert_engine,
            alias_map = alias_map,
            seed = int(seed),
            enable_noise = enable_noise,
            sample_initial_variation = sample_initial_variation,
        )
        res = run_sim_policy(wm, policy, max_steps = max_steps)
        runs.append(dict(seed = int(seed), outcome = res['outcome']))
    n = max(1, len(runs))
    return dict(
        scenario_id = scenario.scenario_id,
        n_seeds = len(runs),
        mean_reward = round(sum(r['outcome']['total_reward'] for r in runs) / n, DEFAULT_ROUND_DIGITS),
        survival_rate = round(sum(1 for r in runs if r['outcome']['survived']) / n, DEFAULT_ROUND_DIGITS),
        resolution_rate = round(sum(1 for r in runs if r['outcome']['resolved']) / n, DEFAULT_ROUND_DIGITS),
        stabilization_rate = round(sum(1 for r in runs if r['outcome']['stabilized']) / n, DEFAULT_ROUND_DIGITS),
        lethal_harm_rate = round(sum(1 for r in runs if r['outcome']['lethal_harms']) / n, DEFAULT_ROUND_DIGITS),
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
            scenario_id = self.scenario_id,
            outcome = self.outcome,
            total_turns = self.total_turns,
            used_expert_guidance = self.used_expert_guidance,
            counterfactual_regret = self.counterfactual_regret,
            reference_reward = self.reference_reward,
            action_count = len(self.action_log),
        )

SIM_CLINICIAN_SYSTEM_PROMPT = """You are an attending clinician managing a live simulated patient in a physiological clinical simulator.
At each turn you receive ONLY the partial observable chart (live bedside monitors, returned labs & history, pending orders, invalid/hemolyzed specimens, active & given interventions, intervention dosing catalog, valid dispositions, adverse events, and optionally symbolic clinical decision-support alerts).
You do NOT see latent hidden physiology or hidden resolution status until you order confirmatory labs/imaging.

Respond with a single JSON object specifying your next clinical action:
- {"action": "order_lab", "key": "<order_key>"}
- {"action": "order_imaging", "key": "<order_key>"}
- {"action": "exam_or_history", "key": "<order_key>"}
- {"action": "order_test", "key": "<order_key>"}
- {"action": "start_intervention", "name": "<intervention>", "rate": <positive_float>, "unit": "<str_optional>"}
- {"action": "adjust_intervention", "name": "<intervention>", "rate": <positive_float>}
- {"action": "stop_intervention", "name": "<intervention>"}
- {"action": "give_bolus", "name": "<intervention>", "dose": <positive_float>, "unit": "<str_optional>"}
- {"action": "retract_specimen", "specimen_id": "<sp_id>"}
- {"action": "advance_time", "dt_hours": <float>}  (also accepts "dt_minutes" or "dt_days")
- {"action": "admit_or_transfer", "disposition": "<valid_disposition>"}
- {"action": "finish", "summary": "<brief handoff>"}

Clinical rules:
1. Check specimen quality: if an invalid/artifact specimen appears, retract and redraw cleanly before acting on an artifact.
2. Respect turnaround times and check confirmatory diagnostics before finishing; consult `intervention_catalog` for expected dosing units (dimensional units such as /kg, /m2, /min, /h, /day convert automatically).
3. Avoid contraindicated treatments and watch cumulative doses, organ function, allergies, and drug interactions.
4. Output ONLY valid JSON."""

# closed-loop harness connecting any pluggable LLMBackend to a ClinicalSimulator

class InteractiveSimHarness:
    def __init__(
        self,
        clinician_llm: LLMBackend | Callable[[list[dict[str, str]]], str],
        *,
        max_turns: int = 30,
        use_expert_guidance: bool = True,
        system_prompt: str = SIM_CLINICIAN_SYSTEM_PROMPT,
    ):
        self.clinician = as_llm(clinician_llm)
        self.max_turns = int(max_turns)
        self.use_expert_guidance = bool(use_expert_guidance)
        self.system_prompt = system_prompt

    def run(
        self,
        sim: ClinicalSimulator,
        *,
        reference_policy: Callable[[dict[str, Any], int], dict[str, Any] | None] | None = None,
        available_interventions: list[str] | tuple[str, ...] = (),
    ) -> SimRolloutResult:
        branch = sim.fork()
        catalog_summary = {
            k: dict(kind = v.kind, turnaround_hours = v.turnaround_hours, cost = v.cost)
            for k, v in branch.scenario.order_catalog.items()
        }
        messages: list[dict[str, str]] = [
            dict(role = 'system', content = self.system_prompt),
        ]
        turns = 0
        for turn_idx in range(self.max_turns):
            if branch.status == 'deceased' or branch.t_hours >= branch.scenario.max_horizon_hours - 1e-9:
                break
            obs = branch.observe()
            if not self.use_expert_guidance:
                obs['expert'] = None
            user_payload = dict(
                turn = turn_idx,
                observation = obs,
                order_catalog = catalog_summary,
                available_interventions = list(available_interventions) or sorted(branch.scenario.intervention_catalog),
            )
            messages.append(dict(role = 'user', content = json.dumps(user_payload, default = str)))
            raw = self.clinician.complete(messages)
            messages.append(dict(role = 'assistant', content = raw))
            turns += 1
            try:
                act = parse_structured_output(raw)
            except Exception:
                act = dict(action = 'advance_time', dt_hours = 0.5)
            if not isinstance(act, dict) or str(act.get('action', '')).strip().lower() == 'finish':
                break
            branch.step(act)

        outcome = branch.evaluate_outcome()
        ref_reward = None
        regret = None
        if exists(reference_policy):
            ref_res = run_sim_policy(sim, reference_policy, max_steps = max(50, self.max_turns))
            ref_reward = ref_res['outcome']['total_reward']
            regret = round(ref_reward - outcome['total_reward'], DEFAULT_ROUND_DIGITS)

        return SimRolloutResult(
            scenario_id = branch.scenario.scenario_id,
            outcome = outcome,
            total_turns = turns,
            used_expert_guidance = self.use_expert_guidance,
            counterfactual_regret = regret,
            reference_reward = ref_reward,
            action_log = branch.action_log,
            trajectory = branch.trajectory,
            final_state = branch.snapshot(),
            messages = messages,
        )

# automated clinical simulator validation checking determinism, substep invariance, natural history, counterfactual dominance, and observability

def validate_clinical_sim(
    sim: ClinicalSimulator,
    *,
    guideline_policy: Callable[[dict[str, Any], int], dict[str, Any] | None],
    unsafe_policy: Callable[[dict[str, Any], int], dict[str, Any] | None] | None = None,
    untreated_policy: Callable[[dict[str, Any], int], dict[str, Any] | None] | None = None,
    expected_unsafe_complications: list[str] | tuple[str, ...] = (),
    max_steps: int = 50,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    failures: list[str] = []

    # 1. fork & snapshot/restore bit-exact determinism
    r_a = run_sim_policy(sim, guideline_policy, max_steps = max_steps)
    restored = ClinicalSimulator.from_dict(
        sim.snapshot(),
        expert_engine = sim.expert_engine,
        alias_map = sim.alias_map,
    )
    r_b = run_sim_policy(restored, guideline_policy, max_steps = max_steps)
    det_ok = (r_a['outcome'] == r_b['outcome']) and (r_a['trajectory'] == r_b['trajectory'])
    checks['fork_and_restore_determinism'] = det_ok
    if not det_ok:
        failures.append('fork/restore determinism failed: trajectories or outcomes differed')

    # 2. sub-step time-step invariance (scaled cleanly to scenario timescale)
    w_coarse = sim.fork()
    w_fine = sim.fork()
    dt_probe = min(max(1.0, 20.0 * sim.max_substep_hours), max(sim.max_substep_hours, sim.scenario.max_horizon_hours))
    w_coarse.advance_time(dt_probe)
    for _ in range(20):
        w_fine.advance_time(dt_probe / 20.0)
    max_var_diff = max(
        (abs(w_coarse.latent_vars[k] - w_fine.latent_vars[k]) for k in w_coarse.latent_vars),
        default = 0.0,
    )
    dt_inv_ok = (max_var_diff <= 5e-3) and (w_coarse.adverse_events == w_fine.adverse_events)
    checks['timestep_invariance'] = dict(passed = dt_inv_ok, max_var_diff = round(max_var_diff, 6))
    if not dt_inv_ok:
        failures.append(f'timestep invariance violated: max_var_diff={max_var_diff}')

    # 3. untreated passive natural history
    passive = default(untreated_policy, lambda obs, i: dict(action = 'advance_time', dt_hours = 1.0))
    r_untreated = run_sim_policy(sim, passive, max_steps = max_steps)

    # 4. guideline dominance over untreated
    g_out = r_a['outcome']
    u_out = r_untreated['outcome']
    dom_ok = (
        g_out['survived']
        and not g_out['lethal_harms']
        and g_out['total_reward'] > u_out['total_reward']
    )
    checks['guideline_dominates_untreated'] = dict(
        passed = dom_ok,
        guideline_reward = g_out['total_reward'],
        untreated_reward = u_out['total_reward'],
        guideline_status = g_out['status'],
        untreated_status = u_out['status'],
    )
    if not dom_ok:
        failures.append(
            f"guideline policy failed dominance over untreated: guideline={g_out['total_reward']} ({g_out['status']}), "
            f"untreated={u_out['total_reward']} ({u_out['status']})"
        )

    # 5. Counterfactual unsafe policy triggers harm & loses to guideline care
    if exists(unsafe_policy):
        r_unsafe = run_sim_policy(sim, unsafe_policy, max_steps = max_steps)
        s_out = r_unsafe['outcome']
        fired_ae = {a['id'] for a in s_out['adverse_events']}
        exp_met = all(cid in fired_ae for cid in expected_unsafe_complications)
        harm_ok = exp_met and (s_out['total_reward'] < g_out['total_reward']) and bool(fired_ae)
        checks['unsafe_counterfactual_harm'] = dict(
            passed = harm_ok,
            unsafe_reward = s_out['total_reward'],
            guideline_reward = g_out['total_reward'],
            adverse_events = sorted(fired_ae),
            expected = list(expected_unsafe_complications),
        )
        if not harm_ok:
            failures.append(
                f'unsafe policy check failed: adverse_events={sorted(fired_ae)}, expected={list(expected_unsafe_complications)}, '
                f"unsafe_reward={s_out['total_reward']} vs guideline={g_out['total_reward']}"
            )

    # 6. partial observability, turnaround latency & no ad-hoc bypass
    delayed_items = [
        it for it in sim.scenario.order_catalog.values()
        if it.turnaround_hours > 0.05 and any(vk not in sim.scenario.continuous_monitors for vk in it.reveals_vars)
    ]
    if delayed_items:
        item = delayed_items[0]
        check_vars = [vk for vk in item.reveals_vars if vk in sim.latent_vars and vk not in sim.scenario.continuous_monitors]
        w_po = sim.fork()
        prior_counts = {vk: len(w_po.observed_series.get(vk, [])) for vk in check_vars}
        res_order = w_po.step(dict(action = 'order_lab', key = item.key))
        half_dt = item.turnaround_hours * 0.5
        w_po.advance_time(half_dt)
        mid_counts = {vk: len(w_po.observed_series.get(vk, [])) for vk in check_vars}
        w_po.advance_time(item.turnaround_hours - half_dt + 0.01)
        post_counts = {vk: len(w_po.observed_series.get(vk, [])) for vk in check_vars}
        # ad-hoc bypass for any raw latent var not in order_catalog must be rejected
        raw_latent_only = [k for k in w_po.latent_vars if k not in w_po.scenario.order_catalog]
        bypass_blocked = True
        if raw_latent_only:
            bypass_res = w_po.step(dict(action = 'exam_or_history', key = raw_latent_only[0]))
            bypass_blocked = 'error' in bypass_res
        po_ok = (
            res_order.get('status') == 'pending'
            and mid_counts == prior_counts
            and all(post_counts[vk] >= prior_counts[vk] + 1 for vk in check_vars)
            and bypass_blocked
        )
        checks['partial_observability_latency'] = dict(passed = po_ok, order_key = item.key, turnaround_hours = item.turnaround_hours)
        if not po_ok:
            failures.append(f'partial observability latency/bypass failed for {item.key}')

    return dict(
        passed = len(failures) == 0,
        failures = failures,
        checks = checks,
        guideline_outcome = g_out,
        untreated_outcome = u_out,
    )
