import copy
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from clinical_calculator_tooluse.expert_engine import (
    STATE_SCHEMA_VERSION,
    ExpertEngine,
    ExpertSession,
    _iter_keyed,
    default,
    evaluate_temporal_features,
    exists,
    load_state_file,
    normalize_measurements,
    save_state_file,
)
from clinical_calculator_tooluse.guideline_harness import (
    KBContract,
    LLMBackend,
    _compact_engine_output,
    as_llm,
    extract_kb_contract,
    parse_structured_output,
)

# data structures

@dataclass
class LiveUpdate:
    update_id: str
    description: str
    assert_facts: list[str] = field(default_factory = list)
    retract_facts: list[str] = field(default_factory = list)
    measurements: dict[str, Any] = field(default_factory = dict)
    retract_measurements: list[str] = field(default_factory = list)
    measurement_units: dict[str, str] = field(default_factory = dict)
    present: list[str] = field(default_factory = list)
    absent: list[str] = field(default_factory = list)
    retract_findings: list[str] = field(default_factory = list)
    series: dict[str, list[Any]] = field(default_factory = dict)
    retract_series: list[str] = field(default_factory = list)
    events: dict[str, list[Any]] = field(default_factory = dict)
    retract_events: list[str] = field(default_factory = list)
    interventions: list[dict[str, Any]] = field(default_factory = list)
    patient_profile: dict[str, Any] | None = None
    now: float | str | None = None
    resolve_diagnoses: list[str] = field(default_factory = list)
    expected_alerts: list[str] | None = None
    expected_outputs: dict[str, Any] = field(default_factory = dict)
    expected_active_diagnoses: list[str] | None = None

@dataclass
class PatientCase:
    case_id: str
    triage_note: str
    # revealed at turn 0
    initial_present: list[str] = field(default_factory = list)
    initial_absent: list[str] = field(default_factory = list)
    initial_measurements: dict[str, Any] = field(default_factory = dict)
    initial_backward_facts: dict[str, Any] = field(default_factory = dict)
    initial_reactive_facts: list[str] = field(default_factory = list)
    initial_series: dict[str, list[Any]] = field(default_factory = dict)
    initial_events: dict[str, list[Any]] = field(default_factory = dict)
    initial_interventions: list[dict[str, Any]] = field(default_factory = list)
    patient_profile: dict[str, Any] = field(default_factory = dict)
    # hidden EHR chart revealed only on query
    hidden_present: list[str] = field(default_factory = list)
    hidden_absent: list[str] = field(default_factory = list)
    hidden_measurements: dict[str, Any] = field(default_factory = dict)
    measurement_units: dict[str, str] = field(default_factory = dict)
    hidden_backward_facts: dict[str, Any] = field(default_factory = dict)
    hidden_reactive_facts: dict[str, bool] = field(default_factory = dict)
    hidden_series: dict[str, list[Any]] = field(default_factory = dict)
    hidden_events: dict[str, list[Any]] = field(default_factory = dict)
    calculators: dict[str, dict[str, Any]] | None = None
    backward_goals: list[str] | None = None
    # mid-consult live deterioration / recovery events
    live_updates: list[LiveUpdate] = field(default_factory = list)
    # ground-truth clinical targets
    expected_diagnoses: list[str] = field(default_factory = list)
    expected_outputs: dict[str, Any] = field(default_factory = dict)
    expected_alerts: list[str] = field(default_factory = list)
    expected_backward: dict[str, Any] = field(default_factory = dict)

@dataclass
class ConsultTurn:
    turn_idx: int
    action: dict[str, Any]
    observation: dict[str, Any]
    cost_incurred: int = 0
    engine_guided: bool = True

@dataclass
class ConsultMetrics:
    diagnostic_f1: float
    exact_diagnoses: bool
    output_accuracy: float
    alert_recall: float
    backward_accuracy: float
    trace_faithfulness: float
    information_efficiency: float
    guided_query_ratio: float
    total_cost: int
    total_turns: int
    tms_reactivity_passed: bool
    concluded: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class ConsultResult:
    case_id: str
    metrics: ConsultMetrics
    final_plan: dict[str, Any]
    final_engine_state: dict[str, Any]
    turns: list[ConsultTurn]
    tms_checks: list[dict[str, Any]]
    critique: dict[str, Any] = field(default_factory = dict)
    session_state: dict[str, Any] = field(default_factory = dict)
    messages: list[dict[str, str]] = field(default_factory = list)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            case_id = self.case_id,
            metrics = self.metrics.to_dict(),
            final_plan = self.final_plan,
            tms_checks = self.tms_checks,
            critique = self.critique,
            turns = [dict(turn = t.turn_idx, action = t.action, cost = t.cost_incurred, guided = t.engine_guided) for t in self.turns],
        )

# interactive consultation session

def _set_f1(gt: set[str], pred: set[str]) -> float:
    if not gt and not pred:
        return 1.
    return (2. * len(gt & pred)) / max(1, len(gt) + len(pred))

# stateful clinical consultation environment coupling longitudinal ExpertSession + hidden PatientCase chart

class ConsultSession:
    def __init__(self, engine: ExpertEngine, case: PatientCase, *, persist_diagnoses: bool = True):
        self.engine = engine
        self.case = case
        self.persist_diagnoses = bool(persist_diagnoses)

        self.present: list[str] = list(case.initial_present)
        self.absent: list[str] = list(case.initial_absent)
        # store self-describing raw measurements (never double-converted) + pending delta + canonical mirror
        self._raw_measurements: dict[str, Any] = {}
        for mk, mv in case.initial_measurements.items():
            self._raw_measurements[mk] = self._stamp_case_meas(mk, mv, case.measurement_units)
        self._pending_raw_measurements: dict[str, Any] = copy.deepcopy(self._raw_measurements)
        norm_init, _ = normalize_measurements(self._raw_measurements, unit_specs = engine.units)
        self.measurements: dict[str, float] = dict(norm_init)
        self.backward_facts: dict[str, Any] = dict(case.initial_backward_facts)
        self.reactive_facts: list[str] = list(case.initial_reactive_facts)
        self.series: dict[str, list[Any]] = copy.deepcopy(dict(case.initial_series))
        self.events: dict[str, list[Any]] = copy.deepcopy(dict(case.initial_events))
        self.now: float | str | None = None

        self.finding_costs: dict[str, int] = {}
        if exists(engine.hypotheses):
            for fid, f in _iter_keyed(engine.hypotheses.kb.get('findings', {})):
                self.finding_costs[fid] = int(f.get('cost', 2))

        self.backward_costs: dict[str, int] = {}
        if exists(engine.backward):
            for p in engine.backward.kb.get('parameters', []):
                key = f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}"
                self.backward_costs[key] = int(p.get('cost', 1))

        self.expert_session: ExpertSession = engine.start_session(
            session_id = case.case_id,
            persist_diagnoses = persist_diagnoses,
            backward_goals = case.backward_goals,
            measurement_units = case.measurement_units or None,
            patient_profile = case.patient_profile or None,
        )
        self._initial_interventions_pending: list[dict[str, Any]] = copy.deepcopy(list(case.initial_interventions))
        self.backward_session = (
            engine.backward.start_session(
                initial_facts = self.backward_facts,
                goals = case.backward_goals,
                measurement_units = case.measurement_units or None,
            )
            if exists(engine.backward) else None
        )
        if exists(self.backward_session):
            self.backward_facts = copy.deepcopy(self.backward_session.facts)

        self.last_state: dict[str, Any] = {}
        self.last_recommended_findings: set[str] = set()
        self.last_recommended_meas: set[str] = set()
        self.last_backward_question_key: str | None = None

        self.queried_keys: set[str] = set()
        self.total_cost: int = 0
        self.query_count: int = 0
        self.guided_query_count: int = 0
        self.live_update_idx: int = 0
        self.tms_checks: list[dict[str, Any]] = []
        self.final_plan: dict[str, Any] | None = None
        self.concluded: bool = False

    def total_hidden_items(self) -> int:
        return (
            len(self.case.hidden_present)
            + len(self.case.hidden_absent)
            + len(self.case.hidden_measurements)
            + len(self.case.hidden_backward_facts)
            + len(self.case.hidden_reactive_facts)
            + len(self.case.hidden_series)
            + len(self.case.hidden_events)
        )

    def _stamp_case_meas(self, key: str, raw: Any, units_map: dict[str, str] | None) -> Any:
        if isinstance(raw, dict) and 'value' in raw:
            entry = copy.deepcopy(raw)
            if not exists(entry.get('unit')):
                u = (units_map or {}).get(key)
                if not exists(u) and key in self.engine.units:
                    u = self.engine.units[key].get('canonical') or self.engine.units[key].get('unit')
                if exists(u):
                    entry['unit'] = u
            return entry
        u = (units_map or {}).get(key)
        if not exists(u) and key in self.engine.units:
            u = self.engine.units[key].get('canonical') or self.engine.units[key].get('unit')
        return dict(value = float(raw), unit = u) if exists(u) else float(raw)

    def _sync_backward_session(self, out: dict[str, Any]):
        if not exists(self.backward_session):
            return
        # bridge calculators (calc.<name>_score / attrs), measurements, computed_metrics, and boolean findings/reactive facts
        # without polluting explicit self.backward_facts so live updates/retractions propagate cleanly
        auto_bf: dict[str, Any] = {}
        for cname, entry in (out.get('calculators') or {}).items():
            if 'score' in entry:
                auto_bf[f'calc.{cname}_score'] = float(entry['score'])
            for attr, val in entry.items():
                if attr != 'score' and exists(val):
                    auto_bf[f'calc.{cname}_{attr}'] = val
        known_nums = {
            **(out.get('hypotheses', {}).get('computed_metrics', {}) if exists(out.get('hypotheses')) else {}),
            **(out.get('temporal', {}).get('latest_series', {}) if exists(out.get('temporal')) else {}),
            **dict(self.expert_session.measurements),
        }
        pres_set = set(self.present)
        abs_set = set(self.absent)
        rfact_set = set(self.reactive_facts)
        active_dx_set = set(out.get('active_diagnoses') or ())
        for p in self.engine.backward.kb.get('parameters', []):
            ctx = p.get('context', p.get('context_name', 'root'))
            pname = p['name']
            pkey = f'{ctx}.{pname}'
            if pkey in auto_bf:
                continue
            if ctx == 'diagnosis':
                auto_bf[pkey] = (pname in active_dx_set)
            elif pname in known_nums:
                auto_bf[pkey] = known_nums[pname]
            elif str(p.get('kind', '')).lower() == 'bool':
                if pname in pres_set or pname in rfact_set:
                    auto_bf[pkey] = True
                elif pname in abs_set:
                    auto_bf[pkey] = False

        effective_bf = {**auto_bf, **self.backward_facts}
        self.backward_session.facts = dict(effective_bf)
        self.backward_session.raw_facts = copy.deepcopy(effective_bf)
        self.backward_session.last_result = self.engine.backward.consult(
            self.backward_session.facts,
            goals = self.backward_session.goals,
            interactive = True,
        )
        self.last_state['backward'] = self.backward_session.last_result

    def assess(self) -> dict[str, Any]:
        # sync full gathered longitudinal state into isolated ExpertSession using self-describing raw measurements (no double conversion)
        prev_series_lens = {k: len(v) for k, v in self.expert_session.series.items()}
        self.expert_session.series = {}
        for skey, pts in self.series.items():
            default_u = self.case.measurement_units.get(skey)
            if not exists(default_u) and skey in self.engine.units:
                default_u = self.engine.units[skey].get('canonical') or self.engine.units[skey].get('unit')
            norm_pts = []
            for pt in pts:
                if isinstance(pt, dict):
                    e = copy.deepcopy(pt)
                    if not exists(e.get('unit')) and exists(default_u):
                        e['unit'] = default_u
                    norm_pts.append(e)
                elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    e = dict(t = pt[0], value = pt[1])
                    pu = pt[2] if len(pt) >= 3 else default_u
                    if exists(pu):
                        e['unit'] = pu
                    norm_pts.append(e)
                else:
                    norm_pts.append(copy.deepcopy(pt))
            self.expert_session.series[skey] = norm_pts
            if len(norm_pts) > prev_series_lens.get(skey, 0):
                self.expert_session._series_step[skey] = self.expert_session.step_count + 1
        self.expert_session.events = copy.deepcopy(self.events)
        self.expert_session.reactive_facts = {k: 'true' for k in self.reactive_facts}
        pending_meas = copy.deepcopy(self._pending_raw_measurements)
        self._pending_raw_measurements.clear()
        pending_iv = copy.deepcopy(self._initial_interventions_pending)
        self._initial_interventions_pending.clear()
        out = self.expert_session.update(
            calculators = self.case.calculators,
            backward_facts = self.backward_facts if (exists(self.engine.backward) and self.backward_facts) else None,
            backward_goals = self.case.backward_goals,
            present = self.present,
            absent = self.absent,
            measurements = pending_meas or None,
            interventions = pending_iv or None,
            measurement_units = None,
            now = self.now,
        )
        self.measurements = dict(self.expert_session.measurements)
        self.last_state = out

        obs: dict[str, Any] = _compact_engine_output(out)
        obs['active_diagnoses'] = list(out.get('active_diagnoses', ()))
        if out.get('persisted_diagnoses'):
            obs['persisted_diagnoses'] = list(out['persisted_diagnoses'])
        if out.get('resolved_diagnoses'):
            obs['resolved_diagnoses'] = list(out['resolved_diagnoses'])
        if out.get('retracted_diagnoses'):
            obs['retracted_diagnoses'] = list(out['retracted_diagnoses'])

        self.last_recommended_findings = set()
        self.last_recommended_meas = set()

        rec_meas_list: list[dict[str, Any]] = []
        if exists(out.get('hypotheses')):
            h = out['hypotheses']
            obs['questioning_mode'] = h.get('questioning_mode')
            obs['next_questions'] = h.get('next_questions', [])
            rec_meas_list = list(h.get('recommended_measurements', []))
            obs['comorbidity_screening'] = h.get('comorbidity_screening', [])
            obs['active_hypotheses'] = [
                dict(id = x['hypothesis_id'], score = x['total_score'], critical = x['critical'], rule_cf = x['rule_cf'])
                for x in h.get('active_hypotheses', [])[:5]
            ]
            self.last_recommended_findings = {q['finding_id'] for q in h.get('next_questions', [])}
            self.last_recommended_meas = {m['measurement_id'] for m in rec_meas_list}
            for cs in h.get('comorbidity_screening', []):
                for mi in cs.get('missing_inputs', ()):
                    if mi in self.finding_costs:
                        self.last_recommended_findings.add(mi)
                    else:
                        self.last_recommended_meas.add(mi)

        # merge missing measurements needed by active/guarded reactive therapy & dosing rules
        seen_rec_m = {m['measurement_id'] for m in rec_meas_list}
        for rm in out.get('missing_reactive_measurements', ()):
            mid = rm['measurement_id']
            self.last_recommended_meas.add(mid)
            if mid not in seen_rec_m:
                rec_meas_list.append(rm)
                seen_rec_m.add(mid)
        if rec_meas_list or exists(out.get('hypotheses')):
            obs['recommended_measurements'] = rec_meas_list
        if out.get('missing_reactive_facts'):
            obs['recommended_reactive_facts'] = list(out['missing_reactive_facts'])

        if exists(self.backward_session):
            self._sync_backward_session(out)
            nq = self.backward_session.next_question()
            self.last_backward_question_key = nq['key'] if exists(nq) else None
            obs['backward_interactive'] = dict(
                status = self.backward_session.last_result['status'],
                next_question = nq,
                why = self.backward_session.explain_why() if exists(nq) else '',
                goal_findings = self.backward_session.findings(),
            )

        obs['pending_live_updates'] = len(self.case.live_updates) - self.live_update_idx
        return obs

    def _step_query_finding(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        fid = str(action.get('finding_id', '')).strip()
        cost = self.finding_costs.get(fid, 2)
        guided = (not self.last_state) or (fid in self.last_recommended_findings)
        self.total_cost += cost
        self.query_count += 1
        self.guided_query_count += int(guided)
        self.queried_keys.add(f'finding:{fid}')

        if fid in self.case.hidden_present or fid in self.present:
            if fid not in self.present:
                self.present.append(fid)
            return dict(finding_id = fid, status = 'present', cost = cost), cost, guided
        if fid in self.case.hidden_absent or fid in self.absent:
            if fid not in self.absent:
                self.absent.append(fid)
            return dict(finding_id = fid, status = 'absent', cost = cost), cost, guided
        return dict(finding_id = fid, status = 'unknown_in_chart', cost = cost), cost, guided

    def _step_order_measurement(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        mid = str(action.get('measurement_id', '')).strip()
        cost = 2
        guided = (not self.last_state) or (mid in self.last_recommended_meas)
        self.total_cost += cost
        self.query_count += 1
        self.guided_query_count += int(guided)
        self.queried_keys.add(f'meas:{mid}')

        revealed: dict[str, Any] = dict(measurement_id = mid, cost = cost)
        found = False
        if mid in self.case.hidden_measurements:
            raw_v = self.case.hidden_measurements[mid]
            stamped = self._stamp_case_meas(mid, raw_v, self.case.measurement_units)
            self._raw_measurements[mid] = stamped
            self._pending_raw_measurements[mid] = stamped
            norm_one, _ = normalize_measurements({mid: stamped}, unit_specs = self.engine.units)
            self.measurements[mid] = norm_one[mid]
            revealed['value'] = raw_v
            if mid in self.case.measurement_units:
                revealed['unit'] = self.case.measurement_units[mid]
            found = True
        if mid in self.case.hidden_series:
            self.series[mid] = copy.deepcopy(list(self.case.hidden_series[mid]))
            if mid not in self.case.hidden_measurements:
                self._pending_raw_measurements.pop(mid, None)
            revealed['series'] = self.case.hidden_series[mid]
            found = True
        if mid in self.case.hidden_events:
            self.events[mid] = copy.deepcopy(list(self.case.hidden_events[mid]))
            revealed['events'] = self.case.hidden_events[mid]
            found = True
        if not found:
            revealed['status'] = 'not_available_in_chart'
        return revealed, cost, guided

    def _step_query_backward(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        key = str(action.get('param_key', self.last_backward_question_key or '')).strip()
        cost = self.backward_costs.get(key, 1)
        guided = (not exists(self.last_backward_question_key)) or (key == self.last_backward_question_key)
        self.total_cost += cost
        self.query_count += 1
        self.guided_query_count += int(guided)
        self.queried_keys.add(f'backward:{key}')

        val = self.case.hidden_backward_facts.get(key, 'unknown')
        self.backward_facts[key] = None if val == 'unknown' else val
        if exists(self.backward_session):
            self.backward_session.answer(key, val)
            self.backward_facts[key] = copy.deepcopy(self.backward_session.facts.get(key))
            self.last_state['backward'] = self.backward_session.last_result
            nq = self.backward_session.next_question()
            self.last_backward_question_key = nq['key'] if exists(nq) else None
            return dict(
                param_key = key,
                value = val,
                cost = cost,
                backward_status = self.backward_session.last_result['status'],
                next_question = nq,
                goal_findings = self.backward_session.findings(),
            ), cost, guided
        return dict(param_key = key, value = val, cost = cost), cost, guided

    def _step_explain(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        kind = str(action.get('kind', 'how')).lower()
        target = action.get('target')
        if kind == 'why' and exists(self.backward_session):
            return dict(explanation = self.backward_session.explain_why()), 0, True
        if kind == 'how' and exists(self.backward_session):
            return dict(explanation = self.backward_session.explain_how(target)), 0, True
        if kind == 'backward_chain' and exists(self.engine.hypotheses) and exists(target):
            bc_meas = dict(self.measurements)
            if self.last_state.get('temporal'):
                for k, v in self.last_state['temporal'].get('latest_series', {}).items():
                    if k not in bc_meas or self.expert_session._series_step.get(k, 0) > self.expert_session._meas_step.get(k, 0):
                        bc_meas[k] = v
                bc_meas.update(self.last_state['temporal'].get('features', {}))
            elif self.series or self.events:
                t_meas, _, _, t_sum, _ = evaluate_temporal_features(
                    self.engine.temporal,
                    series = self.series,
                    events = self.events,
                    now = self.now,
                    unit_specs = self.engine.units,
                    measurement_units = self.case.measurement_units or None,
                )
                for k, v in t_sum.get('latest_series', {}).items():
                    bc_meas.setdefault(k, v)
                bc_meas.update(t_meas)
            bc = self.engine.hypotheses.backward_chain(
                str(target),
                present = self.present,
                absent = self.absent,
                measurements = bc_meas or None,
            )
            return dict(
                missing_inputs = bc['missing_inputs'],
                explanation = self.engine.hypotheses.explain_backward_chain(bc),
            ), 0, True
        return dict(error = f'cannot explain kind={kind!r} target={target!r}'), 0, False

    def _step_apply_live_update(self) -> tuple[dict[str, Any], int, bool]:
        if self.live_update_idx >= len(self.case.live_updates):
            return dict(status = 'no_more_live_updates'), 0, True
        upd = self.case.live_updates[self.live_update_idx]
        self.live_update_idx += 1

        if not self.last_state:
            self.assess()

        for fk in upd.assert_facts:
            if fk not in self.reactive_facts:
                self.reactive_facts.append(fk)
        for fk in upd.retract_facts:
            if fk in self.reactive_facts:
                self.reactive_facts.remove(fk)
        for fid in upd.present:
            if fid in self.absent:
                self.absent.remove(fid)
            if fid not in self.present:
                self.present.append(fid)
        for fid in upd.absent:
            if fid in self.present:
                self.present.remove(fid)
            if fid not in self.absent:
                self.absent.append(fid)
        for fid in upd.retract_findings:
            if fid in self.present:
                self.present.remove(fid)
            if fid in self.absent:
                self.absent.remove(fid)

        upd_units = upd.measurement_units or self.case.measurement_units or None
        stamped_upd: dict[str, Any] = {}
        for mk, raw_v in upd.measurements.items():
            st = self._stamp_case_meas(mk, raw_v, upd_units)
            self._raw_measurements[mk] = st
            stamped_upd[mk] = st
        for mk in upd.retract_measurements:
            self._raw_measurements.pop(mk, None)
            self._pending_raw_measurements.pop(mk, None)
            self.measurements.pop(mk, None)
        for sk, pts in upd.series.items():
            self.series.setdefault(sk, []).extend(copy.deepcopy(pts))
            if sk not in upd.measurements:
                self._pending_raw_measurements.pop(sk, None)
        for sk in upd.retract_series:
            self.series.pop(sk, None)
        for ek, evs in upd.events.items():
            self.events.setdefault(ek, []).extend(copy.deepcopy(evs if isinstance(evs, (list, tuple)) else [evs]))
        for ek in upd.retract_events:
            self.events.pop(ek, None)
        if exists(upd.now):
            self.now = upd.now

        # route through longitudinal ExpertSession so temporal, hypotheses, persistence & live tms stay in lockstep
        out = self.expert_session.update(
            present = upd.present,
            absent = upd.absent,
            retract_findings = upd.retract_findings,
            measurements = stamped_upd or None,
            retract_measurements = upd.retract_measurements,
            measurement_units = None,
            series = upd.series or None,
            retract_series = upd.retract_series,
            events = upd.events or None,
            retract_events = upd.retract_events,
            interventions = upd.interventions or None,
            patient_profile = upd.patient_profile,
            now = upd.now,
            reactive_facts = upd.assert_facts or None,
            retract_reactive_facts = upd.retract_facts,
            resolve_diagnoses = upd.resolve_diagnoses,
        )
        self.measurements = dict(self.expert_session.measurements)
        self.last_state = out
        if exists(self.backward_session):
            self._sync_backward_session(out)
        tms_state: dict[str, Any] = out.get('reactive') or {}

        check_failures: list[str] = []
        if exists(upd.expected_active_diagnoses):
            if set(out.get('active_diagnoses', ())) != set(upd.expected_active_diagnoses):
                check_failures.append(f'active_diagnoses={out.get("active_diagnoses")} != expected {upd.expected_active_diagnoses}')
        if exists(upd.expected_alerts):
            if set(tms_state.get('alerts', ())) != set(upd.expected_alerts):
                check_failures.append(f'alerts={tms_state.get("alerts")} != expected {upd.expected_alerts}')
        for oname, exp in upd.expected_outputs.items():
            outs = tms_state.get('outputs', {})
            if not exists(exp):
                if oname in outs:
                    check_failures.append(f'output {oname!r} expected retracted, got {outs[oname]}')
            elif oname not in outs:
                check_failures.append(f'output {oname!r} missing after live update')
            elif isinstance(exp, (int, float)) and not isinstance(exp, bool):
                if abs(float(outs[oname]['value']) - float(exp)) > 1e-2:
                    check_failures.append(f'output {oname!r}={outs[oname]["value"]} != {exp}')
            elif outs[oname]['value'] != exp:
                check_failures.append(f'output {oname!r}={outs[oname]["value"]} != {exp}')

        self.tms_checks.append(dict(
            update_id = upd.update_id,
            description = upd.description,
            passed = len(check_failures) == 0,
            failures = check_failures,
        ))
        return dict(
            update_id = upd.update_id,
            description = upd.description,
            active_diagnoses = list(out.get('active_diagnoses', ())),
            persisted_diagnoses = list(out.get('persisted_diagnoses', ())),
            resolved_diagnoses = list(out.get('resolved_diagnoses', ())),
            retracted_diagnoses = list(out.get('retracted_diagnoses', ())),
            reactive_state = dict(
                alerts = tms_state.get('alerts', []),
                outputs = tms_state.get('outputs', {}),
                derived_facts = tms_state.get('derived_facts', {}),
                active_rules = tms_state.get('active_rules', []),
                tms_events = tms_state.get('tms_events', [])[-6:],
            ),
            pending_live_updates = len(self.case.live_updates) - self.live_update_idx,
        ), 0, True

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        act = str(action.get('action', '')).strip().lower()

        if act == 'assess':
            return self.assess(), 0, True
        if act == 'query_finding':
            return self._step_query_finding(action)
        if act == 'order_measurement':
            return self._step_order_measurement(action)
        if act == 'query_backward':
            return self._step_query_backward(action)
        if act == 'explain':
            return self._step_explain(action)
        if act == 'apply_live_update':
            return self._step_apply_live_update()

        if act == 'query_reactive_fact':
            fk = str(action.get('fact_key', '')).strip()
            self.total_cost += 1
            self.query_count += 1
            self.guided_query_count += 1
            self.queried_keys.add(f'reactive:{fk}')
            val = self.case.hidden_reactive_facts.get(fk, False)
            if val and fk not in self.reactive_facts:
                self.reactive_facts.append(fk)
            return dict(fact_key = fk, present = bool(val), cost = 1), 1, True

        if act == 'retract_finding':
            fid = str(action.get('finding_id', '')).strip()
            if fid in self.present:
                self.present.remove(fid)
            if fid in self.absent:
                self.absent.remove(fid)
            out = self.expert_session.update(retract_findings = [fid])
            self.last_state = out
            return dict(retracted_finding = fid, active_diagnoses = out['active_diagnoses'], retracted_diagnoses = out.get('retracted_diagnoses', [])), 0, True

        if act == 'retract_measurement':
            mid = str(action.get('measurement_id', '')).strip()
            self._raw_measurements.pop(mid, None)
            self._pending_raw_measurements.pop(mid, None)
            self.measurements.pop(mid, None)
            out = self.expert_session.update(retract_measurements = [mid])
            self.measurements = dict(self.expert_session.measurements)
            self.last_state = out
            return dict(retracted_measurement = mid, active_diagnoses = out['active_diagnoses'], retracted_diagnoses = out.get('retracted_diagnoses', [])), 0, True

        if act == 'retract_series':
            sid = str(action.get('series_id', action.get('measurement_id', ''))).strip()
            self.series.pop(sid, None)
            out = self.expert_session.update(retract_series = [sid])
            self.last_state = out
            return dict(retracted_series = sid, active_diagnoses = out['active_diagnoses'], retracted_diagnoses = out.get('retracted_diagnoses', [])), 0, True

        if act == 'retract_event':
            eid = str(action.get('event_id', '')).strip()
            self.events.pop(eid, None)
            out = self.expert_session.update(retract_events = [eid])
            self.last_state = out
            return dict(retracted_event = eid, active_diagnoses = out['active_diagnoses']), 0, True

        if act == 'retract_reactive_fact':
            fk = str(action.get('fact_key', '')).strip()
            if fk in self.reactive_facts:
                self.reactive_facts.remove(fk)
            out = self.expert_session.update(retract_reactive_facts = [fk])
            self.last_state = out
            return dict(retracted_reactive_fact = fk, alerts = (out.get('reactive') or {}).get('alerts', [])), 0, True

        if act == 'resolve_diagnosis':
            hid = str(action.get('hypothesis_id', '')).strip()
            out = self.expert_session.resolve_diagnosis(hid, reason = str(action.get('reason', 'clinician_manual')))
            self.last_state = out
            return dict(resolved_diagnosis = hid, active_diagnoses = out['active_diagnoses'], resolved_diagnoses = out['resolved_diagnoses']), 0, True

        if act == 'conclude':
            if not self.last_state:
                self.assess()
            self.final_plan = dict(action)
            self.concluded = True
            return dict(status = 'concluded'), 0, True

        return dict(error = f'unknown action: {act!r}'), 0, False

    def snapshot(self) -> dict[str, Any]:
        return dict(
            kind = 'consult_session',
            schema_version = STATE_SCHEMA_VERSION,
            kb_fingerprint = self.engine.kb_fingerprint(),
            case_id = self.case.case_id,
            persist_diagnoses = self.persist_diagnoses,
            present = list(self.present),
            absent = list(self.absent),
            measurements = copy.deepcopy(self.measurements),
            raw_measurements = copy.deepcopy(self._raw_measurements),
            pending_raw_measurements = copy.deepcopy(self._pending_raw_measurements),
            backward_facts = copy.deepcopy(self.backward_facts),
            reactive_facts = list(self.reactive_facts),
            series = copy.deepcopy(self.series),
            events = copy.deepcopy(self.events),
            now = self.now,
            expert_session = self.expert_session.snapshot(),
            backward_session = self.backward_session.snapshot() if exists(self.backward_session) else None,
            last_state = copy.deepcopy(self.last_state),
            last_recommended_findings = sorted(self.last_recommended_findings),
            last_recommended_meas = sorted(self.last_recommended_meas),
            last_backward_question_key = self.last_backward_question_key,
            queried_keys = sorted(self.queried_keys),
            total_cost = self.total_cost,
            query_count = self.query_count,
            guided_query_count = self.guided_query_count,
            live_update_idx = self.live_update_idx,
            tms_checks = copy.deepcopy(self.tms_checks),
            final_plan = copy.deepcopy(self.final_plan),
            concluded = self.concluded,
        )

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False):
        if state.get('kind') != 'consult_session':
            raise ValueError(f"expected kind='consult_session', got {state.get('kind')!r}")
        if int(state.get('schema_version', 0)) != STATE_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {state.get('schema_version')!r}")
        if strict and not recompute and state.get('kb_fingerprint') != self.engine.kb_fingerprint():
            raise ValueError(
                f"consult_session kb_fingerprint mismatch ({state.get('kb_fingerprint')} != {self.engine.kb_fingerprint()}); "
                'pass strict=False, recompute=True to migrate'
            )

        self.persist_diagnoses = bool(state.get('persist_diagnoses', True))
        self.present = list(state.get('present') or ())
        self.absent = list(state.get('absent') or ())
        self.measurements = copy.deepcopy(dict(state.get('measurements') or {}))
        self._raw_measurements = copy.deepcopy(dict(state.get('raw_measurements') or {}))
        self._pending_raw_measurements = copy.deepcopy(dict(state.get('pending_raw_measurements') or {}))
        self.backward_facts = copy.deepcopy(dict(state.get('backward_facts') or {}))
        self.reactive_facts = list(state.get('reactive_facts') or ())
        self.series = copy.deepcopy(dict(state.get('series') or {}))
        self.events = copy.deepcopy(dict(state.get('events') or {}))
        self.now = state.get('now')

        es_state = state.get('expert_session')
        if exists(es_state):
            self.expert_session.restore(es_state, strict = strict, recompute = recompute)
            self.measurements = dict(self.expert_session.measurements)
            if not self._raw_measurements:
                self._raw_measurements = copy.deepcopy(self.expert_session.raw_measurements)
            if recompute:
                self.backward_facts = copy.deepcopy(self.expert_session.backward_facts)
        bs_state = state.get('backward_session')
        if exists(self.backward_session) and exists(bs_state):
            self.backward_session.restore(bs_state, strict = strict, recompute = recompute)

        self.last_state = copy.deepcopy(dict(state.get('last_state') or {}))
        if exists(self.expert_session.reactive):
            self.last_state['reactive'] = self.expert_session.reactive.state()
        if exists(self.backward_session):
            self.last_state['backward'] = self.backward_session.last_result

        self.last_recommended_findings = set(state.get('last_recommended_findings') or ())
        self.last_recommended_meas = set(state.get('last_recommended_meas') or ())
        self.last_backward_question_key = state.get('last_backward_question_key')
        self.queried_keys = set(state.get('queried_keys') or ())
        self.total_cost = int(state.get('total_cost', 0))
        self.query_count = int(state.get('query_count', 0))
        self.guided_query_count = int(state.get('guided_query_count', 0))
        self.live_update_idx = int(state.get('live_update_idx', 0))
        self.tms_checks = copy.deepcopy(list(state.get('tms_checks') or ()))
        self.final_plan = copy.deepcopy(state.get('final_plan'))
        self.concluded = bool(state.get('concluded', False))

    @classmethod
    def from_dict(
        cls,
        engine: ExpertEngine,
        case: PatientCase,
        state: dict[str, Any],
        *,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'ConsultSession':
        sess = cls(engine, case)
        sess.restore(state, strict = strict, recompute = recompute)
        return sess

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls,
        engine: ExpertEngine,
        case: PatientCase,
        path: str | Path,
        *,
        strict: bool = True,
        recompute: bool = False,
    ) -> 'ConsultSession':
        return cls.from_dict(engine, case, load_state_file(path), strict = strict, recompute = recompute)

# interactive consultation runner + judge

def _clinician_system_prompt(contract: KBContract) -> str:
    return (
        'You are a board-certified clinician interacting with a deterministic symbolic clinical expert system '
        'to evaluate a patient. Do NOT guess labs or diagnoses from thin air—use the expert system to guide '
        'targeted questions/orders, inspect explanations, respond to live clinical updates, and ground your final '
        'plan faithfully in the symbolic outputs and alerts.\n\n'
        f'Expert System I/O Contract:\n{contract.to_prompt_text()}\n'
        'At each turn, output ONLY a single JSON object with one of these actions:\n'
        '  {"action": "assess"}\n'
        '  {"action": "query_finding", "finding_id": "<raw_finding>"}\n'
        '  {"action": "order_measurement", "measurement_id": "<measurement_or_series_or_event>"}\n'
        '  {"action": "query_backward", "param_key": "<ctx.param>"}\n'
        '  {"action": "query_reactive_fact", "fact_key": "<reactive_fact>"}\n'
        '  {"action": "retract_finding", "finding_id": "<finding_id>"}\n'
        '  {"action": "retract_measurement", "measurement_id": "<measurement_id>"}\n'
        '  {"action": "retract_series", "series_id": "<series_id>"}\n'
        '  {"action": "retract_event", "event_id": "<event_id>"}\n'
        '  {"action": "retract_reactive_fact", "fact_key": "<fact_key>"}\n'
        '  {"action": "resolve_diagnosis", "hypothesis_id": "<hypothesis_id>"}\n'
        '  {"action": "explain", "kind": "why"|"how"|"backward_chain", "target": "<optional>"}\n'
        '  {"action": "apply_live_update"}   (use when pending_live_updates > 0 to process evolving patient state)\n'
        '  {"action": "conclude", "diagnoses": [...], "therapies": {<output_name>: <value>}, '
        '"alerts": [...], "backward_conclusions": {<goal>: <val>}, "reasoning": "...", "citations": [...]}\n'
    )

def _judge_critique_prompt(guideline_text: str, case: PatientCase, result: ConsultResult) -> list[dict[str, str]]:
    return [
        dict(
            role = 'system',
            content = (
                'You are a brutally honest senior academic physician critiquing an interactive consultation between '
                'a clinician LLM and a compiled symbolic expert system. Evaluate whether the system genuinely '
                'emulated sound clinical reasoning (not just pattern matching): did it prioritize critical differentials, '
                'avoid unnecessary tests, obey safety gates and live clinical changes, and stay faithful to the guideline? '
                'Identify concrete flaws, edge-case gaps, and improvements. '
                'Return ONLY JSON: {"clinical_realism_score": 0..10, "strengths": [...], "flaws_and_gaps": [...], "kb_improvements": [...]}.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Guideline:\n"""\n{guideline_text}\n"""\n\n'
                f'Patient triage note: {case.triage_note}\n'
                f'Metrics: {json.dumps(result.metrics.to_dict(), indent = 2)}\n'
                f'TMS live checks: {json.dumps(result.tms_checks, indent = 2)}\n'
                f'Final plan: {json.dumps(result.final_plan, indent = 2)}\n'
                f'Final symbolic state: {json.dumps(_compact_engine_output(result.final_engine_state), indent = 2)}\n'
                f'Transcript summary: {json.dumps([dict(turn = t.turn_idx, action = t.action, obs = t.observation) for t in result.turns], indent = 2)}'
            ),
        ),
    ]

class InteractiveConsultHarness:
    def __init__(
        self,
        engine: ExpertEngine,
        clinician_llm: LLMBackend | Callable[..., str],
        *,
        judge_llm: LLMBackend | Callable[..., str] | None = None,
        contract: KBContract | None = None,
    ):
        self.engine = engine
        self.clinician = as_llm(clinician_llm)
        self.judge = as_llm(judge_llm) if exists(judge_llm) else None
        self.contract = default(contract, extract_kb_contract(dict(
            name = engine.metadata.get('name', 'expert_kb'),
            units = engine.units,
            temporal = engine.temporal,
            backward = engine.backward.kb if exists(engine.backward) else None,
            hypotheses = engine.hypotheses.kb if exists(engine.hypotheses) else None,
            reactive = engine.reactive.spec if exists(engine.reactive) else None,
        ), calculators = tuple(engine.calculators)))

    def _score_consult_metrics(
        self,
        case: PatientCase,
        sess: ConsultSession,
        plan: dict[str, Any],
        turns: list[ConsultTurn],
    ) -> ConsultMetrics:
        eng_state = sess.last_state
        pred_dx = set(plan.get('diagnoses') or ())
        gt_dx = set(case.expected_diagnoses)
        dx_f1 = _set_f1(gt_dx, pred_dx)

        pred_tx = dict(plan.get('therapies') or {})
        if case.expected_outputs:
            tx_hits = 0
            for k, exp in case.expected_outputs.items():
                got = pred_tx.get(k)
                if not exists(exp):
                    tx_hits += int(not exists(got))
                elif isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(got, (int, float)):
                    tx_hits += int(abs(float(got) - float(exp)) <= 1e-2)
                else:
                    tx_hits += int(got == exp)
            tx_acc = tx_hits / len(case.expected_outputs)
        else:
            tx_acc = 1.

        pred_alerts = set(plan.get('alerts') or ())
        gt_alerts = set(case.expected_alerts)
        alert_rec = (len(pred_alerts & gt_alerts) / len(gt_alerts)) if gt_alerts else (1. if not pred_alerts else 0.5)

        pred_back = dict(plan.get('backward_conclusions') or {})
        back_acc = (
            sum(pred_back.get(k) == v for k, v in case.expected_backward.items()) / len(case.expected_backward)
            if case.expected_backward else 1.
        )

        # score trace faithfulness vs the symbolic engine's final state
        faith_parts: list[float] = []
        if exists(eng_state.get('active_diagnoses')):
            faith_parts.append(_set_f1(set(eng_state['active_diagnoses']), pred_dx))
        elif exists(eng_state.get('hypotheses')):
            sym_dx = {c['hypothesis_id'] for c in eng_state['hypotheses'].get('concluded_hypotheses', ())}
            faith_parts.append(_set_f1(sym_dx, pred_dx))
        if exists(eng_state.get('reactive')):
            faith_parts.append(_set_f1(set(eng_state['reactive'].get('alerts', ())), pred_alerts))
            sym_outs = {k: v['value'] for k, v in eng_state['reactive'].get('outputs', {}).items()}
            if sym_outs or pred_tx:
                keys = set(sym_outs) | set(pred_tx)
                matched = sum(
                    (isinstance(sym_outs.get(k), (int, float)) and isinstance(pred_tx.get(k), (int, float)) and abs(float(sym_outs[k]) - float(pred_tx[k])) <= 1e-2)
                    or (sym_outs.get(k) == pred_tx.get(k))
                    for k in keys
                )
                faith_parts.append(matched / max(1, len(keys)))
        if exists(eng_state.get('backward')):
            sym_back = {k: vals[0]['value'] for k, vals in eng_state['backward'].get('goal_findings', {}).items() if vals}
            if sym_back:
                faith_parts.append(sum(pred_back.get(k) == v for k, v in sym_back.items()) / len(sym_back))
        faithfulness = sum(faith_parts) / len(faith_parts) if faith_parts else 1.

        total_hidden = sess.total_hidden_items()
        unqueried_frac = max(0., 1. - (len(sess.queried_keys) / total_hidden)) if total_hidden > 0 else 1.
        guided_ratio = (sess.guided_query_count / sess.query_count) if sess.query_count > 0 else 1.
        tms_ok = all(c['passed'] for c in sess.tms_checks) and (sess.live_update_idx == len(case.live_updates))

        return ConsultMetrics(
            diagnostic_f1 = round(dx_f1, 4),
            exact_diagnoses = (pred_dx == gt_dx),
            output_accuracy = round(tx_acc, 4),
            alert_recall = round(alert_rec, 4),
            backward_accuracy = round(back_acc, 4),
            trace_faithfulness = round(faithfulness, 4),
            information_efficiency = round(unqueried_frac, 4),
            guided_query_ratio = round(guided_ratio, 4),
            total_cost = sess.total_cost,
            total_turns = len(turns),
            tms_reactivity_passed = tms_ok,
            concluded = sess.concluded,
        )

    def run_case(
        self,
        case: PatientCase,
        *,
        max_turns: int = 16,
        guideline_text: str = '',
        resume_state: dict[str, Any] | str | Path | None = None,
        resume_messages: list[dict[str, str]] | None = None,
        strict_restore: bool = True,
    ) -> ConsultResult:
        if exists(resume_state):
            sess = (
                ConsultSession.load_state(self.engine, case, resume_state, strict = strict_restore)
                if isinstance(resume_state, (str, Path))
                else ConsultSession.from_dict(self.engine, case, resume_state, strict = strict_restore)
            )
        else:
            sess = ConsultSession(self.engine, case)

        if exists(resume_messages):
            messages = copy.deepcopy(list(resume_messages))
        else:
            messages = [
                dict(role = 'system', content = _clinician_system_prompt(self.contract)),
                dict(
                    role = 'user',
                    content = (
                        f'New patient consultation (case_id={case.case_id}):\n{case.triage_note}\n\n'
                        f'Initially documented findings: present={case.initial_present}, absent={case.initial_absent}, '
                        f'measurements={case.initial_measurements}, reactive_facts={case.initial_reactive_facts}.\n'
                        'Begin by assessing with the expert system and gathering any needed missing clinical information.'
                    ),
                ),
            ]

        turns: list[ConsultTurn] = []
        for turn_idx in range(1, max_turns + 1):
            raw = self.clinician.complete(messages, json_mode = True)
            try:
                action = parse_structured_output(raw)
                if not isinstance(action, dict):
                    action = dict(action = 'assess')
            except Exception as err:
                action = dict(action = 'invalid', raw = raw[:200], error = str(err))

            obs, cost, guided = sess.step(action)
            turns.append(ConsultTurn(
                turn_idx = turn_idx,
                action = action,
                observation = obs,
                cost_incurred = cost,
                engine_guided = guided,
            ))
            messages.append(dict(role = 'assistant', content = json.dumps(action)))
            messages.append(dict(role = 'user', content = f'Observation:\n{json.dumps(obs)}'))

            if sess.concluded:
                break

        if not sess.last_state:
            sess.assess()

        plan = default(sess.final_plan, {})
        metrics = self._score_consult_metrics(case, sess, plan, turns)

        res = ConsultResult(
            case_id = case.case_id,
            metrics = metrics,
            final_plan = plan,
            final_engine_state = sess.last_state,
            turns = turns,
            tms_checks = sess.tms_checks,
            session_state = sess.snapshot(),
            messages = messages,
        )

        if exists(self.judge) and guideline_text:
            try:
                raw_j = self.judge.complete(_judge_critique_prompt(guideline_text, case, res), json_mode = True)
                parsed_j = parse_structured_output(raw_j)
                if isinstance(parsed_j, dict):
                    res.critique = parsed_j
            except Exception as err:
                res.critique = dict(error = str(err))

        return res
