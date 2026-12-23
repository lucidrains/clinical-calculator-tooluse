import json
import math
from pathlib import Path
from typing import Any, Callable

import yaml

# constants

CF_MIN = -1.
CF_MAX = 1.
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
HYPOTHESIS_OPS = frozenset({'present', 'absent', 'gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='})
REACTIVE_OPS = frozenset({'present', 'not_present', 'absent', 'neg', 'ncc', 'gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=', 'eq', '=='})
BIND_OPS = frozenset({'div', '/', 'add', '+', 'sub', '-', 'mul', '*', 'linear'})

_NIM_CORE = None

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def compact_dict(**kwargs) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if exists(v) and v != ''}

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

def validate_backward_kb(kb: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(kb, dict):
        raise ValueError('backward kb must be a dict')

    rules = kb.get('rules', [])
    if not isinstance(rules, list):
        raise ValueError('backward kb.rules must be a list')

    for i, r in enumerate(rules):
        rid = r.get('id', f'rule[{i}]')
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

        for co in conclusions:
            if 'param' not in co or 'value' not in co:
                raise ValueError(f'backward rule {rid} conclusion missing "param" or "value"')

    return kb

def validate_hypothesis_kb(kb: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(kb, dict):
        raise ValueError('hypothesis kb must be a dict')

    rules = kb.get('rules', [])
    if not isinstance(rules, list):
        raise ValueError('hypothesis kb.rules must be a list')

    for i, r in enumerate(rules):
        rid = r.get('id')
        if not rid:
            raise ValueError(f'hypothesis rule[{i}] missing "id"')
        if 'cf' in r:
            _check_cf(r['cf'], rid)

        conds = r.get('conditions', [])
        if not conds:
            raise ValueError(f'hypothesis rule {rid} must define at least one condition')
        for c in conds:
            if 'finding_id' not in c:
                raise ValueError(f'hypothesis rule {rid} condition missing "finding_id"')
            op = str(c.get('op', 'present')).lower()
            if op not in HYPOTHESIS_OPS:
                raise ValueError(f'hypothesis rule {rid} unknown condition op: {op!r}')

    return kb

def validate_reactive_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError('reactive spec must be a dict')

    for b in spec.get('binds', []):
        if 'name' not in b:
            raise ValueError("reactive bind missing 'name'")
        op = b.get('op', 'div')
        if op not in BIND_OPS:
            raise ValueError(f'reactive bind {b["name"]} unknown op: {op!r}')
        if op == 'linear':
            if not b.get('terms'):
                raise ValueError(f'reactive linear bind {b["name"]} missing "terms"')
        else:
            for req in ('left', 'right'):
                if req not in b:
                    raise ValueError(f'reactive bind {b["name"]} missing {req!r}')

    for i, r in enumerate(spec.get('rules', [])):
        rid = r.get('id')
        if not rid:
            raise ValueError(f'reactive rule[{i}] missing "id"')
        for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
            op = str(c.get('op', 'present')).lower()
            if op not in REACTIVE_OPS:
                raise ValueError(f'reactive rule {rid} unknown condition op: {op!r}')
            if op == 'ncc':
                if not c.get('keys'):
                    raise ValueError(f'reactive rule {rid} ncc condition missing "keys"')
            elif 'key' not in c:
                raise ValueError(f'reactive rule {rid} condition missing "key"')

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
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id,
        name = name if exists(name) and name != rule_id else None,
        cf = cf,
        premises = premises,
        conclusions = conclusions,
        rationale = rationale,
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
    links: list[dict[str, Any]] | None = None,
    suggestions: list[str] | None = None,
) -> dict[str, Any]:
    return compact_dict(
        name = name,
        category = category,
        critical = True if critical else None,
        profile = profile,
        links = links or None,
        suggestions = suggestions,
    )

def cond(finding_id: str, op: str = 'present', value: float | None = None) -> dict[str, Any]:
    return compact_dict(finding_id = finding_id, op = op, value = value)

def forward_rule(
    rule_id: str,
    conditions: list[dict[str, Any]],
    *,
    cf: float = CF_MAX,
    derive: str | None = None,
    target: str | None = None,
    min_match: int = 0,
    name: str | None = None,
    evidence_group: str = '',
    alert_level: str = 'none',
    recommendation: str = '',
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id,
        name = name,
        conditions = conditions,
        cf = cf,
        min_match = min_match if min_match > 0 else None,
        derive_finding = derive,
        target_hypothesis_id = target,
        evidence_group = evidence_group,
        alert_level = alert_level if alert_level != 'none' else None,
        recommendation = recommendation,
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
    assert_facts: list[str] | None = None,
    alerts: list[str] | None = None,
    outputs: list[dict[str, Any] | str] | None = None,
    salience: int = 0,
) -> dict[str, Any]:
    return compact_dict(
        id = rule_id,
        salience = salience if salience else None,
        conditions = conditions,
        any_conditions = any_conditions,
        assert_facts = assert_facts,
        alerts = alerts,
        outputs = outputs,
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
            f"<- {prems}"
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
    ) -> dict[str, Any]:
        raw = self._core.backward_consult_json(
            self._handle,
            json.dumps(default(facts, {})),
            json.dumps(list(default(goals, ()))),
            bool(interactive),
        )
        return json.loads(raw)

    def start_session(
        self,
        initial_facts: dict[str, Any] | None = None,
        *,
        goals: list[str] | tuple[str, ...] | None = None,
    ) -> 'BackwardSession':
        return BackwardSession(self, initial_facts = initial_facts, goals = goals)

    def explain_how(self, result: dict[str, Any], target: str | None = None) -> str:
        return format_how_trace(result.get('how_trace', []), target, blocked_goals = result.get('blocked_goals'))

class BackwardSession:
    def __init__(
        self,
        engine: BackwardEngine,
        *,
        initial_facts: dict[str, Any] | None = None,
        goals: list[str] | tuple[str, ...] | None = None,
    ):
        self.engine = engine
        self.facts: dict[str, Any] = dict(default(initial_facts, {}))
        self.goals = tuple(default(goals, ()))
        self.last_result = self.engine.consult(self.facts, goals = self.goals, interactive = True)

    @property
    def is_concluded(self) -> bool:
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

    def answer(self, key: str, value: Any, *, cf: float = CF_MAX) -> dict[str, Any]:
        if not exists(value) or (isinstance(value, str) and value.strip().lower() == 'unknown'):
            self.facts[key] = None
        elif cf != CF_MAX:
            self.facts[key] = dict(value = value, cf = float(cf))
        else:
            self.facts[key] = value

        self.last_result = self.engine.consult(self.facts, goals = self.goals, interactive = True)
        return self.last_result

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
        measurements: dict[str, float] | None = None,
        hypothesis_cfs: dict[str, float] | None = None,
        config: dict[str, Any] | None = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS,
        max_cost: int = DEFAULT_MAX_COST,
    ) -> dict[str, Any]:
        raw = self._core.hypothesis_infer_json(
            self._handle,
            self._pack_case(present, absent, present_cfs, measurements, hypothesis_cfs),
            json.dumps(config) if exists(config) else '',
            int(top_k_questions),
            int(max_cost),
        )
        return json.loads(raw)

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
        return json.loads(raw)

    def explain_backward_chain(self, bc: dict[str, Any]) -> str:
        return format_backward_chain(bc)

# reactive / tms engine

class ReactiveEngine:
    def __init__(self, spec: dict[str, Any] | str | Path):
        self._core = get_nim_core()
        self.spec = resolve_spec(spec, validate_reactive_spec)
        self._handle = int(self._core.create_reactive_engine(json.dumps(self.spec)))

    @classmethod
    def from_file(cls, path: str | Path) -> 'ReactiveEngine':
        return cls(load_kb(path))

    def reset(self):
        self._core.reactive_reset(self._handle)

    def update(
        self,
        *,
        assert_facts: list[str] | dict[str, Any] | None = None,
        retract_facts: list[str] | tuple[str, ...] | None = None,
        measurements: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        raw = self._core.reactive_update_json(
            self._handle,
            json.dumps(assert_facts) if exists(assert_facts) else '',
            json.dumps(list(retract_facts)) if exists(retract_facts) else '',
            json.dumps(measurements) if exists(measurements) else '',
        )
        return json.loads(raw)

    def assert_fact(self, key: str, value: Any = 'true') -> dict[str, Any]:
        return self.update(assert_facts = {key: str(value)})

    def retract_fact(self, key: str) -> dict[str, Any]:
        return self.update(retract_facts = [key])

    def set_measurements(self, measurements: dict[str, float]) -> dict[str, Any]:
        return self.update(measurements = measurements)

    def state(self) -> dict[str, Any]:
        return json.loads(self._core.reactive_state_json(self._handle))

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
    ):
        self.backward = BackwardEngine(backward_kb) if exists(backward_kb) else None
        self.hypotheses = HypothesisEngine(hypothesis_kb) if exists(hypothesis_kb) else None
        self.reactive = ReactiveEngine(reactive_spec) if exists(reactive_spec) else None
        self.calculators = dict(default(calculators, {}))
        self.label_attrs = tuple(label_attrs)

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
        measurements: dict[str, float] | None = None,
        reactive_facts: list[str] | dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        top_k_questions: int = DEFAULT_TOP_K_QUESTIONS,
        max_cost: int = DEFAULT_MAX_COST,
    ) -> dict[str, Any]:
        calc_out = (
            run_calculators(calculators, self.calculators, label_attrs = self.label_attrs)
            if exists(calculators) else {}
        )
        meas = dict(default(measurements, {}))
        for cname, entry in calc_out.items():
            if 'score' in entry:
                meas[f'calc_{cname}_score'] = float(entry['score'])

        backward_out = None
        if exists(self.backward) and exists(backward_facts):
            backward_out = self.backward.consult(backward_facts, goals = backward_goals, interactive = False)

        hyp_out = None
        if exists(self.hypotheses):
            hyp_out = self.hypotheses.infer(
                present = present,
                absent = absent,
                present_cfs = present_cfs,
                measurements = meas,
                config = config,
                top_k_questions = top_k_questions,
                max_cost = max_cost,
            )

        reactive_out = None
        if exists(self.reactive):
            self.reactive.reset()
            facts_to_assert: dict[str, Any] = {}

            if isinstance(reactive_facts, dict):
                facts_to_assert.update(reactive_facts)
            elif isinstance(reactive_facts, (list, tuple)):
                for k in reactive_facts:
                    facts_to_assert[k] = 'true'

            for fid in present:
                facts_to_assert[f'finding:{fid}'] = 'true'

            if exists(hyp_out):
                for h in hyp_out['concluded_hypotheses']:
                    facts_to_assert[f"hypothesis:{h['hypothesis_id']}"] = 'true'
                for df in hyp_out['derived_findings']:
                    facts_to_assert[f"finding:{df['finding_id']}"] = 'true'

            if exists(backward_out):
                for g_key, vals in backward_out['goal_findings'].items():
                    if vals:
                        facts_to_assert[f"{g_key}:{vals[0]['value']}"] = 'true'

            reactive_out = self.reactive.update(assert_facts = facts_to_assert, measurements = meas)

        return dict(
            calculators = calc_out,
            backward = backward_out,
            hypotheses = hyp_out,
            reactive = reactive_out,
        )
