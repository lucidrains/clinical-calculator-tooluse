import copy
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Protocol, runtime_checkable
import urllib.error
import urllib.request

import yaml

from clinical_calculator_tooluse.expert_engine import (
    ANALYTE_UNITS, STATE_SCHEMA_VERSION, AuditReport, CaseResult, ExpertEngine, ExpertSession,
    VerificationCase, VerificationReport, _ABSENT_OPS, _BRIDGE_FACT_PREFIXES, _DERIVED_MEAS_PREFIXES,
    _DERIVED_MEAS_SUFFIXES, _NUM_INEQ_OPS, _PROFILE_MEAS_KEYS, _canonical_unit_for,
    _check_snapshot_header, _extract_math_deps, _iter_keyed, _stamp_raw, audit_expert_kb,
    default, evaluate_temporal_features, exists, load_state_file, normalize_measurements,
    save_kb, save_state_file, verify_expert_kb,
)
from clinical_calculator_tooluse.tools import ToolSpec

# pluggable llm backends & structured output parsing

@runtime_checkable
class LLMBackend(Protocol):
    def complete(
        self, messages: list[dict[str, str]], *,
        temperature: float = 0.0, max_tokens: int = 4096, json_mode: bool = False,
    ) -> str:
        ...

class CallableLLM:
    def __init__(self, fn: Callable[..., str], name: str = 'callable'):
        self.fn = fn
        self.name = name

    def complete(
        self, messages: list[dict[str, str]], *,
        temperature: float = 0.0, max_tokens: int = 4096, json_mode: bool = False,
    ) -> str:
        try:
            return self.fn(
                messages, temperature = temperature, max_tokens = max_tokens, json_mode = json_mode,
            )
        except TypeError:
            return self.fn(messages)

def _http_post_json(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 120.,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data = json.dumps(payload).encode('utf-8'),
        headers = {'Content-Type': 'application/json', **headers}, method = 'POST',
    )
    try:
        with urllib.request.urlopen(req, timeout = timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as err:
        err_body = err.read().decode('utf-8', errors = 'replace')[:500]
        raise RuntimeError(f'HTTP {err.code} from {url}: {err_body}') from err

class OpenAICompatibleLLM:
    def __init__(
        self, model: str, *, api_key: str | None = None,
        base_url: str = 'https://api.openai.com/v1', timeout: float = 120.,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.api_key = default(api_key, os.environ.get('OPENAI_API_KEY', ''))
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.extra_headers = dict(default(extra_headers, {}))

    def complete(
        self, messages: list[dict[str, str]], *,
        temperature: float = 0.0, max_tokens: int = 4096, json_mode: bool = False,
    ) -> str:
        payload: dict[str, Any] = dict(
            model = self.model, messages = messages,
            temperature = float(temperature), max_tokens = int(max_tokens),
        )
        if json_mode:
            payload['response_format'] = dict(type = 'json_object')
        headers = dict(self.extra_headers)
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        data = _http_post_json(f'{self.base_url}/chat/completions', headers, payload, timeout = self.timeout)
        return data['choices'][0]['message']['content'] or ''

class AnthropicLLM:
    def __init__(
        self, model: str, *, api_key: str | None = None,
        base_url: str = 'https://api.anthropic.com/v1', timeout: float = 120.,
    ):
        self.model = model
        self.api_key = default(api_key, os.environ.get('ANTHROPIC_API_KEY', ''))
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def complete(
        self, messages: list[dict[str, str]], *,
        temperature: float = 0.0, max_tokens: int = 4096, json_mode: bool = False,
    ) -> str:
        system_parts = [m['content'] for m in messages if m['role'] == 'system']
        chat_msgs = [dict(role = m['role'], content = m['content']) for m in messages if m['role'] != 'system']
        payload: dict[str, Any] = dict(
            model = self.model, max_tokens = int(max_tokens),
            temperature = float(temperature), messages = chat_msgs,
        )
        if system_parts:
            payload['system'] = '\n\n'.join(system_parts)
        headers = {'x-api-key': self.api_key, 'anthropic-version': '2023-06-01'}
        data = _http_post_json(f'{self.base_url}/messages', headers, payload, timeout = self.timeout)
        return '\n'.join(block['text'] for block in data.get('content', []) if block.get('type') == 'text')

class GeminiLLM:
    def __init__(
        self, model: str, *, api_key: str | None = None,
        base_url: str = 'https://generativelanguage.googleapis.com/v1beta', timeout: float = 120.,
    ):
        self.model = model
        self.api_key = default(api_key, os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY', ''))
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def complete(
        self, messages: list[dict[str, str]], *,
        temperature: float = 0.0, max_tokens: int = 4096, json_mode: bool = False,
    ) -> str:
        system_parts = [m['content'] for m in messages if m['role'] == 'system']
        contents = [
            dict(role = 'model' if m['role'] == 'assistant' else 'user', parts = [dict(text = m['content'])])
            for m in messages if m['role'] != 'system'
        ]
        gen_config: dict[str, Any] = dict(temperature = float(temperature), maxOutputTokens = int(max_tokens))
        if json_mode:
            gen_config['responseMimeType'] = 'application/json'
        payload: dict[str, Any] = dict(contents = contents, generationConfig = gen_config)
        if system_parts:
            payload['systemInstruction'] = dict(parts = [dict(text = '\n\n'.join(system_parts))])
        url = f'{self.base_url}/models/{self.model}:generateContent?key={self.api_key}'
        data = _http_post_json(url, {}, payload, timeout = self.timeout)
        return '\n'.join(p.get('text', '') for p in data['candidates'][0]['content'].get('parts', []))

class HuggingFaceLLM:
    def __init__(
        self, model_id_or_obj: Any, tokenizer: Any = None, *,
        device: str | None = None, enable_thinking: bool = False,
    ):
        self.enable_thinking = enable_thinking
        if isinstance(model_id_or_obj, str):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = default(tokenizer, AutoTokenizer.from_pretrained(model_id_or_obj))
            if exists(device):
                target_device = device
            elif torch.cuda.is_available():
                target_device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                target_device = 'mps'
            else:
                target_device = 'cpu'
            dtype = torch.bfloat16 if target_device in ('cuda', 'mps') else torch.float32
            model = AutoModelForCausalLM.from_pretrained(model_id_or_obj, torch_dtype = dtype)
            self.model = model.to(target_device).eval()
            self.device = target_device
        else:
            self.model = model_id_or_obj
            self.tokenizer = tokenizer
            self.device = default(device, str(next(model_id_or_obj.parameters()).device))

    def complete(
        self, messages: list[dict[str, str]], *,
        temperature: float = 0.0, max_tokens: int = 4096, json_mode: bool = False,
    ) -> str:
        import torch

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize = False, add_generation_prompt = True, enable_thinking = self.enable_thinking,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
        inputs = self.tokenizer(prompt, return_tensors = 'pt').to(self.device)
        gen_kwargs: dict[str, Any] = dict(max_new_tokens = int(max_tokens), do_sample = temperature > 0.)
        if temperature > 0.:
            gen_kwargs['temperature'] = float(temperature)
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        text = self.tokenizer.decode(out_ids[0][inputs['input_ids'].shape[-1]:], skip_special_tokens = True)
        if '</think>' in text:
            return text.split('</think>', 1)[1].strip()
        return text

def as_llm(backend: LLMBackend | Callable[..., str]) -> LLMBackend:
    if isinstance(backend, LLMBackend):
        return backend
    if callable(backend):
        return CallableLLM(backend)
    raise TypeError(f'expected LLMBackend or callable, got {type(backend).__name__}')

def extract_fenced_block(text: str, langs: tuple[str, ...] = ('yaml', 'yml', 'json')) -> str:
    if '</think>' in text:
        text = text.split('</think>', 1)[1].strip()
    patterns = [rf'```{lang}\s*\n(.*?)```' for lang in langs] + [r'```\s*\n(.*?)```']
    for pattern in patterns:
        match = re.search(pattern, text, flags = re.DOTALL | re.IGNORECASE)
        if exists(match):
            return match.group(1).strip()
    return text.strip()

def _try_parse(text: str) -> Any | None:
    for parser in (json.loads, yaml.safe_load):
        try:
            parsed = parser(text)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass
    return None

def parse_structured_output(text: str) -> Any:
    block = extract_fenced_block(text)
    parsed = _try_parse(block)
    if exists(parsed):
        return parsed
    for open_char, close_char in (('{', '}'), ('[', ']')):
        start = block.find(open_char)
        end = block.rfind(close_char)
        if start == -1 or end <= start:
            continue
        parsed = _try_parse(block[start:end + 1])
        if exists(parsed):
            return parsed
    raise ValueError(f'could not parse JSON/YAML from LLM output: {text[:300]!r}')

# kb contract, compact trace & dynamic tool synthesis

@dataclass
class KBContract:
    name: str
    measurements: dict[str, dict[str, Any]] = field(default_factory = dict)
    raw_findings: dict[str, dict[str, Any]] = field(default_factory = dict)
    derived_findings: list[str] = field(default_factory = list)
    hypotheses: dict[str, str] = field(default_factory = dict)
    resolution_criteria: dict[str, list[dict[str, Any]]] = field(default_factory = dict)
    backward_params: dict[str, dict[str, Any]] = field(default_factory = dict)
    backward_goals: list[str] = field(default_factory = list)
    series: list[str] = field(default_factory = list)
    events: list[str] = field(default_factory = list)
    reactive_input_facts: list[str] = field(default_factory = list)
    reactive_outputs: list[str] = field(default_factory = list)
    reactive_output_values: dict[str, list[str]] = field(default_factory = dict)
    reactive_alerts: list[str] = field(default_factory = list)
    calculators: list[str] = field(default_factory = list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_prompt_text(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys = False)

_CONTRACT_BRIDGE_PREFIXES = tuple(p for p in _BRIDGE_FACT_PREFIXES if p != 'profile:')

def _collect_cond_meas(node: dict[str, Any], measurement_keys: set[str]):
    for group_key in ('any_of', 'all_of'):
        if group_key in node:
            for sub_node in node[group_key]:
                _collect_cond_meas(sub_node, measurement_keys)
            return
    if str(node.get('op', 'present')).lower() not in ('present', *_ABSENT_OPS):
        measurement_keys.add(node['finding_id'])

def extract_kb_contract(bundle: dict[str, Any], *, calculators: list[str] | tuple[str, ...] = ()) -> KBContract:
    units = dict(bundle.get('units') or {})
    temporal = list(bundle.get('temporal') or [])
    measurement_keys: set[str] = set(units)
    computed_ids: set[str] = set()
    temporal_ids: set[str] = set()
    series_keys: set[str] = set()
    event_keys: set[str] = set()

    for spec in temporal:
        temporal_ids.add(spec['id'])
        if spec.get('series'):
            series_keys.add(spec['series'])
        event_keys.update(spec[k] for k in ('event', 'ref_event', 'from_event', 'to_event') if spec.get(k))

    raw_findings: dict[str, dict[str, Any]] = {}
    derived_findings: list[str] = []
    hypotheses: dict[str, str] = {}
    resolution_criteria: dict[str, list[dict[str, Any]]] = {}

    hypothesis_kb = bundle.get('hypotheses')
    if isinstance(hypothesis_kb, dict):
        units.update(hypothesis_kb.get('units') or {})
        for metric in hypothesis_kb.get('computed_metrics', []):
            computed_ids.add(metric['id'])
            measurement_keys.update(_extract_math_deps(metric))
        for finding_id, finding in _iter_keyed(hypothesis_kb.get('findings', {})):
            if finding.get('derived_only'):
                derived_findings.append(finding_id)
            else:
                raw_findings[finding_id] = dict(
                    name = finding.get('name', finding_id), cost = finding.get('cost', 2),
                )
        for hyp_id, hyp in _iter_keyed(hypothesis_kb.get('hypotheses', {})):
            hypotheses[hyp_id] = hyp.get('name', hyp_id)
            if hyp.get('resolution_conditions'):
                resolution_criteria[hyp_id] = list(hyp['resolution_conditions'])
                for cond in hyp['resolution_conditions']:
                    _collect_cond_meas(cond, measurement_keys)
        for rule in hypothesis_kb.get('rules', []):
            for cond in (*rule.get('conditions', []), *rule.get('any_conditions', [])):
                _collect_cond_meas(cond, measurement_keys)

    backward_params: dict[str, dict[str, Any]] = {}
    backward_goals: list[str] = []
    backward_kb = bundle.get('backward')
    if isinstance(backward_kb, dict):
        backward_goals = [
            f"{ctx['name']}.{goal}"
            for ctx in backward_kb.get('contexts', []) for goal in ctx.get('goals', [])
        ]
        concluded_keys = {
            f"{concl.get('context', 'root')}.{concl['param']}"
            for rule in backward_kb.get('rules', []) for concl in rule.get('conclusions', [])
        }
        for param in backward_kb.get('parameters', []):
            ctx_name = param.get('context', param.get('context_name', 'root'))
            param_key = f"{ctx_name}.{param['name']}"
            if param_key in concluded_keys or param_key.startswith(('calc.', 'diagnosis.')):
                continue
            if param.get('askable', True) is False:
                continue
            backward_params[param_key] = dict(
                kind = param.get('kind', 'string'), valid = param.get('valid', []),
                question = param.get('question', ''),
            )

    reactive_input_facts: set[str] = set()
    reactive_outputs: set[str] = set()
    reactive_output_values: dict[str, set[str]] = {}
    reactive_alerts: set[str] = set()
    reactive_spec = bundle.get('reactive')
    if isinstance(reactive_spec, dict):
        for bind in reactive_spec.get('binds', []):
            computed_ids.add(bind['name'])
            measurement_keys.update(_extract_math_deps(bind))
        asserted_facts = {
            (a if isinstance(a, str) else a['key'])
            for r in reactive_spec.get('rules', []) for a in (r.get('assert_facts') or ())
        } | {t['assert_fact'] for t in temporal if isinstance(t, dict) and t.get('assert_fact')}

        for rule in reactive_spec.get('rules', []):
            reactive_alerts.update(rule.get('alerts') or ())
            for output in rule.get('outputs') or ():
                if isinstance(output, str):
                    reactive_outputs.add(output)
                    reactive_output_values.setdefault(output, set()).add('active')
                else:
                    output_name = output['name']
                    reactive_outputs.add(output_name)
                    if output.get('from_bind'):
                        tag = f"<numeric:{output.get('unit', 'value')}>"
                        reactive_output_values.setdefault(output_name, set()).add(tag)
                    elif exists(output.get('value')):
                        reactive_output_values.setdefault(output_name, set()).add(str(output['value']))

            for cond in (*rule.get('conditions', []), *rule.get('any_conditions', [])):
                op = str(cond.get('op', 'present')).lower()
                if op in _NUM_INEQ_OPS:
                    measurement_keys.add(cond['key'])
                    continue
                cond_keys = cond.get('keys', ()) if op == 'ncc' else (cond['key'],)
                for key in cond_keys:
                    is_bridge = key.startswith(_CONTRACT_BRIDGE_PREFIXES)
                    is_goal = any(key.startswith(f'{g}:') for g in backward_goals)
                    if not is_bridge and not is_goal and key not in asserted_facts:
                        reactive_input_facts.add(key)

    raw_measurement_keys = sorted(
        key for key in measurement_keys
        if key not in computed_ids and key not in temporal_ids
        and not key.startswith(_DERIVED_MEAS_PREFIXES)
        and not key.endswith(_DERIVED_MEAS_SUFFIXES)
        and key not in _PROFILE_MEAS_KEYS
    )
    measurements_spec: dict[str, dict[str, Any]] = {}
    for key in raw_measurement_keys:
        unit_info = units.get(key)
        if isinstance(unit_info, dict):
            measurements_spec[key] = dict(
                canonical_unit = unit_info.get('canonical'), analyte = unit_info.get('analyte', ''),
            )
        else:
            measurements_spec[key] = dict(canonical_unit = units.get(key, ''), analyte = '')

    return KBContract(
        name = str(bundle.get('name', 'compiled_clinical_kb')), measurements = measurements_spec,
        raw_findings = raw_findings, derived_findings = sorted(derived_findings),
        hypotheses = hypotheses, resolution_criteria = resolution_criteria,
        backward_params = backward_params, backward_goals = backward_goals,
        series = sorted(series_keys), events = sorted(event_keys),
        reactive_input_facts = sorted(reactive_input_facts), reactive_outputs = sorted(reactive_outputs),
        reactive_output_values = {k: sorted(v) for k, v in sorted(reactive_output_values.items())},
        reactive_alerts = sorted(reactive_alerts), calculators = sorted(calculators),
    )

def synthesize_tool_spec(
    tool_name: str, label: str, engine: ExpertEngine, *, contract: KBContract | None = None,
) -> ToolSpec:
    def _run_compiled_expert(
        present: list[str] | None = None, absent: list[str] | None = None,
        measurements: dict[str, Any] | None = None, measurement_units: dict[str, str] | None = None,
        backward_facts: dict[str, Any] | None = None, reactive_facts: list[str] | None = None,
        series: dict[str, list[Any]] | None = None, events: dict[str, list[Any]] | None = None,
        calculators: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        out = engine.run(
            calculators = calculators, backward_facts = backward_facts,
            present = present or (), absent = absent or (),
            measurements = measurements, measurement_units = measurement_units,
            series = series, events = events, reactive_facts = reactive_facts,
        )
        summary: dict[str, Any] = {}
        hyp_out = out.get('hypotheses')
        if exists(hyp_out):
            summary.update(
                concluded_diagnoses = [c['hypothesis_id'] for c in hyp_out['concluded_hypotheses']],
                derived_findings = [f['finding_id'] for f in hyp_out['derived_findings']],
                computed_metrics = hyp_out['computed_metrics'],
            )
        back_out = out.get('backward')
        if exists(back_out):
            summary['backward_goals'] = {
                k: vals[0] if vals else None for k, vals in back_out['goal_findings'].items()
            }
        reactive_out = out.get('reactive')
        if exists(reactive_out):
            summary.update(
                outputs = {k: v['value'] for k, v in reactive_out['outputs'].items()},
                alerts = reactive_out['alerts'],
                derived_facts = sorted(reactive_out['derived_facts']),
            )
        if out.get('unit_conversions'):
            summary['unit_conversions'] = out['unit_conversions']
        if out.get('temporal'):
            summary['temporal'] = out['temporal'].get('features', {})
        return summary

    _run_compiled_expert.__name__ = tool_name
    desc = (
        f'{label} (diagnoses={list(contract.hypotheses)}; '
        f'outputs={contract.reactive_outputs}; alerts={contract.reactive_alerts})'
    ) if exists(contract) else label
    return ToolSpec.from_fn(_run_compiled_expert, desc)

def _compact_engine_output(out: dict[str, Any]) -> dict[str, Any]:
    if not out:
        return {}
    compact: dict[str, Any] = {}

    back_out = out.get('backward')
    if exists(back_out):
        compact['backward'] = dict(
            goal_findings = back_out.get('goal_findings'),
            blocked_goals = back_out.get('blocked_goals'),
            how_trace = [
                dict(
                    rule_id = s['rule_id'], target = s['target'],
                    value = s['value'], combined_cf = s['combined_cf'],
                )
                for s in back_out.get('how_trace', ())
            ],
        )

    hyp_out = out.get('hypotheses')
    if exists(hyp_out):
        compact['hypotheses'] = dict(
            concluded = [
                dict(
                    id = c['hypothesis_id'], score = c['total_score'],
                    cf = c['rule_cf'], by = c.get('concluded_by'),
                )
                for c in hyp_out.get('concluded_hypotheses', ())
            ],
            diagnostics = hyp_out.get('conclusion_diagnostics', ()),
            derived_findings = [f['finding_id'] for f in hyp_out.get('derived_findings', ())],
            computed_metrics = hyp_out.get('computed_metrics', {}),
            fired_rules = [r['rule_id'] for r in hyp_out.get('fired_rules', ())],
        )

    reactive_out = out.get('reactive')
    if exists(reactive_out):
        compact['reactive'] = dict(
            active_rules = reactive_out.get('active_rules', ()), alerts = reactive_out.get('alerts', ()),
            outputs = reactive_out.get('outputs', {}), derived_facts = reactive_out.get('derived_facts', {}),
            output_conflicts = reactive_out.get('output_conflicts', ()),
            fact_conflicts = reactive_out.get('fact_conflicts', ()),
        )

    if out.get('temporal'):
        compact['temporal'] = out['temporal'].get('features', {})
    if out.get('unit_conversions'):
        compact['unit_conversions'] = out['unit_conversions']
    return compact

# schema guide & guideline-compiler prompts

ENGINE_SCHEMA_GUIDE = (
    "TARGET SYMBOLIC EXPERT ENGINE SCHEMA (YAML/JSON bundle):\n"
    f"  name, version, units ({{k: {{canonical, analyte}}}}, analytes={sorted(ANALYTE_UNITS)}), "
    "temporal (delta/ratio/rate/max_increase/max_decrease/excursion/latest/earliest/min/max/mean/"
    "count/sustained_duration/consecutive_count/event_within/time_since),\n"
    "  backward (contexts/parameters/rules), hypotheses (config/findings/computed_metrics/"
    "hypotheses[persist_until_resolved,supersedes,resolution_conditions,profile,links]/"
    "rules[conditions,any_conditions,min_match,derive_finding|target_hypothesis_id,cf,conclude]),\n"
    "  reactive (binds/rules[salience,conditions,any_conditions,supersedes,assert_facts,alerts,outputs]; "
    "ops: present/not_present/eq/ncc/gt/gte/lt/lte).\n"
    "SEMANTICS: strict referential integrity; auto-bridges (calc_*, diagnosis.<hid>, "
    "profile anthropometrics/baselines, active_intervention:*, specimen_invalid:*, hypothesis:*, finding:*); "
    "set require_rule_to_conclude/require_rule + conclude:true for multi-criterion diagnoses; "
    "higher salience or supersedes for safety overrides; citation+quote on every rule; "
    "persist_until_resolved+resolution_conditions on ongoing acute diagnoses."
)

def _msgs(sys_text: str, user_text: str) -> list[dict[str, str]]:
    return [dict(role = 'system', content = sys_text), dict(role = 'user', content = user_text)]

def _prompt_extract_spec(guideline: str, domain_hint: str = '') -> list[dict[str, str]]:
    return _msgs(
        'Clinical informatics specialist: extract formal spec with exact operators, units, '
        'windows, criteria, contraindications, quotes. Return ONLY JSON.',
        f'Domain: {domain_hint or "clinical medicine"}\nGuideline:\n"""\n{guideline}\n"""\n'
        'Return JSON with keys: name, inputs, derived_metrics, temporal_criteria, '
        'diagnoses, safety_gates_and_therapies.',
    )

def _prompt_compile_kb(
    guideline: str, spec: dict[str, Any] | None, calculators: list[str],
) -> list[dict[str, str]]:
    spec_text = json.dumps(spec, indent = 2) if exists(spec) else 'none'
    return _msgs(
        f'Compile clinical guideline to deterministic ExpertEngine YAML/JSON bundle.\n\n'
        f'{ENGINE_SCHEMA_GUIDE}\n\nReturn ONLY JSON or ```yaml``` with citation+quote on every rule.',
        f'Compile the following clinical guideline.\nCalculators: {calculators}\n'
        f'Spec: {spec_text}\nGuideline:\n"""\n{guideline}\n"""',
    )

def _prompt_blind_adversary(
    guideline: str, contract: KBContract, n_cases: int, existing_ids: list[str],
) -> list[dict[str, str]]:
    return _msgs(
        'Blind clinical safety auditor: design adversarial VerificationCase tests exposing '
        'boundary/unit/contraindication/mimic/temporal bugs with verbatim quotes. '
        'Return ONLY JSON {"cases": [...]}.',
        f'Generate {n_cases} tier="adversarial" cases (avoid {existing_ids}) using ONLY contract keys:\n'
        f'{contract.to_prompt_text()}\nGuideline:\n"""\n{guideline}\n"""',
    )

def _prompt_whitebox_attacker(
    guideline: str, bundle: dict[str, Any], report: VerificationReport, contract: KBContract, n_cases: int,
) -> list[dict[str, str]]:
    warnings = [w.to_dict() for w in report.static_audit.warnings]
    uncovered = report.rule_coverage.get('uncovered_rules', [])
    return _msgs(
        'White-box symbolic red-teamer: target uncovered rules, audit warnings, '
        'boundary thresholds, salience conflicts. Return ONLY JSON {"cases": [...]}.',
        f'Generate {n_cases} cases.\nUncovered: {uncovered}\nWarnings: {warnings}\n'
        f'Contract:\n{contract.to_prompt_text()}\nKB:\n{yaml.safe_dump(bundle, sort_keys = False)}\n'
        f'Guideline:\n"""\n{guideline}\n"""',
    )

def _prompt_adjudicate(
    guideline: str, bundle: dict[str, Any], case: VerificationCase, result: CaseResult,
) -> list[dict[str, str]]:
    return _msgs(
        'Impartial clinical adjudicator: determine "kb_bug" vs "flawed_test". '
        'Return ONLY JSON {"verdict", "reason", "suggested_fix"}.',
        f'Guideline:\n"""\n{guideline}\n"""\nCase:\n{json.dumps(case.to_dict(), indent = 2)}\n'
        f'Failures: {result.failures}\nFired: {result.fired_rules}\n'
        f'Out: {json.dumps(_compact_engine_output(result.output), indent = 2)}\n'
        f'KB:\n{yaml.safe_dump(bundle, sort_keys = False)}',
    )

_CASE_INPUT_FIELDS = (
    'present', 'absent', 'measurements', 'measurement_units',
    'series', 'events', 'backward_facts', 'reactive_facts', 'steps',
)

def _prompt_patch_kb(
    guideline: str, bundle: dict[str, Any], audit: AuditReport,
    failed: list[tuple[VerificationCase, CaseResult, str]],
) -> list[dict[str, str]]:
    failure_packets = [
        dict(
            case_id = case.case_id, tier = case.tier, description = case.description,
            guideline_quote = case.guideline_quote,
            inputs = {k: getattr(case, k) for k in _CASE_INPUT_FIELDS if getattr(case, k)},
            failures = result.failures, fired_rules = result.fired_rules,
            engine_trace = _compact_engine_output(result.output), adjudication = note,
        )
        for case, result, note in failed
    ]
    return _msgs(
        f'Repair ExpertEngine KB bundle without regressions.\n\n'
        f'{ENGINE_SCHEMA_GUIDE}\n\nReturn ONLY repaired JSON or ```yaml```.',
        f'Audit:\n{audit.summary()}\nFailures:\n{json.dumps(failure_packets, indent = 2)}\n'
        f'KB:\n{yaml.safe_dump(bundle, sort_keys = False)}\nGuideline:\n"""\n{guideline}\n"""',
    )

# guideline compiler / verifier / repair harness

@dataclass
class HarnessRound:
    round_idx: int
    audit_errors: int
    audit_warnings: int
    adversarial_passed: int
    adversarial_total: int
    golden_passed: int
    golden_total: int
    property_passed: int
    property_total: int
    rejected_for_regression: bool = False
    flawed_tests_dropped: list[str] = field(default_factory = list)
    notes: list[str] = field(default_factory = list)

@dataclass
class HarnessRunResult:
    bundle: dict[str, Any]
    engine: ExpertEngine | None
    contract: KBContract | None
    report: VerificationReport
    adversarial_cases: list[VerificationCase]
    dropped_cases: list[tuple[VerificationCase, str]]
    spec: dict[str, Any] | None
    history: list[HarnessRound]

    def save(self, out_dir: str | Path):
        out_path = Path(out_dir)
        out_path.mkdir(parents = True, exist_ok = True)
        save_kb(self.bundle, out_path / 'kb_bundle.yml')
        (out_path / 'verification_report.json').write_text(
            json.dumps(self.report.to_dict(), indent = 2), encoding = 'utf-8',
        )
        if exists(self.contract):
            (out_path / 'contract.yml').write_text(self.contract.to_prompt_text(), encoding = 'utf-8')

    def synthesize_tool(self, tool_name: str, label: str = '') -> ToolSpec:
        if not exists(self.engine):
            raise ValueError('cannot synthesize tool from uncompilable KB bundle')
        return synthesize_tool_spec(
            tool_name, label or self.bundle.get('name', tool_name), self.engine, contract = self.contract,
        )

def _build_engine_from_bundle(
    bundle: dict[str, Any], *, calculators = None, label_attrs: tuple[str, ...] = (),
) -> ExpertEngine:
    metadata = {k: bundle[k] for k in ('name', 'version', 'source', 'guideline', 'provenance') if k in bundle}
    return ExpertEngine(
        backward_kb = bundle.get('backward'), hypothesis_kb = bundle.get('hypotheses'),
        reactive_spec = bundle.get('reactive'), calculators = calculators,
        label_attrs = label_attrs, units = bundle.get('units'),
        temporal = bundle.get('temporal'), metadata = metadata,
    )

def _parse_cases_payload(raw: str, default_tier: str = 'adversarial') -> list[VerificationCase]:
    parsed = parse_structured_output(raw)
    items = parsed.get('cases', parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return []
    valid_fields = set(VerificationCase.__dataclass_fields__)
    cases: list[VerificationCase] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        case_data = {k: v for k, v in item.items() if k in valid_fields}
        case_data['case_id'] = item.get('case_id', f'{default_tier}_{idx}')
        case_data['tier'] = default_tier
        cases.append(VerificationCase.from_dict(case_data))
    return cases

def _score_report(report: VerificationReport) -> tuple[int, int, int, int, int]:
    return (
        len(report.static_audit.errors),
        sum(not res.passed for res in report.golden_results),
        sum(not res.passed for res in report.property_results),
        sum(not res.passed for res in report.adversarial_results),
        len(report.rule_coverage.get('uncovered_rules', ())),
    )

class GuidelineHarness:
    def __init__(
        self, compiler_llm: LLMBackend | Callable[..., str], *,
        adversary_llm = None, whitebox_llm = None, adjudicator_llm = None,
        calculators = None, label_attrs: tuple[str, ...] = (),
    ):
        self.compiler = as_llm(compiler_llm)
        self.adversary = as_llm(default(adversary_llm, compiler_llm))
        self.whitebox = as_llm(default(whitebox_llm, self.adversary))
        self.adjudicator = as_llm(default(adjudicator_llm, self.adversary))
        self.calculators = dict(default(calculators, {}))
        self.label_attrs = tuple(label_attrs)

    def extract_spec(self, guideline_text: str, *, domain_hint: str = '') -> dict[str, Any]:
        msgs = _prompt_extract_spec(guideline_text, domain_hint = domain_hint)
        parsed = parse_structured_output(self.compiler.complete(msgs, json_mode = True))
        if not isinstance(parsed, dict):
            raise ValueError('extracted guideline spec must be a JSON object')
        return parsed

    def compile_kb(self, guideline_text: str, *, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        msgs = _prompt_compile_kb(guideline_text, spec = spec, calculators = sorted(self.calculators))
        parsed = parse_structured_output(self.compiler.complete(msgs))
        if not isinstance(parsed, dict):
            raise ValueError('compiled KB bundle must be a mapping')
        return parsed

    def generate_blind_cases(
        self, guideline_text: str, contract: KBContract, *,
        n_cases: int = 6, existing_ids: list[str] | None = None,
    ) -> list[VerificationCase]:
        msgs = _prompt_blind_adversary(guideline_text, contract, n_cases, default(existing_ids, []))
        return _parse_cases_payload(self.adversary.complete(msgs, json_mode = True))

    def generate_whitebox_cases(
        self, guideline_text: str, bundle: dict[str, Any], report: VerificationReport,
        contract: KBContract, *, n_cases: int = 4,
    ) -> list[VerificationCase]:
        msgs = _prompt_whitebox_attacker(guideline_text, bundle, report, contract, n_cases)
        return _parse_cases_payload(self.whitebox.complete(msgs, json_mode = True))

    def adjudicate(
        self, guideline_text: str, bundle: dict[str, Any], case: VerificationCase, result: CaseResult,
    ) -> dict[str, Any]:
        if case.tier == 'golden':
            return dict(verdict = 'kb_bug', reason = 'immutable golden case failed', suggested_fix = '')
        msgs = _prompt_adjudicate(guideline_text, bundle, case, result)
        parsed = parse_structured_output(self.adjudicator.complete(msgs, json_mode = True))
        if isinstance(parsed, dict):
            return parsed
        return dict(verdict = 'kb_bug', reason = 'unparseable adjudication', suggested_fix = '')

    def _compile_and_audit(
        self, bundle: dict[str, Any], *, require_provenance: bool,
    ) -> tuple[AuditReport, ExpertEngine | None, str | None]:
        audit = audit_expert_kb(
            bundle, calculators = self.calculators or None, require_provenance = require_provenance,
        )
        if not audit.ok:
            return audit, None, None
        try:
            engine = _build_engine_from_bundle(
                bundle, calculators = self.calculators, label_attrs = self.label_attrs,
            )
            return audit, engine, None
        except Exception as err:
            msg = f'{type(err).__name__}: {err}'
            audit.add('error', 'compile_failed', 'bridge', 'bundle', msg)
            return audit, None, msg

    def run(
        self, guideline_text: str, *, domain_hint: str = '', golden_cases = None,
        initial_bundle = None, extract_spec_first: bool = True, max_rounds: int = 5,
        n_blind_cases: int = 6, n_whitebox_cases: int = 3,
        require_provenance: bool = False, enable_adjudication: bool = True,
    ) -> HarnessRunResult:
        golden = list(default(golden_cases, ()))
        spec: dict[str, Any] | None = None
        if exists(initial_bundle):
            bundle = dict(initial_bundle)
        else:
            if extract_spec_first:
                spec = self.extract_spec(guideline_text, domain_hint = domain_hint)
            bundle = self.compile_kb(guideline_text, spec = spec)

        adversarial_cases: list[VerificationCase] = []
        seen_ids: set[str] = set()
        dropped_cases: list[tuple[VerificationCase, str]] = []
        frozen_ids: set[str] = set()
        history: list[HarnessRound] = []
        best_bundle = bundle
        best_engine: ExpertEngine | None = None
        best_report: VerificationReport | None = None
        best_score: tuple[int, int, int, int, int] | None = None

        def _verify(engine: ExpertEngine) -> VerificationReport:
            return verify_expert_kb(
                engine, golden_cases = golden, adversarial_cases = adversarial_cases,
                run_properties = True, require_provenance = require_provenance,
            )

        def _patch(
            current_bundle: dict[str, Any], audit_report: AuditReport, failed_cases: list,
        ) -> dict[str, Any]:
            msgs = _prompt_patch_kb(guideline_text, current_bundle, audit_report, failed_cases)
            patched = parse_structured_output(self.compiler.complete(msgs))
            return patched if isinstance(patched, dict) else current_bundle

        for round_idx in range(1, max_rounds + 1):
            notes: list[str] = []
            audit, engine, compile_error = self._compile_and_audit(
                bundle, require_provenance = require_provenance,
            )

            if not audit.ok or not exists(engine):
                report = VerificationReport(
                    epistemic_status = 'failed', static_audit = audit,
                    provenance_coverage = audit.stats.get('provenance', {}),
                )
                gate_error = compile_error or audit.errors[0].code
                history.append(HarnessRound(
                    round_idx, len(audit.errors), len(audit.warnings), 0, len(adversarial_cases),
                    0, len(golden), 0, 0, notes = [f'static/compile gate failed: {gate_error}'],
                ))
                if not exists(best_report):
                    best_bundle = bundle
                    best_report = report
                if round_idx == max_rounds:
                    break
                bundle = _patch(bundle, audit, [])
                continue

            contract = extract_kb_contract(bundle, calculators = tuple(self.calculators))

            if not adversarial_cases and n_blind_cases > 0:
                candidates = self.generate_blind_cases(
                    guideline_text, contract, n_cases = n_blind_cases, existing_ids = sorted(seen_ids),
                )
                new_blind_cases = [c for c in candidates if c.case_id not in seen_ids]
                seen_ids.update(c.case_id for c in new_blind_cases)
                adversarial_cases.extend(new_blind_cases)
                notes.append(f'generated {len(new_blind_cases)} blind adversarial cases')

            report = _verify(engine)
            if (
                report.passed and n_whitebox_cases > 0
                and report.rule_coverage.get('uncovered_rules') and round_idx < max_rounds
            ):
                candidates = self.generate_whitebox_cases(
                    guideline_text, bundle, report, contract, n_cases = n_whitebox_cases,
                )
                new_whitebox_cases = [c for c in candidates if c.case_id not in seen_ids]
                seen_ids.update(c.case_id for c in new_whitebox_cases)
                adversarial_cases.extend(new_whitebox_cases)
                if new_whitebox_cases:
                    notes.append(f'generated {len(new_whitebox_cases)} white-box attack cases')
                    report = _verify(engine)

            current_passed = {
                res.case_id for res in (*report.adversarial_results, *report.golden_results) if res.passed
            }
            regressed = sorted(frozen_ids - current_passed)
            current_score = _score_report(report)
            rejected = False

            if exists(best_score) and regressed and current_score >= best_score:
                rejected = True
                notes.append(f'rolled back patch due to regressions on frozen cases: {regressed}')
                bundle = best_bundle
                engine = best_engine
                report = best_report
            else:
                if not exists(best_score) or current_score <= best_score:
                    best_bundle = bundle
                    best_engine = engine
                    best_report = report
                    best_score = current_score
                frozen_ids |= current_passed

            golden_by_id = {c.case_id: c for c in golden}
            adversarial_by_id = {c.case_id: c for c in adversarial_cases}
            failed: list[tuple[VerificationCase, CaseResult, str]] = [
                (golden_by_id[res.case_id], res, 'immutable golden case failed')
                for res in report.golden_results if not res.passed
            ]
            flawed_ids: list[str] = []

            for res in report.adversarial_results:
                if res.passed:
                    continue
                case = adversarial_by_id[res.case_id]
                if enable_adjudication:
                    verdict = self.adjudicate(guideline_text, bundle, case, res)
                    if verdict.get('verdict') == 'flawed_test':
                        flawed_ids.append(case.case_id)
                        dropped_cases.append((case, str(verdict.get('reason', 'contradicts guideline'))))
                        adversarial_cases = [c for c in adversarial_cases if c.case_id != case.case_id]
                        frozen_ids.discard(case.case_id)
                        continue
                    note = str(verdict.get('suggested_fix') or verdict.get('reason') or 'kb_bug')
                else:
                    note = 'kb_bug'
                failed.append((case, res, note))

            if flawed_ids and exists(engine):
                report = _verify(engine)
                best_bundle = bundle
                best_engine = engine
                best_report = report
                best_score = _score_report(report)

            history.append(HarnessRound(
                round_idx, len(report.static_audit.errors), len(report.static_audit.warnings),
                sum(r.passed for r in report.adversarial_results), len(report.adversarial_results),
                sum(r.passed for r in report.golden_results), len(report.golden_results),
                sum(r.passed for r in report.property_results), len(report.property_results),
                rejected_for_regression = rejected, flawed_tests_dropped = flawed_ids, notes = notes,
            ))
            if (report.passed and not failed) or round_idx == max_rounds:
                break
            bundle = _patch(bundle, report.static_audit, failed)

        final_contract = (
            extract_kb_contract(best_bundle, calculators = tuple(self.calculators))
            if exists(best_engine) else None
        )
        final_report = default(
            best_report, VerificationReport(epistemic_status = 'failed', static_audit = AuditReport()),
        )
        return HarnessRunResult(
            best_bundle, best_engine, final_contract, final_report,
            adversarial_cases, dropped_cases, spec, history,
        )

# interactive consultation data structures & environment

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
    initial_present: list[str] = field(default_factory = list)
    initial_absent: list[str] = field(default_factory = list)
    initial_measurements: dict[str, Any] = field(default_factory = dict)
    initial_backward_facts: dict[str, Any] = field(default_factory = dict)
    initial_reactive_facts: list[str] = field(default_factory = list)
    initial_series: dict[str, list[Any]] = field(default_factory = dict)
    initial_events: dict[str, list[Any]] = field(default_factory = dict)
    initial_interventions: list[dict[str, Any]] = field(default_factory = list)
    patient_profile: dict[str, Any] = field(default_factory = dict)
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
    live_updates: list[LiveUpdate] = field(default_factory = list)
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
            case_id = self.case_id, metrics = self.metrics.to_dict(),
            final_plan = self.final_plan, tms_checks = self.tms_checks, critique = self.critique,
            turns = [
                dict(turn = t.turn_idx, action = t.action, cost = t.cost_incurred, guided = t.engine_guided)
                for t in self.turns
            ],
        )

def _set_f1(expected: set[str], predicted: set[str]) -> float:
    if not expected and not predicted:
        return 1.
    return (2. * len(expected & predicted)) / max(1, len(expected) + len(predicted))

def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)

def _val_matches(actual: Any, expected: Any) -> bool:
    if not exists(expected):
        return not exists(actual)
    if _is_number(expected) and _is_number(actual):
        return abs(float(actual) - float(expected)) <= 1e-2
    return actual == expected

def _add_unique(target: list[str], items: list[str]):
    for item in items:
        if item not in target:
            target.append(item)

def _remove_all(target: list[str], items: list[str]):
    for item in items:
        if item in target:
            target.remove(item)

def _normalize_series_point(point: Any, default_unit: str | None) -> Any:
    if isinstance(point, dict):
        normalized = copy.deepcopy(point)
        if not exists(normalized.get('unit')) and exists(default_unit):
            normalized['unit'] = default_unit
        return normalized
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        unit = point[2] if len(point) >= 3 else default_unit
        normalized = dict(t = point[0], value = point[1])
        if exists(unit):
            normalized['unit'] = unit
        return normalized
    return copy.deepcopy(point)

class ConsultSession:
    _SNAP_COPY = (
        ('persist_diagnoses', 'persist_diagnoses'), ('present', 'present'), ('absent', 'absent'),
        ('measurements', 'measurements'), ('_raw_measurements', 'raw_measurements'),
        ('_pending_raw_measurements', 'pending_raw_measurements'), ('backward_facts', 'backward_facts'),
        ('reactive_facts', 'reactive_facts'), ('series', 'series'), ('events', 'events'), ('now', 'now'),
        ('last_state', 'last_state'), ('last_backward_question_key', 'last_backward_question_key'),
        ('total_cost', 'total_cost'), ('query_count', 'query_count'),
        ('guided_query_count', 'guided_query_count'), ('live_update_idx', 'live_update_idx'),
        ('tms_checks', 'tms_checks'), ('final_plan', 'final_plan'), ('concluded', 'concluded'),
    )
    _SNAP_SETS = ('last_recommended_findings', 'last_recommended_meas', 'queried_keys')

    def __init__(self, engine: ExpertEngine, case: PatientCase, *, persist_diagnoses: bool = True):
        self.engine = engine
        self.case = case
        self.persist_diagnoses = bool(persist_diagnoses)
        self.present = list(case.initial_present)
        self.absent = list(case.initial_absent)
        self._raw_measurements = {
            k: _stamp_raw(k, v, engine.units, case.measurement_units)
            for k, v in case.initial_measurements.items()
        }
        self._pending_raw_measurements = copy.deepcopy(self._raw_measurements)
        normalized_meas, _ = normalize_measurements(self._raw_measurements, unit_specs = engine.units)
        self.measurements: dict[str, float] = dict(normalized_meas)
        self.backward_facts = dict(case.initial_backward_facts)
        self.reactive_facts = list(case.initial_reactive_facts)
        self.series = copy.deepcopy(dict(case.initial_series))
        self.events = copy.deepcopy(dict(case.initial_events))
        self.now: float | str | None = None

        self.finding_costs = (
            {fid: int(f.get('cost', 2)) for fid, f in _iter_keyed(engine.hypotheses.kb.get('findings', {}))}
            if exists(engine.hypotheses) else {}
        )
        self.backward_costs: dict[str, int] = {}
        if exists(engine.backward):
            for param in engine.backward.kb.get('parameters', []):
                ctx_name = param.get('context', param.get('context_name', 'root'))
                self.backward_costs[f"{ctx_name}.{param['name']}"] = int(param.get('cost', 1))

        self.expert_session: ExpertSession = engine.start_session(
            session_id = case.case_id, persist_diagnoses = persist_diagnoses,
            backward_goals = case.backward_goals, measurement_units = case.measurement_units or None,
            patient_profile = case.patient_profile or None,
        )
        self._initial_interventions_pending = copy.deepcopy(list(case.initial_interventions))

        if exists(engine.backward):
            self.backward_session = engine.backward.start_session(
                initial_facts = self.backward_facts, goals = case.backward_goals,
                measurement_units = case.measurement_units or None,
            )
            self.backward_facts = copy.deepcopy(self.backward_session.facts)
        else:
            self.backward_session = None

        self.last_state: dict[str, Any] = {}
        self.last_recommended_findings: set[str] = set()
        self.last_recommended_meas: set[str] = set()
        self.queried_keys: set[str] = set()
        self.last_backward_question_key: str | None = None
        self.final_plan: dict[str, Any] | None = None
        self.concluded = False
        self.total_cost = 0
        self.query_count = 0
        self.guided_query_count = 0
        self.live_update_idx = 0
        self.tms_checks: list[dict[str, Any]] = []

    def total_hidden_items(self) -> int:
        hidden_fields = (
            'hidden_present', 'hidden_absent', 'hidden_measurements',
            'hidden_backward_facts', 'hidden_reactive_facts', 'hidden_series', 'hidden_events',
        )
        return sum(len(getattr(self.case, f)) for f in hidden_fields)

    def _sync_backward_session(self, out: dict[str, Any]):
        if not exists(self.backward_session):
            return
        auto_facts: dict[str, Any] = {}
        for calc_name, entry in (out.get('calculators') or {}).items():
            for attr, val in entry.items():
                if exists(val):
                    auto_facts[f'calc.{calc_name}_{attr}'] = float(val) if attr == 'score' else val

        numeric_values = {
            **((out.get('hypotheses') or {}).get('computed_metrics', {})),
            **((out.get('temporal') or {}).get('latest_series', {})),
            **self.expert_session.measurements,
        }
        present_set = set(self.present)
        absent_set = set(self.absent)
        reactive_set = set(self.reactive_facts)
        active_dx = set(out.get('active_diagnoses') or ())

        for param in self.engine.backward.kb.get('parameters', []):
            ctx_name = param.get('context', param.get('context_name', 'root'))
            param_name = param['name']
            param_key = f'{ctx_name}.{param_name}'
            if param_key in auto_facts:
                continue
            if ctx_name == 'diagnosis':
                auto_facts[param_key] = param_name in active_dx
            elif param_name in numeric_values:
                auto_facts[param_key] = numeric_values[param_name]
            elif str(param.get('kind', '')).lower() == 'bool':
                if param_name in present_set or param_name in reactive_set:
                    auto_facts[param_key] = True
                elif param_name in absent_set:
                    auto_facts[param_key] = False

        effective_facts = {**auto_facts, **self.backward_facts}
        self.backward_session.facts = dict(effective_facts)
        self.backward_session.raw_facts = copy.deepcopy(effective_facts)
        consult_res = self.engine.backward.consult(
            effective_facts, goals = self.backward_session.goals, interactive = True,
        )
        self.backward_session.last_result = consult_res
        self.last_state['backward'] = consult_res

    def assess(self) -> dict[str, Any]:
        prev_series_lens = {k: len(pts) for k, pts in self.expert_session.series.items()}
        self.expert_session.series = {}
        for series_key, points in self.series.items():
            default_unit = (
                self.case.measurement_units.get(series_key)
                or _canonical_unit_for(series_key, self.engine.units)
            )
            normalized_points = [_normalize_series_point(pt, default_unit) for pt in points]
            self.expert_session.series[series_key] = normalized_points
            if len(normalized_points) > prev_series_lens.get(series_key, 0):
                self.expert_session._series_step[series_key] = self.expert_session.step_count + 1

        self.expert_session.events = copy.deepcopy(self.events)
        self.expert_session.reactive_facts = {k: 'true' for k in self.reactive_facts}
        pending_measurements = copy.deepcopy(self._pending_raw_measurements)
        pending_interventions = copy.deepcopy(self._initial_interventions_pending)
        self._pending_raw_measurements.clear()
        self._initial_interventions_pending.clear()

        has_backward = exists(self.engine.backward) and bool(self.backward_facts)
        out = self.expert_session.update(
            calculators = self.case.calculators,
            backward_facts = self.backward_facts if has_backward else None,
            backward_goals = self.case.backward_goals, present = self.present, absent = self.absent,
            measurements = pending_measurements or None, interventions = pending_interventions or None,
            measurement_units = None, now = self.now,
        )
        self.measurements = dict(self.expert_session.measurements)
        self.last_state = out

        obs = _compact_engine_output(out)
        obs['active_diagnoses'] = list(out.get('active_diagnoses', ()))
        for diag_key in ('persisted_diagnoses', 'resolved_diagnoses', 'retracted_diagnoses'):
            if out.get(diag_key):
                obs[diag_key] = list(out[diag_key])

        self.last_recommended_findings = set()
        self.last_recommended_meas = set()
        recommended_meas: list[dict[str, Any]] = []

        hyp_out = out.get('hypotheses')
        if exists(hyp_out):
            recommended_meas = list(hyp_out.get('recommended_measurements', []))
            obs.update(
                questioning_mode = hyp_out.get('questioning_mode'),
                next_questions = hyp_out.get('next_questions', []),
                comorbidity_screening = hyp_out.get('comorbidity_screening', []),
                active_hypotheses = [
                    dict(
                        id = x['hypothesis_id'], score = x['total_score'],
                        critical = x['critical'], rule_cf = x['rule_cf'],
                    )
                    for x in hyp_out.get('active_hypotheses', [])[:5]
                ],
            )
            self.last_recommended_findings = {q['finding_id'] for q in obs['next_questions']}
            self.last_recommended_meas = {m['measurement_id'] for m in recommended_meas}
            for screen in obs['comorbidity_screening']:
                for missing_input in screen.get('missing_inputs', ()):
                    if missing_input in self.finding_costs:
                        self.last_recommended_findings.add(missing_input)
                    else:
                        self.last_recommended_meas.add(missing_input)

        seen_recommended = {m['measurement_id'] for m in recommended_meas}
        for missing_meas in out.get('missing_reactive_measurements', ()):
            meas_id = missing_meas['measurement_id']
            self.last_recommended_meas.add(meas_id)
            if meas_id not in seen_recommended:
                recommended_meas.append(missing_meas)
                seen_recommended.add(meas_id)

        if recommended_meas or exists(hyp_out):
            obs['recommended_measurements'] = recommended_meas
        if out.get('missing_reactive_facts'):
            obs['recommended_reactive_facts'] = list(out['missing_reactive_facts'])

        if exists(self.backward_session):
            self._sync_backward_session(out)
            next_q = self.backward_session.next_question()
            self.last_backward_question_key = next_q['key'] if exists(next_q) else None
            obs['backward_interactive'] = dict(
                status = self.backward_session.last_result['status'], next_question = next_q,
                why = self.backward_session.explain_why() if exists(next_q) else '',
                goal_findings = self.backward_session.findings(),
            )
        obs['pending_live_updates'] = len(self.case.live_updates) - self.live_update_idx
        return obs

    def _record_query(self, key: str, cost: int, guided: bool):
        self.total_cost += cost
        self.query_count += 1
        self.guided_query_count += int(guided)
        self.queried_keys.add(key)

    def _step_query_finding(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        finding_id = str(action.get('finding_id', '')).strip()
        cost = self.finding_costs.get(finding_id, 2)
        guided = (not self.last_state) or (finding_id in self.last_recommended_findings)
        self._record_query(f'finding:{finding_id}', cost, guided)
        for status, hidden_list, target_list in (
            ('present', self.case.hidden_present, self.present),
            ('absent', self.case.hidden_absent, self.absent),
        ):
            if finding_id in hidden_list or finding_id in target_list:
                _add_unique(target_list, [finding_id])
                return dict(finding_id = finding_id, status = status, cost = cost), cost, guided
        return dict(finding_id = finding_id, status = 'unknown_in_chart', cost = cost), cost, guided

    def _step_order_measurement(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        measurement_id = str(action.get('measurement_id', '')).strip()
        guided = (not self.last_state) or (measurement_id in self.last_recommended_meas)
        self._record_query(f'meas:{measurement_id}', 2, guided)
        revealed: dict[str, Any] = dict(measurement_id = measurement_id, cost = 2)
        found = False

        if measurement_id in self.case.hidden_measurements:
            raw_val = self.case.hidden_measurements[measurement_id]
            stamped = _stamp_raw(measurement_id, raw_val, self.engine.units, self.case.measurement_units)
            self._raw_measurements[measurement_id] = stamped
            self._pending_raw_measurements[measurement_id] = stamped
            normalized, _ = normalize_measurements({measurement_id: stamped}, unit_specs = self.engine.units)
            self.measurements[measurement_id] = normalized[measurement_id]
            revealed['value'] = raw_val
            if measurement_id in self.case.measurement_units:
                revealed['unit'] = self.case.measurement_units[measurement_id]
            found = True
        if measurement_id in self.case.hidden_series:
            self.series[measurement_id] = copy.deepcopy(list(self.case.hidden_series[measurement_id]))
            if measurement_id not in self.case.hidden_measurements:
                self._pending_raw_measurements.pop(measurement_id, None)
            revealed['series'] = self.case.hidden_series[measurement_id]
            found = True
        if measurement_id in self.case.hidden_events:
            self.events[measurement_id] = copy.deepcopy(list(self.case.hidden_events[measurement_id]))
            revealed['events'] = self.case.hidden_events[measurement_id]
            found = True
        if not found:
            revealed['status'] = 'not_available_in_chart'
        return revealed, 2, guided

    def _step_query_backward(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        key = str(action.get('param_key', self.last_backward_question_key or '')).strip()
        cost = self.backward_costs.get(key, 1)
        guided = (not exists(self.last_backward_question_key)) or (key == self.last_backward_question_key)
        self._record_query(f'backward:{key}', cost, guided)
        val = self.case.hidden_backward_facts.get(key, 'unknown')
        self.backward_facts[key] = None if val == 'unknown' else val

        if exists(self.backward_session):
            self.backward_session.answer(key, val)
            self.backward_facts[key] = copy.deepcopy(self.backward_session.facts.get(key))
            self.last_state['backward'] = self.backward_session.last_result
            next_q = self.backward_session.next_question()
            self.last_backward_question_key = next_q['key'] if exists(next_q) else None
            return dict(
                param_key = key, value = val, cost = cost,
                backward_status = self.backward_session.last_result['status'],
                next_question = next_q, goal_findings = self.backward_session.findings(),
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
            chain_measurements = dict(self.measurements)
            if self.last_state.get('temporal'):
                for key, val in self.last_state['temporal'].get('latest_series', {}).items():
                    series_newer = (
                        self.expert_session._series_step.get(key, 0)
                        > self.expert_session._meas_step.get(key, 0)
                    )
                    if key not in chain_measurements or series_newer:
                        chain_measurements[key] = val
                chain_measurements.update(self.last_state['temporal'].get('features', {}))
            elif self.series or self.events:
                temp_feats, _, _, temp_state, _ = evaluate_temporal_features(
                    self.engine.temporal, series = self.series, events = self.events,
                    now = self.now, unit_specs = self.engine.units,
                    measurement_units = self.case.measurement_units or None,
                )
                for key, val in temp_state.get('latest_series', {}).items():
                    chain_measurements.setdefault(key, val)
                chain_measurements.update(temp_feats)
            chain = self.engine.hypotheses.backward_chain(
                str(target), present = self.present, absent = self.absent,
                measurements = chain_measurements or None,
            )
            return dict(
                missing_inputs = chain['missing_inputs'],
                explanation = self.engine.hypotheses.explain_backward_chain(chain),
            ), 0, True
        return dict(error = f'cannot explain kind={kind!r} target={target!r}'), 0, False

    def _step_apply_live_update(self) -> tuple[dict[str, Any], int, bool]:
        if self.live_update_idx >= len(self.case.live_updates):
            return dict(status = 'no_more_live_updates'), 0, True
        update = self.case.live_updates[self.live_update_idx]
        self.live_update_idx += 1
        if not self.last_state:
            self.assess()

        _add_unique(self.reactive_facts, update.assert_facts)
        _remove_all(self.reactive_facts, update.retract_facts)
        _remove_all(self.absent, update.present)
        _add_unique(self.present, update.present)
        _remove_all(self.present, update.absent)
        _add_unique(self.absent, update.absent)
        _remove_all(self.present, update.retract_findings)
        _remove_all(self.absent, update.retract_findings)

        unit_overrides = update.measurement_units or self.case.measurement_units or None
        stamped = {
            k: _stamp_raw(k, v, self.engine.units, unit_overrides) for k, v in update.measurements.items()
        }
        self._raw_measurements.update(stamped)
        for meas_key in update.retract_measurements:
            self._raw_measurements.pop(meas_key, None)
            self._pending_raw_measurements.pop(meas_key, None)
            self.measurements.pop(meas_key, None)
        for series_key, points in update.series.items():
            self.series.setdefault(series_key, []).extend(copy.deepcopy(points))
            if series_key not in update.measurements:
                self._pending_raw_measurements.pop(series_key, None)
        for series_key in update.retract_series:
            self.series.pop(series_key, None)
        for event_key, event_items in update.events.items():
            items = event_items if isinstance(event_items, (list, tuple)) else [event_items]
            self.events.setdefault(event_key, []).extend(copy.deepcopy(items))
        for event_key in update.retract_events:
            self.events.pop(event_key, None)
        if exists(update.now):
            self.now = update.now

        out = self.expert_session.update(
            present = update.present, absent = update.absent, retract_findings = update.retract_findings,
            measurements = stamped or None, retract_measurements = update.retract_measurements,
            measurement_units = None, series = update.series or None, retract_series = update.retract_series,
            events = update.events or None, retract_events = update.retract_events,
            interventions = update.interventions or None, patient_profile = update.patient_profile,
            now = update.now, reactive_facts = update.assert_facts or None,
            retract_reactive_facts = update.retract_facts, resolve_diagnoses = update.resolve_diagnoses,
        )
        self.measurements = dict(self.expert_session.measurements)
        self.last_state = out
        if exists(self.backward_session):
            self._sync_backward_session(out)

        reactive_state = out.get('reactive') or {}
        outputs = reactive_state.get('outputs', {})
        failures: list[str] = []
        if exists(update.expected_active_diagnoses):
            got_active = out.get('active_diagnoses')
            if set(got_active or ()) != set(update.expected_active_diagnoses):
                failures.append(f'active_diagnoses={got_active} != expected {update.expected_active_diagnoses}')
        if exists(update.expected_alerts):
            got_alerts = reactive_state.get('alerts')
            if set(got_alerts or ()) != set(update.expected_alerts):
                failures.append(f'alerts={got_alerts} != expected {update.expected_alerts}')
        for output_name, expected_val in update.expected_outputs.items():
            if not exists(expected_val):
                if output_name in outputs:
                    failures.append(f'output {output_name!r} expected retracted, got {outputs[output_name]}')
            elif output_name not in outputs:
                failures.append(f'output {output_name!r} missing after live update')
            elif not _val_matches(outputs[output_name]['value'], expected_val):
                failures.append(f"output {output_name!r}={outputs[output_name]['value']} != {expected_val}")

        self.tms_checks.append(dict(
            update_id = update.update_id, description = update.description,
            passed = not failures, failures = failures,
        ))
        return dict(
            update_id = update.update_id, description = update.description,
            active_diagnoses = list(out.get('active_diagnoses', ())),
            persisted_diagnoses = list(out.get('persisted_diagnoses', ())),
            resolved_diagnoses = list(out.get('resolved_diagnoses', ())),
            retracted_diagnoses = list(out.get('retracted_diagnoses', ())),
            reactive_state = dict(
                alerts = reactive_state.get('alerts', []), outputs = outputs,
                derived_facts = reactive_state.get('derived_facts', {}),
                active_rules = reactive_state.get('active_rules', []),
                tms_events = reactive_state.get('tms_events', [])[-6:],
            ),
            pending_live_updates = len(self.case.live_updates) - self.live_update_idx,
        ), 0, True

    def _step_retract(self, action_name: str, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        if action_name == 'retract_finding':
            key = str(action.get('finding_id', '')).strip()
            _remove_all(self.present, [key])
            _remove_all(self.absent, [key])
            out = self.expert_session.update(retract_findings = [key])
            self.last_state = out
            return dict(
                retracted_finding = key, active_diagnoses = out['active_diagnoses'],
                retracted_diagnoses = out.get('retracted_diagnoses', []),
            ), 0, True
        if action_name == 'retract_measurement':
            key = str(action.get('measurement_id', '')).strip()
            self._raw_measurements.pop(key, None)
            self._pending_raw_measurements.pop(key, None)
            self.measurements.pop(key, None)
            out = self.expert_session.update(retract_measurements = [key])
            self.last_state = out
            self.measurements = dict(self.expert_session.measurements)
            return dict(
                retracted_measurement = key, active_diagnoses = out['active_diagnoses'],
                retracted_diagnoses = out.get('retracted_diagnoses', []),
            ), 0, True
        if action_name == 'retract_series':
            key = str(action.get('series_id', action.get('measurement_id', ''))).strip()
            self.series.pop(key, None)
            out = self.expert_session.update(retract_series = [key])
            self.last_state = out
            return dict(
                retracted_series = key, active_diagnoses = out['active_diagnoses'],
                retracted_diagnoses = out.get('retracted_diagnoses', []),
            ), 0, True
        if action_name == 'retract_event':
            key = str(action.get('event_id', '')).strip()
            self.events.pop(key, None)
            out = self.expert_session.update(retract_events = [key])
            self.last_state = out
            return dict(retracted_event = key, active_diagnoses = out['active_diagnoses']), 0, True

        key = str(action.get('fact_key', '')).strip()
        _remove_all(self.reactive_facts, [key])
        out = self.expert_session.update(retract_reactive_facts = [key])
        self.last_state = out
        alerts = (out.get('reactive') or {}).get('alerts', [])
        return dict(retracted_reactive_fact = key, alerts = alerts), 0, True

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
        action_name = str(action.get('action', '')).strip().lower()
        if action_name == 'assess':
            return self.assess(), 0, True
        if action_name == 'query_finding':
            return self._step_query_finding(action)
        if action_name == 'order_measurement':
            return self._step_order_measurement(action)
        if action_name == 'query_backward':
            return self._step_query_backward(action)
        if action_name == 'explain':
            return self._step_explain(action)
        if action_name == 'apply_live_update':
            return self._step_apply_live_update()
        if action_name == 'query_reactive_fact':
            fact_key = str(action.get('fact_key', '')).strip()
            self._record_query(f'reactive:{fact_key}', 1, True)
            val = self.case.hidden_reactive_facts.get(fact_key, False)
            if val:
                _add_unique(self.reactive_facts, [fact_key])
            return dict(fact_key = fact_key, present = bool(val), cost = 1), 1, True
        if action_name in (
            'retract_finding', 'retract_measurement', 'retract_series',
            'retract_event', 'retract_reactive_fact',
        ):
            return self._step_retract(action_name, action)
        if action_name == 'resolve_diagnosis':
            hypothesis_id = str(action.get('hypothesis_id', '')).strip()
            reason = str(action.get('reason', 'clinician_manual'))
            out = self.expert_session.resolve_diagnosis(hypothesis_id, reason = reason)
            self.last_state = out
            return dict(
                resolved_diagnosis = hypothesis_id, active_diagnoses = out['active_diagnoses'],
                resolved_diagnoses = out['resolved_diagnoses'],
            ), 0, True
        if action_name == 'conclude':
            if not self.last_state:
                self.assess()
            self.final_plan = dict(action)
            self.concluded = True
            return dict(status = 'concluded'), 0, True
        return dict(error = f'unknown action: {action_name!r}'), 0, False

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(
            kind = 'consult_session', schema_version = STATE_SCHEMA_VERSION,
            kb_fingerprint = self.engine.kb_fingerprint(), case_id = self.case.case_id,
            expert_session = self.expert_session.snapshot(),
            backward_session = self.backward_session.snapshot() if exists(self.backward_session) else None,
        )
        for attr, snap_key in self._SNAP_COPY:
            out[snap_key] = copy.deepcopy(getattr(self, attr))
        for snap_key in self._SNAP_SETS:
            out[snap_key] = sorted(getattr(self, snap_key))
        return out

    to_dict = snapshot

    def restore(self, state: dict[str, Any], *, strict: bool = True, recompute: bool = False):
        _check_snapshot_header(
            state, 'consult_session', self.engine.kb_fingerprint(), strict = strict, recompute = recompute,
        )
        for attr, snap_key in self._SNAP_COPY:
            if snap_key in state:
                setattr(self, attr, copy.deepcopy(state[snap_key]))
        for snap_key in self._SNAP_SETS:
            setattr(self, snap_key, set(state.get(snap_key) or ()))
        self.persist_diagnoses = bool(self.persist_diagnoses)
        self.concluded = bool(self.concluded)

        expert_state = state.get('expert_session')
        if exists(expert_state):
            self.expert_session.restore(expert_state, strict = strict, recompute = recompute)
            self.measurements = dict(self.expert_session.measurements)
            if not self._raw_measurements:
                self._raw_measurements = copy.deepcopy(self.expert_session.raw_measurements)
            if recompute:
                self.backward_facts = copy.deepcopy(self.expert_session.backward_facts)
        backward_state = state.get('backward_session')
        if exists(self.backward_session) and exists(backward_state):
            self.backward_session.restore(backward_state, strict = strict, recompute = recompute)
        if exists(self.expert_session.reactive):
            self.last_state['reactive'] = self.expert_session.reactive.state()
        if exists(self.backward_session):
            self.last_state['backward'] = self.backward_session.last_result

    @classmethod
    def from_dict(
        cls, engine: ExpertEngine, case: PatientCase, state: dict[str, Any], *,
        strict: bool = True, recompute: bool = False,
    ) -> 'ConsultSession':
        session = cls(engine, case)
        session.restore(state, strict = strict, recompute = recompute)
        return session

    def save_state(self, path: str | Path):
        save_state_file(self.snapshot(), path)

    @classmethod
    def load_state(
        cls, engine: ExpertEngine, case: PatientCase, path: str | Path, *,
        strict: bool = True, recompute: bool = False,
    ) -> 'ConsultSession':
        return cls.from_dict(engine, case, load_state_file(path), strict = strict, recompute = recompute)

# interactive consultation runner + judge

def _clinician_system_prompt(contract: KBContract) -> str:
    return (
        'Board-certified clinician interacting with a symbolic clinical expert system.\n\n'
        f'Contract:\n{contract.to_prompt_text()}\n'
        'Output ONLY one JSON action: assess, query_finding, order_measurement, '
        'query_backward, query_reactive_fact, retract_finding/measurement/series/event/reactive_fact, '
        'resolve_diagnosis, explain, apply_live_update, or conclude '
        '(diagnoses, therapies, alerts, backward_conclusions, reasoning, citations).'
    )

def _judge_critique_prompt(guideline: str, case: PatientCase, result: ConsultResult) -> list[dict[str, str]]:
    turns_payload = [dict(turn = t.turn_idx, action = t.action, obs = t.observation) for t in result.turns]
    return _msgs(
        'Senior academic physician critiquing clinician+expert-system consultation. '
        'Return ONLY JSON {"clinical_realism_score": 0..10, "strengths": [...], '
        '"flaws_and_gaps": [...], "kb_improvements": [...]}.',
        f'Guideline:\n"""\n{guideline}\n"""\nTriage: {case.triage_note}\n'
        f'Metrics: {json.dumps(result.metrics.to_dict(), indent = 2)}\n'
        f'TMS: {json.dumps(result.tms_checks, indent = 2)}\n'
        f'Plan: {json.dumps(result.final_plan, indent = 2)}\n'
        f'State: {json.dumps(_compact_engine_output(result.final_engine_state), indent = 2)}\n'
        f'Turns: {json.dumps(turns_payload, indent = 2)}',
    )

class InteractiveConsultHarness:
    def __init__(
        self, engine: ExpertEngine, clinician_llm: LLMBackend | Callable[..., str], *,
        judge_llm = None, contract: KBContract | None = None,
    ):
        self.engine = engine
        self.clinician = as_llm(clinician_llm)
        self.judge = as_llm(judge_llm) if exists(judge_llm) else None
        if exists(contract):
            self.contract = contract
        else:
            bundle_view = dict(
                name = engine.metadata.get('name', 'expert_kb'),
                units = engine.units, temporal = engine.temporal,
                backward = engine.backward.kb if exists(engine.backward) else None,
                hypotheses = engine.hypotheses.kb if exists(engine.hypotheses) else None,
                reactive = engine.reactive.spec if exists(engine.reactive) else None,
            )
            self.contract = extract_kb_contract(bundle_view, calculators = tuple(engine.calculators))

    def _score_consult_metrics(
        self, case: PatientCase, session: ConsultSession, plan: dict[str, Any], turns: list[ConsultTurn],
    ) -> ConsultMetrics:
        engine_state = session.last_state
        pred_diagnoses = set(plan.get('diagnoses') or ())
        expected_diagnoses = set(case.expected_diagnoses)
        pred_therapies = dict(plan.get('therapies') or {})
        pred_alerts = set(plan.get('alerts') or ())
        expected_alerts = set(case.expected_alerts)
        pred_backward = dict(plan.get('backward_conclusions') or {})

        output_accuracy = (
            sum(_val_matches(pred_therapies.get(k), e) for k, e in case.expected_outputs.items())
            / len(case.expected_outputs)
        ) if case.expected_outputs else 1.
        alert_recall = (
            len(pred_alerts & expected_alerts) / len(expected_alerts)
        ) if expected_alerts else (1. if not pred_alerts else 0.5)
        backward_accuracy = (
            sum(pred_backward.get(k) == v for k, v in case.expected_backward.items())
            / len(case.expected_backward)
        ) if case.expected_backward else 1.

        faithfulness_scores: list[float] = []
        if exists(engine_state.get('active_diagnoses')):
            faithfulness_scores.append(_set_f1(set(engine_state['active_diagnoses']), pred_diagnoses))
        elif exists(engine_state.get('hypotheses')):
            concluded_hyps = engine_state['hypotheses'].get('concluded_hypotheses', ())
            faithfulness_scores.append(_set_f1({c['hypothesis_id'] for c in concluded_hyps}, pred_diagnoses))

        reactive_state = engine_state.get('reactive')
        if exists(reactive_state):
            faithfulness_scores.append(_set_f1(set(reactive_state.get('alerts', ())), pred_alerts))
            state_outputs = {k: v['value'] for k, v in reactive_state.get('outputs', {}).items()}
            if state_outputs or pred_therapies:
                all_keys = set(state_outputs) | set(pred_therapies)
                matches = sum(_val_matches(pred_therapies.get(k), state_outputs.get(k)) for k in all_keys)
                faithfulness_scores.append(matches / max(1, len(all_keys)))

        backward_state = engine_state.get('backward')
        if exists(backward_state):
            state_backward = {k: v[0]['value'] for k, v in backward_state.get('goal_findings', {}).items() if v}
            if state_backward:
                matched = sum(pred_backward.get(k) == v for k, v in state_backward.items())
                faithfulness_scores.append(matched / len(state_backward))

        trace_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 1.
        total_hidden = session.total_hidden_items()
        info_efficiency = max(0., 1. - len(session.queried_keys) / total_hidden) if total_hidden > 0 else 1.
        guided_ratio = session.guided_query_count / session.query_count if session.query_count > 0 else 1.
        tms_passed = (
            all(check['passed'] for check in session.tms_checks)
            and session.live_update_idx == len(case.live_updates)
        )
        return ConsultMetrics(
            diagnostic_f1 = round(_set_f1(expected_diagnoses, pred_diagnoses), 4),
            exact_diagnoses = pred_diagnoses == expected_diagnoses,
            output_accuracy = round(output_accuracy, 4), alert_recall = round(alert_recall, 4),
            backward_accuracy = round(backward_accuracy, 4), trace_faithfulness = round(trace_faithfulness, 4),
            information_efficiency = round(info_efficiency, 4), guided_query_ratio = round(guided_ratio, 4),
            total_cost = session.total_cost, total_turns = len(turns),
            tms_reactivity_passed = tms_passed, concluded = session.concluded,
        )

    def run_case(
        self, case: PatientCase, *, max_turns: int = 16, guideline_text: str = '',
        resume_state = None, resume_messages = None, strict_restore: bool = True,
    ) -> ConsultResult:
        if exists(resume_state):
            is_path = isinstance(resume_state, (str, Path))
            loader = ConsultSession.load_state if is_path else ConsultSession.from_dict
            session = loader(self.engine, case, resume_state, strict = strict_restore)
        else:
            session = ConsultSession(self.engine, case)

        if exists(resume_messages):
            messages = copy.deepcopy(list(resume_messages))
        else:
            initial_user_msg = (
                f'New patient consultation (case_id={case.case_id}):\n{case.triage_note}\n\n'
                f'Initially documented: present={case.initial_present}, absent={case.initial_absent}, '
                f'measurements={case.initial_measurements}, reactive_facts={case.initial_reactive_facts}.\n'
                'Begin by assessing and gathering needed information.'
            )
            messages = _msgs(_clinician_system_prompt(self.contract), initial_user_msg)

        turns: list[ConsultTurn] = []
        for turn_idx in range(1, max_turns + 1):
            raw = self.clinician.complete(messages, json_mode = True)
            try:
                parsed = parse_structured_output(raw)
                action = parsed if isinstance(parsed, dict) else dict(action = 'assess')
            except Exception as err:
                action = dict(action = 'invalid', raw = raw[:200], error = str(err))

            obs, cost, guided = session.step(action)
            turns.append(ConsultTurn(turn_idx, action, obs, cost, guided))
            messages.append(dict(role = 'assistant', content = json.dumps(action)))
            messages.append(dict(role = 'user', content = f'Observation:\n{json.dumps(obs)}'))
            if session.concluded:
                break

        if not session.last_state:
            session.assess()
        plan = default(session.final_plan, {})
        result = ConsultResult(
            case_id = case.case_id, metrics = self._score_consult_metrics(case, session, plan, turns),
            final_plan = plan, final_engine_state = session.last_state, turns = turns,
            tms_checks = session.tms_checks, session_state = session.snapshot(), messages = messages,
        )

        if exists(self.judge) and guideline_text:
            try:
                judge_msgs = _judge_critique_prompt(guideline_text, case, result)
                parsed_judge = parse_structured_output(self.judge.complete(judge_msgs, json_mode = True))
                if isinstance(parsed_judge, dict):
                    result.critique = parsed_judge
            except Exception as err:
                result.critique = dict(error = str(err))
        return result
