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
    ANALYTE_UNITS,
    ExpertEngine,
    _iter_keyed,
    default,
    exists,
    save_kb,
)
from clinical_calculator_tooluse.expert_verify import (
    AuditReport,
    CaseResult,
    VerificationCase,
    VerificationReport,
    _extract_math_deps,
    audit_expert_kb,
    verify_expert_kb,
)
from clinical_calculator_tooluse.tools import ToolSpec

# pluggable llm interface

@runtime_checkable
class LLMBackend(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str: ...

class CallableLLM:
    def __init__(self, fn: Callable[..., str], name: str = 'callable'):
        self.fn = fn
        self.name = name

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        try:
            return self.fn(messages, temperature = temperature, max_tokens = max_tokens, json_mode = json_mode)
        except TypeError:
            return self.fn(messages)

def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 120.) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data = json.dumps(payload).encode('utf-8'),
        headers = {'Content-Type': 'application/json', **headers},
        method = 'POST',
    )
    try:
        with urllib.request.urlopen(req, timeout = timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as err:
        body = err.read().decode('utf-8', errors = 'replace')
        raise RuntimeError(f'HTTP {err.code} from {url}: {body[:500]}') from err

# works with openai, openrouter, vllm, sglang, ollama, deepseek, lm studio, etc.

class OpenAICompatibleLLM:
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = 'https://api.openai.com/v1',
        timeout: float = 120.,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.api_key = default(api_key, os.environ.get('OPENAI_API_KEY', ''))
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.extra_headers = dict(default(extra_headers, {}))

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, Any] = dict(
            model = self.model,
            messages = messages,
            temperature = float(temperature),
            max_tokens = int(max_tokens),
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
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = 'https://api.anthropic.com/v1',
        timeout: float = 120.,
    ):
        self.model = model
        self.api_key = default(api_key, os.environ.get('ANTHROPIC_API_KEY', ''))
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        system_parts = [m['content'] for m in messages if m['role'] == 'system']
        chat_msgs = [dict(role = m['role'], content = m['content']) for m in messages if m['role'] != 'system']
        payload: dict[str, Any] = dict(
            model = self.model,
            max_tokens = int(max_tokens),
            temperature = float(temperature),
            messages = chat_msgs,
        )
        if system_parts:
            payload['system'] = '\n\n'.join(system_parts)
        headers = {
            'x-api-key': self.api_key,
            'anthropic-version': '2023-06-01',
        }
        data = _http_post_json(f'{self.base_url}/messages', headers, payload, timeout = self.timeout)
        blocks = [b['text'] for b in data.get('content', []) if b.get('type') == 'text']
        return '\n'.join(blocks)

class GeminiLLM:
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = 'https://generativelanguage.googleapis.com/v1beta',
        timeout: float = 120.,
    ):
        self.model = model
        self.api_key = default(api_key, os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY', ''))
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        system_parts = [m['content'] for m in messages if m['role'] == 'system']
        contents = [
            dict(
                role = 'model' if m['role'] == 'assistant' else 'user',
                parts = [dict(text = m['content'])],
            )
            for m in messages if m['role'] != 'system'
        ]
        gen_cfg: dict[str, Any] = dict(temperature = float(temperature), maxOutputTokens = int(max_tokens))
        if json_mode:
            gen_cfg['responseMimeType'] = 'application/json'
        payload: dict[str, Any] = dict(contents = contents, generationConfig = gen_cfg)
        if system_parts:
            payload['systemInstruction'] = dict(parts = [dict(text = '\n\n'.join(system_parts))])
        url = f'{self.base_url}/models/{self.model}:generateContent?key={self.api_key}'
        data = _http_post_json(url, {}, payload, timeout = self.timeout)
        parts = data['candidates'][0]['content'].get('parts', [])
        return '\n'.join(p.get('text', '') for p in parts)

# thin adapter for local huggingface causal lms (lazy-loads transformers/torch)

class HuggingFaceLLM:
    def __init__(
        self,
        model_id_or_obj: Any,
        tokenizer: Any = None,
        *,
        device: str | None = None,
        enable_thinking: bool = False,
    ):
        self.enable_thinking = enable_thinking
        if isinstance(model_id_or_obj, str):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = default(tokenizer, AutoTokenizer.from_pretrained(model_id_or_obj))
            dev = default(device, 'cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu'))
            dtype = torch.bfloat16 if dev in ('cuda', 'mps') else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(model_id_or_obj, torch_dtype = dtype).to(dev)
            self.model.eval()
            self.device = dev
        else:
            self.model = model_id_or_obj
            self.tokenizer = tokenizer
            self.device = default(device, str(next(model_id_or_obj.parameters()).device))

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        import torch

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize = False,
                add_generation_prompt = True,
                enable_thinking = self.enable_thinking,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize = False,
                add_generation_prompt = True,
            )
        inputs = self.tokenizer(prompt, return_tensors = 'pt').to(self.device)
        gen_kwargs: dict[str, Any] = dict(max_new_tokens = int(max_tokens))
        if temperature > 0.:
            gen_kwargs.update(do_sample = True, temperature = float(temperature))
        else:
            gen_kwargs.update(do_sample = False)
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        new_ids = out_ids[0][inputs['input_ids'].shape[-1]:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens = True)
        # strip optional thinking blocks if present
        if '</think>' in text:
            text = text.split('</think>', 1)[1].strip()
        return text

def as_llm(backend: LLMBackend | Callable[..., str]) -> LLMBackend:
    if isinstance(backend, LLMBackend):
        return backend
    if callable(backend):
        return CallableLLM(backend)
    raise TypeError(f'expected LLMBackend or callable, got {type(backend).__name__}')

# structured parsing helpers

def extract_fenced_block(text: str, langs: tuple[str, ...] = ('yaml', 'yml', 'json')) -> str:
    if '</think>' in text:
        text = text.split('</think>', 1)[1].strip()
    for lang in langs:
        m = re.search(rf'```{lang}\s*\n(.*?)```', text, flags = re.DOTALL | re.IGNORECASE)
        if exists(m):
            return m.group(1).strip()
    m = re.search(r'```\s*\n(.*?)```', text, flags = re.DOTALL)
    if exists(m):
        return m.group(1).strip()
    return text.strip()

def parse_structured_output(text: str) -> Any:
    block = extract_fenced_block(text)
    try:
        return json.loads(block)
    except Exception:
        pass
    try:
        parsed = yaml.safe_load(block)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass
    # fallback: find outermost JSON object or array
    for open_ch, close_ch in (('{', '}'), ('[', ']')):
        start = block.find(open_ch)
        end = block.rfind(close_ch)
        if start != -1 and end > start:
            snippet = block[start:end + 1]
            try:
                return json.loads(snippet)
            except Exception:
                try:
                    parsed = yaml.safe_load(snippet)
                    if isinstance(parsed, (dict, list)):
                        return parsed
                except Exception:
                    pass
    raise ValueError(f'could not parse JSON/YAML from LLM output: {text[:300]!r}')

# kb contract & dynamic tool synthesis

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

def _extract_hyp_contract(
    hkb: dict[str, Any],
    units: dict[str, Any],
    meas_keys: set[str],
    computed_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, str], dict[str, list[dict[str, Any]]]]:
    raw_findings: dict[str, dict[str, Any]] = {}
    derived_findings: list[str] = []
    hyps: dict[str, str] = {}
    res_criteria: dict[str, list[dict[str, Any]]] = {}

    if 'units' in hkb:
        units.update(hkb['units'] or {})
    for cm in hkb.get('computed_metrics', []):
        computed_ids.add(cm['id'])
        meas_keys.update(_extract_math_deps(cm))

    for fid, f in _iter_keyed(hkb.get('findings', {})):
        if f.get('derived_only'):
            derived_findings.append(fid)
        else:
            raw_findings[fid] = dict(name = f.get('name', fid), cost = f.get('cost', 2))

    def _collect_res_meas(rc: dict[str, Any]):
        if 'any_of' in rc:
            for sub in rc['any_of']:
                _collect_res_meas(sub)
            return
        if 'all_of' in rc:
            for sub in rc['all_of']:
                _collect_res_meas(sub)
            return
        if str(rc.get('op', 'present')).lower() not in ('present', 'absent', 'not_present', 'neg'):
            meas_keys.add(rc['finding_id'])

    for hid, h in _iter_keyed(hkb.get('hypotheses', {})):
        hyps[hid] = h.get('name', hid)
        if h.get('resolution_conditions'):
            res_criteria[hid] = list(h['resolution_conditions'])
            for rc in h['resolution_conditions']:
                _collect_res_meas(rc)

    for r in hkb.get('rules', []):
        for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
            if str(c.get('op', 'present')).lower() not in ('present', 'absent', 'not_present', 'neg'):
                meas_keys.add(c['finding_id'])

    return raw_findings, derived_findings, hyps, res_criteria

def _extract_backward_contract(bkb: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    b_params: dict[str, dict[str, Any]] = {}
    b_goals = [f"{c['name']}.{g}" for c in bkb.get('contexts', []) for g in c.get('goals', [])]
    concluded_keys = {
        f"{co.get('context', 'root')}.{co['param']}"
        for r in bkb.get('rules', [])
        for co in r.get('conclusions', [])
    }
    for p in bkb.get('parameters', []):
        key = f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}"
        if key not in concluded_keys and not key.startswith('calc.') and not key.startswith('diagnosis.') and p.get('askable', True) is not False:
            b_params[key] = dict(
                kind = p.get('kind', 'string'),
                valid = p.get('valid', []),
                question = p.get('question', ''),
            )
    return b_params, b_goals

def _extract_reactive_contract(
    rspec: dict[str, Any],
    temporal: list[dict[str, Any]],
    b_goals: list[str],
    meas_keys: set[str],
    computed_ids: set[str],
) -> tuple[set[str], set[str], dict[str, set[str]], set[str]]:
    r_inputs: set[str] = set()
    r_outputs: set[str] = set()
    r_output_vals: dict[str, set[str]] = {}
    r_alerts: set[str] = set()

    computed_ids.update(b['name'] for b in rspec.get('binds', []))
    asserted_by_rules = {
        (a if isinstance(a, str) else a['key'])
        for r in rspec.get('rules', [])
        for a in (r.get('assert_facts') or ())
    } | {
        t['assert_fact'] for t in temporal if isinstance(t, dict) and t.get('assert_fact')
    }

    for b in rspec.get('binds', []):
        meas_keys.update(_extract_math_deps(b))

    bridge_prefixes = (
        'hypothesis:', 'active_hypothesis:', 'critical_differential:',
        'finding:', 'absent_finding:', 'hyp_alert:', 'calc:', 'backward:',
        'specimen_invalid:', 'specimen_', 'active_intervention:', 'intervention_given:',
        'chronic:', 'patient_sex:', 'patient_state:', 'allergy:', 'home_med:',
    )
    for r in rspec.get('rules', []):
        r_alerts.update(r.get('alerts') or ())
        for o in r.get('outputs') or ():
            if isinstance(o, str):
                r_outputs.add(o)
                r_output_vals.setdefault(o, set()).add('active')
            else:
                oname = o['name']
                r_outputs.add(oname)
                if o.get('from_bind'):
                    r_output_vals.setdefault(oname, set()).add(f"<numeric:{o.get('unit', 'value')}>")
                elif 'value' in o and exists(o['value']):
                    r_output_vals.setdefault(oname, set()).add(str(o['value']))

        for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
            op = str(c.get('op', 'present')).lower()
            if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<='):
                meas_keys.add(c['key'])
                continue
            keys = c.get('keys', ()) if op == 'ncc' else (c['key'],)
            for k in keys:
                is_bridge = k.startswith(bridge_prefixes) or any(k.startswith(f'{g}:') for g in b_goals)
                if not is_bridge and k not in asserted_by_rules:
                    r_inputs.add(k)

    return r_inputs, r_outputs, r_output_vals, r_alerts

def extract_kb_contract(bundle: dict[str, Any], *, calculators: list[str] | tuple[str, ...] = ()) -> KBContract:
    name = str(bundle.get('name', 'compiled_clinical_kb'))
    units = dict(bundle.get('units') or {})
    temporal = list(bundle.get('temporal') or [])

    meas_keys: set[str] = set(units.keys())
    computed_ids: set[str] = set()
    temporal_ids: set[str] = set()
    series_keys: set[str] = set()
    event_keys: set[str] = set()

    for t in temporal:
        temporal_ids.add(t['id'])
        if t.get('series'):
            series_keys.add(t['series'])
        for ek in ('event', 'ref_event', 'from_event', 'to_event'):
            if t.get(ek):
                event_keys.add(t[ek])

    hkb = bundle.get('hypotheses')
    raw_findings, derived_findings, hyps, res_criteria = (
        _extract_hyp_contract(hkb, units, meas_keys, computed_ids)
        if isinstance(hkb, dict) else ({}, [], {}, {})
    )

    bkb = bundle.get('backward')
    b_params, b_goals = _extract_backward_contract(bkb) if isinstance(bkb, dict) else ({}, [])

    rspec = bundle.get('reactive')
    r_inputs, r_outputs, r_output_vals, r_alerts = (
        _extract_reactive_contract(rspec, temporal, b_goals, meas_keys, computed_ids)
        if isinstance(rspec, dict) else (set(), set(), {}, set())
    )

    # remove derived, computed, temporal, calc, intervention, and profile keys from raw measurements
    derived_prefixes = (
        'calc_', 'hyp_score_', 'hyp_cf_', 'metric_', 'backward_cf_',
        'cumulative_', 'rate_', 'hours_on_', 'hours_since_', 'profile_',
    )
    derived_suffixes = ('_baseline', '_delta_from_baseline', '_ratio_to_baseline')
    profile_keys = {
        'sex_female', 'bmi', 'ibw_kg', 'adj_bw_kg', 'bsa_m2',
        'age_adjusted_ddimer_uln', 'cockcroft_gault_crcl',
        'gestational_age_weeks', 'trimester', 'age_years', 'age_days', 'age_months',
    }
    raw_meas_keys = sorted(
        k for k in meas_keys
        if k not in computed_ids
        and k not in temporal_ids
        and not k.startswith(derived_prefixes)
        and not k.endswith(derived_suffixes)
        and k not in profile_keys
    )
    measurements_spec = {
        k: dict(
            canonical_unit = units[k].get('canonical') if isinstance(units.get(k), dict) else units.get(k, ''),
            analyte = units[k].get('analyte', '') if isinstance(units.get(k), dict) else '',
        )
        for k in raw_meas_keys
    }

    return KBContract(
        name = name,
        measurements = measurements_spec,
        raw_findings = raw_findings,
        derived_findings = sorted(derived_findings),
        hypotheses = hyps,
        resolution_criteria = res_criteria,
        backward_params = b_params,
        backward_goals = b_goals,
        series = sorted(series_keys),
        events = sorted(event_keys),
        reactive_input_facts = sorted(r_inputs),
        reactive_outputs = sorted(r_outputs),
        reactive_output_values = {k: sorted(v) for k, v in sorted(r_output_vals.items())},
        reactive_alerts = sorted(r_alerts),
        calculators = sorted(calculators),
    )

# wrap any compiled ExpertEngine as a ToolSpec callable via execute_tool_call / run_tool_loop

def synthesize_tool_spec(
    tool_name: str,
    label: str,
    engine: ExpertEngine,
    *,
    contract: KBContract | None = None,
) -> ToolSpec:
    def _run_compiled_expert(
        present: list[str] | None = None,
        absent: list[str] | None = None,
        measurements: dict[str, Any] | None = None,
        measurement_units: dict[str, str] | None = None,
        backward_facts: dict[str, Any] | None = None,
        reactive_facts: list[str] | None = None,
        series: dict[str, list[Any]] | None = None,
        events: dict[str, list[Any]] | None = None,
        calculators: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        out = engine.run(
            calculators = calculators,
            backward_facts = backward_facts,
            present = present or (),
            absent = absent or (),
            measurements = measurements,
            measurement_units = measurement_units,
            series = series,
            events = events,
            reactive_facts = reactive_facts,
        )
        summary: dict[str, Any] = {}
        if exists(out.get('hypotheses')):
            summary['concluded_diagnoses'] = [c['hypothesis_id'] for c in out['hypotheses']['concluded_hypotheses']]
            summary['derived_findings'] = [f['finding_id'] for f in out['hypotheses']['derived_findings']]
            summary['computed_metrics'] = out['hypotheses']['computed_metrics']
        if exists(out.get('backward')):
            summary['backward_goals'] = {
                k: vals[0] if vals else None
                for k, vals in out['backward']['goal_findings'].items()
            }
        if exists(out.get('reactive')):
            summary['outputs'] = {k: v['value'] for k, v in out['reactive']['outputs'].items()}
            summary['alerts'] = out['reactive']['alerts']
            summary['derived_facts'] = sorted(out['reactive']['derived_facts'].keys())
        if out.get('unit_conversions'):
            summary['unit_conversions'] = out['unit_conversions']
        if out.get('temporal'):
            summary['temporal'] = out['temporal'].get('features', {})
        return summary

    _run_compiled_expert.__name__ = tool_name
    desc = label
    if exists(contract):
        desc = f'{label} (diagnoses={list(contract.hypotheses)}; outputs={contract.reactive_outputs}; alerts={contract.reactive_alerts})'
    return ToolSpec.from_fn(_run_compiled_expert, desc)

# engine schema cheat-sheet & prompt builders

ENGINE_SCHEMA_GUIDE = f"""
TARGET SYMBOLIC EXPERT ENGINE SCHEMA (YAML or JSON bundle):
Top-level keys (include only those needed):
  name: string
  version: string
  units: {{ <meas_key>: {{ canonical: <unit>, analyte: <analyte> }} }}
    Supported analytes: {sorted(ANALYTE_UNITS.keys())}
  temporal: [ {{ id, op, series|event|from_event/to_event, window_hours, baseline, min_samples, cmp_op, threshold, per_hours, derive_finding, assert_fact }} ]
    Supported temporal ops: delta, ratio, rate, latest, earliest, min, max, mean, count, sustained_duration, consecutive_count, event_within, time_since.
  backward: (MYCIN-style goal-driven consultation)
    name, version, optimize_premise_order: true, stop_on_concluded_goal: true
    contexts: [ {{ name, goals: [param_name, ...] }} ]
    parameters: [ {{ context, name, kind: bool|int|float|string, cost: 1..5, ask_first: bool, valid: [...], question: "..." }} ]
    rules: [ {{ id, name, cf: -1.0..1.0 (|cf| > 0.2), premises: [{{ context, param, op: ==|!=|>|>=|<|<=|in|not_in, value|values }}], conclusions: [{{ context, param, value }}], citation, quote }} ]
  hypotheses: (INTERNIST-1 differential scoring + forward chaining)
    name, version
    config: {{ conclude_margin: 45.0, min_positive_score: 20.0, rule_score_scale: 60.0, unexplained_penalty_scale: 1.0, rule_conclude_cf: 0.0, require_rule_to_conclude: false }}
    findings: {{ <fid>: {{ name, import_level: 1..5, cost: 1..5, derived_only: bool, predisposing: bool, evidence_group: str, implies: [...], excludes: [...], requires: [...] }} }}
    computed_metrics: [ {{ id, kind: linear|ratio|div|add|sub|mul|pow|min|max|clamp|ln|log10|exp|sqrt|abs|floor|ceil|round|piecewise, ... }} ]
    hypotheses: {{ <hid>: {{ name, category, critical: bool, require_rule: bool, persist_until_resolved: bool, supersedes: [<lower_tier_hid>, ...], resolution_conditions: [{{ finding_id, op: present|absent|gt|gte|lt|lte, value }} OR {{ any_of: [...] }} OR {{ all_of: [...] }}], resolution_min_match: int, profile: [{{ finding_id, evoking: 0..5, frequency: 1..5 }}], links: [{{ target_id, kind: causes|predisposes, bonus }}] }} }}
    rules: [ {{ id, name, conditions: [{{ finding_id, op: present|absent|not_present|gt|gte|lt|lte, value }}], min_match: int, derive_finding: <fid> OR target_hypothesis_id: <hid>, cf: -1.0..1.0, conclude: bool, evidence_group, alert_level, recommendation, citation, quote }} ]
  reactive: (Alpha-indexed RETE + TMS safety gates, overrides & dosing)
    binds: [ {{ name, op: linear|div|add|sub|mul|pow|min|max|clamp|ln|sqrt|piecewise, ... }} ]
    rules: [ {{ id, salience: int (higher salience ALWAYS wins on output/fact conflict), conditions: [...], any_conditions: [...], assert_facts: [str or {{key, value}}], alerts: [...], outputs: [{{ name, value|from_bind, unit }}], citation, quote }} ]
      Reactive condition ops: present, not_present, eq, ncc (with keys: [...]), gt, gte, lt, lte.

CRITICAL ENGINE SEMANTICS:
1. STRICT REFERENCES: Every finding_id, target_hypothesis_id, profile finding, link target, implies/excludes/requires, and backward parameter MUST be declared. Typos raise ValueError.
2. CROSS-ENGINE BRIDGES (auto-populated during ExpertEngine.run & ExpertSession.update):
   - Calculators -> measurements `calc_<name>_score`, backward facts `calc.<name>_score`, AND reactive facts `calc:<name>:<attr>:<slug>` / `calc:<name>:<attr>`.
   - Shared findings, reactive_facts, measurements & computed_metrics -> matching declared backward parameters (by parameter name: numeric values auto-bridge to float/int params; `present`/`absent`/`reactive_facts` auto-bridge to `kind: bool` params — reuse exact clinical names across backward/hypotheses/reactive so clinicians never get asked twice and contraindications gate backward disposition!). Declare `diagnosis.<hid>` (`kind: bool`, `askable: false`) in `backward` to directly gate disposition on concluded/active diagnoses!
   - Patient profile (`age_years`/`age_months`/`age_days`, `sex`, `height_cm`, `weight_kg`, `pregnant`, `gestational_age_weeks`, `allergies`, `medications`, `special_states`, `baselines`, `comorbidities`, and arbitrary typed `attributes`) auto-derives anthropometrics, `<lab>_baseline`/`_delta_from_baseline`/`_ratio_to_baseline`, `profile_<attr>`, and facts `chronic:<name>`, `patient_sex:<sex>`, `patient_state:<state>`, `allergy:<drug>`, `home_med:<drug>`, `profile:<k>:<v>`. Any specialty-specific score or eGFR formula can be declared directly in `computed_metrics` or `binds`.
   - Hypothesis rules support both `conditions` (AND / `min_match`) AND `any_conditions` (OR); reactive rules support `supersedes: [<rule_id>, ...]` for true TMS override suppression (retracting superseded alerts, outputs, and `assert_facts`).
   - Temporal features support `delta`, `ratio`, `rate`, `max_increase`, `max_decrease`, `excursion`, `latest`, `earliest`, `min`, `max`, `mean`, `count`, `sustained_duration`, `consecutive_count`, `event_within`, `time_since` (including negative pre-arrival timestamps such as `last_known_well: [-3.8]`).
   - Intervention ledger auto-projects `active_intervention:<name>`, `intervention_given:<name>`, `cumulative_<name>`, `rate_<name>`, `hours_on_<name>`, `hours_since_<name>`.
   - Specimen quality metadata (`quality: hemolyzed|clotted|artifact`) automatically excludes invalid samples from numeric aggregation and asserts `specimen_invalid:<key>` / `specimen_<quality>:<key>`.
   - Use open-world `absent` in hypothesis rules when clinicians MUST verify absence (e.g. rule out aortic flap before STEMI lytics) vs closed-world `not_present` for default tier exclusion.
   - Backward goals -> reactive facts `<ctx>.<param>:<value>` AND `backward:<ctx>.<param>` (top-1).
   - Hypotheses -> reactive facts `hypothesis:<hid>` (concluded), `active_hypothesis:<hid>`, `critical_differential:<hid>`, `finding:<fid>`, `absent_finding:<fid>`, `hyp_alert:<rule_id>`, and non-shadowing computed_metrics.
3. STRICT GUIDELINE CRITERIA: For explicit multi-criterion diagnoses (e.g. DKA requiring ALL 3 criteria), set `config: {{ require_rule_to_conclude: true }}` (or `require_rule: true` on the hypothesis) AND `conclude: true` on confirming rules so partial profile matches rank differentials & drive questioning WITHOUT falsely concluding before all mandatory criteria are met.
4. SAFETY OVERRIDES: Give contraindication/hold rules strictly HIGHER `salience` (e.g. 35-50) than standard therapy rules (e.g. 10-20), or make conditions mutually exclusive.
5. PROVENANCE: Attach concise `citation` and verbatim `quote` from the guideline to EVERY rule.
6. LONGITUDINAL PERSISTENCE, SEVERITY TIERS & RESOLUTION: Whenever an acute diagnosis undergoes ongoing therapy/monitoring that can normalize an entry criterion before the disease resolves (e.g., DKA glucose dropping < 200 mg/dL on insulin while ketoacidosis persists), set `persist_until_resolved: true` AND declare explicit `resolution_conditions` from the guideline (supporting nested `any_of`/`all_of`). For mutually exclusive severity tiers (e.g. `hyperkalemia_emergency` over `moderate_hyperkalemia`), declare `supersedes: [<lower_tier_hid>]` on the higher-severity hypothesis so longitudinal persistence or escalation never collides with the lower tier.
""".strip()

def _prompt_extract_spec(guideline_text: str, domain_hint: str = '') -> list[dict[str, str]]:
    return [
        dict(
            role = 'system',
            content = (
                'You are a clinical informatics specialist extracting a precise, unambiguous formal specification '
                'from a clinical practice guideline. Preserve exact numeric operators (< vs <=, > vs >=), units, '
                'temporal windows, inclusion/exclusion criteria, contraindications, and verbatim quotes. '
                'Return ONLY a single JSON object.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Domain hint: {domain_hint or "clinical medicine"}\n\n'
                f'Guideline text:\n"""\n{guideline_text}\n"""\n\n'
                'Return JSON with keys: name, inputs (list of {key, kind, canonical_unit, analyte, description}), '
                'derived_metrics (list of {id, formula, description}), temporal_criteria (list), '
                'diagnoses (list of {id, name, critical, criteria, exclusions, resolution_criteria, quote}), '
                'safety_gates_and_therapies (list of {id, trigger, contraindications, action, priority, quote}).'
            ),
        ),
    ]

def _prompt_compile_kb(guideline_text: str, spec: dict[str, Any] | None, calculators: list[str]) -> list[dict[str, str]]:
    spec_block = f'\nExtracted Guideline Spec:\n{json.dumps(spec, indent = 2)}\n' if exists(spec) else ''
    calc_block = f'\nAvailable Python calculators (inject calc_<name>_score): {calculators}\n' if calculators else ''
    return [
        dict(
            role = 'system',
            content = (
                'You are an expert symbolic-AI knowledge engineer compiling a clinical guideline into a '
                'deterministic ExpertEngine YAML/JSON bundle.\n\n' + ENGINE_SCHEMA_GUIDE + '\n\n'
                'Return ONLY the complete bundle as a single JSON or ```yaml``` block. '
                'Every rule must include citation and verbatim quote from the guideline.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Compile the following clinical guideline into a complete, strictly valid ExpertEngine bundle.\n'
                f'{calc_block}{spec_block}\n'
                f'Guideline text:\n"""\n{guideline_text}\n"""'
            ),
        ),
    ]

def _prompt_blind_adversary(guideline_text: str, contract: KBContract, n_cases: int, existing_ids: list[str]) -> list[dict[str, str]]:
    return [
        dict(
            role = 'system',
            content = (
                'You are an adversarial clinical safety auditor. You have NOT seen the rulebase implementation; '
                'you only see the authoritative clinical guideline and the system I/O contract. '
                'Your job is to design hard, realistic test cases that expose common implementation bugs: '
                'exact boundary thresholds (< vs <=), SI/US unit conversions, contraindication overrides, '
                'mimics, comorbidities, temporal window edge cases, and missing data. '
                'Every case MUST cite a verbatim quote from the guideline justifying its expected outputs. '
                'Return ONLY JSON: {"cases": [...]}.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Generate {n_cases} diverse, adversarial VerificationCase objects (tier="adversarial") '
                f'using ONLY keys from the I/O contract below. Avoid duplicating case_ids {existing_ids}.\n\n'
                f'I/O Contract:\n{contract.to_prompt_text()}\n'
                f'VerificationCase schema fields: case_id, tier ("adversarial"), description, guideline_quote, citation, '
                f'present (list of raw_findings), absent (list of raw_findings), measurements (dict), measurement_units (dict), '
                f'series (dict of {{key: [{{t, value, unit?}}]}}), events (dict of {{key: [t]}}), backward_facts (dict), '
                f'reactive_facts (list), must_conclude (list), must_not_conclude (list), expected_backward (dict), '
                f'must_alert (list), must_not_alert (list), expected_outputs (dict where null means MUST be absent), '
                f'must_derive_facts (list), must_not_derive_facts (list). '
                f'For longitudinal on-treatment / resolution courses, you may also pass `steps` (ordered list of step dicts with inputs + optional per-step assertions `must_conclude`, `must_persist`, `must_resolve`, `must_alert`, `expected_outputs`).\n\n'
                f'Guideline text:\n"""\n{guideline_text}\n"""'
            ),
        ),
    ]

def _prompt_whitebox_attacker(
    guideline_text: str,
    bundle: dict[str, Any],
    report: VerificationReport,
    contract: KBContract,
    n_cases: int,
) -> list[dict[str, str]]:
    return [
        dict(
            role = 'system',
            content = (
                'You are a white-box symbolic verification red-teamer. Inspect the compiled KB bundle, '
                'its uncovered rules, audit warnings, and threshold boundaries, and synthesize adversarial cases '
                'grounded in the clinical guideline that target uncovered rules, off-by-one boundaries, '
                'near-margin hypothesis scores, salience conflicts, and unguarded contraindications. '
                'Return ONLY JSON: {"cases": [...]}.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Generate {n_cases} targeted white-box VerificationCase objects (tier="adversarial").\n\n'
                f'Uncovered rules: {report.rule_coverage.get("uncovered_rules", [])}\n'
                f'Static audit warnings: {[w.to_dict() for w in report.static_audit.warnings]}\n'
                f'I/O Contract:\n{contract.to_prompt_text()}\n'
                f'Compiled KB:\n{yaml.safe_dump(bundle, sort_keys = False)}\n'
                f'Guideline text:\n"""\n{guideline_text}\n"""'
            ),
        ),
    ]

def _prompt_adjudicate(guideline_text: str, bundle: dict[str, Any], case: VerificationCase, result: CaseResult) -> list[dict[str, str]]:
    return [
        dict(
            role = 'system',
            content = (
                'You are an impartial clinical guideline adjudicator performing rigorous self-critique. '
                'A generated adversarial test case FAILED against the compiled KB. Determine objectively '
                'whether the KB has a bug ("kb_bug") OR the generated adversarial test contradicts the guideline '
                'or uses invalid/impossible expectations ("flawed_test"). '
                'Return ONLY JSON: {"verdict": "kb_bug"|"flawed_test", "reason": "...", "suggested_fix": "..."}.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Guideline text:\n"""\n{guideline_text}\n"""\n\n'
                f'Test case:\n{json.dumps(case.to_dict(), indent = 2)}\n\n'
                f'Failure details: {result.failures}\n'
                f'Engine fired rules: {result.fired_rules}\n'
                f'Engine output summary: {json.dumps(_compact_engine_output(result.output), indent = 2)}\n\n'
                f'Compiled KB:\n{yaml.safe_dump(bundle, sort_keys = False)}'
            ),
        ),
    ]

def _prompt_patch_kb(
    guideline_text: str,
    bundle: dict[str, Any],
    audit: AuditReport,
    failed_cases: list[tuple[VerificationCase, CaseResult, str]],
) -> list[dict[str, str]]:
    failure_packets = [
        dict(
            case_id = c.case_id,
            tier = c.tier,
            description = c.description,
            guideline_quote = c.guideline_quote,
            inputs = {k: v for k, v in dict(
                present = c.present, absent = c.absent, measurements = c.measurements,
                measurement_units = c.measurement_units, series = c.series, events = c.events,
                backward_facts = c.backward_facts, reactive_facts = c.reactive_facts,
                steps = c.steps,
            ).items() if v},
            failures = r.failures,
            fired_rules = r.fired_rules,
            engine_trace = _compact_engine_output(r.output),
            adjudication = note,
        )
        for c, r, note in failed_cases
    ]
    return [
        dict(
            role = 'system',
            content = (
                'You are repairing a symbolic ExpertEngine KB bundle to fix verified audit errors and failing clinical test cases '
                'WITHOUT regressing any previously passing behavior.\n\n' + ENGINE_SCHEMA_GUIDE + '\n\n'
                'Return ONLY the complete repaired bundle as a single JSON or ```yaml``` block.'
            ),
        ),
        dict(
            role = 'user',
            content = (
                f'Static Audit:\n{audit.summary()}\n\n'
                f'Failed Cases & Engine Traces:\n{json.dumps(failure_packets, indent = 2)}\n\n'
                f'Current KB Bundle:\n{yaml.safe_dump(bundle, sort_keys = False)}\n\n'
                f'Authoritative Guideline:\n"""\n{guideline_text}\n"""\n\n'
                'Fix every root cause cleanly while preserving all existing valid IDs, contracts, and passing rules.'
            ),
        ),
    ]

def _compact_engine_output(out: dict[str, Any]) -> dict[str, Any]:
    if not out:
        return {}
    res: dict[str, Any] = {}
    if exists(out.get('backward')):
        b = out['backward']
        res['backward'] = dict(
            goal_findings = b.get('goal_findings'),
            blocked_goals = b.get('blocked_goals'),
            how_trace = [dict(rule_id = s['rule_id'], target = s['target'], value = s['value'], combined_cf = s['combined_cf']) for s in b.get('how_trace', ())],
        )
    if exists(out.get('hypotheses')):
        h = out['hypotheses']
        res['hypotheses'] = dict(
            concluded = [dict(id = c['hypothesis_id'], score = c['total_score'], cf = c['rule_cf'], by = c.get('concluded_by')) for c in h.get('concluded_hypotheses', ())],
            diagnostics = h.get('conclusion_diagnostics', ()),
            derived_findings = [f['finding_id'] for f in h.get('derived_findings', ())],
            computed_metrics = h.get('computed_metrics', {}),
            fired_rules = [r['rule_id'] for r in h.get('fired_rules', ())],
        )
    if exists(out.get('reactive')):
        r = out['reactive']
        res['reactive'] = dict(
            active_rules = r.get('active_rules', ()),
            alerts = r.get('alerts', ()),
            outputs = r.get('outputs', {}),
            derived_facts = r.get('derived_facts', {}),
            output_conflicts = r.get('output_conflicts', ()),
            fact_conflicts = r.get('fact_conflicts', ()),
        )
    if out.get('temporal'):
        res['temporal'] = out['temporal'].get('features', {})
    if out.get('unit_conversions'):
        res['unit_conversions'] = out['unit_conversions']
    return res

# harness data structures & main loop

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
        p = Path(out_dir)
        p.mkdir(parents = True, exist_ok = True)
        save_kb(self.bundle, p / 'kb_bundle.yml')
        (p / 'verification_report.json').write_text(json.dumps(self.report.to_dict(), indent = 2), encoding = 'utf-8')
        if exists(self.contract):
            (p / 'contract.yml').write_text(self.contract.to_prompt_text(), encoding = 'utf-8')

    def synthesize_tool(self, tool_name: str, label: str = '') -> ToolSpec:
        if not exists(self.engine):
            raise ValueError('cannot synthesize tool from uncompilable KB bundle')
        return synthesize_tool_spec(tool_name, label or self.bundle.get('name', tool_name), self.engine, contract = self.contract)

def _build_engine_from_bundle(
    bundle: dict[str, Any],
    *,
    calculators: dict[str, Callable[..., Any]] | None = None,
    label_attrs: tuple[str, ...] = (),
) -> ExpertEngine:
    return ExpertEngine(
        backward_kb = bundle.get('backward'),
        hypothesis_kb = bundle.get('hypotheses'),
        reactive_spec = bundle.get('reactive'),
        calculators = calculators,
        label_attrs = label_attrs,
        units = bundle.get('units'),
        temporal = bundle.get('temporal'),
        metadata = {k: bundle[k] for k in ('name', 'version', 'source', 'guideline', 'provenance') if k in bundle},
    )

def _parse_cases_payload(raw: str, default_tier: str = 'adversarial') -> list[VerificationCase]:
    parsed = parse_structured_output(raw)
    items = parsed.get('cases', parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return []
    valid_fields = set(VerificationCase.__dataclass_fields__)
    cases: list[VerificationCase] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        clean = {k: v for k, v in item.items() if k in valid_fields}
        clean.setdefault('case_id', f'{default_tier}_{i}')
        clean['tier'] = default_tier
        cases.append(VerificationCase.from_dict(clean))
    return cases

# lower is strictly better: (audit_errors, golden_fails, prop_fails, adv_fails, uncovered_rules)

def _score_report(rep: VerificationReport) -> tuple[int, int, int, int, int]:
    gold_fails = sum(not r.passed for r in rep.golden_results)
    prop_fails = sum(not r.passed for r in rep.property_results)
    adv_fails = sum(not r.passed for r in rep.adversarial_results)
    uncovered = len(rep.rule_coverage.get('uncovered_rules', ()))
    return (len(rep.static_audit.errors), gold_fails, prop_fails, adv_fails, uncovered)

class GuidelineHarness:
    def __init__(
        self,
        compiler_llm: LLMBackend | Callable[..., str],
        *,
        adversary_llm: LLMBackend | Callable[..., str] | None = None,
        whitebox_llm: LLMBackend | Callable[..., str] | None = None,
        adjudicator_llm: LLMBackend | Callable[..., str] | None = None,
        calculators: dict[str, Callable[..., Any]] | None = None,
        label_attrs: tuple[str, ...] = (),
    ):
        self.compiler = as_llm(compiler_llm)
        self.adversary = as_llm(default(adversary_llm, compiler_llm))
        self.whitebox = as_llm(default(whitebox_llm, self.adversary))
        self.adjudicator = as_llm(default(adjudicator_llm, self.adversary))
        self.calculators = dict(default(calculators, {}))
        self.label_attrs = tuple(label_attrs)

    def extract_spec(self, guideline_text: str, *, domain_hint: str = '') -> dict[str, Any]:
        raw = self.compiler.complete(_prompt_extract_spec(guideline_text, domain_hint = domain_hint), json_mode = True)
        parsed = parse_structured_output(raw)
        if not isinstance(parsed, dict):
            raise ValueError('extracted guideline spec must be a JSON object')
        return parsed

    def compile_kb(self, guideline_text: str, *, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = self.compiler.complete(
            _prompt_compile_kb(guideline_text, spec = spec, calculators = sorted(self.calculators)),
        )
        parsed = parse_structured_output(raw)
        if not isinstance(parsed, dict):
            raise ValueError('compiled KB bundle must be a mapping')
        return parsed

    def generate_blind_cases(
        self,
        guideline_text: str,
        contract: KBContract,
        *,
        n_cases: int = 6,
        existing_ids: list[str] | None = None,
    ) -> list[VerificationCase]:
        raw = self.adversary.complete(
            _prompt_blind_adversary(guideline_text, contract, n_cases, default(existing_ids, [])),
            json_mode = True,
        )
        return _parse_cases_payload(raw, default_tier = 'adversarial')

    def generate_whitebox_cases(
        self,
        guideline_text: str,
        bundle: dict[str, Any],
        report: VerificationReport,
        contract: KBContract,
        *,
        n_cases: int = 4,
    ) -> list[VerificationCase]:
        raw = self.whitebox.complete(
            _prompt_whitebox_attacker(guideline_text, bundle, report, contract, n_cases),
            json_mode = True,
        )
        return _parse_cases_payload(raw, default_tier = 'adversarial')

    def adjudicate(
        self,
        guideline_text: str,
        bundle: dict[str, Any],
        case: VerificationCase,
        result: CaseResult,
    ) -> dict[str, Any]:
        # golden cases are immutable ground truth — never dropped by an LLM adjudicator
        if case.tier == 'golden':
            return dict(verdict = 'kb_bug', reason = 'immutable golden case failed', suggested_fix = '')
        raw = self.adjudicator.complete(
            _prompt_adjudicate(guideline_text, bundle, case, result),
            json_mode = True,
        )
        parsed = parse_structured_output(raw)
        if not isinstance(parsed, dict):
            return dict(verdict = 'kb_bug', reason = 'unparseable adjudication', suggested_fix = '')
        return parsed

    def _compile_and_audit(
        self,
        bundle: dict[str, Any],
        *,
        require_provenance: bool,
    ) -> tuple[AuditReport, ExpertEngine | None, str | None]:
        audit = audit_expert_kb(
            bundle,
            calculators = self.calculators or None,
            require_provenance = require_provenance,
        )
        if not audit.ok:
            return audit, None, None
        try:
            engine = _build_engine_from_bundle(
                bundle,
                calculators = self.calculators,
                label_attrs = self.label_attrs,
            )
            return audit, engine, None
        except Exception as err:
            compile_err = f'{type(err).__name__}: {err}'
            audit.add('error', 'compile_failed', 'bridge', 'bundle', compile_err)
            return audit, None, compile_err

    def _adjudicate_failures(
        self,
        guideline_text: str,
        bundle: dict[str, Any],
        rep: VerificationReport,
        gold: list[VerificationCase],
        adv_cases: list[VerificationCase],
        frozen_passing_ids: set[str],
        dropped_cases: list[tuple[VerificationCase, str]],
        *,
        enable_adjudication: bool,
    ) -> tuple[list[tuple[VerificationCase, CaseResult, str]], list[VerificationCase], list[str]]:
        adv_by_id = {c.case_id: c for c in adv_cases}
        gold_by_id = {c.case_id: c for c in gold}
        failed_packets: list[tuple[VerificationCase, CaseResult, str]] = []
        flawed_dropped: list[str] = []

        for r in rep.golden_results:
            if not r.passed:
                failed_packets.append((gold_by_id[r.case_id], r, 'immutable golden case failed'))

        for r in rep.adversarial_results:
            if r.passed:
                continue
            case = adv_by_id[r.case_id]
            if enable_adjudication:
                verdict = self.adjudicate(guideline_text, bundle, case, r)
                if verdict.get('verdict') == 'flawed_test':
                    reason = str(verdict.get('reason', 'contradicts guideline'))
                    flawed_dropped.append(case.case_id)
                    dropped_cases.append((case, reason))
                    adv_cases = [c for c in adv_cases if c.case_id != case.case_id]
                    frozen_passing_ids.discard(case.case_id)
                    continue
                note = str(verdict.get('suggested_fix') or verdict.get('reason') or 'kb_bug')
            else:
                note = 'kb_bug'
            failed_packets.append((case, r, note))

        return failed_packets, adv_cases, flawed_dropped

    def run(
        self,
        guideline_text: str,
        *,
        domain_hint: str = '',
        golden_cases: list[VerificationCase] | None = None,
        initial_bundle: dict[str, Any] | None = None,
        extract_spec_first: bool = True,
        max_rounds: int = 5,
        n_blind_cases: int = 6,
        n_whitebox_cases: int = 3,
        require_provenance: bool = False,
        enable_adjudication: bool = True,
    ) -> HarnessRunResult:
        gold = list(default(golden_cases, ()))
        spec: dict[str, Any] | None = None
        if exists(initial_bundle):
            bundle = dict(initial_bundle)
        else:
            if extract_spec_first:
                spec = self.extract_spec(guideline_text, domain_hint = domain_hint)
            bundle = self.compile_kb(guideline_text, spec = spec)

        adv_cases: list[VerificationCase] = []
        seen_case_ids: set[str] = set()
        dropped_cases: list[tuple[VerificationCase, str]] = []
        frozen_passing_ids: set[str] = set()
        history: list[HarnessRound] = []

        best_bundle: dict[str, Any] = bundle
        best_engine: ExpertEngine | None = None
        best_report: VerificationReport | None = None
        best_score: tuple[int, int, int, int, int] | None = None

        for round_idx in range(1, max_rounds + 1):
            notes: list[str] = []

            # 1. static audit & compile check
            audit, engine, compile_err = self._compile_and_audit(bundle, require_provenance = require_provenance)
            if not audit.ok or not exists(engine):
                rep = VerificationReport(
                    epistemic_status = 'failed',
                    static_audit = audit,
                    provenance_coverage = audit.stats.get('provenance', {}),
                )
                history.append(HarnessRound(
                    round_idx = round_idx,
                    audit_errors = len(audit.errors),
                    audit_warnings = len(audit.warnings),
                    adversarial_passed = 0,
                    adversarial_total = len(adv_cases),
                    golden_passed = 0,
                    golden_total = len(gold),
                    property_passed = 0,
                    property_total = 0,
                    notes = [f'static/compile gate failed: {compile_err or audit.errors[0].code}'],
                ))
                if not exists(best_report):
                    best_bundle, best_report = bundle, rep
                if round_idx == max_rounds:
                    break
                repaired = parse_structured_output(self.compiler.complete(
                    _prompt_patch_kb(guideline_text, bundle, audit, []),
                ))
                if isinstance(repaired, dict):
                    bundle = repaired
                continue

            contract = extract_kb_contract(bundle, calculators = tuple(self.calculators))

            # 2. generate blind adversarial cases once contract stabilizes
            if not adv_cases and n_blind_cases > 0:
                new_blind = self.generate_blind_cases(
                    guideline_text,
                    contract,
                    n_cases = n_blind_cases,
                    existing_ids = sorted(seen_case_ids),
                )
                for c in new_blind:
                    if c.case_id not in seen_case_ids:
                        seen_case_ids.add(c.case_id)
                        adv_cases.append(c)
                notes.append(f'generated {len(new_blind)} blind adversarial cases')

            # 3. run full verification gate
            rep = verify_expert_kb(
                engine,
                golden_cases = gold,
                adversarial_cases = adv_cases,
                run_properties = True,
                require_provenance = require_provenance,
            )

            # 4. white-box coverage/mutation attack when rules remain uncovered
            if rep.passed and n_whitebox_cases > 0 and rep.rule_coverage.get('uncovered_rules') and round_idx < max_rounds:
                wb_cases = self.generate_whitebox_cases(guideline_text, bundle, rep, contract, n_cases = n_whitebox_cases)
                added = 0
                for c in wb_cases:
                    if c.case_id not in seen_case_ids:
                        seen_case_ids.add(c.case_id)
                        adv_cases.append(c)
                        added += 1
                if added > 0:
                    notes.append(f'generated {added} white-box attack cases')
                    rep = verify_expert_kb(
                        engine,
                        golden_cases = gold,
                        adversarial_cases = adv_cases,
                        run_properties = True,
                        require_provenance = require_provenance,
                    )

            # 5. monotonic regression protection against frozen passing cases
            cur_passing = {r.case_id for r in (*rep.adversarial_results, *rep.golden_results) if r.passed}
            regressed_frozen = sorted(frozen_passing_ids - cur_passing)
            cur_score = _score_report(rep)

            rejected_for_regression = False
            if exists(best_score) and (regressed_frozen and cur_score >= best_score):
                rejected_for_regression = True
                notes.append(f'rolled back patch due to regressions on frozen cases: {regressed_frozen}')
                bundle, engine, rep = best_bundle, best_engine, best_report
            else:
                if not exists(best_score) or cur_score <= best_score:
                    best_bundle, best_engine, best_report, best_score = bundle, engine, rep, cur_score
                frozen_passing_ids |= cur_passing

            # 6. collect failures & adjudicate generated adversarial cases (never golden)
            failed_packets, adv_cases, flawed_dropped = self._adjudicate_failures(
                guideline_text,
                bundle,
                rep,
                gold,
                adv_cases,
                frozen_passing_ids,
                dropped_cases,
                enable_adjudication = enable_adjudication,
            )
            if flawed_dropped and exists(engine):
                rep = verify_expert_kb(
                    engine,
                    golden_cases = gold,
                    adversarial_cases = adv_cases,
                    run_properties = True,
                    require_provenance = require_provenance,
                )
                best_bundle, best_engine, best_report, best_score = bundle, engine, rep, _score_report(rep)

            history.append(HarnessRound(
                round_idx = round_idx,
                audit_errors = len(rep.static_audit.errors),
                audit_warnings = len(rep.static_audit.warnings),
                adversarial_passed = sum(r.passed for r in rep.adversarial_results),
                adversarial_total = len(rep.adversarial_results),
                golden_passed = sum(r.passed for r in rep.golden_results),
                golden_total = len(rep.golden_results),
                property_passed = sum(r.passed for r in rep.property_results),
                property_total = len(rep.property_results),
                rejected_for_regression = rejected_for_regression,
                flawed_tests_dropped = flawed_dropped,
                notes = notes,
            ))

            if (rep.passed and not failed_packets) or round_idx == max_rounds:
                break

            # 7. trace-guided repair
            repaired = parse_structured_output(self.compiler.complete(
                _prompt_patch_kb(guideline_text, bundle, rep.static_audit, failed_packets),
            ))
            if isinstance(repaired, dict):
                bundle = repaired

        final_report = default(best_report, VerificationReport(epistemic_status = 'failed', static_audit = AuditReport()))
        final_contract = extract_kb_contract(best_bundle, calculators = tuple(self.calculators)) if exists(best_engine) else None
        return HarnessRunResult(
            bundle = best_bundle,
            engine = best_engine,
            contract = final_contract,
            report = final_report,
            adversarial_cases = adv_cases,
            dropped_cases = dropped_cases,
            spec = spec,
            history = history,
        )
