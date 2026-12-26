from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable

import yaml

from clinical_calculator_tooluse.expert_engine import (
    CF_CUTOFF,
    ExpertEngine,
    HypothesisEngine,
    _iter_keyed,
    default,
    exists,
    load_kb,
    validate_backward_kb,
    validate_hypothesis_kb,
    validate_reactive_spec,
    validate_temporal_specs,
    validate_unit_specs,
)

# constants

BOUNDARY_EPS = 1e-3
APPROX_DEFAULT_TOL = 1e-2

# data structures

@dataclass(frozen = True)
class AuditIssue:
    severity: str       # 'error' | 'warning'
    code: str
    engine: str         # 'backward' | 'hypotheses' | 'reactive' | 'bridge' | 'provenance'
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
        issue = AuditIssue(severity = severity, code = code, engine = engine, location = location, message = message)
        if severity == 'error':
            self.errors.append(issue)
        else:
            self.warnings.append(issue)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            ok = self.ok,
            errors = [e.to_dict() for e in self.errors],
            warnings = [w.to_dict() for w in self.warnings],
            stats = self.stats,
        )

    def summary(self) -> str:
        lines = [f"Audit: {'PASS' if self.ok else 'FAIL'} ({len(self.errors)} errors, {len(self.warnings)} warnings)"]
        for e in self.errors:
            lines.append(f'  [ERROR:{e.code}] ({e.engine}:{e.location}) {e.message}')
        for w in self.warnings:
            lines.append(f'  [WARN:{w.code}] ({w.engine}:{w.location}) {w.message}')
        return '\n'.join(lines)

@dataclass
class VerificationCase:
    case_id: str
    tier: str = 'golden'  # 'golden' | 'adversarial' | 'property'
    description: str = ''
    guideline_quote: str = ''
    citation: str = ''
    # inputs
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
    # optional multi-step longitudinal session trajectory (runs via ExpertSession)
    steps: list[dict[str, Any]] = field(default_factory = list)
    persist_diagnoses: bool = True
    # assertions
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
        if 'expected_backward_cf' in data and isinstance(data['expected_backward_cf'], dict):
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
            case_id = self.case_id,
            tier = self.tier,
            passed = self.passed,
            failures = self.failures,
            fired_rules = self.fired_rules,
            guideline_quote = self.guideline_quote,
        )

@dataclass
class VerificationReport:
    epistemic_status: str   # 'failed' | 'unverified' | 'self_consistent_only' | 'golden_verified'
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
            epistemic_status = self.epistemic_status,
            passed = self.passed,
            is_clinically_verified = self.is_clinically_verified,
            static_audit = self.static_audit.to_dict(),
            property_results = [r.to_dict() for r in self.property_results],
            adversarial_results = [r.to_dict() for r in self.adversarial_results],
            golden_results = [r.to_dict() for r in self.golden_results],
            rule_coverage = self.rule_coverage,
            provenance_coverage = self.provenance_coverage,
        )

    def summary(self) -> str:
        def _rate(rs: list[CaseResult]) -> str:
            return f'{sum(r.passed for r in rs)}/{len(rs)}'
        lines = [
            f'Verification [{self.epistemic_status.upper()}]',
            f'  {self.static_audit.summary().splitlines()[0]}',
            f'  Properties: {_rate(self.property_results)} | Adversarial: {_rate(self.adversarial_results)} | Golden: {_rate(self.golden_results)}',
            f"  Rule coverage: {self.rule_coverage.get('fired_count', 0)}/{self.rule_coverage.get('total_rules', 0)} ({self.rule_coverage.get('coverage_pct', 0.):.1f}%)",
            f"  Provenance: {self.provenance_coverage.get('cited_rules', 0)}/{self.provenance_coverage.get('total_rules', 0)} cited, {self.provenance_coverage.get('quoted_rules', 0)}/{self.provenance_coverage.get('total_rules', 0)} quoted",
        ]
        for bucket in (self.property_results, self.adversarial_results, self.golden_results):
            for r in bucket:
                if not r.passed:
                    lines.append(f'  [FAIL:{r.tier}:{r.case_id}] ' + '; '.join(r.failures))
        return '\n'.join(lines)

# helpers for graph & expression inspection

def _extract_math_deps(node: dict[str, Any]) -> list[str]:
    deps: list[str] = []

    def add_opd(val: Any):
        if isinstance(val, str) and val not in deps:
            deps.append(val)
        elif isinstance(val, dict) and isinstance(val.get('var'), str) and val['var'] not in deps:
            deps.append(val['var'])

    for t in node.get('terms') or ():
        add_opd(t.get('var'))
    for k in ('numerator', 'denominator', 'left', 'right', 'base', 'exponent', 'var', 'arg', 'input', 'lo', 'min', 'hi', 'max', 'default'):
        if k in node:
            add_opd(node[k])
    for item in node.get('vars') or ():
        add_opd(item)
    for c in node.get('cases') or ():
        for k in ('result', 'then', 'output', 'default', 'else'):
            if k in c:
                add_opd(c[k])
    return deps

def _find_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []
    seen_sigs: set[tuple[str, ...]] = set()

    def dfs(u: str):
        state[u] = 1
        stack.append(u)
        for v in graph.get(u, ()):
            if v not in graph:
                continue
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                cyc = stack[idx:] + [v]
                sig = tuple(sorted(set(cyc)))
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    cycles.append(cyc)
            elif st == 0:
                dfs(v)
        stack.pop()
        state[u] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            dfs(node)
    return cycles

def _check_threshold_boundaries(
    var_thresholds: dict[str, list[tuple[str, float, str]]],
    engine_name: str,
    report: AuditReport,
):
    for var_name, entries in sorted(var_thresholds.items()):
        by_val: dict[float, list[tuple[str, str]]] = {}
        lt_vals: list[tuple[float, str, str]] = []
        gt_vals: list[tuple[float, str, str]] = []
        for op, thr, rid in entries:
            op_l = op.lower()
            norm_op = {'<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte'}.get(op_l, op_l)
            by_val.setdefault(thr, []).append((norm_op, rid))
            if norm_op in ('lt', 'lte'):
                lt_vals.append((thr, norm_op, rid))
            elif norm_op in ('gt', 'gte'):
                gt_vals.append((thr, norm_op, rid))

        for thr, ops_rids in sorted(by_val.items()):
            ops = {o for o, _ in ops_rids}
            rids = sorted({r for _, r in ops_rids})
            if 'lt' in ops and 'gt' in ops and 'lte' not in ops and 'gte' not in ops:
                report.add(
                    'warning',
                    'boundary_point_uncovered',
                    engine_name,
                    var_name,
                    f'variable {var_name!r} uses strict < and > at {thr} (rules {rids}) leaving exact equality == {thr} uncovered',
                )
            if 'lte' in ops and 'gte' in ops:
                report.add(
                    'warning',
                    'boundary_point_overlap',
                    engine_name,
                    var_name,
                    f'variable {var_name!r} uses both <= and >= at {thr} (rules {rids}); exact value {thr} matches both branches',
                )

        # check disjoint interval gaps between distinct rules (skip same-rule two-tailed normal ranges)
        if lt_vals and gt_vals:
            max_low = max(lt_vals, key = lambda x: x[0])
            min_high = min(gt_vals, key = lambda x: x[0])
            if max_low[2] != min_high[2] and max_low[0] < min_high[0] - 1e-9:
                interior_mid = 0.5 * (max_low[0] + min_high[0])
                covered = any(
                    (o == 'lt' and interior_mid < t) or
                    (o == 'lte' and interior_mid <= t) or
                    (o == 'gt' and interior_mid > t) or
                    (o == 'gte' and interior_mid >= t)
                    for o, t, _ in entries
                )
                if not covered:
                    report.add(
                        'warning',
                        'threshold_interval_gap',
                        engine_name,
                        var_name,
                        f'variable {var_name!r} has uncovered interval between {max_low[0]} ({max_low[2]}) and {min_high[0]} ({min_high[2]})',
                    )

def _reactive_rules_mutually_exclusive(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
    id1, id2 = r1.get('id'), r2.get('id')
    if (exists(id1) and id1 in (r2.get('supersedes') or ())) or (exists(id2) and id2 in (r1.get('supersedes') or ())):
        return True
    c1 = r1.get('conditions', [])
    c2 = r2.get('conditions', [])
    if not c1 or not c2:
        return False

    def _index(conds):
        pres, negs, eqs, nums = set(), set(), {}, {}
        for c in conds:
            op = str(c.get('op', 'present')).lower()
            k = c.get('key')
            if not exists(k):
                continue
            if op == 'present':
                pres.add(k)
            elif op in ('not_present', 'absent', 'neg'):
                negs.add(k)
            elif op in ('eq', '=='):
                eqs[k] = str(c.get('value', ''))
            elif op in ('lt', '<', 'lte', '<=', 'gt', '>', 'gte', '>=') and isinstance(c.get('value'), (int, float)):
                norm = {'<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte'}.get(op, op)
                nums.setdefault(k, []).append((norm, float(c['value'])))
        return pres, negs, eqs, nums

    p1, n1, e1, m1 = _index(c1)
    p2, n2, e2, m2 = _index(c2)
    if (p1 & n2) or (p2 & n1):
        return True
    for k in set(e1) & set(e2):
        if e1[k] != e2[k]:
            return True
    for k in set(m1) & set(m2):
        for o1, v1 in m1[k]:
            for o2, v2 in m2[k]:
                if (o1 == 'lt' and o2 in ('gt', 'gte') and v1 <= v2) or (o1 == 'lte' and o2 == 'gt' and v1 <= v2):
                    return True
                if (o2 == 'lt' and o1 in ('gt', 'gte') and v2 <= v1) or (o2 == 'lte' and o1 == 'gt' and v2 <= v1):
                    return True
    return False

def _has_provenance(rule: dict[str, Any]) -> tuple[bool, bool]:
    src = rule.get('source') if isinstance(rule.get('source'), dict) else {}
    has_cit = bool(rule.get('citation') or src.get('citation') or src.get('guideline') or src.get('section'))
    has_q = bool(rule.get('quote') or src.get('quote'))
    return has_cit, has_q

# hypothesis calibration feasibility analyzer

def _satisfy_hyp_rule_inputs(
    kb: dict[str, Any],
    rule: dict[str, Any],
) -> tuple[list[str], list[str], dict[str, float], bool]:
    findings = {fid: f for fid, f in _iter_keyed(kb.get('findings', {}))}
    derive_rules: dict[str, list[dict[str, Any]]] = {}
    for r in kb.get('rules', []):
        df = r.get('derive_finding')
        if exists(df):
            derive_rules.setdefault(df, []).append(r)
    metrics = {m['id']: m for m in kb.get('computed_metrics', [])}

    present: list[str] = []
    absent: list[str] = []
    meas_bounds: dict[str, list[tuple[str, float]]] = {}
    solvable = True

    def add_present(fid: str, depth: int):
        nonlocal solvable
        if depth > 10 or fid in present:
            return
        fdef = findings.get(fid, {})
        if not fdef.get('derived_only'):
            present.append(fid)
            return
        cands = derive_rules.get(fid, [])
        if not cands:
            solvable = False
            return
        # pick simplest rule (fewest conditions)
        sub = min(cands, key = lambda r: len(r.get('conditions') or ()) + (1 if r.get('any_conditions') else 0))
        satisfy_rule(sub, depth + 1)

    def satisfy_cond(c: dict[str, Any], depth: int):
        nonlocal solvable
        fid = c['finding_id']
        op = str(c.get('op', 'present')).lower()
        if op == 'present':
            add_present(fid, depth)
        elif op in ('absent', 'not_present', 'neg'):
            if fid not in absent and fid not in present:
                absent.append(fid)
        else:
            if fid in metrics:
                # computed metric constraints are non-trivial to invert in general
                solvable = False
            else:
                meas_bounds.setdefault(fid, []).append((op, float(c['value'])))

    def satisfy_rule(r: dict[str, Any], depth: int):
        conds = r.get('conditions') or []
        need = int(r.get('min_match', 0) or 0)
        to_sat = conds[:need] if need > 0 else conds
        for c in to_sat:
            satisfy_cond(c, depth)
        any_conds = r.get('any_conditions') or []
        if any_conds:
            # prefer a directly satisfiable disjunct (non-computed metric, non-derived finding)
            def _any_rank(c: dict[str, Any]) -> tuple[int, int]:
                fid = c['finding_id']
                op = str(c.get('op', 'present')).lower()
                if op in ('absent', 'not_present', 'neg'):
                    return (0, 0)
                if op == 'present':
                    return (1 if not findings.get(fid, {}).get('derived_only') else 2, 0)
                return (0 if fid not in metrics else 3, 0)
            chosen = min(any_conds, key = _any_rank)
            satisfy_cond(chosen, depth)

    satisfy_rule(rule, 0)

    meas: dict[str, float] = {}
    for mkey, bounds in meas_bounds.items():
        lo = -math.inf
        hi = math.inf
        lo_strict = False
        hi_strict = False
        for op, v in bounds:
            if op in ('gt', '>'):
                if v > lo or (v == lo and not lo_strict):
                    lo, lo_strict = v, True
            elif op in ('gte', '>='):
                if v > lo:
                    lo, lo_strict = v, False
            elif op in ('lt', '<'):
                if v < hi or (v == hi and not hi_strict):
                    hi, hi_strict = v, True
            elif op in ('lte', '<='):
                if v < hi:
                    hi, hi_strict = v, False
        if lo > hi or (lo == hi and (lo_strict or hi_strict)):
            solvable = False
            continue
        if math.isfinite(lo) and math.isfinite(hi):
            meas[mkey] = 0.5 * (lo + hi)
        elif math.isfinite(lo):
            meas[mkey] = lo + (1. if lo_strict else 0.)
        elif math.isfinite(hi):
            meas[mkey] = hi - (1. if hi_strict else 0.)

    return present, absent, meas, solvable

def analyze_hypothesis_calibration(kb: dict[str, Any]) -> dict[str, Any]:
    eng = HypothesisEngine(kb)
    findings = {fid: f for fid, f in _iter_keyed(kb.get('findings', {}))}
    hyps = {hid: h for hid, h in _iter_keyed(kb.get('hypotheses', {}))}

    per_hyp: dict[str, Any] = {}
    for hid, h in hyps.items():
        # 1. test full profile (all non-derived findings in profile + directly asserted derived findings if needed)
        prof_fids = [pe['finding_id'] for pe in h.get('profile') or ()]
        raw_prof = [fid for fid in prof_fids if not findings.get(fid, {}).get('derived_only')]
        res_full = eng.infer(present = prof_fids)
        concl_full = {c['hypothesis_id'] for c in res_full['concluded_hypotheses']}
        diag_full = next((d for d in res_full.get('conclusion_diagnostics', ()) if d['hypothesis_id'] == hid), None)

        res_raw = eng.infer(present = raw_prof) if raw_prof else dict(concluded_hypotheses = [])
        concl_raw = {c['hypothesis_id'] for c in res_raw['concluded_hypotheses']}

        # 2. test each positive confirming rule in isolation (for raw-input rules)
        rule_checks: list[dict[str, Any]] = []
        any_rule_concludes = False
        for r in kb.get('rules', []):
            if r.get('target_hypothesis_id') != hid or float(r.get('cf', 0.)) <= CF_CUTOFF:
                continue
            pres, abs_, meas, solvable = _satisfy_hyp_rule_inputs(kb, r)
            if not solvable:
                rule_checks.append(dict(rule_id = r['id'], status = 'skipped_computed_metric'))
                continue
            res_r = eng.infer(present = pres, absent = abs_, measurements = meas)
            fired_ids = {fr['rule_id'] for fr in res_r['fired_rules']}
            concl_ids = {c['hypothesis_id'] for c in res_r['concluded_hypotheses']}
            concluded_ok = hid in concl_ids
            if concluded_ok:
                any_rule_concludes = True
            diag_r = next((d for d in res_r.get('conclusion_diagnostics', ()) if d['hypothesis_id'] == hid), None)
            rule_checks.append(dict(
                rule_id = r['id'],
                status = 'ok' if concluded_ok else ('not_fired' if r['id'] not in fired_ids else 'fired_but_unconcluded'),
                fired = r['id'] in fired_ids,
                concluded = concluded_ok,
                diagnostic = diag_r,
            ))

        per_hyp[hid] = dict(
            profile_full_concludes = hid in concl_full,
            profile_raw_concludes = hid in concl_raw,
            any_confirming_rule_concludes = any_rule_concludes,
            profile_full_diagnostic = diag_full,
            rule_checks = rule_checks,
        )

    return per_hyp

# main static auditor (Fixes 1, 2, 3, 5, 6)

def _extract_bundle_parts(
    bundle_or_engine: ExpertEngine | dict[str, Any] | str | Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    if isinstance(bundle_or_engine, ExpertEngine):
        return (
            bundle_or_engine.backward.kb if exists(bundle_or_engine.backward) else None,
            bundle_or_engine.hypotheses.kb if exists(bundle_or_engine.hypotheses) else None,
            bundle_or_engine.reactive.spec if exists(bundle_or_engine.reactive) else None,
            dict(bundle_or_engine.units),
            list(bundle_or_engine.temporal),
        )

    if isinstance(bundle_or_engine, (str, Path)):
        p = Path(bundle_or_engine)
        cfg = load_kb(p)
        base = p.parent

        def _resolve(entry):
            if isinstance(entry, str):
                ref = Path(entry)
                return load_kb(ref if ref.is_absolute() else base / ref)
            return entry

        if any(k in cfg for k in ('backward', 'hypotheses', 'reactive')) and not ('findings' in cfg and 'rules' in cfg):
            bkb = _resolve(cfg.get('backward'))
            hkb = _resolve(cfg.get('hypotheses'))
            rspec = _resolve(cfg.get('reactive'))
            return bkb, hkb, rspec, dict(cfg.get('units') or {}), list(cfg.get('temporal') or [])
        cfg_dict = cfg
    else:
        cfg_dict = bundle_or_engine

    if any(k in cfg_dict for k in ('backward', 'hypotheses', 'reactive')) and not ('findings' in cfg_dict and 'rules' in cfg_dict):
        return (
            cfg_dict.get('backward'),
            cfg_dict.get('hypotheses'),
            cfg_dict.get('reactive'),
            dict(cfg_dict.get('units') or {}),
            list(cfg_dict.get('temporal') or []),
        )
    if 'findings' in cfg_dict or ('hypotheses' in cfg_dict and 'rules' in cfg_dict):
        return None, cfg_dict, None, dict(cfg_dict.get('units') or {}), list(cfg_dict.get('temporal') or [])
    if 'parameters' in cfg_dict or 'contexts' in cfg_dict:
        return cfg_dict, None, None, dict(cfg_dict.get('units') or {}), list(cfg_dict.get('temporal') or [])
    return None, None, cfg_dict, dict(cfg_dict.get('units') or {}), list(cfg_dict.get('temporal') or [])

def _audit_backward_kb(
    bkb: dict[str, Any],
    *,
    require_provenance: bool,
    report: AuditReport,
) -> tuple[list[str], int, int]:
    try:
        validate_backward_kb(bkb)
    except ValueError as err:
        report.add('error', 'schema_invalid', 'backward', 'kb', str(err))

    param_defs = {
        f"{p.get('context', p.get('context_name', 'root'))}.{p['name']}": p
        for p in bkb.get('parameters', [])
    }

    concluding_map: dict[str, list[str]] = {}
    dep_graph: dict[str, list[str]] = {}
    b_thresholds: dict[str, list[tuple[str, float, str]]] = {}
    rule_ids: list[str] = []
    cited = 0
    quoted = 0

    for i, r in enumerate(bkb.get('rules', [])):
        rid = r.get('id', f'rule[{i}]')
        rule_ids.append(f'backward:{rid}')
        c_ok, q_ok = _has_provenance(r)
        cited += int(c_ok)
        quoted += int(q_ok)
        if require_provenance and not (c_ok and q_ok):
            report.add('error', 'missing_provenance', 'provenance', f'backward:{rid}', f'rule {rid} missing citation or guideline quote')

        cf = float(r.get('cf', 1.))
        if abs(cf) <= CF_CUTOFF:
            report.add('error', 'dead_rule_cf', 'backward', rid, f'rule {rid} has |cf|={abs(cf)} <= {CF_CUTOFF} and can never fire')

        prem_keys = []
        for pr in r.get('premises', []):
            pk = f"{pr.get('context', 'root')}.{pr['param']}"
            prem_keys.append(pk)
            op = pr.get('op', '==')
            if op in ('<', 'lt', '<=', 'lte', '>', 'gt', '>=', 'gte') and isinstance(pr.get('value'), (int, float)):
                b_thresholds.setdefault(pk, []).append((op, float(pr['value']), rid))
        for co in r.get('conclusions', []):
            ck = f"{co.get('context', 'root')}.{co['param']}"
            concluding_map.setdefault(ck, []).append(rid)
            dep_graph.setdefault(ck, []).extend(prem_keys)

    for cyc in _find_cycles(dep_graph):
        report.add('warning', 'backward_cycle', 'backward', '->'.join(cyc), f'cyclic backward derivation: {" -> ".join(cyc)}')

    for c in bkb.get('contexts', []):
        for g in c.get('goals', []):
            gkey = f"{c['name']}.{g}"
            pdef = param_defs.get(gkey, {})
            if gkey not in concluding_map and not pdef.get('askable', False):
                report.add('error', 'unreachable_goal', 'backward', gkey, f'goal {gkey!r} has no concluding rule and is not askable')

    _check_threshold_boundaries(b_thresholds, 'backward', report)
    return rule_ids, cited, quoted

def _audit_hypothesis_kb(
    hkb: dict[str, Any],
    *,
    temporal_derived_findings: set[str],
    calculators: dict[str, Callable[..., Any]] | None,
    require_provenance: bool,
    check_calibration: bool,
    report: AuditReport,
) -> tuple[set[str], set[str], list[str], int, int, dict[str, Any]]:
    h_valid = True
    try:
        validate_hypothesis_kb(hkb)
    except ValueError as err:
        h_valid = False
        report.add('error', 'schema_invalid', 'hypotheses', 'kb', str(err))

    f_map = {fid: f for fid, f in _iter_keyed(hkb.get('findings', {}))}
    h_map = {hid: h for hid, h in _iter_keyed(hkb.get('hypotheses', {}))}

    for s in hkb.get('temporal') or ():
        if isinstance(s, dict) and s.get('derive_finding'):
            temporal_derived_findings.add(s['derive_finding'])

    m_graph = {m['id']: _extract_math_deps(m) for m in hkb.get('computed_metrics', []) if 'id' in m}
    for cyc in _find_cycles(m_graph):
        report.add('error', 'metric_cycle', 'hypotheses', '->'.join(cyc), f'cyclic computed_metrics dependency: {" -> ".join(cyc)}')

    sup_graph = {hid: list(h.get('supersedes') or ()) for hid, h in h_map.items() if h.get('supersedes')}
    for cyc in _find_cycles(sup_graph):
        report.add('error', 'supersedes_cycle', 'hypotheses', '->'.join(cyc), f'cyclic hypothesis supersedes relation: {" -> ".join(cyc)}')

    derivable_findings = set(temporal_derived_findings) | {
        imp for f in f_map.values() for imp in (f.get('implies') or ())
    }
    referenced_findings: set[str] = set()

    def _walk_res_cond(hid: str, rc: dict[str, Any]):
        if 'any_of' in rc:
            for sub in rc['any_of']:
                _walk_res_cond(hid, sub)
            return
        if 'all_of' in rc:
            for sub in rc['all_of']:
                _walk_res_cond(hid, sub)
            return
        rfid = rc['finding_id']
        rop = str(rc.get('op', 'present')).lower()
        if rop in ('present', 'absent', 'not_present', 'neg'):
            referenced_findings.add(rfid)
        elif exists(calculators) and rfid.startswith('calc_') and rfid.endswith('_score'):
            cname = rfid[len('calc_'):-len('_score')]
            if cname not in calculators:
                report.add('error', 'broken_bridge_calculator', 'bridge', f'hypotheses:{hid}:resolution', f'resolution_condition on {hid!r} references {rfid!r} but calculator {cname!r} is not registered')

    for hid, h in h_map.items():
        for pe in h.get('profile') or ():
            referenced_findings.add(pe['finding_id'])
        res_conds = h.get('resolution_conditions') or ()
        if h.get('persist_until_resolved') and not res_conds:
            report.add(
                'warning',
                'missing_resolution_conditions',
                'hypotheses',
                hid,
                f'hypothesis {hid!r} sets persist_until_resolved=True without resolution_conditions; diagnosis will persist until manual resolve_diagnosis()',
            )
        for rc in res_conds:
            _walk_res_cond(hid, rc)

    for fid, f in f_map.items():
        for rel in ('implies', 'excludes', 'requires'):
            for tid in f.get(rel) or ():
                referenced_findings.add(fid)
                referenced_findings.add(tid)

    f_dep_graph: dict[str, list[str]] = {}
    h_thresholds: dict[str, list[tuple[str, float, str]]] = {}
    rule_ids: list[str] = []
    cited = 0
    quoted = 0

    for i, r in enumerate(hkb.get('rules', [])):
        rid = r.get('id', f'rule[{i}]')
        rule_ids.append(f'hypotheses:{rid}')
        c_ok, q_ok = _has_provenance(r)
        cited += int(c_ok)
        quoted += int(q_ok)
        if require_provenance and not (c_ok and q_ok):
            report.add('error', 'missing_provenance', 'provenance', f'hypotheses:{rid}', f'rule {rid} missing citation or guideline quote')

        df = r.get('derive_finding')
        th = r.get('target_hypothesis_id')
        alert = r.get('alert_level', 'none')
        if not exists(df) and not exists(th) and alert == 'none':
            report.add('error', 'noop_rule', 'hypotheses', rid, f'rule {rid} has neither derive_finding, target_hypothesis_id, nor alert_level')

        cf = float(r.get('cf', 0.))
        if exists(th) and abs(cf) <= CF_CUTOFF:
            report.add('error', 'dead_rule_cf', 'hypotheses', rid, f'rule {rid} targets {th!r} with |cf|={abs(cf)} <= {CF_CUTOFF} and can never contribute')
        if exists(df):
            derivable_findings.add(df)
            referenced_findings.add(df)

        cond_fids = []
        for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
            fid = c['finding_id']
            op = str(c.get('op', 'present')).lower()
            if op in ('present', 'absent', 'not_present', 'neg'):
                referenced_findings.add(fid)
                cond_fids.append(fid)
            else:
                if isinstance(c.get('value'), (int, float)):
                    h_thresholds.setdefault(fid, []).append((op, float(c['value']), rid))
                if exists(calculators) and fid.startswith('calc_') and fid.endswith('_score'):
                    cname = fid[len('calc_'):-len('_score')]
                    if cname not in calculators:
                        report.add('error', 'broken_bridge_calculator', 'bridge', f'hypotheses:{rid}', f'rule {rid} references {fid!r} but calculator {cname!r} is not registered')
        if exists(df):
            f_dep_graph.setdefault(df, []).extend(cond_fids)

    for cyc in _find_cycles(f_dep_graph):
        report.add('warning', 'finding_derivation_cycle', 'hypotheses', '->'.join(cyc), f'cyclic finding derivation: {" -> ".join(cyc)}')

    for fid, f in f_map.items():
        if f.get('derived_only') and fid not in derivable_findings:
            report.add('error', 'underivable_finding', 'hypotheses', fid, f'derived_only finding {fid!r} has no rule, implication, or temporal feature deriving it')
        if fid not in referenced_findings:
            report.add('warning', 'orphan_finding', 'hypotheses', fid, f'finding {fid!r} is never referenced by any profile, rule, or relation')

    _check_threshold_boundaries(h_thresholds, 'hypotheses', report)

    calibration_stats: dict[str, Any] = {}
    if h_valid and check_calibration and h_map:
        calibration_stats = analyze_hypothesis_calibration(hkb)
        for hid, cal in calibration_stats.items():
            if not cal['profile_full_concludes'] and not cal['any_confirming_rule_concludes']:
                if not any(rc['status'] == 'skipped_computed_metric' for rc in cal['rule_checks']):
                    report.add(
                        'error',
                        'unconcludable_hypothesis',
                        'hypotheses',
                        hid,
                        f'hypothesis {hid!r} cannot conclude from its full profile or any isolated confirming rule (diag={cal["profile_full_diagnostic"]})',
                    )
            for rc in cal['rule_checks']:
                if rc['status'] == 'fired_but_unconcluded':
                    diag = rc.get('diagnostic') or {}
                    report.add(
                        'warning',
                        'calibration_rule_fails_to_conclude',
                        'hypotheses',
                        f'{hid}:{rc["rule_id"]}',
                        f'rule {rc["rule_id"]} fires for {hid!r} but fails to conclude (shortfall={diag.get("margin_shortfall")}, reason={diag.get("blocking_reason")}); consider conclude=True or calibrating weights/config',
                    )

    return set(f_map), set(h_map), rule_ids, cited, quoted, calibration_stats

def _audit_cross_engine_resolution(
    hkb: dict[str, Any],
    rspec: dict[str, Any],
    report: AuditReport,
):
    h_map_x = {hid: h for hid, h in _iter_keyed(hkb.get('hypotheses', {}))}
    norm_ops = {'<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte'}

    derive_num_conds: dict[str, list[tuple[str, str, float]]] = {}
    for r in hkb.get('rules', []):
        df = r.get('derive_finding')
        if not exists(df):
            continue
        for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
            op = str(c.get('op', 'present')).lower()
            if op in ('<', 'lt', '<=', 'lte', '>', 'gt', '>=', 'gte') and isinstance(c.get('value'), (int, float)):
                derive_num_conds.setdefault(df, []).append((c['finding_id'], norm_ops.get(op, op), float(c['value'])))

    hyp_entry_nums: dict[str, list[tuple[str, str, float]]] = {}
    for r in hkb.get('rules', []):
        th = r.get('target_hypothesis_id')
        if not exists(th) or float(r.get('cf', 0.)) <= CF_CUTOFF:
            continue
        for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
            fid = c['finding_id']
            op = str(c.get('op', 'present')).lower()
            if op == 'present' and fid in derive_num_conds:
                hyp_entry_nums.setdefault(th, []).extend(derive_num_conds[fid])
            elif op in ('<', 'lt', '<=', 'lte', '>', 'gt', '>=', 'gte') and isinstance(c.get('value'), (int, float)):
                hyp_entry_nums.setdefault(th, []).append((fid, norm_ops.get(op, op), float(c['value'])))

    hyp_to_classifier_facts: dict[str, set[str]] = {hid: {f'hypothesis:{hid}'} for hid in h_map_x}
    for rr in rspec.get('rules', []):
        rr_keys = {c.get('key', '') for c in (*rr.get('conditions', []), *rr.get('any_conditions', []))}
        rr_asserts = {(a if isinstance(a, str) else a['key']) for a in (rr.get('assert_facts') or ())}
        for hid in h_map_x:
            if f'hypothesis:{hid}' in rr_keys:
                hyp_to_classifier_facts[hid].update(rr_asserts)

    flagged_res = {w.location for w in report.warnings if w.code == 'missing_resolution_conditions'}
    for hid, hdef in h_map_x.items():
        if hid in flagged_res or hdef.get('resolution_conditions') or hdef.get('persist_until_resolved') is False:
            continue
        entry_nums = hyp_entry_nums.get(hid, ())
        if not entry_nums:
            continue
        triggers = hyp_to_classifier_facts.get(hid, set())
        for rr in rspec.get('rules', []):
            rr_conds = list(rr.get('conditions', []))
            rr_keys = {c.get('key', '') for c in rr_conds if str(c.get('op', 'present')).lower() == 'present'}
            if not (rr_keys & triggers):
                continue
            for rc in rr_conds:
                rop = str(rc.get('op', 'present')).lower()
                if rop not in ('<', 'lt', '<=', 'lte', '>', 'gt', '>=', 'gte') or not isinstance(rc.get('value'), (int, float)):
                    continue
                rnorm = norm_ops.get(rop, rop)
                rvar, rval = rc['key'], float(rc['value'])
                for evar, eop, eval_v in entry_nums:
                    if evar != rvar:
                        continue
                    opposite = (eop in ('gt', 'gte') and rnorm in ('lt', 'lte')) or (eop in ('lt', 'lte') and rnorm in ('gt', 'gte'))
                    if opposite:
                        report.add(
                            'warning',
                            'missing_resolution_conditions',
                            'bridge',
                            hid,
                            f'hypothesis {hid!r} entry rule requires {evar} {eop} {eval_v} while reactive rule {rr.get("id")!r} monitors {rvar} {rnorm} {rval}; define resolution_conditions so longitudinal reassessment does not drop {hid!r} prematurely',
                        )
                        flagged_res.add(hid)
                        break
                if hid in flagged_res:
                    break
            if hid in flagged_res:
                break

def _audit_reactive_spec(
    rspec: dict[str, Any],
    *,
    hkb: dict[str, Any] | None,
    h_findings: set[str],
    h_hyps: set[str],
    temporal_asserted_facts: set[str],
    calculators: dict[str, Callable[..., Any]] | None,
    require_provenance: bool,
    report: AuditReport,
) -> tuple[list[str], int, int]:
    try:
        validate_reactive_spec(rspec)
    except ValueError as err:
        report.add('error', 'schema_invalid', 'reactive', 'spec', str(err))

    b_graph = {b['name']: _extract_math_deps(b) for b in rspec.get('binds', []) if 'name' in b}
    for cyc in _find_cycles(b_graph):
        report.add('error', 'bind_cycle', 'reactive', '->'.join(cyc), f'cyclic reactive bind dependency: {" -> ".join(cyc)}')

    sup_graph = {r['id']: list(r.get('supersedes') or ()) for r in rspec.get('rules', []) if 'id' in r}
    for cyc in _find_cycles(sup_graph):
        report.add('error', 'supersedes_cycle', 'reactive', '->'.join(cyc), f'cyclic reactive supersedes chain: {" -> ".join(cyc)}')

    reactive_asserted = set(temporal_asserted_facts) | {
        (a if isinstance(a, str) else a['key'])
        for r in rspec.get('rules', [])
        for a in (r.get('assert_facts') or ())
    }

    r_thresholds: dict[str, list[tuple[str, float, str]]] = {}
    outputs_by_name: dict[str, list[tuple[int, str, str]]] = {}
    rule_ids: list[str] = []
    cited = 0
    quoted = 0

    for i, r in enumerate(rspec.get('rules', [])):
        rid = r.get('id', f'rule[{i}]')
        rule_ids.append(f'reactive:{rid}')
        c_ok, q_ok = _has_provenance(r)
        cited += int(c_ok)
        quoted += int(q_ok)
        if require_provenance and not (c_ok and q_ok):
            report.add('error', 'missing_provenance', 'provenance', f'reactive:{rid}', f'rule {rid} missing citation or guideline quote')

        sal = int(r.get('salience', 0) or 0)
        for out_item in r.get('outputs') or ():
            if isinstance(out_item, str):
                oname, oval = out_item, 'active'
            else:
                oname = out_item['name']
                oval = f"bind:{out_item['from_bind']}" if out_item.get('from_bind') else str(out_item.get('value', ''))
            outputs_by_name.setdefault(oname, []).append((sal, rid, oval))

        for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
            op = str(c.get('op', 'present')).lower()
            keys = list(c.get('keys', ())) if op == 'ncc' else [c['key']]

            if op in ('<', 'lt', '<=', 'lte', '>', 'gt', '>=', 'gte') and isinstance(c.get('value'), (int, float)):
                r_thresholds.setdefault(keys[0], []).append((op, float(c['value']), rid))

            for k in keys:
                if exists(hkb):
                    for pref in ('hypothesis:', 'active_hypothesis:', 'critical_differential:'):
                        if k.startswith(pref):
                            hid = k[len(pref):]
                            if hid not in h_hyps and k not in reactive_asserted:
                                report.add('error', 'broken_bridge_hypothesis', 'bridge', f'reactive:{rid}', f'rule {rid} references {k!r} but hypothesis {hid!r} is not declared')
                    for pref in ('finding:', 'absent_finding:'):
                        if k.startswith(pref):
                            fid = k[len(pref):]
                            if fid not in h_findings and k not in reactive_asserted:
                                report.add('error', 'broken_bridge_finding', 'bridge', f'reactive:{rid}', f'rule {rid} references {k!r} but finding {fid!r} is not declared')
                if exists(calculators):
                    if k.startswith('calc_') and k.endswith('_score'):
                        cname = k[len('calc_'):-len('_score')]
                        if cname not in calculators:
                            report.add('error', 'broken_bridge_calculator', 'bridge', f'reactive:{rid}', f'rule {rid} references {k!r} but calculator {cname!r} is not registered')
                    elif k.startswith('calc:'):
                        parts = k.split(':')
                        if len(parts) >= 2 and parts[1] not in calculators:
                            report.add('error', 'broken_bridge_calculator', 'bridge', f'reactive:{rid}', f'rule {rid} references {k!r} but calculator {parts[1]!r} is not registered')

    rules_by_id = {r.get('id', f'rule[{i}]'): r for i, r in enumerate(rspec.get('rules', []))}
    for oname, writers in outputs_by_name.items():
        by_sal: dict[int, list[tuple[str, str]]] = {}
        for sal, rid, oval in writers:
            by_sal.setdefault(sal, []).append((rid, oval))
        for sal, pairs in by_sal.items():
            conflicting_rids: set[str] = set()
            conflicting_vals: set[str] = set()
            for idx_a in range(len(pairs)):
                rid_a, val_a = pairs[idx_a]
                for idx_b in range(idx_a + 1, len(pairs)):
                    rid_b, val_b = pairs[idx_b]
                    if val_a != val_b and not _reactive_rules_mutually_exclusive(rules_by_id[rid_a], rules_by_id[rid_b]):
                        conflicting_rids.update((rid_a, rid_b))
                        conflicting_vals.update((val_a, val_b))
            if conflicting_rids:
                report.add(
                    'warning',
                    'same_salience_output_collision',
                    'reactive',
                    oname,
                    f'output {oname!r} can be written with distinct values {sorted(conflicting_vals)} at identical salience={sal} by non-exclusive rules {sorted(conflicting_rids)}',
                )

    _check_threshold_boundaries(r_thresholds, 'reactive', report)
    if exists(hkb):
        _audit_cross_engine_resolution(hkb, rspec, report)
    return rule_ids, cited, quoted

def audit_expert_kb(
    bundle_or_engine: ExpertEngine | dict[str, Any] | str | Path,
    *,
    calculators: dict[str, Callable[..., Any]] | None = None,
    require_provenance: bool = False,
    check_calibration: bool = True,
) -> AuditReport:
    report = AuditReport()
    bkb, hkb, rspec, top_units, top_temporal = _extract_bundle_parts(bundle_or_engine)
    if isinstance(bundle_or_engine, ExpertEngine) and not exists(calculators):
        calculators = bundle_or_engine.calculators

    try:
        validate_unit_specs(top_units)
    except ValueError as err:
        report.add('error', 'invalid_units', 'bridge', 'units', str(err))
    try:
        validate_temporal_specs(top_temporal)
    except ValueError as err:
        report.add('error', 'invalid_temporal', 'bridge', 'temporal', str(err))

    temporal_derived_findings = {s['derive_finding'] for s in top_temporal if isinstance(s, dict) and s.get('derive_finding')}
    temporal_asserted_facts = {s['assert_fact'] for s in top_temporal if isinstance(s, dict) and s.get('assert_fact')}

    all_rule_ids: list[str] = []
    cited_rules = 0
    quoted_rules = 0
    h_findings: set[str] = set()
    h_hyps: set[str] = set()
    calibration_stats: dict[str, Any] = {}

    if exists(bkb):
        b_ids, b_cit, b_q = _audit_backward_kb(bkb, require_provenance = require_provenance, report = report)
        all_rule_ids.extend(b_ids)
        cited_rules += b_cit
        quoted_rules += b_q

    if exists(hkb):
        h_findings, h_hyps, h_ids, h_cit, h_q, calibration_stats = _audit_hypothesis_kb(
            hkb,
            temporal_derived_findings = temporal_derived_findings,
            calculators = calculators,
            require_provenance = require_provenance,
            check_calibration = check_calibration,
            report = report,
        )
        all_rule_ids.extend(h_ids)
        cited_rules += h_cit
        quoted_rules += h_q

    if exists(rspec):
        r_ids, r_cit, r_q = _audit_reactive_spec(
            rspec,
            hkb = hkb,
            h_findings = h_findings,
            h_hyps = h_hyps,
            temporal_asserted_facts = temporal_asserted_facts,
            calculators = calculators,
            require_provenance = require_provenance,
            report = report,
        )
        all_rule_ids.extend(r_ids)
        cited_rules += r_cit
        quoted_rules += r_q

    total_rules = len(all_rule_ids)
    report.stats = dict(
        total_rules = total_rules,
        all_rule_ids = all_rule_ids,
        provenance = dict(
            total_rules = total_rules,
            cited_rules = cited_rules,
            quoted_rules = quoted_rules,
            citation_pct = round(100. * cited_rules / total_rules, 1) if total_rules else 100.,
            quote_pct = round(100. * quoted_rules / total_rules, 1) if total_rules else 100.,
        ),
        calibration = calibration_stats,
    )
    return report

# case evaluation & property fuzzing

def _collect_fired_rules(out: dict[str, Any]) -> list[str]:
    fired: list[str] = []
    if exists(out.get('backward')):
        for step in out['backward'].get('how_trace', ()):
            rid = f"backward:{step['rule_id']}"
            if rid not in fired:
                fired.append(rid)
    if exists(out.get('hypotheses')):
        for fr in out['hypotheses'].get('fired_rules', ()):
            rid = f"hypotheses:{fr['rule_id']}"
            if rid not in fired:
                fired.append(rid)
    if exists(out.get('reactive')):
        for r in out['reactive'].get('active_rules', ()):
            rid = f'reactive:{r}'
            if rid not in fired:
                fired.append(rid)
    return fired

def _check_case_assertions(
    out: dict[str, Any],
    fired_full: list[str],
    spec: dict[str, Any],
    *,
    prefix: str = '',
    is_longitudinal: bool = False,
) -> list[str]:
    failures: list[str] = []
    fired_bare = {r.split(':', 1)[1] for r in fired_full} | set(fired_full)

    hyp_out = out.get('hypotheses') or {}
    if is_longitudinal and 'active_diagnoses' in out:
        concluded_set = set(out.get('active_diagnoses') or ())
    else:
        concluded_set = {c['hypothesis_id'] for c in hyp_out.get('concluded_hypotheses', ())}
    active_diag_set = set(out.get('active_diagnoses') or concluded_set)
    persisted_set = set(out.get('persisted_diagnoses') or ())
    resolved_set = set(out.get('resolved_diagnoses') or ())
    derived_finding_set = {f['finding_id'] for f in hyp_out.get('derived_findings', ())}

    if exists(spec.get('exact_concluded')):
        exp = set(spec['exact_concluded'])
        if concluded_set != exp:
            failures.append(f'{prefix}concluded_hypotheses={sorted(concluded_set)}, expected exact {sorted(exp)}')
    if exists(spec.get('exact_active_diagnoses')):
        exp = set(spec['exact_active_diagnoses'])
        if active_diag_set != exp:
            failures.append(f'{prefix}active_diagnoses={sorted(active_diag_set)}, expected exact {sorted(exp)}')
    for hid in spec.get('must_conclude') or ():
        if hid not in concluded_set:
            diag = next((d for d in hyp_out.get('conclusion_diagnostics', ()) if d['hypothesis_id'] == hid), None)
            failures.append(f'{prefix}missing expected concluded hypothesis {hid!r} (concluded={sorted(concluded_set)}, diag={diag})')
    for hid in spec.get('must_not_conclude') or ():
        if hid in concluded_set:
            failures.append(f'{prefix}unexpectedly concluded hypothesis {hid!r}')
    for hid in spec.get('must_persist') or ():
        if hid not in persisted_set:
            failures.append(f'{prefix}expected persisted diagnosis {hid!r} (persisted={sorted(persisted_set)})')
    for hid in spec.get('must_resolve') or ():
        if hid not in resolved_set:
            failures.append(f'{prefix}expected resolved diagnosis {hid!r} (resolved={sorted(resolved_set)})')

    for fid in spec.get('must_derive_findings') or ():
        if fid not in derived_finding_set:
            failures.append(f'{prefix}missing expected derived finding {fid!r}')
    for fid in spec.get('must_not_derive_findings') or ():
        if fid in derived_finding_set:
            failures.append(f'{prefix}unexpectedly derived finding {fid!r}')

    b_out = out.get('backward') or {}
    b_goals = b_out.get('goal_findings', {})
    for gkey, exp_val in (spec.get('expected_backward') or {}).items():
        vals = b_goals.get(gkey, [])
        if not exists(exp_val):
            if vals:
                failures.append(f'{prefix}backward {gkey} expected empty, got {vals}')
        else:
            top = vals[0]['value'] if vals else None
            if top != exp_val:
                failures.append(f'{prefix}backward {gkey}={top!r}, expected {exp_val!r}')
    for gkey, bounds in (spec.get('expected_backward_cf') or {}).items():
        lo, hi = bounds
        vals = b_goals.get(gkey, [])
        cf = float(vals[0]['cf']) if vals else None
        if not exists(cf) or not (lo <= cf <= hi):
            failures.append(f'{prefix}backward {gkey} cf={cf!r}, expected in [{lo}, {hi}]')

    r_out = out.get('reactive') or {}
    alerts_set = set(r_out.get('alerts', ()))
    outputs = r_out.get('outputs', {})
    derived_facts = r_out.get('derived_facts', {})

    if exists(spec.get('exact_alerts')):
        exp_a = set(spec['exact_alerts'])
        if alerts_set != exp_a:
            failures.append(f'{prefix}alerts={sorted(alerts_set)}, expected exact {sorted(exp_a)}')
    for al in spec.get('must_alert') or ():
        if al not in alerts_set:
            failures.append(f'{prefix}missing expected alert {al!r} (got {sorted(alerts_set)})')
    for al in spec.get('must_not_alert') or ():
        if al in alerts_set:
            failures.append(f'{prefix}unexpected alert {al!r}')

    for oname, exp in (spec.get('expected_outputs') or {}).items():
        if not exists(exp):
            if oname in outputs:
                failures.append(f'{prefix}output {oname!r} expected absent, got {outputs[oname]}')
        elif oname not in outputs:
            failures.append(f'{prefix}missing expected output {oname!r}')
        else:
            got_val = outputs[oname]['value']
            if isinstance(exp, dict) and 'approx' in exp:
                tol = float(exp.get('tol', APPROX_DEFAULT_TOL))
                if not isinstance(got_val, (int, float)) or abs(float(got_val) - float(exp['approx'])) > tol:
                    failures.append(f'{prefix}output {oname!r}={got_val!r}, expected {exp["approx"]} ± {tol}')
            elif isinstance(exp, (int, float)) and not isinstance(exp, bool):
                if not isinstance(got_val, (int, float)) or abs(float(got_val) - float(exp)) > APPROX_DEFAULT_TOL:
                    failures.append(f'{prefix}output {oname!r}={got_val!r}, expected {exp!r}')
            elif got_val != exp:
                failures.append(f'{prefix}output {oname!r}={got_val!r}, expected {exp!r}')

    for fk in spec.get('must_derive_facts') or ():
        if fk not in derived_facts:
            failures.append(f'{prefix}missing expected derived fact {fk!r}')
    for fk in spec.get('must_not_derive_facts') or ():
        if fk in derived_facts:
            failures.append(f'{prefix}unexpected derived fact {fk!r}')

    if spec.get('forbid_same_salience_conflicts', True):
        for c in r_out.get('output_conflicts', ()):
            if c.get('same_salience'):
                failures.append(f'{prefix}same-salience output conflict on {c["output"]!r}: {c["winner_rule_id"]} vs {c["overridden_rule_id"]}')
        for c in r_out.get('fact_conflicts', ()):
            if c.get('same_salience'):
                failures.append(f'{prefix}same-salience fact conflict on {c["fact"]!r}: {c["winner_rule_id"]} vs {c["overridden_rule_id"]}')

    for rid in spec.get('must_fire_rules') or ():
        if rid not in fired_bare:
            failures.append(f'{prefix}expected rule {rid!r} did not fire')
    for rid in spec.get('must_not_fire_rules') or ():
        if rid in fired_bare:
            failures.append(f'{prefix}forbidden rule {rid!r} fired')

    return failures

def evaluate_verification_case(engine: ExpertEngine, case: VerificationCase) -> CaseResult:
    try:
        if case.steps:
            sess = engine.start_session(
                session_id = case.case_id,
                persist_diagnoses = case.persist_diagnoses,
                backward_goals = case.backward_goals,
                config = case.config,
                measurement_units = case.measurement_units,
            )
            step_failures: list[str] = []
            fired_full: list[str] = []
            out: dict[str, Any] = {}
            for s_idx, st in enumerate(case.steps):
                out = sess.update(
                    calculators = st.get('calculators', case.calculators if s_idx == 0 else None),
                    backward_facts = st.get('backward_facts'),
                    retract_backward_facts = st.get('retract_backward_facts') or (),
                    backward_goals = st.get('backward_goals'),
                    present = st.get('present') or (),
                    absent = st.get('absent') or (),
                    retract_findings = st.get('retract_findings') or (),
                    present_cfs = st.get('present_cfs'),
                    measurements = st.get('measurements'),
                    retract_measurements = st.get('retract_measurements') or (),
                    measurement_units = st.get('measurement_units'),
                    series = st.get('series'),
                    retract_series = st.get('retract_series') or (),
                    events = st.get('events'),
                    retract_events = st.get('retract_events') or (),
                    now = st.get('now'),
                    reactive_facts = st.get('reactive_facts'),
                    retract_reactive_facts = st.get('retract_reactive_facts') or (),
                    resolve_diagnoses = st.get('resolve_diagnoses') or (),
                    config = st.get('config'),
                )
                step_fired = _collect_fired_rules(out)
                for rid in step_fired:
                    if rid not in fired_full:
                        fired_full.append(rid)
                step_failures.extend(_check_case_assertions(
                    out,
                    step_fired,
                    st,
                    prefix = f'[step {s_idx}] ',
                    is_longitudinal = True,
                ))
            failures = step_failures + _check_case_assertions(
                out,
                fired_full,
                case.to_dict(),
                is_longitudinal = True,
            )
            return CaseResult(
                case_id = case.case_id,
                tier = case.tier,
                passed = len(failures) == 0,
                failures = failures,
                fired_rules = fired_full,
                guideline_quote = case.guideline_quote,
                output = out,
            )

        out = engine.run(
            calculators = case.calculators,
            backward_facts = case.backward_facts,
            backward_goals = case.backward_goals,
            present = case.present,
            absent = case.absent,
            present_cfs = case.present_cfs,
            measurements = case.measurements,
            measurement_units = case.measurement_units,
            series = case.series,
            events = case.events,
            now = case.now,
            reactive_facts = case.reactive_facts,
            config = case.config,
        )
    except Exception as err:
        return CaseResult(
            case_id = case.case_id,
            tier = case.tier,
            passed = False,
            failures = [f'execution raised {type(err).__name__}: {err}'],
            guideline_quote = case.guideline_quote,
        )

    fired_full = _collect_fired_rules(out)
    failures = _check_case_assertions(out, fired_full, case.to_dict(), is_longitudinal = False)
    return CaseResult(
        case_id = case.case_id,
        tier = case.tier,
        passed = len(failures) == 0,
        failures = failures,
        fired_rules = fired_full,
        guideline_quote = case.guideline_quote,
        output = out,
    )

def run_property_checks(
    engine: ExpertEngine,
    *,
    boundary_eps: float = BOUNDARY_EPS,
) -> list[CaseResult]:
    results: list[CaseResult] = []

    # 1. TMS assert -> retract rollback invariance on reactive guard facts
    if exists(engine.reactive):
        spec = engine.reactive.spec
        guard_keys: list[str] = []
        for r in spec.get('rules', []):
            for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
                op = str(c.get('op', 'present')).lower()
                if op == 'ncc':
                    for k in c.get('keys', ()):
                        if k not in guard_keys:
                            guard_keys.append(k)
                elif op in ('present', 'not_present', 'absent', 'neg', 'eq', '=='):
                    k = c['key']
                    if k not in guard_keys:
                        guard_keys.append(k)

        tms_failures: list[str] = []
        fired_seen: set[str] = set()
        for gk in guard_keys:
            engine.reactive.reset()
            base = engine.reactive.update(assert_facts = [])
            s_on = engine.reactive.assert_fact(gk)
            for rid in s_on.get('active_rules', ()):
                fired_seen.add(f'reactive:{rid}')
            s_off = engine.reactive.retract_fact(gk)
            for field_name in ('facts', 'derived_facts', 'active_rules', 'alerts', 'outputs'):
                if s_off[field_name] != base[field_name]:
                    tms_failures.append(f'TMS rollback mismatch on {gk!r}.{field_name}: got {s_off[field_name]} != base {base[field_name]}')
                    break
        engine.reactive.reset()
        results.append(CaseResult(
            case_id = 'prop:tms_rollback_invariance',
            tier = 'property',
            passed = len(tms_failures) == 0,
            failures = tms_failures,
            fired_rules = sorted(fired_seen),
        ))

        # 1b. TMS measurement set -> retract rollback invariance
        meas_probes: dict[str, float] = {}
        for r in spec.get('rules', []):
            for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
                op = str(c.get('op', 'present')).lower()
                if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=') and isinstance(c.get('value'), (int, float)):
                    meas_probes.setdefault(c['key'], float(c['value']))
        for b in spec.get('binds', []):
            for dep in _extract_math_deps(b):
                meas_probes.setdefault(dep, 10.0)
        if meas_probes:
            m_failures: list[str] = []
            m_fired: set[str] = set()
            for mk, probe in sorted(meas_probes.items()):
                engine.reactive.reset()
                base = engine.reactive.update(assert_facts = [])
                s_on = engine.reactive.set_measurements({mk: probe})
                for rid in s_on.get('active_rules', ()):
                    m_fired.add(f'reactive:{rid}')
                s_off = engine.reactive.retract_measurement(mk)
                for field_name in ('facts', 'derived_facts', 'derived_measurements', 'active_rules', 'alerts', 'outputs'):
                    if s_off[field_name] != base[field_name]:
                        m_failures.append(f'TMS measurement retract mismatch on {mk!r}.{field_name}: got {s_off[field_name]} != base {base[field_name]}')
                        break
            engine.reactive.reset()
            results.append(CaseResult(
                case_id = 'prop:tms_measurement_retract_invariance',
                tier = 'property',
                passed = len(m_failures) == 0,
                failures = m_failures,
                fired_rules = sorted(m_fired),
            ))

    # 2. Numeric threshold boundary sweep (v - eps, v, v + eps) crash/NaN-freeness
    thresholds: dict[str, set[float]] = {}
    if exists(engine.hypotheses):
        for r in engine.hypotheses.kb.get('rules', []):
            for c in (*(r.get('conditions') or ()), *(r.get('any_conditions') or ())):
                op = str(c.get('op', 'present')).lower()
                if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=') and isinstance(c.get('value'), (int, float)):
                    thresholds.setdefault(c['finding_id'], set()).add(float(c['value']))
    if exists(engine.reactive):
        for r in engine.reactive.spec.get('rules', []):
            for c in (*r.get('conditions', []), *r.get('any_conditions', [])):
                op = str(c.get('op', 'present')).lower()
                if op in ('gt', '>', 'gte', '>=', 'lt', '<', 'lte', '<=') and isinstance(c.get('value'), (int, float)):
                    thresholds.setdefault(c['key'], set()).add(float(c['value']))

    if thresholds:
        sweep_failures: list[str] = []
        fired_seen = set()
        for mkey, vals in sorted(thresholds.items()):
            for thr in sorted(vals):
                for probe in (thr - boundary_eps, thr, thr + boundary_eps):
                    try:
                        out = engine.run(measurements = {mkey: probe})
                        fired_seen.update(_collect_fired_rules(out))
                    except Exception as err:
                        sweep_failures.append(f'boundary probe {mkey}={probe} raised {type(err).__name__}: {err}')
        results.append(CaseResult(
            case_id = 'prop:numeric_boundary_sweep',
            tier = 'property',
            passed = len(sweep_failures) == 0,
            failures = sweep_failures,
            fired_rules = sorted(fired_seen),
        ))

    return results

# verification suite io & gate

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
        p.write_text(yaml.safe_dump(payload, sort_keys = False), encoding = 'utf-8')
    else:
        p.write_text(json.dumps(payload, indent = 2), encoding = 'utf-8')

def verify_expert_kb(
    engine: ExpertEngine,
    *,
    golden_cases: list[VerificationCase] | str | Path | None = None,
    adversarial_cases: list[VerificationCase] | str | Path | None = None,
    run_properties: bool = True,
    require_provenance: bool = False,
    check_calibration: bool = True,
) -> VerificationReport:
    audit = audit_expert_kb(
        engine,
        require_provenance = require_provenance,
        check_calibration = check_calibration,
    )

    prop_res = run_property_checks(engine) if run_properties else []

    adv_list = (
        load_verification_suite(adversarial_cases) if isinstance(adversarial_cases, (str, Path))
        else list(default(adversarial_cases, ()))
    )
    gold_list = (
        load_verification_suite(golden_cases) if isinstance(golden_cases, (str, Path))
        else list(default(golden_cases, ()))
    )

    adv_res = [evaluate_verification_case(engine, c) for c in adv_list]
    gold_res = [evaluate_verification_case(engine, c) for c in gold_list]

    all_rules = set(audit.stats.get('all_rule_ids', ()))
    fired_rules: set[str] = set()
    for bucket in (prop_res, adv_res, gold_res):
        for r in bucket:
            fired_rules.update(r.fired_rules)
    uncovered = sorted(all_rules - fired_rules)
    total_r = len(all_rules)
    rule_coverage = dict(
        total_rules = total_r,
        fired_count = len(all_rules & fired_rules),
        uncovered_rules = uncovered,
        coverage_pct = round(100. * len(all_rules & fired_rules) / total_r, 1) if total_r else 100.,
    )

    any_failed = (
        (not audit.ok)
        or any(not r.passed for r in prop_res)
        or any(not r.passed for r in adv_res)
        or any(not r.passed for r in gold_res)
    )
    if any_failed:
        status = 'failed'
    elif gold_res:
        status = 'golden_verified'
    elif adv_res or prop_res:
        status = 'self_consistent_only'
    else:
        status = 'unverified'

    return VerificationReport(
        epistemic_status = status,
        static_audit = audit,
        property_results = prop_res,
        adversarial_results = adv_res,
        golden_results = gold_res,
        rule_coverage = rule_coverage,
        provenance_coverage = audit.stats.get('provenance', {}),
    )
