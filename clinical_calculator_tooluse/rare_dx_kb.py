import copy
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable
import xml.etree.ElementTree as ET

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, default, engine_backend_cache_key, exists, load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import KB_DIR, _download_file, _fetch_bytes

# constants

DEFAULT_RARE_DX_KB_PATH = KB_DIR / 'rare_dx_orphanet_hpo.json.gz'
LOINC_LAB_HPO_SPECS_PATH = KB_DIR / 'loinc_lab_hpo_specs.yml'

ORPHADATA_PRODUCT4_URL = 'https://www.orphadata.com/data/xml/en_product4.xml'
HPO_JSON_URL = 'https://purl.obolibrary.org/obo/hp.json'
LOINC2HPO_TSV_URL = 'https://raw.githubusercontent.com/TheJacksonLaboratory/loinc2hpoAnnotation/master/loinc2hpo-annotations.tsv'

DEFAULT_HTTP_TIMEOUT = 120.
DEFAULT_TSV_TIMEOUT = 60.

_RARE_DX_SPEC_DEFAULTS: dict[str, Any] = load_kb(LOINC_LAB_HPO_SPECS_PATH) if LOINC_LAB_HPO_SPECS_PATH.exists() else {}
_ORPHA_FREQ_MAP: dict[str, int] = {
    str(k).lower(): int(v) for k, v in (_RARE_DX_SPEC_DEFAULTS.get('orphadata_frequency_map') or {}).items()
}
_DEFAULT_COMPILER_CFG: dict[str, Any] = copy.deepcopy(_RARE_DX_SPEC_DEFAULTS.get('compiler') or {})

# helpers

def _hpo_to_fid(hpo_id: str) -> str:
    clean = hpo_id.strip().upper()
    if clean.startswith('HP_'):
        clean = 'HP:' + clean.removeprefix('HP_')
    return clean.lower().replace(':', '_')

def _fid_to_hpo(fid: str) -> str:
    clean = fid.strip().lower()
    return f'HP:{clean.removeprefix("hp_")}' if clean.startswith('hp_') else fid.upper()

def _obo_uri_to_hpo(uri: str) -> str:
    if 'HP_' in uri:
        tail = uri.rsplit('HP_', 1)[1]
        if tail.isdigit():
            return f'HP:{tail}'
    return ''

def _read_text_source(source: str | Path | bytes, *, inline_prefix: tuple[str, ...] = ()) -> str:
    if isinstance(source, bytes):
        return source.decode('utf-8', errors = 'replace')
    if isinstance(source, Path):
        return source.read_text(encoding = 'utf-8', errors = 'replace')
    if inline_prefix and source.lstrip().startswith(inline_prefix):
        return source
    if not inline_prefix and '\t' in source.split('\n', 1)[0]:
        return source
    return Path(source).read_text(encoding = 'utf-8', errors = 'replace')

def _normalized_ic(df: int, n_disorders: int) -> float:
    if n_disorders <= 1:
        return 1.0
    bounded_df = max(1, min(df, n_disorders))
    return math.log(n_disorders / bounded_df) / math.log(n_disorders)

def _tier_from_norm_ic(norm_ic: float, tiers: Iterable[tuple[float, int]], default_val: int = 1) -> int:
    return next((int(val) for threshold, val in tiers if norm_ic >= float(threshold)), default_val)

def _resolve_compiler_cfg(lab_doc: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(_DEFAULT_COMPILER_CFG)
    overrides = lab_doc.get('compiler') or {}
    for key, val in overrides.items():
        if key == 'infer_config' and isinstance(val, dict):
            cfg.setdefault('infer_config', {}).update(val)
        else:
            cfg[key] = val
    for tier_key in ('evoking_norm_ic_tiers', 'import_norm_ic_tiers'):
        cfg[tier_key] = tuple((float(thr), int(tier)) for thr, tier in (cfg.get(tier_key) or ()))
    return cfg

# data containers & parsers

@dataclass
class OrphadataAssociation:
    hpo_id: str
    hpo_term: str
    frequency: int  # 0 = Excluded, 1..5 = Very rare..Always present
    criteria: str = ''

@dataclass
class OrphadataDisorder:
    orpha_code: str
    slug: str
    name: str
    disorder_type: str
    associations: list[OrphadataAssociation] = field(default_factory = list)

@dataclass
class OrphadataHPOData:
    version: str = 'orphanet'
    disorders: dict[str, OrphadataDisorder] = field(default_factory = dict)
    hpo_terms: dict[str, str] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            disorders = len(self.disorders),
            unique_hpos = len(self.hpo_terms),
            total_associations = sum(len(d.associations) for d in self.disorders.values()),
            excluded_associations = sum(
                1 for d in self.disorders.values() for a in d.associations if a.frequency == 0
            ),
        )

@dataclass
class HPOOntologyData:
    version: str = 'hpo'
    labels: dict[str, str] = field(default_factory = dict)
    synonyms: dict[str, list[str]] = field(default_factory = dict)
    parents: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))

def download_orphadata_product4(
    dest_path: str | Path,
    *,
    url: str = ORPHADATA_PRODUCT4_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_hpo_json(
    dest_path: str | Path,
    *,
    url: str = HPO_JSON_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_loinc2hpo_tsv(
    dest_path: str | Path,
    *,
    url: str = LOINC2HPO_TSV_URL,
    timeout: float = DEFAULT_TSV_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def parse_orphadata_product4_xml(source: str | Path | bytes) -> OrphadataHPOData:
    root = ET.fromstring(_read_text_source(source, inline_prefix = ('<',)).encode('utf-8'))
    version = str(root.attrib.get('version') or root.attrib.get('date') or 'orphanet').strip()
    out = OrphadataHPOData(version = version)
    used_slugs: set[str] = set()

    disorder_nodes = root.findall('.//DisorderList/Disorder') or root.findall('.//HPODisorderSetStatus/Disorder')
    for idx, dnode in enumerate(disorder_nodes):
        name = (dnode.findtext('Name') or '').strip()
        if not name:
            continue
        raw_code = (dnode.findtext('OrphaCode') or dnode.attrib.get('id') or str(idx)).strip().lstrip(':')
        dtype = (dnode.findtext('DisorderType/Name') or 'Disease').strip()

        base_slug = slugify_label(name) or f'orpha_{raw_code}'
        dslug = base_slug if base_slug not in used_slugs else f'{base_slug}_{raw_code}'
        used_slugs.add(dslug)

        assoc_nodes = dnode.findall('.//HpoDisorderAssociation') or dnode.findall('.//HPODisorderAssociation')
        best_by_hpo: dict[str, OrphadataAssociation] = {}
        for anode in assoc_nodes:
            hpo_id = (anode.findtext('.//HpoId') or anode.findtext('.//HPOId') or '').strip().upper()
            hpo_term = (anode.findtext('.//HpoTerm') or anode.findtext('.//HPOTerm') or '').strip()
            if not hpo_id.startswith('HP:'):
                continue

            freq_text = (
                anode.findtext('.//HpoFrequency/Name') or anode.findtext('.//HPOFrequency/Name') or ''
            ).strip().lower()
            freq = _ORPHA_FREQ_MAP.get(freq_text, _DEFAULT_COMPILER_CFG['default_frequency'])

            crit_texts = [
                (c.text or '').strip().lower()
                for c in (anode.findall('.//HpoCriteriaList//Name') or anode.findall('.//DiagnosticCriteria/Name'))
                if (c.text or '').strip()
            ]
            crit = (
                'Pathognomonic sign' if any('pathognomonic' in c for c in crit_texts)
                else ('Diagnostic criterion' if any('diagnostic' in c for c in crit_texts) else '')
            )

            out.hpo_terms.setdefault(hpo_id, hpo_term or hpo_id)
            prev = best_by_hpo.get(hpo_id)
            if not exists(prev) or freq > prev.frequency or (crit and not prev.criteria):
                best_by_hpo[hpo_id] = OrphadataAssociation(
                    hpo_id = hpo_id, hpo_term = hpo_term or hpo_id, frequency = freq, criteria = crit,
                )

        if best_by_hpo:
            out.disorders[dslug] = OrphadataDisorder(
                orpha_code = raw_code,
                slug = dslug,
                name = name,
                disorder_type = dtype,
                associations = list(best_by_hpo.values()),
            )

    return out

def parse_hpo_json(source: str | Path | bytes | dict[str, Any]) -> HPOOntologyData:
    payload = source if isinstance(source, dict) else json.loads(_read_text_source(source, inline_prefix = ('{',)))
    graphs = payload.get('graphs') or []
    graph = graphs[0] if graphs else {}
    ver_raw = str((graph.get('meta') or {}).get('version') or 'hpo')
    m_ver = re.search(r'(\d{4}-\d{2}-\d{2})', ver_raw)
    out = HPOOntologyData(version = m_ver.group(1) if exists(m_ver) else ver_raw)

    for node in graph.get('nodes') or ():
        hid = _obo_uri_to_hpo(str(node.get('id') or ''))
        if not hid:
            continue
        lbl = str(node.get('lbl') or '').strip()
        if lbl:
            out.labels[hid] = lbl
        exact_syns = [
            str(s.get('val') or '').strip()
            for s in ((node.get('meta') or {}).get('synonyms') or ())
            if isinstance(s, dict) and s.get('pred') == 'hasExactSynonym' and s.get('val')
        ]
        if exact_syns:
            out.synonyms[hid] = exact_syns

    for edge in graph.get('edges') or ():
        if edge.get('pred') != 'is_a':
            continue
        sub = _obo_uri_to_hpo(str(edge.get('sub') or ''))
        obj = _obo_uri_to_hpo(str(edge.get('obj') or ''))
        if sub and obj and sub != obj:
            out.parents[sub].add(obj)

    return out

def parse_loinc2hpo_tsv(
    source: str | Path | bytes,
    *,
    valid_hpo_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, str]:
    text = _read_text_source(source)
    mapping: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(text), delimiter = '\t'):
        loinc = (row.get('loincId') or '').strip()
        outcome = (row.get('outcome') or '').strip().upper()
        hpo_id = (row.get('hpoTermId') or '').strip().upper()
        if not loinc or outcome not in ('H', 'L', 'POS', 'NEG') or not hpo_id.startswith('HP:'):
            continue
        if exists(valid_hpo_ids) and hpo_id not in valid_hpo_ids:
            continue
        mapping.setdefault(f'{loinc}:{outcome}', _hpo_to_fid(hpo_id))
    return mapping

# INTERNIST-1 compiler

def _ic_evoking_strength(
    df: int, n_disorders: int, freq: int, criteria: str, cfg: dict[str, Any],
) -> int:
    max_tier = int(cfg['max_tier'])
    if criteria == 'Pathognomonic sign':
        return max_tier

    norm_ic = _normalized_ic(df, n_disorders)
    base = _tier_from_norm_ic(norm_ic, cfg['evoking_norm_ic_tiers'])

    if criteria == 'Diagnostic criterion':
        if base >= int(cfg['diagnostic_criterion_min_base']) and freq >= int(cfg['diagnostic_criterion_min_freq']):
            return min(int(cfg['diagnostic_criterion_cap']), base + 1)
        return base
    if freq <= int(cfg['freq_evoking_cap_threshold']):
        return min(base, freq + 1)
    if freq == max_tier and norm_ic >= float(cfg['obligate_boost_norm_ic']):
        return max_tier
    return base

def _ic_import_level(df: int, n_disorders: int, cfg: dict[str, Any]) -> int:
    return _tier_from_norm_ic(_normalized_ic(df, n_disorders), cfg['import_norm_ic_tiers'])

def _compute_propagated_hpo_stats(
    disorders: dict[str, OrphadataDisorder],
    hpo_ontology: HPOOntologyData | None,
    all_used_hpos: set[str],
    *,
    min_implies_depth: int,
    max_parent_df_frac: float,
    min_parent_df_floor: int,
) -> tuple[Counter[str], dict[str, list[str]], int]:
    anc_cache: dict[str, set[str]] = {}
    depth_cache: dict[str, int] = {'HP:0000001': 0, 'HP:0000118': 1}

    def ancestors(term: str) -> set[str]:
        if term in anc_cache:
            return anc_cache[term]
        seen: set[str] = set()
        if exists(hpo_ontology):
            stack = list(hpo_ontology.parents.get(term, ()))
            while stack:
                parent = stack.pop()
                if parent not in seen and parent != term:
                    seen.add(parent)
                    stack.extend(hpo_ontology.parents.get(parent, ()))
        anc_cache[term] = seen
        return seen

    def hpo_depth(term: str) -> int:
        if term in depth_cache:
            return depth_cache[term]
        if not exists(hpo_ontology) or not hpo_ontology.parents.get(term):
            depth_cache[term] = min_implies_depth
            return min_implies_depth
        depth_cache[term] = min_implies_depth  # guard against ontology cycles
        depth_cache[term] = 1 + min(hpo_depth(p) for p in hpo_ontology.parents[term])
        return depth_cache[term]

    prop_df: Counter[str] = Counter()
    for dis in disorders.values():
        covered: set[str] = set()
        for assoc in dis.associations:
            if assoc.frequency > 0:
                covered.add(assoc.hpo_id)
                covered.update(ancestors(assoc.hpo_id))
        for term in covered:
            prop_df[term] += 1

    max_parent_df = max(min_parent_df_floor, int(max(1, len(disorders)) * max_parent_df_frac))
    implies_map: dict[str, list[str]] = {}
    implies_count = 0
    if exists(hpo_ontology):
        for child in sorted(all_used_hpos):
            parents = sorted(
                _hpo_to_fid(p)
                for p in hpo_ontology.parents.get(child, ())
                if p != child and p in all_used_hpos and hpo_depth(p) >= min_implies_depth and 0 < prop_df.get(p, 0) <= max_parent_df
            )
            if parents:
                implies_map[_hpo_to_fid(child)] = parents
                implies_count += len(parents)

    return prop_df, implies_map, implies_count

def _compile_lab_to_hpo_rules(
    lab_doc: dict[str, Any],
    findings: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    lab_bounds: dict[str, dict[str, float]] = defaultdict(dict)
    rule_cf = float(cfg['lab_rule_cf'])
    finding_cost = int(cfg['default_finding_cost'])

    for spec in (lab_doc.get('lab_to_hpo_rules') or ()):
        hpo_id = str(spec.get('hpo_id') or '').strip().upper()
        fid = _hpo_to_fid(hpo_id)
        if fid not in findings:
            continue
        meas_key = str(spec['measurement'])
        op_str = str(spec['op']).lower()
        thr_val = float(spec['value'])
        if op_str in ('lt', '<', 'lte', '<='):
            lab_bounds[meas_key]['lo'] = thr_val
        elif op_str in ('gt', '>', 'gte', '>='):
            lab_bounds[meas_key]['hi'] = thr_val

        rules.append(dict(
            id = str(spec['id']),
            name = f"{meas_key} {op_str} {thr_val} -> {findings[fid]['name']}",
            conditions = [dict(finding_id = meas_key, op = op_str, value = thr_val)],
            derive_finding = fid,
            cf = rule_cf,
            citation = str(spec.get('citation', f'LOINC2HPO ({hpo_id})')),
            quote = str(spec.get('quote', f'Numeric measurement derives {hpo_id}.')),
        ))

    for meas_key, bounds in sorted(lab_bounds.items()):
        if 'lo' in bounds and 'hi' in bounds and bounds['lo'] < bounds['hi']:
            lo_v, hi_v = bounds['lo'], bounds['hi']
            nfid = f'lab_normal_{meas_key}'
            findings[nfid] = dict(
                name = f'{meas_key} within reference interval ({lo_v}-{hi_v})',
                import_level = 1,
                cost = finding_cost,
                derived_only = True,
                predisposing = True,
            )
            rules.append(dict(
                id = f'LAB_HPO_NORMAL_{meas_key.upper()}',
                name = f'{meas_key} in normal reference band ({lo_v}..{hi_v})',
                conditions = [
                    dict(finding_id = meas_key, op = 'gte', value = lo_v),
                    dict(finding_id = meas_key, op = 'lte', value = hi_v),
                ],
                derive_finding = nfid,
                cf = rule_cf,
                citation = f'Clinical Chemistry Reference Band ({lo_v} <= {meas_key} <= {hi_v})',
                quote = f'{meas_key} between {lo_v} and {hi_v} is within normal limits (no abnormal HPO lab phenotype).',
            ))

    return rules

def compile_rare_dx_kb(
    orphadata: OrphadataHPOData,
    *,
    hpo_ontology: HPOOntologyData | None = None,
    loinc2hpo: dict[str, str] | None = None,
    lab_specs: dict[str, Any] | str | Path | None = None,
    disorder_filter: Iterable[str] | None = None,
    max_implies_parent_df_frac: float | None = None,
    include_excluded_rules: bool = True,
    include_lab_rules: bool = True,
) -> dict[str, Any]:
    if not exists(lab_specs):
        lab_doc = load_kb(LOINC_LAB_HPO_SPECS_PATH) if LOINC_LAB_HPO_SPECS_PATH.exists() else {}
    elif isinstance(lab_specs, (str, Path)):
        lab_doc = load_kb(lab_specs)
    else:
        lab_doc = copy.deepcopy(lab_specs)

    cfg = _resolve_compiler_cfg(lab_doc)
    parent_df_frac = float(default(max_implies_parent_df_frac, cfg['max_implies_parent_df_frac']))
    finding_cost = int(cfg['default_finding_cost'])
    excl_cf = float(cfg['excluded_rule_cf'])

    wanted = {slugify_label(d) for d in disorder_filter if slugify_label(d)} if exists(disorder_filter) else None
    selected = {
        slug: dis for slug, dis in sorted(orphadata.disorders.items())
        if not exists(wanted) or slug in wanted or dis.orpha_code in wanted
    }
    n_dis = max(1, len(selected))

    hpo_df: Counter[str] = Counter()
    all_used_hpos: set[str] = set()
    for dis in selected.values():
        for assoc in dis.associations:
            all_used_hpos.add(assoc.hpo_id)
            if assoc.frequency > 0:
                hpo_df[assoc.hpo_id] += 1

    prop_df, implies_map, implies_count = _compute_propagated_hpo_stats(
        selected, hpo_ontology, all_used_hpos,
        min_implies_depth = int(cfg['min_implies_depth']),
        max_parent_df_frac = parent_df_frac,
        min_parent_df_floor = int(cfg['min_parent_df_floor']),
    )

    findings: dict[str, dict[str, Any]] = {}
    label_to_fid: dict[str, str] = {}
    for hpo_id in sorted(all_used_hpos):
        fid = _hpo_to_fid(hpo_id)
        name = (hpo_ontology.labels.get(hpo_id) if exists(hpo_ontology) else None) or orphadata.hpo_terms.get(hpo_id, hpo_id)
        eff_df = max(1, prop_df.get(hpo_id, hpo_df.get(hpo_id, 1)))
        f_entry: dict[str, Any] = dict(name = name, import_level = _ic_import_level(eff_df, n_dis, cfg), cost = finding_cost)
        if fid in implies_map:
            f_entry['implies'] = implies_map[fid]
        findings[fid] = f_entry

        label_to_fid[slugify_label(name)] = fid
        label_to_fid[fid] = fid
        if exists(hpo_ontology):
            for syn in hpo_ontology.synonyms.get(hpo_id, ()):
                sslug = slugify_label(syn)
                if sslug:
                    label_to_fid.setdefault(sslug, fid)

    hypotheses: dict[str, dict[str, Any]] = {}
    rules: list[dict[str, Any]] = []
    excl_rule_count = 0

    for dslug, dis in sorted(selected.items()):
        profile: list[dict[str, Any]] = []
        for assoc in sorted(dis.associations, key = lambda a: a.hpo_id):
            fid = _hpo_to_fid(assoc.hpo_id)
            if assoc.frequency == 0:
                if include_excluded_rules:
                    excl_rule_count += 1
                    rules.append(dict(
                        id = f'ORPHA_EXCL_{dis.orpha_code}_{fid}',
                        name = f'Exclude {dis.name} on {assoc.hpo_term}',
                        conditions = [dict(finding_id = fid, op = 'present')],
                        target_hypothesis_id = dslug,
                        cf = excl_cf,
                        citation = f'Orphadata Product 4 ({orphadata.version}, ORPHA:{dis.orpha_code})',
                        quote = f'{assoc.hpo_term} ({assoc.hpo_id}) is annotated as Excluded (0%) in {dis.name}.',
                    ))
                continue

            eff_df = max(1, prop_df.get(assoc.hpo_id, hpo_df.get(assoc.hpo_id, 1)))
            profile.append(dict(
                finding_id = fid,
                evoking = _ic_evoking_strength(eff_df, n_dis, assoc.frequency, assoc.criteria, cfg),
                frequency = assoc.frequency,
            ))

        if profile:
            hypotheses[dslug] = dict(
                name = f'{dis.name} (ORPHA:{dis.orpha_code})',
                category = slugify_label(dis.disorder_type) or 'rare_disease',
                profile = profile,
            )

    lab_rules = _compile_lab_to_hpo_rules(lab_doc, findings, cfg) if include_lab_rules else []
    rules.extend(lab_rules)

    kept_loinc = {k: fid for k, fid in (loinc2hpo or {}).items() if fid in findings}
    hpo_ver = hpo_ontology.version if exists(hpo_ontology) else 'none'
    hyp_kb = dict(
        name = f'Public Orphadata + HPO + LOINC2HPO Rare Disease Differential KB ({orphadata.version})',
        version = f'orpha-{orphadata.version}+hpo-{hpo_ver}',
        config = dict(cfg['infer_config']),
        findings = findings,
        hypotheses = hypotheses,
        rules = rules,
    )

    return dict(
        name = hyp_kb['name'],
        version = hyp_kb['version'],
        source = dict(
            database = 'Orphadata Product 4 (Orphanet Rare Diseases + HPO Frequencies) + HPO DAG + LOINC2HPO',
            authority = 'Orphanet / INSERM (CC BY 4.0) + Monarch/HPO (Open) + JAX LOINC2HPO (BSD-3)',
            urls = dict(orphadata = ORPHADATA_PRODUCT4_URL, hpo = HPO_JSON_URL, loinc2hpo = LOINC2HPO_TSV_URL),
            release = hyp_kb['version'],
        ),
        provenance = dict(
            stats = dict(
                disorders = len(hypotheses),
                findings = len(findings),
                hpo_implies_edges = implies_count,
                excluded_rules = excl_rule_count,
                lab_to_hpo_rules = len(lab_rules),
                loinc2hpo_mappings = len(kept_loinc),
                label_synonyms = len(label_to_fid),
            ),
            label_to_fid = label_to_fid,
            loinc_to_fid = kept_loinc,
        ),
        hypotheses = hyp_kb,
    )

def build_and_save_rare_dx_kb(
    output_path: str | Path = DEFAULT_RARE_DX_KB_PATH,
    *,
    orphadata_path: str | Path | None = None,
    hpo_json_path: str | Path | None = None,
    loinc2hpo_path: str | Path | None = None,
    lab_specs_path: str | Path = LOINC_LAB_HPO_SPECS_PATH,
    disorder_filter: Iterable[str] | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> dict[str, Any]:
    orpha_data = parse_orphadata_product4_xml(
        Path(orphadata_path) if exists(orphadata_path) else _fetch_bytes(ORPHADATA_PRODUCT4_URL, timeout)
    )
    hpo_data = parse_hpo_json(
        Path(hpo_json_path) if exists(hpo_json_path) else _fetch_bytes(HPO_JSON_URL, timeout)
    )
    l2h_map = parse_loinc2hpo_tsv(
        Path(loinc2hpo_path) if exists(loinc2hpo_path) else _fetch_bytes(LOINC2HPO_TSV_URL, timeout),
        valid_hpo_ids = set(orpha_data.hpo_terms),
    )

    kb = compile_rare_dx_kb(
        orpha_data, hpo_ontology = hpo_data, loinc2hpo = l2h_map,
        lab_specs = lab_specs_path, disorder_filter = disorder_filter,
    )
    save_kb(kb, output_path, json_indent = None)
    return kb

# loading & INTERNIST-1 differential diagnosis API

_CACHED_RARE_DX_KB: dict[str, Any] | None = None
_CACHED_RARE_DX_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}

def load_rare_dx_kb(path: str | Path = DEFAULT_RARE_DX_KB_PATH) -> dict[str, Any]:
    global _CACHED_RARE_DX_KB
    kb_path = Path(path)
    if kb_path == DEFAULT_RARE_DX_KB_PATH:
        if not exists(_CACHED_RARE_DX_KB):
            _CACHED_RARE_DX_KB = load_kb(kb_path)
        return copy.deepcopy(_CACHED_RARE_DX_KB)
    return load_kb(kb_path)

def build_rare_dx_engine(path: str | Path = DEFAULT_RARE_DX_KB_PATH, *, backend: Any = None) -> ExpertEngine:
    kb_path = Path(path)
    if kb_path == DEFAULT_RARE_DX_KB_PATH:
        ckey = engine_backend_cache_key(backend)
        if ckey not in _CACHED_RARE_DX_ENGINES:
            _CACHED_RARE_DX_ENGINES[ckey] = ExpertEngine.from_dict(load_rare_dx_kb(kb_path), backend = backend)
        return _CACHED_RARE_DX_ENGINES[ckey]
    return ExpertEngine.from_file(kb_path, backend = backend)

def _resolve_hpo_inputs(
    items: Iterable[str],
    label_to_fid: dict[str, str],
    valid_fids: dict[str, Any] | set[str],
) -> tuple[list[str], list[str]]:
    resolved: list[str] = []
    unresolved: list[str] = []
    for raw in items:
        text = str(raw).strip()
        if not text:
            continue
        fid_cand = _hpo_to_fid(text) if text.upper().startswith(('HP:', 'HP_')) else ''
        if fid_cand in valid_fids:
            resolved.append(fid_cand)
            continue
        mapped = label_to_fid.get(slugify_label(text))
        if exists(mapped) and mapped in valid_fids:
            resolved.append(mapped)
        else:
            unresolved.append(text)
    return list(dict.fromkeys(resolved)), unresolved

def diagnose_rare_disease(
    findings: Iterable[str] = (),
    *,
    absent_findings: Iterable[str] = (),
    loinc_results: dict[str, str] | None = None,
    measurements: dict[str, Any] | None = None,
    patient_profile: dict[str, Any] | None = None,
    top_k: int = 10,
    top_k_questions: int = 5,
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    dx_engine = engine if exists(engine) else build_rare_dx_engine()
    prov = dx_engine.metadata.get('provenance') or {}
    label_to_fid: dict[str, str] = prov.get('label_to_fid') or {}
    loinc_to_fid: dict[str, str] = prov.get('loinc_to_fid') or {}
    valid_fids = dx_engine.hypotheses.kb.get('findings') or {}

    present_fids, unresolved_present = _resolve_hpo_inputs(findings, label_to_fid, valid_fids)
    absent_fids, unresolved_absent = _resolve_hpo_inputs(absent_findings, label_to_fid, valid_fids)

    loinc_mapped: list[dict[str, str]] = []
    for loinc_code, raw_outcome in (loinc_results or {}).items():
        outcome = str(raw_outcome).strip().upper()
        fid = loinc_to_fid.get(f'{str(loinc_code).strip()}:{outcome}')
        if exists(fid) and fid in valid_fids:
            if fid not in present_fids:
                present_fids.append(fid)
            loinc_mapped.append(dict(loinc = str(loinc_code), outcome = outcome, hpo_id = _fid_to_hpo(fid), finding_id = fid))

    out = dx_engine.run(
        present = present_fids,
        absent = absent_fids,
        measurements = measurements,
        patient_profile = patient_profile,
        top_k_questions = top_k_questions,
    )
    hyp_out = out['hypotheses']
    concluded = hyp_out.get('concluded_hypotheses') or []
    active = hyp_out.get('active_hypotheses') or []

    seen_ids: set[str] = set()
    differential: list[dict[str, Any]] = []
    for is_concluded, entries in ((True, concluded), (False, active)):
        for entry in entries:
            if not is_concluded and len(differential) >= top_k:
                break
            hid = entry['hypothesis_id']
            if hid in seen_ids:
                continue
            seen_ids.add(hid)
            differential.append(dict(
                hypothesis_id = hid,
                name = entry['name'],
                concluded = is_concluded,
                total_score = entry['total_score'],
                positive_score = entry['positive_score'],
                explained_findings = entry['explained_findings'],
            ))

    next_questions = [
        dict(
            finding_id = q['finding_id'],
            hpo_id = _fid_to_hpo(q['finding_id']),
            name = q['name'],
            utility = q['utility'],
            target_hypotheses = q['target_hypotheses'],
        )
        for q in (hyp_out.get('next_questions') or ())
    ]

    return dict(
        matched_findings = [dict(finding_id = f, hpo_id = _fid_to_hpo(f)) for f in present_fids],
        loinc_mapped_findings = loinc_mapped,
        derived_findings = [
            dict(finding_id = d['finding_id'], hpo_id = _fid_to_hpo(d['finding_id']), name = d['name'], cf = d['cf'])
            for d in (hyp_out.get('derived_findings') or ())
        ],
        unresolved_findings = unresolved_present + unresolved_absent,
        concluded_diagnoses = [c['hypothesis_id'] for c in concluded],
        top_diagnoses = differential[:top_k],
        questioning_mode = hyp_out.get('questioning_mode', 'DONE'),
        next_questions = next_questions,
        kb_version = dx_engine.metadata.get('version', ''),
    )
