import copy
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import io
import json
from pathlib import Path
import re
from typing import Any, Iterable
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, _iter_keyed, default, engine_backend_cache_key, exists, load_kb, save_kb, slugify_label,
)

# constants & declarative mappings

KB_DIR = Path(__file__).parent / 'kbs'
DEFAULT_ADES_KB_PATH = KB_DIR / 'ades_onsides.json.gz'
DEFAULT_PGX_KB_PATH = KB_DIR / 'pharmacogenomics_cpic.json.gz'
DEFAULT_ORGAN_DOSING_KB_PATH = KB_DIR / 'organ_dosing_fda.json.gz'
ORGAN_DOSING_SPECS_PATH = KB_DIR / 'organ_dosing_fda_specs.yml'

OPENFDA_NDC_ZIP_URL = 'https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip'
ONSIDES_ZIP_URL = 'https://github.com/tatonetti-lab/onsides/releases/download/v3.1.1/onsides-v3.1.1.zip'
CPIC_SQL_GZ_URL = 'https://files.cpicpgx.org/data/database/cpic_db_dump-v1.62.0.sql.gz'
FDA_DILIRANK_XLSX_URL = 'https://www.fda.gov/media/113052/download?attachment'
OPENFDA_LABEL_API_URL = 'https://api.fda.gov/drug/label.json'

SALIENCE_ORGAN_METRIC = 98
SALIENCE_BRAND_BRIDGE = 97
SALIENCE_ORGAN_FALLBACK = 96
SALIENCE_NORM_BRIDGE = 95
SALIENCE_ORGAN_AVOID = 58
SALIENCE_ORGAN_RRT = 55
SALIENCE_PGX_AVOID_STRONG = 54
SALIENCE_ORGAN_DOSE = 53
SALIENCE_PGX_AVOID_MODERATE = 52
SALIENCE_PGX_DOSE_STRONG = 48
SALIENCE_PGX_DOSE_MODERATE = 46
SALIENCE_ORGAN_MONITOR = 45
SALIENCE_ONSIDES_BW = 42
SALIENCE_DILIRANK_BOX = 41
SALIENCE_ONSIDES_WP = 40
SALIENCE_DILIRANK_WP = 39

_CI_CFG = load_kb(KB_DIR / 'contraindications_mappings.yml')
DRUG_SYNONYM_TO_CANONICAL: dict[str, str] = _CI_CFG['drug_synonym_to_canonical']
SUPPLEMENTAL_BRAND_TO_INGREDIENTS: dict[str, list[str]] = _CI_CFG.get('supplemental_brand_to_ingredients', {})
ONSIDES_SYNDROME_SPECS: dict[str, dict[str, Any]] = _CI_CFG.get('onsides_syndrome_specs', {})
ONSIDES_LAB_GATE_DEFS: list[list[Any]] = _CI_CFG.get('onsides_lab_gate_defs', [])
CPIC_PGX_STATE_ALIASES: dict[str, list[str]] = _CI_CFG.get('cpic_pgx_state_aliases', {})
CPIC_CONDITION_TO_PGX: dict[str, list[str]] = _CI_CFG.get('cpic_condition_to_pgx', {})

_NDC_SALT_TOKENS = frozenset({
    'sodium', 'potassium', 'calcium', 'magnesium', 'zinc', 'aluminum', 'lithium', 'iron',
    'hydrochloride', 'dihydrochloride', 'trihydrochloride', 'hcl', 'hydrobromide', 'bromide',
    'chloride', 'fluoride', 'iodide', 'sulfate', 'bisulfate', 'hemisulfate', 'mesylate',
    'besylate', 'tosylate', 'esylate', 'camsylate', 'napsylate', 'edisylate', 'estolate',
    'maleate', 'fumarate', 'hemifumarate', 'tartrate', 'bitartrate', 'citrate', 'acetate',
    'diacetate', 'triacetate', 'phosphate', 'disodium', 'dipotassium', 'monosodium', 'trisodium',
    'succinate', 'oxalate', 'lactate', 'gluconate', 'carbonate', 'bicarbonate', 'nitrate',
    'nitrite', 'oxide', 'hydroxide', 'benzoate', 'salicylate', 'pamoate', 'embonate',
    'propionate', 'dipropionate', 'valerate', 'furoate', 'palmitate', 'stearate', 'oleate',
    'enanthate', 'cypionate', 'decanoate', 'undecanoate', 'acetonide', 'hexacetonide',
    'hydrate', 'monohydrate', 'dihydrate', 'trihydrate', 'tetrahydrate', 'pentahydrate',
    'hexahydrate', 'hemihydrate', 'sesquihydrate', 'anhydrous',
    'etexilate', 'medoxomil', 'cilexetil', 'proxetil', 'axetil', 'pivoxil', 'mofetil',
    'disoproxil', 'alafenamide', 'tromethamine', 'trometamol', 'meglumine', 'olamine',
    'ethanolamine', 'diethanolamine', 'lysine', 'arginine', 'erbumine', 'polistirex', 'resin',
})

_NDC_SYSTEMIC_ROUTES = frozenset({
    'ORAL', 'INTRAVENOUS', 'SUBCUTANEOUS', 'INTRAMUSCULAR', 'RESPIRATORY (INHALATION)',
    'TRANSDERMAL', 'SUBLINGUAL', 'BUCCAL', 'NASAL', 'RECTAL', 'EPIDURAL', 'INTRATHECAL',
    'INTRA-ARTERIAL', 'PARENTERAL', 'INJECTION',
})

_NDC_ALLOWED_CATEGORIES = frozenset({
    'NDA', 'BLA', 'ANDA', 'NDA AUTHORIZED GENERIC', 'OTC MONOGRAPH DRUG', 'OTC MONOGRAPH FINAL',
})

_NDC_STORE_BRAND_PREFIXES = (
    'cvs_', 'walgreens_', 'equate_', 'up_and_up_', 'good_sense_', 'careall_', 'leader_',
    'rugby_', 'major_', 'topcare_', 'signature_care_', 'kirkland_', 'member_s_mark_',
    'rite_aid_', 'publix_', 'kroger_', 'target_', 'walmart_', 'meijer_', 'heb_',
    'h_e_b_', 'safeway_', 'albertsons_', 'best_choice_', 'quality_choice_', 'sunmark_',
    'healthmart_', 'good_neighbor_', 'family_wellness_', 'basic_care_', 'amazon_',
    'rexall_', 'dg_health_', 'premier_value_', 'smart_sense_', 'assured_', 'premier_',
    'careone_', 'care_one_', 'western_family_', 'harris_teeter_', 'wegmans_', 'giant_',
    'stop_and_shop_', 'food_lion_', 'winco_', 'hy_vee_', 'shoprite_', 'bowl_and_basket_',
    'first_aid_', 'minor_', 'extra_strength_', 'maximum_strength_', 'pain_relief',
    'allergy_', 'cold_', 'flu_', 'cough_', 'sinus_', 'sleep_', 'antacid', 'laxative',
    'aspirin_', 'acetaminophen_', 'ibuprofen_', 'naproxen_', 'childrens_', 'infants_',
)

# Intentional pharmacokinetic-booster fixed-dose combinations whose co-ingredients appear in DDInter
_NDC_PK_BOOSTER_SKIP = frozenset({'nuedexta'})

_CPIC_EXPLICIT_NO_ACTION = (
    'no reason to avoid',
    'no need to avoid',
    'do not avoid',
    'not contraindicated',
    'no recommendation',
    'neither tpmt or nudt15 phenotype could be assigned',
    'to ascertain g6pd status, enzyme activity must be measured',
)

_CPIC_ROUTINE_PATTERNS = (
    'use at standard dose',
    'prescribe desired starting dose',
    'use carbamazepine per standard',
    'per standard dosing guidelines',
    'use label recommended dosage',
    'use standard',
    'prescribe according to standard',
    'administer standard',
    'no adjustment',
    'normal risk',
    'use drug as directed',
    'initiate therapy with standard starting dose',
    'initiate therapy with recommended standard of care dosing',
)

_CPIC_AVOID_PATTERNS = (
    'avoid ',
    'avoid.',
    'do not use',
    'not recommended',
    'contraindicated',
    'prescribe an alternative',
    'choose an alternative',
    'consider alternative',
    'consider an alternative',
    'select alternative',
    'select an alternative',
    'use an alternative',
)

_CPIC_NON_ABNORMAL_TOKENS = (
    'normal',
    'negative',
    'no result',
    'no hla',
    'indeterminate',
    'uncertain',
    'responsive in cf',
)

# shared helpers

def _strip_tag(text: str) -> str:
    return re.sub(r'\s*\[[^\]]+\]\s*$', '', text.strip()).strip()

def _norm_drug_slug(name: str) -> str:
    slug = slugify_label(_strip_tag(name))
    return DRUG_SYNONYM_TO_CANONICAL.get(slug, slug)

def _present(key: str) -> dict[str, str]:
    return dict(key = key, op = 'present')

def _cmp(key: str, op: str, value: Any) -> dict[str, Any]:
    return dict(key = key, op = op, value = value)

def _fetch_bytes(url: str, timeout: float = 120.) -> bytes:
    req = urllib.request.Request(url, headers = {'User-Agent': 'clinical-calculator-tooluse'})
    with urllib.request.urlopen(req, timeout = timeout) as resp:
        return resp.read()

def _download_file(dest_path: str | Path, url: str, timeout: float) -> Path:
    dest = Path(dest_path)
    dest.parent.mkdir(parents = True, exist_ok = True)
    dest.write_bytes(_fetch_bytes(url, timeout))
    return dest

def _rule(
    rule_id: str,
    salience: int,
    *,
    conditions = None,
    any_conditions = None,
    assert_facts = None,
    alerts = None,
    outputs = None,
    citation: str = '',
    quote: str = '',
) -> dict[str, Any]:
    out: dict[str, Any] = dict(id = rule_id, salience = salience)
    fields = (
        ('conditions', conditions), ('any_conditions', any_conditions),
        ('assert_facts', assert_facts), ('alerts', alerts),
        ('outputs', outputs), ('citation', citation), ('quote', quote),
    )
    for key, val in fields:
        if val:
            out[key] = val
    return out

def _resolve_base_bundle(base_kb: dict[str, Any] | str | Path | ExpertEngine) -> dict[str, Any]:
    if isinstance(base_kb, ExpertEngine):
        out: dict[str, Any] = dict(base_kb.metadata)
        for section, attr in (('backward', 'kb'), ('hypotheses', 'kb'), ('reactive', 'spec')):
            sub = getattr(base_kb, section)
            if exists(sub):
                out[section] = copy.deepcopy(getattr(sub, attr))
        for section in ('units', 'temporal'):
            if getattr(base_kb, section):
                out[section] = copy.deepcopy(getattr(base_kb, section))
        return out

    if isinstance(base_kb, (str, Path)):
        kb_path = Path(base_kb)
        out = copy.deepcopy(load_kb(kb_path))
        for section in ('backward', 'hypotheses', 'reactive'):
            if isinstance(out.get(section), str):
                ref_path = Path(out[section])
                resolved = ref_path if ref_path.is_absolute() else kb_path.parent / ref_path
                out[section] = load_kb(resolved)
        return out

    return copy.deepcopy(base_kb)

def _merge_reactive_rules(bundle: dict[str, Any], new_rules: Iterable[dict[str, Any]]) -> dict[str, Any]:
    base_reactive = copy.deepcopy(bundle.get('reactive') or dict(binds = [], rules = []))
    base_rules = list(base_reactive.get('rules', ()))
    seen_ids = {rule['id'] for rule in base_rules}

    for rule in new_rules:
        if rule['id'] in seen_ids:
            continue
        seen_ids.add(rule['id'])
        base_rules.append(rule)

    merged_reactive: dict[str, Any] = dict(binds = list(base_reactive.get('binds', ())), rules = base_rules)
    if base_reactive.get('facts'):
        merged_reactive['facts'] = list(base_reactive['facts'])
    bundle['reactive'] = merged_reactive
    return bundle

def _canon_ndc_ingredient(
    raw: str,
    known_drugs: set[str] | frozenset[str],
    salt_to_base: dict[str, str],
) -> str:
    slug = _norm_drug_slug(raw)
    if not slug:
        return ''
    slug = salt_to_base.get(slug, slug)
    best = slug if slug in known_drugs else ''
    parts = slug.split('_')
    while len(parts) > 1 and parts[-1] in _NDC_SALT_TOKENS:
        parts.pop()
        cand = '_'.join(parts)
        cand = DRUG_SYNONYM_TO_CANONICAL.get(cand, cand)
        cand = salt_to_base.get(cand, cand)
        if cand in known_drugs:
            best = cand
    return best or '_'.join(parts)

# 1. openFDA drug/ndc (brand & combination product -> canonical active ingredients)

@dataclass
class OpenFDANDCData:
    version: str = ''
    brand_to_ingredients: dict[str, list[str]] = field(default_factory = dict)
    brand_display: dict[str, str] = field(default_factory = dict)
    total_records: int = 0

    def stats(self) -> dict[str, int]:
        combos = sum(len(ings) > 1 for ings in self.brand_to_ingredients.values())
        return dict(
            total_records = self.total_records,
            brands = len(self.brand_to_ingredients),
            single_ingredient_brands = len(self.brand_to_ingredients) - combos,
            combo_brands = combos,
        )

def download_openfda_ndc(
    dest_path: str | Path,
    *,
    url: str = OPENFDA_NDC_ZIP_URL,
    timeout: float = 120.,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _load_ndc_payload(source: str | Path | bytes | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    if isinstance(source, bytes):
        if source[:2] == b'PK':
            with zipfile.ZipFile(io.BytesIO(source)) as zf:
                json_names = [n for n in zf.namelist() if n.lower().endswith('.json')]
                return json.loads(zf.read(json_names[0]).decode('utf-8'))
        return json.loads(source.decode('utf-8'))

    path = Path(source)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as zf:
            json_names = [n for n in zf.namelist() if n.lower().endswith('.json')]
            return json.loads(zf.read(json_names[0]).decode('utf-8'))
    return json.loads(path.read_text(encoding = 'utf-8'))

def parse_openfda_ndc_json(
    source: str | Path | bytes | dict[str, Any],
    *,
    known_drugs: Iterable[str] | None = None,
    salt_to_base: dict[str, str] | None = None,
    min_consensus: float = 0.70,
    include_supplemental: bool = True,
) -> OpenFDANDCData:
    payload = _load_ndc_payload(source)
    records = payload.get('results') or []
    version = str((payload.get('meta') or {}).get('last_updated', '') or 'openfda')
    known_set = {_norm_drug_slug(d) for d in default(known_drugs, ())}
    known_set.discard('')
    salt_map = default(salt_to_base, {})

    exact_votes: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
    base_votes: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
    display_names: dict[str, str] = {}

    for rec in records:
        if not isinstance(rec, dict):
            continue
        pt = str(rec.get('product_type') or '').upper()
        mc = str(rec.get('marketing_category') or '').upper()
        if pt not in ('HUMAN PRESCRIPTION DRUG', 'HUMAN OTC DRUG'):
            continue
        if mc and mc not in _NDC_ALLOWED_CATEGORIES:
            continue

        routes = {str(rt).upper() for rt in (rec.get('route') or ()) if rt}
        if routes and not (routes & _NDC_SYSTEMIC_ROUTES):
            continue

        raw_ings = [
            str(item.get('name') or '').strip()
            for item in (rec.get('active_ingredients') or ())
            if isinstance(item, dict) and item.get('name')
        ]
        if not raw_ings or len(raw_ings) > 3:
            continue

        resolved_ings = tuple(sorted({
            _canon_ndc_ingredient(name, known_set, salt_map)
            for name in raw_ings
            if _canon_ndc_ingredient(name, known_set, salt_map)
        }))
        if not resolved_ings:
            continue

        is_nda = mc in ('NDA', 'BLA', 'NDA AUTHORIZED GENERIC')
        weight = 12 if is_nda else (4 if pt == 'HUMAN PRESCRIPTION DRUG' else 1)

        for field_name, bucket in (('brand_name', exact_votes), ('brand_name_base', base_votes)):
            raw_brand = str(rec.get(field_name) or '').strip()
            brand_slug = slugify_label(raw_brand)
            if (
                not brand_slug or len(brand_slug) < 3 or len(brand_slug) > 28
                or brand_slug.isdigit() or brand_slug.count('_') > 2
                or brand_slug in _NDC_PK_BOOSTER_SKIP
                or brand_slug in known_set or brand_slug in salt_map
                or f'{brand_slug}_'.startswith(_NDC_STORE_BRAND_PREFIXES)
            ):
                continue
            if pt == 'HUMAN OTC DRUG' and not is_nda and '_' in brand_slug:
                continue
            bucket[brand_slug][resolved_ings] += weight
            display_names.setdefault(brand_slug, raw_brand)

    brands: dict[str, list[str]] = {}
    for brand_slug in sorted(set(exact_votes) | set(base_votes)):
        votes = exact_votes[brand_slug] if brand_slug in exact_votes else base_votes[brand_slug]
        top_ings, top_w = votes.most_common(1)[0]
        total_w = sum(votes.values())
        if total_w > 0 and (top_w / total_w) >= min_consensus and brand_slug not in top_ings:
            kept_ings = [ing for ing in top_ings if ing in known_set] if known_set else list(top_ings)
            if kept_ings:
                brands[brand_slug] = kept_ings

    if include_supplemental:
        for brand_slug, raw_list in SUPPLEMENTAL_BRAND_TO_INGREDIENTS.items():
            if brand_slug in known_set:
                continue
            canon_list = [
                _canon_ndc_ingredient(item, known_set, salt_map)
                for item in raw_list
            ]
            canon_list = [item for item in dict.fromkeys(canon_list) if item]
            if known_set:
                canon_list = [item for item in canon_list if item in known_set]
            if canon_list:
                brands[brand_slug] = canon_list
                display_names.setdefault(brand_slug, brand_slug.replace('_', ' ').title())

    return OpenFDANDCData(
        version = version,
        brand_to_ingredients = brands,
        brand_display = {b: display_names.get(b, b.replace('_', ' ').title()) for b in brands},
        total_records = len(records),
    )

def compile_brand_bridge_rules(
    brand_to_ingredients: dict[str, list[str]],
    valid_drugs: set[str] | frozenset[str],
    *,
    version: str = 'openfda',
    brand_display: dict[str, str] | None = None,
    include_eval_bridges: bool = True,
    include_comed_bridges: bool = True,
    include_exposed_bridges: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rules: list[dict[str, Any]] = []
    kept: dict[str, list[str]] = {}
    disp = default(brand_display, {})
    eval_prefixes = ('drug', 'proposed_drug', 'active_intervention', 'therapy.regimen')
    exposed_prefixes = ('home_med', 'co_med', 'active_intervention', 'intervention_given')

    for brand in sorted(brand_to_ingredients):
        if brand in valid_drugs or brand in _NDC_PK_BOOSTER_SKIP:
            continue
        ings = [ing for ing in dict.fromkeys(brand_to_ingredients[brand]) if ing in valid_drugs]
        if not ings:
            continue
        kept[brand] = ings
        label = disp.get(brand, brand.replace('_', ' ').title())
        ing_desc = ', '.join(ings)
        cite = f'openFDA NDC Directory ({version})'

        if include_eval_bridges:
            rules.append(_rule(
                f'NDC_BRAND_{brand}', SALIENCE_BRAND_BRIDGE,
                any_conditions = [_present(f'{pfx}:{brand}') for pfx in eval_prefixes],
                assert_facts = [f'drug:{ing}' for ing in ings],
                citation = cite,
                quote = f'FDA brand/product "{label}" expands to canonical active ingredient(s): {ing_desc}.',
            ))
        if include_comed_bridges:
            rules.append(_rule(
                f'NDC_COMED_{brand}', SALIENCE_BRAND_BRIDGE,
                any_conditions = [_present(f'home_med:{brand}'), _present(f'co_med:{brand}')],
                assert_facts = [f'co_med:{ing}' for ing in ings],
                citation = cite,
                quote = f'Concomitant/home brand "{label}" expands to active ingredient(s): {ing_desc}.',
            ))
        if include_exposed_bridges:
            rules.append(_rule(
                f'NDC_EXPOSED_{brand}', SALIENCE_BRAND_BRIDGE,
                any_conditions = [_present(f'{pfx}:{brand}') for pfx in exposed_prefixes],
                assert_facts = [f'onsides_drug:{ing}' for ing in ings],
                citation = cite,
                quote = f'Exposed/active brand "{label}" expands to active ingredient(s): {ing_desc}.',
            ))

    return rules, kept

def expand_drug_inputs(
    drugs: Iterable[str],
    brand_to_ingredients: dict[str, list[str]] | None = None,
    salt_to_base: dict[str, str] | None = None,
) -> list[str]:
    bmap = default(brand_to_ingredients, {})
    smap = default(salt_to_base, {})
    out: list[str] = []
    for raw in drugs:
        slug = _norm_drug_slug(raw)
        if not slug:
            continue
        if slug in bmap:
            for ing in bmap[slug]:
                out.append(smap.get(ing, ing))
        else:
            out.append(smap.get(slug, slug))
    return list(dict.fromkeys(out))

# 2. OnSIDES v3.1.1 (FDA DailyMed BW + high-severity WP -> iatrogenic ADE KB)

@dataclass
class OnSIDESEdge:
    drug: str
    drug_name: str
    rxnorm_id: str
    syndrome: str
    section: str  # 'BW' or 'WP'
    label_count: int
    total_labels: int
    max_pred1: float
    meddra_terms: list[str] = field(default_factory = list)

@dataclass
class OnSIDESData:
    version: str = 'v3.1.1'
    edges: dict[tuple[str, str], OnSIDESEdge] = field(default_factory = dict)
    drugs: dict[str, dict[str, str]] = field(default_factory = dict)
    single_ingredient_labels: int = 0

    def stats(self) -> dict[str, int]:
        bw = sum(e.section == 'BW' for e in self.edges.values())
        wp = sum(e.section == 'WP' for e in self.edges.values())
        return dict(
            single_ingredient_labels = self.single_ingredient_labels,
            drugs = len(self.drugs),
            syndromes = len({e.syndrome for e in self.edges.values()}),
            total_edges = len(self.edges),
            bw_edges = bw,
            wp_edges = wp,
        )

def download_onsides_zip(
    dest_path: str | Path,
    *,
    url: str = ONSIDES_ZIP_URL,
    timeout: float = 180.,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _open_onsides_csv(source: str | Path | bytes, rel_name: str) -> io.StringIO:
    def _from_zip(zf: zipfile.ZipFile) -> io.StringIO:
        candidates = (rel_name, f'csv/{rel_name}')
        names = set(zf.namelist())
        for cand in candidates:
            if cand in names:
                return io.StringIO(zf.read(cand).decode('utf-8', errors = 'replace'))
        for name in zf.namelist():
            if name.endswith(f'/{rel_name}') or name == rel_name:
                return io.StringIO(zf.read(name).decode('utf-8', errors = 'replace'))
        raise FileNotFoundError(f'missing {rel_name} in OnSIDES zip archive')

    if isinstance(source, bytes):
        with zipfile.ZipFile(io.BytesIO(source)) as zf:
            return _from_zip(zf)

    path = Path(source)
    if path.is_dir():
        for cand in (path / 'csv' / rel_name, path / rel_name):
            if cand.exists():
                return io.StringIO(cand.read_text(encoding = 'utf-8', errors = 'replace'))
        raise FileNotFoundError(f'missing {rel_name} in OnSIDES directory {path}')

    with zipfile.ZipFile(path) as zf:
        return _from_zip(zf)

def _build_meddra_to_syndrome_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for syn_id, spec in ONSIDES_SYNDROME_SPECS.items():
        for raw_term in spec.get('meddra', ()):
            key = str(raw_term).strip().lower()
            if key:
                mapping[key] = syn_id
    return mapping

def parse_onsides_zip(
    source: str | Path | bytes,
    *,
    version: str = 'v3.1.1',
    sources: Iterable[str] = ('US',),
    min_bw_pred1: float = 3.5,
    min_wp_pred1: float = 4.2,
    min_bw_frac: float = 0.15,
    min_bw_count: int = 1,
    min_wp_frac: float = 0.20,
    min_wp_count: int = 2,
    salt_to_base: dict[str, str] | None = None,
) -> OnSIDESData:
    wanted_sources = {s.strip().upper() for s in sources}
    salt_map = default(salt_to_base, {})
    meddra_to_syn = _build_meddra_to_syndrome_map()

    if isinstance(source, (str, Path)):
        match = re.search(r'(v\d+\.\d+\.\d+)', Path(source).name)
        if exists(match):
            version = match.group(1)

    target_labels: set[str] = set()
    with _open_onsides_csv(source, 'product_label.csv') as f:
        for row in csv.DictReader(f):
            if (row.get('source') or '').strip().upper() in wanted_sources:
                target_labels.add(row['label_id'])

    ing_names: dict[str, str] = {}
    with _open_onsides_csv(source, 'vocab_rxnorm_ingredient.csv') as f:
        for row in csv.DictReader(f):
            ing_names[row['rxnorm_id']] = (row.get('rxnorm_name') or '').strip()

    prod_to_ings: dict[str, set[str]] = defaultdict(set)
    with _open_onsides_csv(source, 'vocab_rxnorm_ingredient_to_product.csv') as f:
        for row in csv.DictReader(f):
            prod_to_ings[row['product_id']].add(row['ingredient_id'])

    label_to_ings: dict[str, set[str]] = defaultdict(set)
    with _open_onsides_csv(source, 'product_to_rxnorm.csv') as f:
        for row in csv.DictReader(f):
            lid = row['label_id']
            if lid in target_labels:
                label_to_ings[lid].update(prod_to_ings.get(row['rxnorm_product_id'], ()))

    single_ing_labels = {
        lid: next(iter(ings)) for lid, ings in label_to_ings.items() if len(ings) == 1
    }

    meddra_id_to_info: dict[str, tuple[str, str]] = {}
    with _open_onsides_csv(source, 'vocab_meddra_adverse_effect.csv') as f:
        for row in csv.DictReader(f):
            mname = (row.get('meddra_name') or '').strip()
            syn = meddra_to_syn.get(mname.lower())
            if exists(syn):
                meddra_id_to_info[row['meddra_id']] = (syn, mname)

    # Track per-section label totals so OTC Drug Facts labels without BW/WP sections
    # do not dilute Rx label consensus (e.g., ibuprofen, metformin, warfarin)
    ing_sec_labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    support_labels: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    max_pred: dict[tuple[str, str, str], float] = defaultdict(float)
    seen_terms: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    def _scan_pae(handle):
        for row in csv.DictReader(handle):
            sec = (row.get('label_section') or '').strip().upper()
            if sec not in ('BW', 'WP'):
                continue
            lid = row.get('product_label_id') or ''
            ing_id = single_ing_labels.get(lid)
            if not exists(ing_id):
                continue
            ing_sec_labels[(ing_id, sec)].add(lid)
            info = meddra_id_to_info.get(row.get('effect_meddra_id') or '')
            if not exists(info):
                continue
            try:
                p1 = float(row.get('pred1') or 0.)
            except ValueError:
                p1 = 0.
            min_p1 = min_bw_pred1 if sec == 'BW' else min_wp_pred1
            if p1 < min_p1:
                continue
            syn, mname = info
            key = (ing_id, sec, syn)
            support_labels[key].add(lid)
            if p1 > max_pred[key]:
                max_pred[key] = p1
            seen_terms[key].add(mname)

    if isinstance(source, bytes):
        with zipfile.ZipFile(io.BytesIO(source)) as zf:
            pae_name = next(n for n in zf.namelist() if n.endswith('product_adverse_effect.csv'))
            with zf.open(pae_name) as raw_f:
                _scan_pae(io.TextIOWrapper(raw_f, encoding = 'utf-8', errors = 'replace'))
    elif Path(source).is_dir():
        pae_path = (
            Path(source) / 'csv' / 'product_adverse_effect.csv'
            if (Path(source) / 'csv' / 'product_adverse_effect.csv').exists()
            else Path(source) / 'product_adverse_effect.csv'
        )
        with pae_path.open('r', encoding = 'utf-8', errors = 'replace') as fh:
            _scan_pae(fh)
    else:
        with zipfile.ZipFile(Path(source)) as zf:
            pae_name = next(n for n in zf.namelist() if n.endswith('product_adverse_effect.csv'))
            with zf.open(pae_name) as raw_f:
                _scan_pae(io.TextIOWrapper(raw_f, encoding = 'utf-8', errors = 'replace'))

    out = OnSIDESData(version = version, single_ingredient_labels = len(single_ing_labels))

    for (ing_id, sec, syn), lids in sorted(support_labels.items()):
        tot = len(ing_sec_labels[(ing_id, sec)])
        cnt = len(lids)
        frac = cnt / max(1, tot)
        if sec == 'BW':
            if cnt < min_bw_count:
                continue
            if tot >= 5 and frac < min_bw_frac and cnt < 3:
                continue
        else:
            if tot >= min_wp_count and cnt < min_wp_count:
                continue
            if frac < min_wp_frac:
                continue

        raw_name = ing_names.get(ing_id, '')
        drug_slug = _norm_drug_slug(raw_name)
        drug_slug = salt_map.get(drug_slug, drug_slug)
        if not drug_slug:
            continue

        edge = OnSIDESEdge(
            drug = drug_slug,
            drug_name = raw_name or drug_slug.replace('_', ' '),
            rxnorm_id = ing_id,
            syndrome = syn,
            section = sec,
            label_count = cnt,
            total_labels = tot,
            max_pred1 = round(max_pred[(ing_id, sec, syn)], 2),
            meddra_terms = sorted(seen_terms[(ing_id, sec, syn)]),
        )
        prev = out.edges.get((drug_slug, syn))
        if (
            not exists(prev)
            or (edge.section == 'BW' and prev.section != 'BW')
            or (edge.section == prev.section and edge.label_count > prev.label_count)
        ):
            out.edges[(drug_slug, syn)] = edge
            out.drugs.setdefault(drug_slug, dict(code = ing_id, name = edge.drug_name))

    return out

def compile_onsides_ades_kb(
    data: OnSIDESData,
    *,
    ndc: OpenFDANDCData | None = None,
    drug_filter: Iterable[str] | None = None,
    include_wp: bool = True,
    include_lab_gates: bool = True,
    include_brand_bridges: bool = True,
) -> dict[str, Any]:
    wanted_drugs = (
        {_norm_drug_slug(d) for d in drug_filter if _norm_drug_slug(d)}
        if exists(drug_filter) else None
    )

    rules: list[dict[str, Any]] = []
    used_drugs: set[str] = set()
    used_syndromes: set[str] = set()
    bw_count = 0
    wp_count = 0

    for (drug, syn), edge in sorted(data.edges.items()):
        if exists(wanted_drugs) and drug not in wanted_drugs:
            continue
        if edge.section == 'WP' and not include_wp:
            continue

        used_drugs.add(drug)
        used_syndromes.add(syn)
        sec_lower = edge.section.lower()
        sec_label = 'Boxed Warning' if edge.section == 'BW' else 'Warning & Precaution'
        salience = SALIENCE_ONSIDES_BW if edge.section == 'BW' else SALIENCE_ONSIDES_WP
        if edge.section == 'BW':
            bw_count += 1
        else:
            wp_count += 1

        syn_label = ONSIDES_SYNDROME_SPECS.get(syn, {}).get('label', syn.replace('_', ' ').title())
        terms_str = ', '.join(edge.meddra_terms[:4])
        rules.append(_rule(
            f'ONSIDES_{edge.section}_{drug}__{syn}', salience,
            conditions = [_present(f'onsides_drug:{drug}'), _present(f'ade_syndrome:{syn}')],
            assert_facts = [f'iatrogenic_ade:{drug}:{syn}'],
            alerts = [f'iatrogenic_ade:{drug}:{sec_lower}:{syn}'],
            citation = (
                f'OnSIDES {data.version} FDA DailyMed {edge.section} '
                f'(RxNorm:{edge.rxnorm_id}, {edge.label_count}/{edge.total_labels} US labels, pred1={edge.max_pred1})'
            ),
            quote = (
                f'{edge.drug_name} carries an FDA {sec_label} for {syn_label} '
                f'(MedDRA: {terms_str}; {edge.label_count}/{edge.total_labels} US labels).'
            ),
        ))

    # Causal exposure semantics: iatrogenic ADE attribution ONLY blames currently exposed or
    # previously administered medications — never unstarted proposed/recommended therapies.
    exposed_prefixes = ('home_med', 'co_med', 'active_intervention', 'intervention_given')
    canonical_synonyms: dict[str, list[str]] = defaultdict(list)
    for synonym, canonical in DRUG_SYNONYM_TO_CANONICAL.items():
        canonical_synonyms[canonical].append(synonym)

    for drug in sorted(used_drugs):
        meta = data.drugs.get(drug, dict(code = 'ext', name = drug.replace('_', ' ')))
        aliases = list(dict.fromkeys((drug, *canonical_synonyms.get(drug, ()))))
        rules.append(_rule(
            f'ONSIDES_DRUG_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(f'{pfx}:{alias}') for alias in aliases for pfx in exposed_prefixes],
            assert_facts = [f'onsides_drug:{drug}'],
            citation = f'OnSIDES {data.version} (RxNorm:{meta["code"]})',
            quote = f'Normalize exposed/active medication {meta["name"]} for FDA label ADE workup.',
        ))

    for syn in sorted(used_syndromes):
        spec = ONSIDES_SYNDROME_SPECS.get(syn, {})
        syn_label = spec.get('label', syn.replace('_', ' ').title())
        raw_keys = [syn, *spec.get('aliases', ())]
        cond_keys = list(dict.fromkeys(
            f'{pfx}:{k}'
            for k in raw_keys
            for pfx in ('ade_finding', 'symptom', 'condition', 'chronic', 'medrt_cond')
        ))
        rules.append(_rule(
            f'ONSIDES_SYND_{syn}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(k) for k in cond_keys],
            assert_facts = [f'ade_syndrome:{syn}'],
            citation = f'OnSIDES {data.version} Toxicity Ontology ({syn})',
            quote = f'Normalize presenting finding/condition to ADE syndrome {syn_label}.',
        ))

    lab_gate_count = 0
    if include_lab_gates:
        for rule_id, cond_specs, any_cond_specs, asserts, citation, quote in ONSIDES_LAB_GATE_DEFS:
            if (
                rule_id != 'ONSIDES_LAB_POTASSIUM_IN_RANGE'
                and not any(a.startswith('ade_syndrome:') and a.removeprefix('ade_syndrome:') in used_syndromes for a in asserts)
            ):
                continue
            if rule_id == 'ONSIDES_LAB_POTASSIUM_IN_RANGE' and not ({'hypokalemia', 'hyperkalemia'} & used_syndromes):
                continue
            lab_gate_count += 1
            rules.append(_rule(
                rule_id, SALIENCE_NORM_BRIDGE,
                conditions = [_cmp(k, op, v) for k, op, v in cond_specs],
                any_conditions = [_cmp(k, op, v) for k, op, v in any_cond_specs],
                assert_facts = list(asserts),
                citation = citation,
                quote = quote,
            ))

    brand_map: dict[str, list[str]] = {}
    if include_brand_bridges:
        raw_brands = dict(ndc.brand_to_ingredients) if exists(ndc) else dict(SUPPLEMENTAL_BRAND_TO_INGREDIENTS)
        brand_rules, brand_map = compile_brand_bridge_rules(
            raw_brands, used_drugs,
            version = ndc.version if exists(ndc) else 'supplemental',
            brand_display = ndc.brand_display if exists(ndc) else None,
            include_eval_bridges = False,
            include_comed_bridges = False,
            include_exposed_bridges = True,
        )
        rules.extend(brand_rules)

    databases = [f'OnSIDES {data.version} (FDA DailyMed BW + High-Severity WP)']
    if exists(ndc) and brand_map:
        databases.append(f'openFDA NDC Directory ({ndc.version})')

    return dict(
        name = f'Public OnSIDES FDA Boxed Warning & Iatrogenic ADE KB ({data.version})',
        version = data.version,
        source = dict(
            database = 'OnSIDES (FDA DailyMed Boxed Warnings & Warnings/Precautions) + openFDA NDC',
            databases = databases,
            authority = 'Tatonetti Lab / Cedars-Sinai (CC BY 4.0) + FDA openFDA NDC (Public Domain)',
            urls = dict(onsides = ONSIDES_ZIP_URL, openfda_ndc = OPENFDA_NDC_ZIP_URL),
            release = data.version,
        ),
        provenance = dict(
            stats = dict(
                total_rules = len(rules),
                drugs = len(used_drugs),
                syndromes = len(used_syndromes),
                bw_rules = bw_count,
                wp_rules = wp_count,
                lab_gate_rules = lab_gate_count,
                brand_mappings = len(brand_map),
            ),
            brand_to_ingredients = brand_map,
        ),
        reactive = dict(binds = [], rules = rules),
    )

def build_and_save_onsides_kb(
    output_path: str | Path = DEFAULT_ADES_KB_PATH,
    *,
    onsides_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    include_wp: bool = True,
    include_brand_bridges: bool = True,
    onsides_url: str = ONSIDES_ZIP_URL,
    ndc_url: str = OPENFDA_NDC_ZIP_URL,
    drug_filter: Iterable[str] | None = None,
    timeout: float = 180.,
) -> dict[str, Any]:
    onsides_src = Path(onsides_path) if exists(onsides_path) else _fetch_bytes(onsides_url, timeout)
    data = parse_onsides_zip(onsides_src)

    ndc_data = None
    if include_brand_bridges:
        ndc_src = Path(ndc_path) if exists(ndc_path) else _fetch_bytes(ndc_url, timeout)
        ndc_data = parse_openfda_ndc_json(ndc_src, known_drugs = data.drugs.keys())

    kb = compile_onsides_ades_kb(
        data, ndc = ndc_data, drug_filter = drug_filter,
        include_wp = include_wp, include_brand_bridges = include_brand_bridges,
    )
    save_kb(kb, output_path, json_indent = None)
    return kb

# 3. CPIC v1.62.0 (Pharmacogenomics gene/phenotype x drug -> avoid / dose_adjust KB)

@dataclass
class CPICRecommendationRecord:
    rec_id: str
    drug: str
    drug_name: str
    rxnorm_id: str
    guideline_name: str
    guideline_url: str
    classification: str  # 'Strong' or 'Moderate'
    action: str          # 'avoid' or 'dose_adjust'
    population: str
    gene_states: tuple[tuple[str, str], ...]  # ((gene_slug, state_slug), ...)
    gene_labels: dict[str, str] = field(default_factory = dict)
    recommendation: str = ''

@dataclass
class CPICData:
    version: str = 'v1.62.0'
    drugs: dict[str, dict[str, str]] = field(default_factory = dict)
    recommendations: list[CPICRecommendationRecord] = field(default_factory = list)

    def stats(self) -> dict[str, int]:
        genes = {g for rec in self.recommendations for g, _ in rec.gene_states}
        return dict(
            drugs = len(self.drugs),
            genes = len(genes),
            recommendations = len(self.recommendations),
            avoid_rules = sum(rec.action == 'avoid' for rec in self.recommendations),
            dose_adjust_rules = sum(rec.action == 'dose_adjust' for rec in self.recommendations),
            strong_rules = sum(rec.classification == 'Strong' for rec in self.recommendations),
            moderate_rules = sum(rec.classification == 'Moderate' for rec in self.recommendations),
        )

def download_cpic_sql_dump(
    dest_path: str | Path,
    *,
    url: str = CPIC_SQL_GZ_URL,
    timeout: float = 120.,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _read_pg_copy_tables(
    source: str | Path | bytes,
    wanted_tables: set[str],
) -> dict[str, list[dict[str, str | None]]]:
    def _parse_lines(lines: Iterable[str]) -> dict[str, list[dict[str, str | None]]]:
        tables: dict[str, list[dict[str, str | None]]] = {t: [] for t in wanted_tables}
        cur_table: str | None = None
        cur_cols: list[str] = []

        for line in lines:
            if not exists(cur_table):
                if line.startswith('COPY ') and ') FROM stdin;' in line:
                    head = line[5:line.index(' (')].strip()
                    if head in wanted_tables:
                        col_str = line[line.index('(') + 1:line.index(') FROM stdin;')]
                        cur_cols = [c.strip().strip('"') for c in col_str.split(',')]
                        cur_table = head
                continue

            if line.strip() == r'\.':
                cur_table = None
                cur_cols = []
                continue

            vals: list[str | None] = []
            for raw_val in line.rstrip('\n').split('\t'):
                if raw_val == r'\N':
                    vals.append(None)
                else:
                    vals.append(
                        raw_val.replace(r'\t', '\t').replace(r'\n', '\n').replace('\\\\', '\\')
                    )
            tables[cur_table].append(dict(zip(cur_cols, vals)))
        return tables

    if isinstance(source, bytes):
        if source[:2] == b'\x1f\x8b':
            with gzip.GzipFile(fileobj = io.BytesIO(source), mode = 'rb') as gz:
                return _parse_lines(io.TextIOWrapper(gz, encoding = 'utf-8', errors = 'replace'))
        return _parse_lines(source.decode('utf-8', errors = 'replace').splitlines(keepends = True))

    path = Path(source)
    if path.suffix.lower() == '.gz':
        with gzip.open(path, 'rt', encoding = 'utf-8', errors = 'replace') as fh:
            return _parse_lines(fh)
    with path.open('r', encoding = 'utf-8', errors = 'replace') as fh:
        return _parse_lines(fh)

def _norm_cpic_gene_state(gene: str, state: str) -> tuple[str, str]:
    gslug = slugify_label(gene)
    sslug = slugify_label(state)
    if sslug.startswith(f'{gslug}_'):
        sslug = sslug[len(gslug) + 1:]
    return gslug, sslug

def _is_cpic_routine_text(rec_text: str) -> bool:
    low = rec_text.strip().lower()
    if not low:
        return True
    if any(pat in low for pat in _CPIC_EXPLICIT_NO_ACTION):
        return True
    if any(pat in low for pat in _CPIC_ROUTINE_PATTERNS):
        if any(w in low for w in ('reduced starting', 'decreased starting', '50% reduction', 'slower titration', 'alternative')):
            return False
        return True
    if low == 'initiate therapy with recommended starting dose.':
        return True
    return False

def parse_cpic_sql_dump(
    source: str | Path | bytes,
    *,
    version: str = 'v1.62.0',
    classifications: Iterable[str] = ('Strong', 'Moderate'),
    salt_to_base: dict[str, str] | None = None,
) -> CPICData:
    if isinstance(source, (str, Path)):
        match = re.search(r'(v\d+\.\d+\.\d+)', Path(source).name)
        if exists(match):
            version = match.group(1)

    wanted_cls = {c.strip() for c in classifications}
    salt_map = default(salt_to_base, {})
    tables = _read_pg_copy_tables(
        source, {'cpic.drug', 'cpic.guideline', 'cpic.recommendation', 'cpic.test_alert'},
    )

    drugs_by_id = {r['drugid']: r for r in tables['cpic.drug'] if r.get('drugid')}
    guidelines_by_id = {r['id']: r for r in tables['cpic.guideline'] if r.get('id')}
    no_cds_keys = {
        (r.get('drugid'), r.get('lookupkey'), (r.get('population') or '').strip())
        for r in tables['cpic.test_alert']
        if r.get('cdscontext') == 'No CDS'
    }

    best_by_key: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[tuple[int, int], CPICRecommendationRecord]] = {}

    for row in tables['cpic.recommendation']:
        cls = (row.get('classification') or '').strip()
        if cls not in wanted_cls:
            continue

        drug_meta = drugs_by_id.get(row.get('drugid') or '')
        if not exists(drug_meta):
            continue
        raw_drug = (drug_meta.get('name') or '').strip()
        drug_slug = _norm_drug_slug(raw_drug)
        drug_slug = salt_map.get(drug_slug, drug_slug)
        if not drug_slug:
            continue

        rec_text = (row.get('drugrecommendation') or '').strip()
        if _is_cpic_routine_text(rec_text):
            continue

        pop = (row.get('population') or 'general').strip()
        cds_key = (row.get('drugid'), row.get('lookupkey'), pop)
        low_rec = rec_text.lower()
        is_avoid = any(pat in low_rec for pat in _CPIC_AVOID_PATTERNS)
        if cds_key in no_cds_keys and not is_avoid:
            continue

        try:
            ph = json.loads(row.get('phenotypes') or '{}')
            al = json.loads(row.get('allelestatus') or '{}')
            lk = json.loads(row.get('lookupkey') or '{}')
        except json.JSONDecodeError:
            continue

        abnormal_pairs: list[tuple[str, str]] = []
        gene_labels: dict[str, str] = {}
        for gene in sorted(set(lk) | set(ph) | set(al)):
            val = ph.get(gene) or al.get(gene) or lk.get(gene)
            if not val:
                continue
            vlow = str(val).strip().lower()
            if any(tok in vlow for tok in _CPIC_NON_ABNORMAL_TOKENS):
                continue
            gslug, sslug = _norm_cpic_gene_state(gene, str(val))
            if gslug and sslug:
                abnormal_pairs.append((gslug, sslug))
                gene_labels[gslug] = f'{gene} {val}'

        if not abnormal_pairs:
            continue

        state_key = tuple(sorted(dict.fromkeys(abnormal_pairs)))
        pop_rank = 0 if pop == 'general' else (1 if any(k in pop.lower() for k in ('naive', 'acs', 'adult')) else 2)
        cls_rank = 0 if cls == 'Strong' else 1
        rank = (pop_rank, cls_rank)

        gmeta = guidelines_by_id.get(row.get('guidelineid') or '', {})
        record = CPICRecommendationRecord(
            rec_id = str(row.get('id') or ''),
            drug = drug_slug,
            drug_name = raw_drug,
            rxnorm_id = str(drug_meta.get('rxnormid') or 'ext'),
            guideline_name = str(gmeta.get('name') or 'CPIC Guideline').strip(),
            guideline_url = str(gmeta.get('url') or '').strip(),
            classification = cls,
            action = 'avoid' if is_avoid else 'dose_adjust',
            population = pop,
            gene_states = state_key,
            gene_labels = gene_labels,
            recommendation = rec_text,
        )

        dedup_key = (drug_slug, state_key)
        prev = best_by_key.get(dedup_key)
        if not exists(prev) or rank < prev[0]:
            best_by_key[dedup_key] = (rank, record)

    out = CPICData(version = version)
    for _, record in sorted(best_by_key.values(), key = lambda pair: (pair[1].drug, pair[1].gene_states)):
        out.recommendations.append(record)
        out.drugs.setdefault(record.drug, dict(code = record.rxnorm_id, name = record.drug_name))

    return out

def compile_cpic_pgx_kb(
    data: CPICData,
    *,
    ndc: OpenFDANDCData | None = None,
    drug_filter: Iterable[str] | None = None,
    include_dose_adjust: bool = True,
    include_brand_bridges: bool = True,
) -> dict[str, Any]:
    wanted_drugs = (
        {_norm_drug_slug(d) for d in drug_filter if _norm_drug_slug(d)}
        if exists(drug_filter) else None
    )

    rules: list[dict[str, Any]] = []
    used_drugs: set[str] = set()
    used_gene_states: set[tuple[str, str]] = set()
    avoid_count = 0
    dose_count = 0

    for rec in data.recommendations:
        if exists(wanted_drugs) and rec.drug not in wanted_drugs:
            continue
        if rec.action == 'dose_adjust' and not include_dose_adjust:
            continue

        used_drugs.add(rec.drug)
        used_gene_states.update(rec.gene_states)

        is_avoid = rec.action == 'avoid'
        is_strong = rec.classification == 'Strong'
        combo_bonus = 1 if len(rec.gene_states) > 1 else 0
        if is_avoid:
            salience = (SALIENCE_PGX_AVOID_STRONG if is_strong else SALIENCE_PGX_AVOID_MODERATE) + combo_bonus
            avoid_count += 1
        else:
            salience = (SALIENCE_PGX_DOSE_STRONG if is_strong else SALIENCE_PGX_DOSE_MODERATE) + combo_bonus
            dose_count += 1

        state_slug = '__'.join(f'{g}_{s}' for g, s in rec.gene_states)
        gene_tag = '+'.join(g for g, _ in rec.gene_states)
        cls_lower = rec.classification.lower()
        kind_prefix = 'pgx_avoid' if is_avoid else 'pgx_dose_adjust'
        rule_tag = 'AVOID' if is_avoid else 'DOSE'

        assert_facts = [f'{kind_prefix}:{rec.drug}:{gene_tag}']
        if is_avoid:
            assert_facts.append(f'contraindicated:{rec.drug}')

        conds = [_present(f'cpic_drug:{rec.drug}')] + [
            _present(f'cpic_pgx:{g}:{s}') for g, s in rec.gene_states
        ]
        summary_genes = '; '.join(rec.gene_labels.get(g, f'{g}:{s}') for g, s in rec.gene_states)
        quote_rec = rec.recommendation if len(rec.recommendation) <= 320 else (rec.recommendation[:317] + '...')

        rules.append(_rule(
            f'CPIC_{rule_tag}_{rec.drug}__{state_slug}', salience,
            conditions = conds,
            assert_facts = assert_facts,
            alerts = [f'{kind_prefix}:{rec.drug}:{gene_tag}:{cls_lower}'],
            outputs = [dict(name = f'pgx_action:{rec.drug}', value = rec.action)],
            citation = (
                f'CPIC {data.version} ({rec.guideline_name}, {rec.classification}, '
                f'RxNorm:{rec.rxnorm_id})'
            ),
            quote = f'{rec.drug_name} [{summary_genes}]: {quote_rec}',
        ))

    eval_prefixes = ('drug', 'proposed_drug', 'active_intervention', 'therapy.regimen', 'home_med', 'co_med')
    canonical_synonyms: dict[str, list[str]] = defaultdict(list)
    for synonym, canonical in DRUG_SYNONYM_TO_CANONICAL.items():
        canonical_synonyms[canonical].append(synonym)

    for drug in sorted(used_drugs):
        meta = data.drugs.get(drug, dict(code = 'ext', name = drug.replace('_', ' ')))
        aliases = list(dict.fromkeys((drug, *canonical_synonyms.get(drug, ()))))
        rules.append(_rule(
            f'CPIC_DRUG_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(f'{pfx}:{alias}') for alias in aliases for pfx in eval_prefixes],
            assert_facts = [f'cpic_drug:{drug}'],
            citation = f'CPIC {data.version} (RxNorm:{meta["code"]})',
            quote = f'Normalize medication {meta["name"]} for CPIC pharmacogenomic screening.',
        ))

    for gene, state in sorted(used_gene_states):
        keys = [f'pgx:{gene}:{state}', f'pgx:{gene}_{state}']
        for alias in CPIC_PGX_STATE_ALIASES.get(state, ()):
            keys.append(f'pgx:{gene}:{alias}')
            keys.append(f'pgx:{alias}')
        keys.extend(CPIC_CONDITION_TO_PGX.get(f'{gene}:{state}', ()))
        rules.append(_rule(
            f'CPIC_PGX_{gene}__{state}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(k) for k in dict.fromkeys(keys)],
            assert_facts = [f'cpic_pgx:{gene}:{state}'],
            citation = f'CPIC {data.version} Gene Phenotype Normalization ({gene.upper()})',
            quote = f'Normalize pharmacogenomic phenotype/allele status to {gene.upper()} {state.replace("_", " ")}.',
        ))

    brand_map: dict[str, list[str]] = {}
    if include_brand_bridges:
        raw_brands = dict(ndc.brand_to_ingredients) if exists(ndc) else dict(SUPPLEMENTAL_BRAND_TO_INGREDIENTS)
        brand_rules, brand_map = compile_brand_bridge_rules(
            raw_brands, used_drugs,
            version = ndc.version if exists(ndc) else 'supplemental',
            brand_display = ndc.brand_display if exists(ndc) else None,
            include_eval_bridges = True,
            include_comed_bridges = True,
            include_exposed_bridges = False,
        )
        rules.extend(brand_rules)

    databases = [f'CPIC {data.version} (Clinical Pharmacogenetics Implementation Consortium)']
    if exists(ndc) and brand_map:
        databases.append(f'openFDA NDC Directory ({ndc.version})')

    return dict(
        name = f'Public CPIC Pharmacogenomics KB ({data.version})',
        version = data.version,
        source = dict(
            database = 'CPIC (Clinical Pharmacogenetics Implementation Consortium) + openFDA NDC',
            databases = databases,
            authority = 'CPIC / PharmGKB / NIH (CC0 Public Domain) + FDA openFDA NDC (Public Domain)',
            urls = dict(cpic = CPIC_SQL_GZ_URL, openfda_ndc = OPENFDA_NDC_ZIP_URL),
            release = data.version,
        ),
        provenance = dict(
            stats = dict(
                total_rules = len(rules),
                drugs = len(used_drugs),
                genes = len({g for g, _ in used_gene_states}),
                gene_states = len(used_gene_states),
                avoid_rules = avoid_count,
                dose_adjust_rules = dose_count,
                brand_mappings = len(brand_map),
            ),
            brand_to_ingredients = brand_map,
        ),
        reactive = dict(binds = [], rules = rules),
    )

def build_and_save_cpic_kb(
    output_path: str | Path = DEFAULT_PGX_KB_PATH,
    *,
    cpic_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    include_dose_adjust: bool = True,
    include_brand_bridges: bool = True,
    cpic_url: str = CPIC_SQL_GZ_URL,
    ndc_url: str = OPENFDA_NDC_ZIP_URL,
    drug_filter: Iterable[str] | None = None,
    timeout: float = 120.,
) -> dict[str, Any]:
    cpic_src = Path(cpic_path) if exists(cpic_path) else _fetch_bytes(cpic_url, timeout)
    data = parse_cpic_sql_dump(cpic_src)

    ndc_data = None
    if include_brand_bridges:
        ndc_src = Path(ndc_path) if exists(ndc_path) else _fetch_bytes(ndc_url, timeout)
        ndc_data = parse_openfda_ndc_json(ndc_src, known_drugs = data.drugs.keys())

    kb = compile_cpic_pgx_kb(
        data, ndc = ndc_data, drug_filter = drug_filter,
        include_dose_adjust = include_dose_adjust, include_brand_bridges = include_brand_bridges,
    )
    save_kb(kb, output_path, json_indent = None)
    return kb

# 4. Loading, composition & clinical screening APIs

_CACHED_ADES_KB: dict[str, Any] | None = None
_CACHED_ADES_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}
_CACHED_PGX_KB: dict[str, Any] | None = None
_CACHED_PGX_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}

def load_ades_kb(path: str | Path = DEFAULT_ADES_KB_PATH) -> dict[str, Any]:
    global _CACHED_ADES_KB
    kb_path = Path(path)
    if kb_path == DEFAULT_ADES_KB_PATH:
        if not exists(_CACHED_ADES_KB):
            _CACHED_ADES_KB = load_kb(kb_path)
        return copy.deepcopy(_CACHED_ADES_KB)
    return load_kb(kb_path)

def build_ades_engine(path: str | Path = DEFAULT_ADES_KB_PATH, *, backend: Any = None) -> ExpertEngine:
    kb_path = Path(path)
    if kb_path == DEFAULT_ADES_KB_PATH:
        ckey = engine_backend_cache_key(backend)
        if ckey not in _CACHED_ADES_ENGINES:
            _CACHED_ADES_ENGINES[ckey] = ExpertEngine.from_dict(load_ades_kb(kb_path), backend = backend)
        return _CACHED_ADES_ENGINES[ckey]
    return ExpertEngine.from_file(kb_path, backend = backend)

def load_pharmacogenomics_kb(path: str | Path = DEFAULT_PGX_KB_PATH) -> dict[str, Any]:
    global _CACHED_PGX_KB
    kb_path = Path(path)
    if kb_path == DEFAULT_PGX_KB_PATH:
        if not exists(_CACHED_PGX_KB):
            _CACHED_PGX_KB = load_kb(kb_path)
        return copy.deepcopy(_CACHED_PGX_KB)
    return load_kb(kb_path)

def build_pharmacogenomics_engine(path: str | Path = DEFAULT_PGX_KB_PATH, *, backend: Any = None) -> ExpertEngine:
    kb_path = Path(path)
    if kb_path == DEFAULT_PGX_KB_PATH:
        ckey = engine_backend_cache_key(backend)
        if ckey not in _CACHED_PGX_ENGINES:
            _CACHED_PGX_ENGINES[ckey] = ExpertEngine.from_dict(load_pharmacogenomics_kb(kb_path), backend = backend)
        return _CACHED_PGX_ENGINES[ckey]
    return ExpertEngine.from_file(kb_path, backend = backend)

def _filter_prefixed_kb_rules(
    rules: list[dict[str, Any]],
    wanted_drugs: set[str],
    *,
    drug_rule_prefix: str,
    main_prefixes: tuple[str, ...],
    drug_fact_prefix: str,
    secondary_fact_prefix: str,
    secondary_rule_prefix: str,
    lab_prefix: str | None = None,
) -> list[dict[str, Any]]:
    needed_secondary: set[str] = set()
    kept_main: list[dict[str, Any]] = []

    for rule in rules:
        rid = rule['id']
        if not rid.startswith(main_prefixes):
            continue
        conds = (*rule.get('conditions', ()), *rule.get('any_conditions', ()))
        if not any(c.get('key') in {f'{drug_fact_prefix}:{d}' for d in wanted_drugs} for c in conds):
            continue
        kept_main.append(rule)
        for c in conds:
            key = c.get('key', '')
            if key.startswith(f'{secondary_fact_prefix}:'):
                needed_secondary.add(key[len(secondary_fact_prefix) + 1:])

    out = list(kept_main)
    for rule in rules:
        rid = rule['id']
        if rid.startswith(drug_rule_prefix) and rid[len(drug_rule_prefix):] in wanted_drugs:
            out.append(rule)
        elif rid.startswith(secondary_rule_prefix) and rid[len(secondary_rule_prefix):].replace('__', ':') in needed_secondary:
            out.append(rule)
        elif rid.startswith(secondary_rule_prefix) and rid[len(secondary_rule_prefix):] in needed_secondary:
            out.append(rule)
        elif rid.startswith(('NDC_BRAND_', 'NDC_COMED_', 'NDC_EXPOSED_')):
            asserts = rule.get('assert_facts') or ()
            if any(a.split(':', 1)[1] in wanted_drugs for a in asserts if isinstance(a, str) and ':' in a):
                out.append(rule)
        elif exists(lab_prefix) and rid.startswith(lab_prefix):
            asserts = set(rule.get('assert_facts') or ())
            if (
                rid == 'ONSIDES_LAB_POTASSIUM_IN_RANGE' and ({'hypokalemia', 'hyperkalemia'} & needed_secondary)
                or any(a.startswith(f'{secondary_fact_prefix}:') and a[len(secondary_fact_prefix) + 1:] in needed_secondary for a in asserts)
            ):
                out.append(rule)

    return out

def _auto_regimen_bridges(
    bundle: dict[str, Any],
    avail_drugs: set[str],
    *,
    rule_prefix: str,
    target_fact_prefix: str,
    citation: str,
) -> list[dict[str, Any]]:
    backward_kb = bundle.get('backward')
    if not isinstance(backward_kb, dict):
        return []
    stop_tokens = {
        'iv', 'po', 'im', 'sc', 'plus', 'or', 'and', 'high', 'dose',
        'std', 'standard', 'renal', 'adj', 'crrt', 'desensitized',
    }
    regimens = {
        str(concl['value'])
        for rule in backward_kb.get('rules', ())
        for concl in rule.get('conclusions', ())
        if concl.get('context') == 'therapy' and concl.get('param') == 'regimen'
    }
    bridges: list[dict[str, Any]] = []
    for regimen in sorted(regimens):
        reg_slug = slugify_label(regimen)
        if not reg_slug or reg_slug in avail_drugs:
            continue
        matched = [
            tok for tok in dict.fromkeys(reg_slug.split('_'))
            if tok and tok not in stop_tokens and tok in avail_drugs
        ]
        if not matched:
            continue
        bridges.append(_rule(
            f'{rule_prefix}_{reg_slug}', SALIENCE_NORM_BRIDGE,
            conditions = [_present(f'therapy.regimen:{regimen}')],
            assert_facts = [f'{target_fact_prefix}:{drug}' for drug in matched],
            citation = citation,
            quote = f'Bridge regimen {regimen} to drug(s) {", ".join(matched)}.',
        ))
    return bridges

def compose_with_ades(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    ades_kb: dict[str, Any] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    include_wp: bool = True,
    include_lab_gates: bool = True,
    auto_bridge_hypotheses: bool = True,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(ades_kb):
        kb = load_ades_kb()
    elif isinstance(ades_kb, (str, Path)):
        kb = load_kb(ades_kb)
    else:
        kb = copy.deepcopy(ades_kb)

    version = str(kb.get('version', 'onsides'))
    brand_map = (kb.get('provenance') or {}).get('brand_to_ingredients') or {}
    rules = list((kb.get('reactive') or {}).get('rules', ()))

    if not include_wp:
        rules = [r for r in rules if not r['id'].startswith('ONSIDES_WP_')]
    if not include_lab_gates:
        rules = [r for r in rules if not r['id'].startswith('ONSIDES_LAB_')]
    if exists(drug_filter):
        wanted = set(expand_drug_inputs(drug_filter, brand_map))
        rules = _filter_prefixed_kb_rules(
            rules, wanted,
            drug_rule_prefix = 'ONSIDES_DRUG_',
            main_prefixes = ('ONSIDES_BW_', 'ONSIDES_WP_'),
            drug_fact_prefix = 'onsides_drug',
            secondary_fact_prefix = 'ade_syndrome',
            secondary_rule_prefix = 'ONSIDES_SYND_',
            lab_prefix = 'ONSIDES_LAB_' if include_lab_gates else None,
        )

    avail_syns = {r['id'].removeprefix('ONSIDES_SYND_') for r in rules if r['id'].startswith('ONSIDES_SYND_')}
    bridges: list[dict[str, Any]] = []

    hyp_kb = bundle.get('hypotheses')
    if auto_bridge_hypotheses and isinstance(hyp_kb, dict):
        hyp_to_syns: dict[str, list[str]] = defaultdict(list)
        find_to_syns: dict[str, list[str]] = defaultdict(list)
        for syn, spec in ONSIDES_SYNDROME_SPECS.items():
            if syn not in avail_syns:
                continue
            for hid in spec.get('hypotheses', ()):
                hyp_to_syns[hid].append(syn)
            for fid in spec.get('findings', ()):
                find_to_syns[fid].append(syn)

        for section, mapping, rule_pfx, key_pfx in (
            ('hypotheses', hyp_to_syns, 'ONSIDES_BRIDGE_HYP', 'hypothesis'),
            ('findings', find_to_syns, 'ONSIDES_BRIDGE_FIND', 'finding'),
        ):
            for item_id in sorted(key for key, _ in _iter_keyed(hyp_kb.get(section, {}))):
                targets = list(dict.fromkeys(mapping.get(item_id, ())))
                if not targets and item_id in avail_syns:
                    targets = [item_id]
                if not targets:
                    continue
                bridges.append(_rule(
                    f'{rule_pfx}_{item_id}', SALIENCE_NORM_BRIDGE,
                    conditions = [_present(f'{key_pfx}:{item_id}')],
                    assert_facts = [f'ade_syndrome:{syn}' for syn in targets],
                    citation = f'OnSIDES {version} Clinical Bridge',
                    quote = f'Bridge {key_pfx} {item_id} to ADE syndrome(s) {", ".join(targets)}.',
                ))

    return _merge_reactive_rules(bundle, (*rules, *bridges))

def attach_ades(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    ades_kb = None,
    drug_filter = None,
    include_wp: bool = True,
    include_lab_gates: bool = True,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_ades(
        base_kb, ades_kb = ades_kb, drug_filter = drug_filter,
        include_wp = include_wp, include_lab_gates = include_lab_gates,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

def compose_with_pharmacogenomics(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    pgx_kb: dict[str, Any] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    include_dose_adjust: bool = True,
    auto_bridge_regimens: bool = True,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(pgx_kb):
        kb = load_pharmacogenomics_kb()
    elif isinstance(pgx_kb, (str, Path)):
        kb = load_kb(pgx_kb)
    else:
        kb = copy.deepcopy(pgx_kb)

    version = str(kb.get('version', 'cpic'))
    brand_map = (kb.get('provenance') or {}).get('brand_to_ingredients') or {}
    rules = list((kb.get('reactive') or {}).get('rules', ()))

    if not include_dose_adjust:
        rules = [r for r in rules if not r['id'].startswith('CPIC_DOSE_')]
    if exists(drug_filter):
        wanted = set(expand_drug_inputs(drug_filter, brand_map))
        rules = _filter_prefixed_kb_rules(
            rules, wanted,
            drug_rule_prefix = 'CPIC_DRUG_',
            main_prefixes = ('CPIC_AVOID_', 'CPIC_DOSE_'),
            drug_fact_prefix = 'cpic_drug',
            secondary_fact_prefix = 'cpic_pgx',
            secondary_rule_prefix = 'CPIC_PGX_',
        )

    avail_drugs = {r['id'].removeprefix('CPIC_DRUG_') for r in rules if r['id'].startswith('CPIC_DRUG_')}
    bridges: list[dict[str, Any]] = []
    if auto_bridge_regimens:
        bridges.extend(_auto_regimen_bridges(
            bundle, avail_drugs,
            rule_prefix = 'CPIC_BRIDGE_REGIMEN',
            target_fact_prefix = 'cpic_drug',
            citation = f'CPIC {version} Clinical Bridge',
        ))

    return _merge_reactive_rules(bundle, (*rules, *bridges))

def attach_pharmacogenomics(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    pgx_kb = None,
    drug_filter = None,
    include_dose_adjust: bool = True,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_pharmacogenomics(
        base_kb, pgx_kb = pgx_kb, drug_filter = drug_filter,
        include_dose_adjust = include_dose_adjust,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

def check_drug_induced_ades(
    medications: str | Iterable[str],
    *,
    findings: Iterable[str] = (),
    conditions: Iterable[str] = (),
    measurements: dict[str, Any] | None = None,
    patient_profile: dict[str, Any] | None = None,
    include_wp: bool = True,
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    ade_engine = engine if exists(engine) else build_ades_engine()
    med_list = [medications] if isinstance(medications, str) else list(medications)
    med_slugs = [_norm_drug_slug(m) for m in med_list if _norm_drug_slug(m)]

    reactive_facts = [f'home_med:{m}' for m in med_slugs]
    for raw in findings:
        slug = slugify_label(raw)
        if slug:
            reactive_facts.append(f'ade_finding:{slug}')
    for raw in conditions:
        slug = slugify_label(raw)
        if slug:
            reactive_facts.append(f'condition:{slug}')

    out = ade_engine.run(
        patient_profile = patient_profile,
        measurements = measurements,
        reactive_facts = reactive_facts,
    )
    reactive_out = out['reactive']
    provenance = reactive_out.get('active_rule_provenance') or {}
    active_rules = set(reactive_out.get('active_rules') or ())

    records: list[dict[str, Any]] = []
    alerts: list[str] = []
    drugs_hit: set[str] = set()
    syndromes_hit: set[str] = set()
    fired_rules: set[str] = set()

    for alert in reactive_out.get('alerts') or ():
        parts = alert.split(':', 3)
        if len(parts) != 4 or parts[0] != 'iatrogenic_ade':
            continue
        _, drug, section, syndrome = parts
        if section == 'wp' and not include_wp:
            continue
        rule_id = f'ONSIDES_{section.upper()}_{drug}__{syndrome}'
        rule_prov = provenance.get(rule_id, {}) if rule_id in active_rules else {}
        alerts.append(alert)
        drugs_hit.add(drug)
        syndromes_hit.add(syndrome)
        if rule_id in active_rules:
            fired_rules.add(rule_id)
        records.append(dict(
            drug = drug,
            section = section.upper(),
            syndrome = syndrome,
            syndrome_label = ONSIDES_SYNDROME_SPECS.get(syndrome, {}).get('label', syndrome),
            severity = 'boxed_warning' if section == 'bw' else 'warning_precaution',
            alert = alert,
            rule_id = rule_id if rule_id in active_rules else '',
            citation = rule_prov.get('citation', ''),
            quote = rule_prov.get('quote', ''),
        ))

    return dict(
        queried_medications = med_slugs,
        suspected_ade = bool(records),
        suspected_drugs = sorted(drugs_hit),
        suspected_syndromes = sorted(syndromes_hit),
        suspected_ades = records,
        alerts = sorted(alerts),
        fired_ade_rules = sorted(fired_rules),
        kb_version = ade_engine.metadata.get('version', ''),
        last_reactive_stats = reactive_out.get('alpha_stats', {}),
    )


def check_pharmacogenomics(
    drugs: str | Iterable[str],
    *,
    pgx: dict[str, Any] | Iterable[str] | None = None,
    conditions: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    include_dose_adjust: bool = True,
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    pgx_engine = engine if exists(engine) else build_pharmacogenomics_engine()
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    drug_slugs = [_norm_drug_slug(d) for d in drug_list if _norm_drug_slug(d)]

    profile = copy.deepcopy(dict(patient_profile or {}))
    if exists(pgx):
        if isinstance(pgx, dict):
            existing = dict(profile.get('pgx') or {}) if isinstance(profile.get('pgx'), dict) else {}
            existing.update(pgx)
            profile['pgx'] = existing
        else:
            existing_list = list(profile.get('pgx') or ()) if isinstance(profile.get('pgx'), (list, tuple, set)) else []
            profile['pgx'] = [*existing_list, *pgx]

    reactive_facts = [f'drug:{d}' for d in drug_slugs]
    for raw in conditions:
        slug = slugify_label(raw)
        if slug:
            reactive_facts.append(f'condition:{slug}')

    out = pgx_engine.run(
        patient_profile = profile or None,
        reactive_facts = reactive_facts,
    )
    reactive_out = out['reactive']
    provenance = reactive_out.get('active_rule_provenance') or {}
    active_rules = list(reactive_out.get('active_rules') or ())

    # Map alert -> active CPIC rule id
    alert_to_rule: dict[str, str] = {}
    for rid in active_rules:
        if rid.startswith(('CPIC_AVOID_', 'CPIC_DOSE_')):
            # Match by drug and gene_tag from provenance/id
            body = rid.removeprefix('CPIC_AVOID_') if rid.startswith('CPIC_AVOID_') else rid.removeprefix('CPIC_DOSE_')
            drug_part = body.split('__', 1)[0]
            kind = 'pgx_avoid' if rid.startswith('CPIC_AVOID_') else 'pgx_dose_adjust'
            alert_to_rule.setdefault(f'{kind}:{drug_part}', rid)

    records: list[dict[str, Any]] = []
    alerts: list[str] = []
    avoid_drugs: set[str] = set()
    dose_drugs: set[str] = set()
    fired_rules: set[str] = set()

    for alert in reactive_out.get('alerts') or ():
        parts = alert.split(':', 3)
        if len(parts) != 4 or parts[0] not in ('pgx_avoid', 'pgx_dose_adjust'):
            continue
        kind, drug, gene_tag, classification = parts
        if kind == 'pgx_dose_adjust' and not include_dose_adjust:
            continue
        action = 'avoid' if kind == 'pgx_avoid' else 'dose_adjust'
        matched_rid = ''
        for rid in active_rules:
            pfx = 'CPIC_AVOID_' if action == 'avoid' else 'CPIC_DOSE_'
            if rid.startswith(f'{pfx}{drug}__'):
                genes_in_tag = gene_tag.split('+')
                tail = rid[len(f'{pfx}{drug}__'):]
                if all(g in tail for g in genes_in_tag):
                    matched_rid = rid
                    break
        if not matched_rid:
            matched_rid = alert_to_rule.get(f'{kind}:{drug}', '')

        rule_prov = provenance.get(matched_rid, {})
        alerts.append(alert)
        if matched_rid:
            fired_rules.add(matched_rid)
        if action == 'avoid':
            avoid_drugs.add(drug)
        else:
            dose_drugs.add(drug)
        records.append(dict(
            drug = drug,
            genes = gene_tag.split('+'),
            action = action,
            classification = classification.title(),
            severity = f'pgx_{action}',
            alert = alert,
            rule_id = matched_rid,
            citation = rule_prov.get('citation', ''),
            quote = rule_prov.get('quote', ''),
        ))

    return dict(
        queried_drugs = drug_slugs,
        actionable = bool(records),
        avoid_drugs = sorted(avoid_drugs),
        dose_adjust_drugs = sorted(dose_drugs),
        recommendations = records,
        outputs = {k: v['value'] for k, v in (reactive_out.get('outputs') or {}).items()},
        alerts = sorted(alerts),
        fired_pgx_rules = sorted(fired_rules),
        kb_version = pgx_engine.metadata.get('version', ''),
        last_reactive_stats = reactive_out.get('alpha_stats', {}),
    )


# 4. FDA DailyMed SPL + FDA NCTR DILIrank 2.0 (tiered renal & hepatic dosing KB)

_RENAL_NUMERIC_BANDS: tuple[tuple[str, float | None, str, float | None, str, str], ...] = (
    ('lt_10', None, '', 10.0, 'lt', '<10 mL/min'),
    ('10_to_15', 10.0, 'gte', 15.0, 'lt', '10-14 mL/min'),
    ('15_to_20', 15.0, 'gte', 20.0, 'lt', '15-19 mL/min'),
    ('20_to_25', 20.0, 'gte', 25.0, 'lt', '20-24 mL/min'),
    ('25_to_30', 25.0, 'gte', 30.0, 'lt', '25-29 mL/min'),
    ('30_to_35', 30.0, 'gte', 35.0, 'lt', '30-34 mL/min'),
    ('35_to_40', 35.0, 'gte', 40.0, 'lt', '35-39 mL/min'),
    ('40_to_45', 40.0, 'gte', 45.0, 'lt', '40-44 mL/min'),
    ('45_to_50', 45.0, 'gte', 50.0, 'lt', '45-49 mL/min'),
    ('50_to_60', 50.0, 'gte', 60.0, 'lt', '50-59 mL/min'),
    ('60_to_80', 60.0, 'gte', 80.0, 'lt', '60-79 mL/min'),
    ('80_to_95', 80.0, 'gte', 95.0, 'lte', '80-95 mL/min'),
    ('gt_95', 95.0, 'gt', None, '', '>95 mL/min'),
)

_RRT_BANDS = frozenset({'hemodialysis', 'crrt', 'peritoneal_dialysis'})

_ORGAN_HYPOTHESIS_TO_HEPATIC_BAND: dict[str, tuple[str, str]] = {
    'decompensated_cirrhosis': ('child_pugh_c', 'hepatic_metric:has_child_pugh'),
    'acute_liver_failure': ('child_pugh_c', 'hepatic_metric:has_child_pugh'),
    'hepatic_failure': ('child_pugh_c', 'hepatic_metric:has_child_pugh'),
    'fulminant_hepatic_failure': ('child_pugh_c', 'hepatic_metric:has_child_pugh'),
    'advanced_liver_fibrosis_cirrhosis': ('cirrhosis_unspecified', ''),
    'cirrhosis': ('cirrhosis_unspecified', ''),
    'liver_cirrhosis': ('cirrhosis_unspecified', ''),
}

@dataclass
class DILIrankRecord:
    ltkb_id: str
    drug: str
    compound_name: str
    severity_class: int
    label_section: str
    dili_concern: str

@dataclass
class DILIrankData:
    version: str = '2.0'
    records: dict[str, DILIrankRecord] = field(default_factory = dict)
    total_compounds: int = 0

    def stats(self) -> dict[str, int]:
        bw = sum('box' in r.label_section.lower() for r in self.records.values())
        wp = len(self.records) - bw
        return dict(
            total_compounds = self.total_compounds,
            vmost_active_drugs = len(self.records),
            box_warning_drugs = bw,
            warnings_precautions_drugs = wp,
        )

def download_fda_dilirank(
    dest_path: str | Path,
    *,
    url: str = FDA_DILIRANK_XLSX_URL,
    timeout: float = 90.,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _read_xlsx_rows(source: str | Path | bytes, *, max_consecutive_empty: int = 50) -> list[dict[str, str]]:
    ns_main = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'

    def _parse_zf(zf: zipfile.ZipFile) -> list[dict[str, str]]:
        names = set(zf.namelist())
        shared: list[str] = []
        if 'xl/sharedStrings.xml' in names:
            root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in root.findall(f'{ns_main}si'):
                shared.append(''.join(t.text or '' for t in si.iter(f'{ns_main}t')))

        sheet_names = sorted(
            n for n in names if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')
        )
        if not sheet_names:
            return []

        rows: list[dict[str, str]] = []
        empty_run = 0
        with zf.open(sheet_names[0]) as fh:
            for _, elem in ET.iterparse(fh, events = ('end',)):
                if not elem.tag.endswith('}row'):
                    continue
                vals: dict[str, str] = {}
                for cell in elem:
                    if not cell.tag.endswith('}c'):
                        continue
                    ref = cell.attrib.get('r', '')
                    col = ''.join(ch for ch in ref if ch.isalpha())
                    ctype = cell.attrib.get('t')
                    v_el = cell.find(f'{ns_main}v')
                    is_el = cell.find(f'{ns_main}is')
                    text = ''
                    if exists(v_el) and exists(v_el.text):
                        if ctype == 's':
                            idx = int(v_el.text)
                            text = shared[idx] if 0 <= idx < len(shared) else ''
                        else:
                            text = v_el.text
                    elif exists(is_el):
                        text = ''.join(t.text or '' for t in is_el.iter(f'{ns_main}t'))
                    text = text.replace('\xa0', ' ').strip()
                    if text:
                        vals[col] = text
                elem.clear()
                if vals:
                    rows.append(vals)
                    empty_run = 0
                else:
                    empty_run += 1
                    if len(rows) > 5 and empty_run >= max_consecutive_empty:
                        break
        return rows

    if isinstance(source, bytes):
        with zipfile.ZipFile(io.BytesIO(source)) as zf:
            return _parse_zf(zf)
    with zipfile.ZipFile(Path(source)) as zf:
        return _parse_zf(zf)

def parse_fda_dilirank_xlsx(
    source: str | Path | bytes,
    *,
    include_withdrawn: bool = False,
    min_wp_severity: int = 5,
    salt_to_base: dict[str, str] | None = None,
) -> DILIrankData:
    rows = _read_xlsx_rows(source)
    if not rows:
        return DILIrankData()

    version = '2.0'
    header_idx = 0
    for idx, row in enumerate(rows[:5]):
        vals_lower = {v.lower() for v in row.values()}
        if 'compoundname' in vals_lower or 'ltkbid' in vals_lower:
            header_idx = idx
            break
        joined = ' '.join(row.values())
        m = re.search(r'Ver\s+([0-9.]+)', joined, re.I)
        if exists(m):
            version = m.group(1)

    header = rows[header_idx]
    col_id = next((c for c, v in header.items() if 'ltkb' in v.lower()), 'A')
    col_name = next((c for c, v in header.items() if 'compound' in v.lower()), 'B')
    col_sev = next((c for c, v in header.items() if 'severity' in v.lower()), 'C')
    col_sec = next((c for c, v in header.items() if 'label' in v.lower()), 'D')
    col_con = next((c for c, v in header.items() if 'concern' in v.lower()), 'E')

    salt_map = default(salt_to_base, {})
    out = DILIrankData(version = version, total_compounds = max(0, len(rows) - header_idx - 1))

    for row in rows[header_idx + 1:]:
        concern = row.get(col_con, '').strip()
        if concern.lower() != 'vmost-dili-concern':
            continue
        sec = row.get(col_sec, '').strip()
        sec_low = sec.lower()
        if not include_withdrawn and ('withdrawn' in sec_low or 'discontinued' in sec_low):
            continue

        is_box = 'box' in sec_low
        is_wp = 'warning' in sec_low
        if not (is_box or is_wp):
            continue

        try:
            sev = int(float(row.get(col_sev, '0') or 0))
        except ValueError:
            sev = 0
        if not is_box and sev < min_wp_severity:
            continue

        raw_name = row.get(col_name, '').strip()
        drug_slug = _canon_ndc_ingredient(raw_name, frozenset(), salt_map)
        drug_slug = DRUG_SYNONYM_TO_CANONICAL.get(drug_slug, drug_slug)
        if not drug_slug:
            continue

        rec = DILIrankRecord(
            ltkb_id = row.get(col_id, '').strip() or 'FDA-LTKB',
            drug = drug_slug,
            compound_name = raw_name,
            severity_class = sev,
            label_section = 'Boxed Warning' if is_box else 'Warnings & Precautions',
            dili_concern = 'vMost-DILI-concern',
        )
        prev = out.records.get(drug_slug)
        if (
            not exists(prev)
            or (is_box and 'box' not in prev.label_section.lower())
            or (is_box == ('box' in prev.label_section.lower()) and sev > prev.severity_class)
        ):
            out.records[drug_slug] = rec

    return out

def fetch_openfda_organ_labels(
    dest_path: str | Path | None = None,
    *,
    specs_path: str | Path = ORGAN_DOSING_SPECS_PATH,
    timeout: float = 20.,
) -> dict[str, dict[str, Any]]:
    specs_doc = load_kb(specs_path)
    drugs_spec = specs_doc.get('drugs') or {}
    systemic = {'ORAL', 'INTRAVENOUS', 'SUBCUTANEOUS', 'INTRAMUSCULAR'}
    fields = (
        'dosage_and_administration', 'use_in_specific_populations',
        'contraindications', 'boxed_warning', 'warnings_and_cautions',
    )

    def _score(rec: dict[str, Any]) -> int:
        ofda = rec.get('openfda') or {}
        routes = {str(r).upper() for r in (ofda.get('route') or ())}
        score = 100 if (routes & systemic) else -200
        if 'PRESCRIPTION' in str((ofda.get('product_type') or [''])[0]).upper():
            score += 40
        txt = ' '.join(
            ' '.join(rec.get(f) or ()) for f in ('dosage_and_administration', 'use_in_specific_populations', 'contraindications')
        ).lower()
        for kw, pts in (
            ('renal impairment', 30), ('hepatic impairment', 30), ('creatinine clearance', 25),
            ('child-pugh', 25), ('egfr', 20), ('cirrhosis', 15), ('hemodialysis', 15),
        ):
            if kw in txt:
                score += pts
        if len(ofda.get('generic_name') or ()) == 1:
            score += 10
        return score

    fetched: dict[str, dict[str, Any]] = {}
    for slug, sp in sorted(drugs_spec.items()):
        queries = sp.get('openfda_queries') or [slug.replace('_', ' ')]
        best_rec = None
        best_score = -999
        for q in queries:
            filt = (
                f'openfda.generic_name:"{q}"+AND+openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
                '+AND+(openfda.route:"ORAL"+OR+openfda.route:"INTRAVENOUS"'
                '+OR+openfda.route:"INTRAMUSCULAR"+OR+openfda.route:"SUBCUTANEOUS")'
            )
            enc = urllib.parse.quote(filt, safe = ':+"()')
            url = f'{OPENFDA_LABEL_API_URL}?search={enc}&limit=8'
            try:
                raw = json.loads(_fetch_bytes(url, timeout = timeout).decode('utf-8'))
                for rec in raw.get('results') or ():
                    sc = _score(rec)
                    if sc > best_score:
                        best_score = sc
                        best_rec = rec
                if best_score >= 150:
                    break
            except Exception:
                continue
        if exists(best_rec):
            ofda = best_rec.get('openfda') or {}
            entry: dict[str, Any] = dict(
                slug = slug,
                set_id = best_rec.get('set_id', ''),
                effective_time = best_rec.get('effective_time', ''),
                generic_name = (ofda.get('generic_name') or [sp.get('generic_name', slug.upper())])[0],
                route = ofda.get('route') or [],
            )
            for f in fields:
                if best_rec.get(f):
                    entry[f] = ' '.join(best_rec[f])
            fetched[slug] = entry

    if exists(dest_path):
        out_p = Path(dest_path)
        out_p.parent.mkdir(parents = True, exist_ok = True)
        out_p.write_text(json.dumps(fetched, indent = 2), encoding = 'utf-8')
    return fetched

def _organ_band_gates() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    cite_renal = 'KDIGO 2024 CKD Guidelines & FDA Guidance for Industry: Renal Impairment PK/Dosing'
    cite_hep = 'FDA Guidance for Industry: Hepatic Impairment PK/Dosing (Child-Turcotte-Pugh) & AASLD'
    cite_dili = 'FDA Hy\'s Law / DILI Transaminase & Bilirubin Safety Gate (ALT/AST >= 120 U/L or Bilirubin >= 3.0 mg/dL)'

    # 1. Exact contiguous 13-band partition for both cockcroft_gault_crcl and egfr (0 gaps, 0 overlaps)
    for var_name, rule_pfx, fact_pfx, has_flag, label in (
        ('cockcroft_gault_crcl', 'ORGAN_CRCL_BAND', 'crcl_eff_band', 'renal_metric:has_crcl', 'Cockcroft-Gault CrCl'),
        ('egfr', 'ORGAN_EGFR_BAND', 'egfr_eff_band', 'renal_metric:has_egfr', 'eGFR'),
    ):
        for band, lo, lo_op, hi, hi_op, desc in _RENAL_NUMERIC_BANDS:
            conds = []
            if exists(lo):
                conds.append(_cmp(var_name, lo_op, lo))
            if exists(hi):
                conds.append(_cmp(var_name, hi_op, hi))
            rules.append(_rule(
                f'{rule_pfx}_{band}', SALIENCE_ORGAN_METRIC,
                conditions = conds,
                assert_facts = [f'{fact_pfx}:{band}', has_flag],
                citation = cite_renal,
                quote = f'Classify {label} in range {desc} into contiguous renal dosing band {band}.',
            ))

    # 2. Cross-metric fallbacks: if only eGFR is provided, CrCl-labeled drugs use eGFR (and vice versa)
    for band, _, _, _, _, desc in _RENAL_NUMERIC_BANDS:
        rules.append(_rule(
            f'ORGAN_CRCL_FALLBACK_{band}', SALIENCE_BRAND_BRIDGE,
            conditions = [_present(f'egfr_eff_band:{band}'), dict(key = 'renal_metric:has_crcl', op = 'not_present')],
            assert_facts = [f'crcl_eff_band:{band}'],
            citation = cite_renal,
            quote = f'Fallback CrCl band {band} ({desc}) from eGFR when Cockcroft-Gault CrCl is not available.',
        ))
        rules.append(_rule(
            f'ORGAN_EGFR_FALLBACK_{band}', SALIENCE_BRAND_BRIDGE,
            conditions = [_present(f'crcl_eff_band:{band}'), dict(key = 'renal_metric:has_egfr', op = 'not_present')],
            assert_facts = [f'egfr_eff_band:{band}'],
            citation = cite_renal,
            quote = f'Fallback eGFR band {band} ({desc}) from Cockcroft-Gault CrCl when eGFR is not available.',
        ))

    # 3. Dialysis / RRT modality gates
    for band, keys, desc in (
        (
            'hemodialysis',
            (
                'patient_state:hemodialysis', 'patient_state:hd', 'patient_state:esrd_on_hd',
                'condition:hemodialysis', 'condition:esrd_on_hd', 'chronic:hemodialysis',
                'chronic:esrd_on_hd', 'active_intervention:emergent_hemodialysis',
            ),
            'Hemodialysis / intermittent RRT',
        ),
        (
            'crrt',
            (
                'patient_state:crrt', 'patient_state:continuous_renal_replacement_therapy',
                'condition:crrt', 'chronic:crrt', 'active_intervention:crrt',
            ),
            'Continuous renal replacement therapy (CRRT)',
        ),
        (
            'peritoneal_dialysis',
            (
                'patient_state:peritoneal_dialysis', 'patient_state:capd',
                'condition:peritoneal_dialysis', 'chronic:peritoneal_dialysis',
            ),
            'Peritoneal dialysis (CAPD/CCPD)',
        ),
    ):
        rules.append(_rule(
            f'ORGAN_RRT_{band.upper()}', SALIENCE_BRAND_BRIDGE,
            any_conditions = [_present(k) for k in keys],
            assert_facts = [f'renal_band:{band}'],
            citation = cite_renal,
            quote = f'Recognize {desc} state for dialysis-specific renal dosing rules.',
        ))

    # 4. Contiguous Child-Pugh numeric partition (0 gaps, 0 overlaps)
    for rid, conds, asserts, desc in (
        ('ORGAN_CP_BAND_BELOW_5', [_cmp('child_pugh_score', 'lt', 5.0)], ['hepatic_state:child_pugh_below_range'], 'Child-Pugh score <5 (outside cirrhosis staging scale)'),
        ('ORGAN_CP_BAND_A', [_cmp('child_pugh_score', 'gte', 5.0), _cmp('child_pugh_score', 'lt', 7.0)], ['hepatic_band:child_pugh_a', 'hepatic_metric:has_child_pugh'], 'Child-Pugh Class A (score 5-6, mild hepatic impairment)'),
        ('ORGAN_CP_BAND_B', [_cmp('child_pugh_score', 'gte', 7.0), _cmp('child_pugh_score', 'lt', 10.0)], ['hepatic_band:child_pugh_b', 'hepatic_metric:has_child_pugh'], 'Child-Pugh Class B (score 7-9, moderate hepatic impairment)'),
        ('ORGAN_CP_BAND_C', [_cmp('child_pugh_score', 'gte', 10.0)], ['hepatic_band:child_pugh_c', 'hepatic_metric:has_child_pugh'], 'Child-Pugh Class C (score 10-15, severe hepatic impairment)'),
    ):
        rules.append(_rule(rid, SALIENCE_ORGAN_METRIC, conditions = conds, assert_facts = asserts, citation = cite_hep, quote = desc))

    # 5. Hepatic clinical state fact bridges (explicit Child-Pugh classes & unspecified cirrhosis fallback)
    for rid, keys, band, desc in (
        (
            'ORGAN_HEPATIC_FACT_CP_A',
            ('hepatic:child_pugh_a', 'patient_state:child_pugh_a', 'condition:child_pugh_a', 'condition:mild_hepatic_impairment'),
            'child_pugh_a', 'Explicit Child-Pugh Class A hepatic impairment.',
        ),
        (
            'ORGAN_HEPATIC_FACT_CP_B',
            ('hepatic:child_pugh_b', 'patient_state:child_pugh_b', 'condition:child_pugh_b', 'condition:moderate_hepatic_impairment'),
            'child_pugh_b', 'Explicit Child-Pugh Class B moderate hepatic impairment.',
        ),
        (
            'ORGAN_HEPATIC_FACT_CP_C',
            (
                'hepatic:child_pugh_c', 'patient_state:child_pugh_c', 'condition:child_pugh_c',
                'condition:severe_hepatic_impairment', 'condition:decompensated_cirrhosis',
                'chronic:decompensated_cirrhosis', 'condition:acute_liver_failure',
                'chronic:acute_liver_failure', 'condition:hepatic_failure', 'chronic:hepatic_failure',
                'patient_state:severe_hepatic_impairment', 'patient_state:decompensated_cirrhosis',
            ),
            'child_pugh_c', 'Severe hepatic impairment / Child-Pugh Class C / decompensated cirrhosis / acute liver failure.',
        ),
    ):
        rules.append(_rule(
            rid, SALIENCE_BRAND_BRIDGE,
            any_conditions = [_present(k) for k in keys],
            assert_facts = [f'hepatic_band:{band}', 'hepatic_metric:has_child_pugh'],
            citation = cite_hep,
            quote = desc,
        ))

    rules.append(_rule(
        'ORGAN_HEPATIC_FACT_CIRRHOSIS_UNSPEC', SALIENCE_ORGAN_FALLBACK,
        conditions = [dict(key = 'hepatic_metric:has_child_pugh', op = 'not_present')],
        any_conditions = [
            _present(k) for k in (
                'chronic:cirrhosis', 'condition:cirrhosis', 'chronic:liver_cirrhosis',
                'condition:liver_cirrhosis', 'chronic:chronic_liver_disease',
                'condition:chronic_liver_disease', 'condition:hepatic_impairment',
            )
        ],
        assert_facts = ['hepatic_band:cirrhosis_unspecified'],
        citation = cite_hep,
        quote = 'Unstaged cirrhosis / chronic liver disease fallback when Child-Pugh class is not yet assigned.',
    ))

    # 6. Contiguous biochemical acute liver injury / DILI lab gates (0 gaps, 0 overlaps)
    for var_name, cutoff, tag, desc in (
        ('alt', 120.0, 'ALT', 'ALT >= 120 U/L (~3x ULN)'),
        ('ast', 120.0, 'AST', 'AST >= 120 U/L (~3x ULN)'),
        ('bilirubin', 3.0, 'BILI', 'Total bilirubin >= 3.0 mg/dL'),
    ):
        rules.append(_rule(
            f'ORGAN_DILI_LAB_{tag}_NORMAL', SALIENCE_ORGAN_METRIC,
            conditions = [_cmp(var_name, 'lt', cutoff)],
            assert_facts = [f'hepatic_lab:{var_name}_below_dili'],
            citation = cite_dili,
            quote = f'{tag} below acute liver injury screening threshold (<{cutoff}).',
        ))
        rules.append(_rule(
            f'ORGAN_DILI_LAB_{tag}_ELEV', SALIENCE_ORGAN_METRIC,
            conditions = [_cmp(var_name, 'gte', cutoff)],
            assert_facts = ['hepatic_band:active_liver_injury'],
            citation = cite_dili,
            quote = f'{desc} signals active hepatic injury / elevated DILI risk.',
        ))

    return rules

def compile_organ_dosing_kb(
    specs: dict[str, Any] | str | Path | None = None,
    *,
    dilirank: DILIrankData | None = None,
    ndc: OpenFDANDCData | None = None,
    openfda_labels: dict[str, dict[str, Any]] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    include_dilirank: bool = True,
    include_brand_bridges: bool = True,
) -> dict[str, Any]:
    if not exists(specs):
        spec_doc = load_kb(ORGAN_DOSING_SPECS_PATH)
    elif isinstance(specs, (str, Path)):
        spec_doc = load_kb(specs)
    else:
        spec_doc = copy.deepcopy(specs)

    live_labels: dict[str, dict[str, Any]] = {}
    if isinstance(openfda_labels, (str, Path)):
        live_labels = json.loads(Path(openfda_labels).read_text(encoding = 'utf-8'))
    elif isinstance(openfda_labels, dict):
        live_labels = openfda_labels

    wanted_drugs = (
        {_norm_drug_slug(d) for d in drug_filter if _norm_drug_slug(d)}
        if exists(drug_filter) else None
    )

    rules: list[dict[str, Any]] = _organ_band_gates()
    used_drugs: set[str] = set()
    renal_rule_count = 0
    hepatic_rule_count = 0
    dilirank_rule_count = 0
    renal_drugs: set[str] = set()
    hepatic_drugs: set[str] = set()
    dilirank_drugs: set[str] = set()
    drug_display: dict[str, str] = {}

    drugs_spec = spec_doc.get('drugs') or {}
    for raw_slug in sorted(drugs_spec):
        drug = _norm_drug_slug(raw_slug)
        if not drug or (exists(wanted_drugs) and drug not in wanted_drugs):
            continue
        sp = drugs_spec[raw_slug]
        live = live_labels.get(raw_slug) or live_labels.get(drug) or {}
        generic_name = str(live.get('generic_name') or sp.get('generic_name') or drug.replace('_', ' ').upper())
        set_id = str(live.get('set_id') or sp.get('fda_set_id') or 'dailymed')
        eff_time = str(live.get('effective_time') or sp.get('fda_effective_time') or '')
        renal_metric = str(sp.get('renal_metric', 'crcl')).lower()
        num_pfx = 'egfr_eff_band' if renal_metric == 'egfr' else 'crcl_eff_band'

        drug_display[drug] = generic_name
        r_tiers = list(sp.get('renal_tiers') or ())
        h_tiers = list(sp.get('hepatic_tiers') or ())

        has_dedicated_hd = any(t.get('bands') == ['hemodialysis'] for t in r_tiers)
        has_dedicated_crrt = any(t.get('bands') == ['crrt'] for t in r_tiers)

        # Compile renal tiers with strictly unique saliences per drug (0 output collisions)
        used_r_sals: set[int] = set()
        for idx, t in enumerate(r_tiers):
            used_drugs.add(drug)
            renal_drugs.add(drug)
            renal_rule_count += 1

            label = slugify_label(t['label'])
            action = slugify_label(t.get('action', 'dose_reduce'))
            dose_text = str(t['dose']).strip()
            quote_text = str(t.get('quote', dose_text)).strip()
            sec = str(t.get('section', '2/8.6')).strip()
            bands = list(t.get('bands') or ())

            is_avoid = action == 'avoid'
            is_rrt_only = bool(bands) and all(b in _RRT_BANDS for b in bands)
            base_sal = (
                SALIENCE_ORGAN_AVOID if is_avoid else
                SALIENCE_ORGAN_RRT if is_rrt_only else
                SALIENCE_ORGAN_MONITOR if action == 'monitor' else
                SALIENCE_ORGAN_DOSE
            )
            sal = base_sal - idx
            while sal in used_r_sals:
                sal -= 1
            used_r_sals.add(sal)

            conds: list[dict[str, Any]] = [_present(f'organ_drug:{drug}')]
            if not is_rrt_only:
                if has_dedicated_hd and 'hemodialysis' not in bands:
                    conds.append(dict(key = 'renal_band:hemodialysis', op = 'not_present'))
                if has_dedicated_crrt and 'crrt' not in bands:
                    conds.append(dict(key = 'renal_band:crrt', op = 'not_present'))

            band_conds = [
                _present(f'renal_band:{b}') if b in _RRT_BANDS else _present(f'{num_pfx}:{b}')
                for b in bands
            ]
            rid_kind = 'AVOID' if is_avoid else 'DOSE'
            alert_pfx = 'renal_avoid' if is_avoid else 'renal_dose_adjust'
            eff_tag = f', eff {eff_time}' if eff_time else ''
            cite = f'FDA DailyMed SPL {generic_name} (set_id:{set_id}{eff_tag}, Sec {sec})'
            assert_list = [f'renal_avoid:{drug}'] if is_avoid else [f'renal_adjusted:{drug}']

            rules.append(_rule(
                f'ORGAN_RENAL_{rid_kind}_{drug}__{label}', sal,
                conditions = conds,
                any_conditions = band_conds,
                assert_facts = assert_list,
                alerts = [f'{alert_pfx}:{drug}:{label}:{action}'],
                outputs = [dict(name = f'renal_dosing:{drug}', value = f'{action.upper()}: {dose_text}')],
                citation = cite,
                quote = f'{dose_text} — {quote_text}',
            ))

        # Compile hepatic tiers with strictly unique saliences per drug (0 output collisions)
        used_h_sals: set[int] = set()
        for idx, t in enumerate(h_tiers):
            used_drugs.add(drug)
            hepatic_drugs.add(drug)
            hepatic_rule_count += 1

            label = slugify_label(t['label'])
            action = slugify_label(t.get('action', 'dose_reduce'))
            dose_text = str(t['dose']).strip()
            quote_text = str(t.get('quote', dose_text)).strip()
            sec = str(t.get('section', '2/8.7')).strip()
            bands = list(t.get('bands') or ())

            is_avoid = action == 'avoid'
            base_sal = (
                SALIENCE_ORGAN_AVOID if is_avoid else
                SALIENCE_ORGAN_MONITOR if action == 'monitor' else
                SALIENCE_ORGAN_DOSE
            )
            sal = base_sal - idx
            while sal in used_h_sals:
                sal -= 1
            used_h_sals.add(sal)

            band_conds = [_present(f'hepatic_band:{b}') for b in bands]
            rid_kind = 'AVOID' if is_avoid else 'DOSE'
            alert_pfx = 'hepatic_avoid' if is_avoid else 'hepatic_dose_adjust'
            eff_tag = f', eff {eff_time}' if eff_time else ''
            cite = f'FDA DailyMed SPL {generic_name} (set_id:{set_id}{eff_tag}, Sec {sec})'
            assert_list = [f'hepatic_avoid:{drug}'] if is_avoid else [f'hepatic_adjusted:{drug}']

            rules.append(_rule(
                f'ORGAN_HEPATIC_{rid_kind}_{drug}__{label}', sal,
                conditions = [_present(f'organ_drug:{drug}')],
                any_conditions = band_conds,
                assert_facts = assert_list,
                alerts = [f'{alert_pfx}:{drug}:{label}:{action}'],
                outputs = [dict(name = f'hepatic_dosing:{drug}', value = f'{action.upper()}: {dose_text}')],
                citation = cite,
                quote = f'{dose_text} — {quote_text}',
            ))

    # Compile FDA NCTR DILIrank 2.0 broad hepatotoxicity risk rules (vMost-DILI-concern active US drugs)
    if include_dilirank and exists(dilirank):
        for drug, rec in sorted(dilirank.records.items()):
            if exists(wanted_drugs) and drug not in wanted_drugs:
                continue
            used_drugs.add(drug)
            dilirank_drugs.add(drug)
            dilirank_rule_count += 1
            drug_display.setdefault(drug, rec.compound_name)

            is_box = 'box' in rec.label_section.lower()
            sal = SALIENCE_DILIRANK_BOX if is_box else SALIENCE_DILIRANK_WP
            sec_tag = 'box_warning' if is_box else 'warning_precaution'
            rid_pfx = 'DILIRANK_BOX_' if is_box else 'DILIRANK_WP_'
            cite = (
                f'FDA NCTR DILIrank {dilirank.version} '
                f'({rec.ltkb_id}, {rec.label_section}, Severity {rec.severity_class}/8)'
            )
            quote = (
                f'{rec.compound_name} is classified as FDA {rec.dili_concern} '
                f'(SeverityClass {rec.severity_class}/8, {rec.label_section}); avoid or monitor LFTs closely in moderate-to-severe hepatic impairment or active liver injury.'
            )
            dili_conds = [
                _present(f'organ_drug:{drug}'),
                dict(key = f'hepatic_avoid:{drug}', op = 'not_present'),
            ]
            if not is_box:
                dili_conds.append(dict(key = f'hepatic_adjusted:{drug}', op = 'not_present'))
            rules.append(_rule(
                f'{rid_pfx}{drug}', sal,
                conditions = dili_conds,
                any_conditions = [
                    _present('hepatic_band:child_pugh_b'),
                    _present('hepatic_band:child_pugh_c'),
                    _present('hepatic_band:active_liver_injury'),
                    _present('hepatic_band:cirrhosis_unspecified'),
                ],
                assert_facts = [f'hepatic_dili_risk:{drug}'],
                alerts = [f'hepatic_dili_risk:{drug}:{sec_tag}:sev{rec.severity_class}'],
                outputs = [dict(
                    name = f'hepatic_dili_risk:{drug}',
                    value = f'HIGH DILI CONCERN (FDA DILIrank Severity {rec.severity_class}/8, {rec.label_section}): monitor LFTs or choose lower-hepatotoxicity alternative',
                )],
                citation = cite,
                quote = quote,
            ))

    # Drug normalization bridges (forward prescribing + active/home meds; NOT intervention_given so stopping retracts!)
    norm_prefixes = ('drug', 'proposed_drug', 'active_intervention', 'therapy.regimen', 'home_med', 'co_med')
    canonical_synonyms: dict[str, list[str]] = defaultdict(list)
    for synonym, canonical in DRUG_SYNONYM_TO_CANONICAL.items():
        canonical_synonyms[canonical].append(synonym)

    spec_ver = str(spec_doc.get('version', '2026.12'))
    for drug in sorted(used_drugs):
        aliases = list(dict.fromkeys((drug, *canonical_synonyms.get(drug, ()))))
        disp = drug_display.get(drug, drug.replace('_', ' '))
        rules.append(_rule(
            f'ORGAN_DRUG_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(f'{pfx}:{alias}') for alias in aliases for pfx in norm_prefixes],
            assert_facts = [f'organ_drug:{drug}'],
            citation = f'FDA DailyMed SPL + DILIrank Organ Dosing KB ({spec_ver})',
            quote = f'Normalize medication {disp} for renal/hepatic organ-impairment dosing evaluation.',
        ))

    brand_map: dict[str, list[str]] = {}
    if include_brand_bridges:
        raw_brands: dict[str, list[str]] = {}
        raw_disp: dict[str, str] = {}
        if exists(ndc):
            raw_brands.update(ndc.brand_to_ingredients)
            raw_disp.update(ndc.brand_display)
        for bslug, ings in SUPPLEMENTAL_BRAND_TO_INGREDIENTS.items():
            raw_brands.setdefault(bslug, list(ings))
            raw_disp.setdefault(bslug, bslug.replace('_', ' ').title())

        brand_rules, brand_map = compile_brand_bridge_rules(
            raw_brands, used_drugs,
            version = ndc.version if exists(ndc) else 'supplemental',
            brand_display = raw_disp,
            include_eval_bridges = True,
            include_comed_bridges = True,
            include_exposed_bridges = False,
        )
        rules.extend(brand_rules)

    dili_ver = dilirank.version if exists(dilirank) else 'none'
    ndc_ver = ndc.version if exists(ndc) else 'none'
    return dict(
        name = 'FDA DailyMed SPL + FDA NCTR DILIrank 2.0 Renal & Hepatic Dosing KB',
        version = f'fda-spl-{spec_ver}+dilirank-{dili_ver}',
        source = 'FDA DailyMed SPL (openFDA drug/label) + FDA NCTR DILIrank 2.0 + openFDA NDC',
        guideline = 'FDA Prescribing Information Sec 2/8.6/8.7 + KDIGO 2024 + FDA NCTR DILIrank 2.0',
        provenance = dict(
            sources = [
                'FDA DailyMed SPL Prescribing Information (openFDA drug/label API, public domain)',
                f'FDA NCTR DILIrank {dili_ver} (https://www.fda.gov/media/113052/download)',
                f'openFDA NDC Directory ({ndc_ver})',
            ],
            stats = dict(
                total_drugs = len(used_drugs),
                fda_spl_renal_drugs = len(renal_drugs),
                fda_spl_hepatic_drugs = len(hepatic_drugs),
                dilirank_vmost_drugs = len(dilirank_drugs),
                renal_dosing_rules = renal_rule_count,
                hepatic_dosing_rules = hepatic_rule_count,
                dilirank_rules = dilirank_rule_count,
                brand_mappings = len(brand_map),
                total_rules = len(rules),
            ),
            brand_to_ingredients = brand_map,
        ),
        reactive = dict(binds = [], rules = rules),
    )

def build_and_save_organ_dosing_kb(
    output_path: str | Path = DEFAULT_ORGAN_DOSING_KB_PATH,
    *,
    specs_path: str | Path = ORGAN_DOSING_SPECS_PATH,
    dilirank_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    openfda_labels_path: str | Path | None = None,
    include_dilirank: bool = True,
    include_brand_bridges: bool = True,
    drug_filter: Iterable[str] | None = None,
    timeout: float = 90.,
) -> dict[str, Any]:
    dilirank_data: DILIrankData | None = None
    if include_dilirank:
        src = dilirank_path if exists(dilirank_path) else _fetch_bytes(FDA_DILIRANK_XLSX_URL, timeout = timeout)
        dilirank_data = parse_fda_dilirank_xlsx(src)

    ndc_data: OpenFDANDCData | None = None
    if include_brand_bridges and exists(ndc_path):
        spec_drugs = set((load_kb(specs_path).get('drugs') or {}).keys())
        dili_drugs = set(dilirank_data.records) if exists(dilirank_data) else set()
        ndc_data = parse_openfda_ndc_json(ndc_path, known_drugs = spec_drugs | dili_drugs)

    kb = compile_organ_dosing_kb(
        specs_path,
        dilirank = dilirank_data,
        ndc = ndc_data,
        openfda_labels = openfda_labels_path,
        drug_filter = drug_filter,
        include_dilirank = include_dilirank,
        include_brand_bridges = include_brand_bridges,
    )
    save_kb(kb, output_path)
    return kb

def load_organ_dosing_kb(path: str | Path = DEFAULT_ORGAN_DOSING_KB_PATH) -> dict[str, Any]:
    return load_kb(path)

def build_organ_dosing_engine(
    kb: dict[str, Any] | str | Path | None = None,
    *,
    backend: Any = None,
) -> ExpertEngine:
    if not exists(kb):
        return ExpertEngine.from_file(DEFAULT_ORGAN_DOSING_KB_PATH, backend = backend)
    if isinstance(kb, (str, Path)):
        return ExpertEngine.from_file(kb, backend = backend)
    return ExpertEngine.from_dict(kb, backend = backend)

def _filter_organ_dosing_rules(
    rules: list[dict[str, Any]],
    wanted_drugs: set[str],
) -> list[dict[str, Any]]:
    gate_prefixes = (
        'ORGAN_CRCL_', 'ORGAN_EGFR_', 'ORGAN_RRT_',
        'ORGAN_CP_BAND_', 'ORGAN_HEPATIC_FACT_', 'ORGAN_DILI_LAB_',
    )
    out: list[dict[str, Any]] = []
    for rule in rules:
        rid = rule['id']
        if rid.startswith(gate_prefixes):
            out.append(rule)
        elif rid.startswith('ORGAN_DRUG_'):
            if rid.removeprefix('ORGAN_DRUG_') in wanted_drugs:
                out.append(rule)
        elif rid.startswith(('ORGAN_RENAL_', 'ORGAN_HEPATIC_', 'DILIRANK_')):
            if any(
                c.get('key', '').startswith('organ_drug:') and c['key'].removeprefix('organ_drug:') in wanted_drugs
                for c in rule.get('conditions', ())
            ):
                out.append(rule)
        elif rid.startswith(('NDC_BRAND_', 'NDC_COMED_')):
            if any(
                isinstance(af, str) and ':' in af and af.split(':', 1)[1] in wanted_drugs
                for af in rule.get('assert_facts', ())
            ):
                out.append(rule)
    return out

def compose_with_organ_dosing(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    organ_kb: dict[str, Any] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    include_dilirank: bool = True,
    auto_bridge_hypotheses: bool = True,
    auto_bridge_regimens: bool = True,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(organ_kb):
        kb = load_organ_dosing_kb()
    elif isinstance(organ_kb, (str, Path)):
        kb = load_kb(organ_kb)
    else:
        kb = copy.deepcopy(organ_kb)

    version = str(kb.get('version', 'fda-organ'))
    brand_map = (kb.get('provenance') or {}).get('brand_to_ingredients') or {}
    rules = list((kb.get('reactive') or {}).get('rules', ()))

    if not include_dilirank:
        rules = [r for r in rules if not r['id'].startswith('DILIRANK_')]
    if exists(drug_filter):
        wanted = set(expand_drug_inputs(drug_filter, brand_map))
        rules = _filter_organ_dosing_rules(rules, wanted)

    avail_drugs = {r['id'].removeprefix('ORGAN_DRUG_') for r in rules if r['id'].startswith('ORGAN_DRUG_')}
    bridges: list[dict[str, Any]] = []

    if auto_bridge_regimens:
        bridges.extend(_auto_regimen_bridges(
            bundle, avail_drugs,
            rule_prefix = 'ORGAN_BRIDGE_REGIMEN',
            target_fact_prefix = 'organ_drug',
            citation = f'FDA Organ Dosing ({version}) Clinical Bridge',
        ))

    hyp_kb = bundle.get('hypotheses')
    if auto_bridge_hypotheses and isinstance(hyp_kb, dict):
        for hid, _ in _iter_keyed(hyp_kb.get('hypotheses', {})):
            mapping = _ORGAN_HYPOTHESIS_TO_HEPATIC_BAND.get(hid)
            if not exists(mapping):
                continue
            band, extra_flag = mapping
            conds: list[dict[str, Any]] = [_present(f'hypothesis:{hid}')]
            sal = SALIENCE_BRAND_BRIDGE
            if band == 'cirrhosis_unspecified':
                conds.append(dict(key = 'hepatic_metric:has_child_pugh', op = 'not_present'))
                sal = SALIENCE_ORGAN_FALLBACK
            asserts = [f'hepatic_band:{band}']
            if extra_flag:
                asserts.append(extra_flag)
            bridges.append(_rule(
                f'ORGAN_BRIDGE_HYP_{hid}', sal,
                conditions = conds,
                assert_facts = asserts,
                citation = f'FDA Organ Dosing ({version}) Clinical Bridge',
                quote = f'Bridge concluded hypothesis {hid} to hepatic dosing band {band}.',
            ))

    return _merge_reactive_rules(bundle, (*rules, *bridges))

def attach_organ_dosing(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    organ_kb = None,
    drug_filter = None,
    include_dilirank: bool = True,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_organ_dosing(
        base_kb, organ_kb = organ_kb, drug_filter = drug_filter,
        include_dilirank = include_dilirank,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

def check_organ_dosing(
    drugs: str | Iterable[str],
    *,
    egfr: float | None = None,
    crcl: float | None = None,
    child_pugh: str | int | float | None = None,
    dialysis: str | bool | None = None,
    conditions: Iterable[str] = (),
    measurements: dict[str, Any] | None = None,
    patient_profile: dict[str, Any] | None = None,
    include_dilirank: bool = True,
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    org_engine = engine if exists(engine) else build_organ_dosing_engine()
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    drug_slugs = [_norm_drug_slug(d) for d in drug_list if _norm_drug_slug(d)]

    meas = dict(measurements or {})
    if exists(egfr):
        meas['egfr'] = float(egfr)
    if exists(crcl):
        meas['cockcroft_gault_crcl'] = float(crcl)

    profile = copy.deepcopy(dict(patient_profile or {}))
    if exists(child_pugh):
        if isinstance(child_pugh, (int, float)) and not isinstance(child_pugh, bool):
            profile['child_pugh_score'] = float(child_pugh)
        else:
            profile['child_pugh_class'] = str(child_pugh)
    if exists(dialysis) and dialysis:
        profile['dialysis'] = dialysis

    reactive_facts = [f'drug:{d}' for d in drug_slugs]
    for raw in conditions:
        slug = slugify_label(raw)
        if slug:
            reactive_facts.append(f'condition:{slug}')

    out = org_engine.run(
        patient_profile = profile or None,
        measurements = meas or None,
        reactive_facts = reactive_facts,
    )
    reactive_out = out['reactive']
    provenance = reactive_out.get('active_rule_provenance') or {}
    active_rules = list(reactive_out.get('active_rules') or ())
    raw_outputs = {k: v['value'] for k, v in (reactive_out.get('outputs') or {}).items()}

    records: list[dict[str, Any]] = []
    alerts: list[str] = []
    avoid_drugs: set[str] = set()
    dose_adjust_drugs: set[str] = set()
    dili_risk_drugs: set[str] = set()
    fired_rules: set[str] = set()

    for alert in reactive_out.get('alerts') or ():
        parts = alert.split(':', 3)
        if len(parts) != 4:
            continue
        pfx, drug, tier_or_sec, action_or_sev = parts
        if pfx not in ('renal_avoid', 'renal_dose_adjust', 'hepatic_avoid', 'hepatic_dose_adjust', 'hepatic_dili_risk'):
            continue
        if pfx == 'hepatic_dili_risk' and not include_dilirank:
            continue

        if pfx == 'renal_avoid':
            organ, action, rid = 'renal', 'avoid', f'ORGAN_RENAL_AVOID_{drug}__{tier_or_sec}'
            out_val = raw_outputs.get(f'renal_dosing:{drug}', '')
            avoid_drugs.add(drug)
        elif pfx == 'renal_dose_adjust':
            organ, action, rid = 'renal', action_or_sev, f'ORGAN_RENAL_DOSE_{drug}__{tier_or_sec}'
            out_val = raw_outputs.get(f'renal_dosing:{drug}', '')
            dose_adjust_drugs.add(drug)
        elif pfx == 'hepatic_avoid':
            organ, action, rid = 'hepatic', 'avoid', f'ORGAN_HEPATIC_AVOID_{drug}__{tier_or_sec}'
            out_val = raw_outputs.get(f'hepatic_dosing:{drug}', '')
            avoid_drugs.add(drug)
        elif pfx == 'hepatic_dose_adjust':
            organ, action, rid = 'hepatic', action_or_sev, f'ORGAN_HEPATIC_DOSE_{drug}__{tier_or_sec}'
            out_val = raw_outputs.get(f'hepatic_dosing:{drug}', '')
            dose_adjust_drugs.add(drug)
        else:
            organ, action = 'hepatic', 'dili_risk'
            rid = f'DILIRANK_BOX_{drug}' if tier_or_sec == 'box_warning' else f'DILIRANK_WP_{drug}'
            out_val = raw_outputs.get(f'hepatic_dili_risk:{drug}', '')
            dili_risk_drugs.add(drug)

        rule_prov = provenance.get(rid, {}) if rid in active_rules else {}
        alerts.append(alert)
        if rid in active_rules:
            fired_rules.add(rid)
        records.append(dict(
            drug = drug,
            organ = organ,
            tier = tier_or_sec,
            action = action,
            severity = pfx,
            recommendation = out_val,
            alert = alert,
            rule_id = rid if rid in active_rules else '',
            citation = rule_prov.get('citation', ''),
            quote = rule_prov.get('quote', ''),
        ))

    return dict(
        queried_drugs = drug_slugs,
        actionable = bool(records),
        avoid_drugs = sorted(avoid_drugs),
        dose_adjust_drugs = sorted(dose_adjust_drugs),
        dili_risk_drugs = sorted(dili_risk_drugs),
        recommendations = records,
        outputs = raw_outputs,
        alerts = sorted(alerts),
        fired_organ_rules = sorted(fired_rules),
        derived_profile_metrics = out.get('profile_metrics', {}),
        kb_version = org_engine.metadata.get('version', ''),
        last_reactive_stats = reactive_out.get('alpha_stats', {}),
    )
