import copy
from collections import defaultdict
from dataclasses import dataclass, field
import html as hmod
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Iterator

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, default, engine_backend_cache_key, exists, load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import (
    DRUG_SYNONYM_TO_CANONICAL,
    KB_DIR,
    OPENFDA_NDC_ZIP_URL,
    SALIENCE_BRAND_BRIDGE,
    SALIENCE_NORM_BRIDGE,
    SUPPLEMENTAL_BRAND_TO_INGREDIENTS,
    OpenFDANDCData,
    _auto_regimen_bridges,
    _cmp,
    _download_file,
    _fetch_bytes,
    _merge_reactive_rules,
    _norm_drug_slug,
    _present,
    _resolve_base_bundle,
    _rule,
    compile_brand_bridge_rules,
    expand_drug_inputs,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_PK_DDI_KB_PATH = KB_DIR / 'pk_ddi_fda.json.gz'
PK_PD_BURDEN_SPECS_PATH = KB_DIR / 'pk_pd_burden_specs.yml'
FDA_CYP_CLINICAL_URL = (
    'https://www.fda.gov/drugs/drug-interactions-labeling/'
    'healthcare-professionals-fdas-examples-drugs-interact-cyp-enzymes-and-transporter-systems'
)

DEFAULT_HTTP_TIMEOUT = 60.
MIN_DRUG_SLUG_LEN = 3

SALIENCE_PK_AGE_GATE = 96
SALIENCE_PK_AVOID = 56
SALIENCE_PK_INDUCER_LOE = 55
SALIENCE_PK_PHENOCONVERSION = 54
SALIENCE_PD_BURDEN_HIGH = 52
SALIENCE_PK_DOSE_ADJUST = 50
SALIENCE_PK_TRANSPORTER = 48
SALIENCE_PD_BURDEN_WARN = 46

_FDA_HEADER_TO_ROLE = (
    ('strg inh', 'strong_inhibitor'),
    ('mod inh', 'moderate_inhibitor'),
    ('wk inh', 'weak_inhibitor'),
    ('strg ind', 'strong_inducer'),
    ('mod ind', 'moderate_inducer'),
    ('wk ind', 'weak_inducer'),
    ('mod sens sub', 'moderate_sensitive_substrate'),
    ('sens sub', 'sensitive_substrate'),
    ('trnsp inh', 'transporter_inhibitor'),
    ('trnsp ind', 'transporter_inducer'),
    ('trnsp sub', 'transporter_substrate'),
)

_CYP_TOKEN_RE = re.compile(r'\b(?:CYP)?(1A2|2B6|2C8|2C9|2C19|2D6|3A)\b', re.I)

_CYP_CANON = {
    '1A2': 'cyp1a2', '2B6': 'cyp2b6', '2C8': 'cyp2c8', '2C9': 'cyp2c9',
    '2C19': 'cyp2c19', '2D6': 'cyp2d6', '3A': 'cyp3a4',
}

_CYP_LABELS = {
    'cyp1a2': 'CYP1A2', 'cyp2b6': 'CYP2B6', 'cyp2c8': 'CYP2C8', 'cyp2c9': 'CYP2C9',
    'cyp2c19': 'CYP2C19', 'cyp2d6': 'CYP2D6', 'cyp3a4': 'CYP3A4',
}

_TRNSP_PATTERNS = (
    (re.compile(r'\bP-?gp\b', re.I), ('p_gp',)),
    (re.compile(r'\bBCRP\b', re.I), ('bcrp',)),
    (re.compile(r'\bOATP1B1\b', re.I), ('oatp1b1',)),
    (re.compile(r'\bOATP1B3\b', re.I), ('oatp1b3',)),
    (re.compile(r'\bOATP1B\b', re.I), ('oatp1b1', 'oatp1b3')),
    (re.compile(r'\bOAT1\b', re.I), ('oat1',)),
    (re.compile(r'\bOAT3\b', re.I), ('oat3',)),
    (re.compile(r'\bOCT2\b', re.I), ('oct2',)),
    (re.compile(r'\bMATE1\b', re.I), ('mate1',)),
    (re.compile(r'\bMATE2-?K\b', re.I), ('mate2k',)),
)

_TRNSP_LABELS = {
    'p_gp': 'P-gp', 'bcrp': 'BCRP', 'oatp1b1': 'OATP1B1', 'oatp1b3': 'OATP1B3',
    'oat1': 'OAT1', 'oat3': 'OAT3', 'oct2': 'OCT2', 'mate1': 'MATE1', 'mate2k': 'MATE2-K',
}

_FDA_DRUG_ALIASES = {
    'dabigatran_etexilate': 'dabigatran',
    'oseltamivir_carboxylate': 'oseltamivir',
    'st_john_s_wort': 'st_johns_wort',
    'tobacco_smoking': 'smoking',
}

_SKIP_FDA_DRUGS = frozenset({'oral_contraceptives'})

_CYP_PRODRUG_SUBSTRATES = frozenset({
    ('codeine', 'cyp2d6'),
    ('tamoxifen', 'cyp2d6'),
    ('tramadol', 'cyp2d6'),
    ('clopidogrel', 'cyp2c19'),
})

# helpers

def _unique_pairs(items: list[str]) -> Iterator[tuple[str, str]]:
    for i, first in enumerate(items):
        for second in items[i + 1:]:
            yield first, second

def _pairwise_conds(drug_a: str, drug_b: str) -> dict[str, list[dict[str, str]]]:
    return dict(
        conditions = [_present(f'pk_present:{drug_a}'), _present(f'pk_present:{drug_b}')],
        any_conditions = [_present(f'pk_drug:{drug_a}'), _present(f'pk_drug:{drug_b}')],
    )

def _load_spec_doc(specs: dict[str, Any] | str | Path | None) -> dict[str, Any]:
    if not exists(specs):
        return load_kb(PK_PD_BURDEN_SPECS_PATH)
    if isinstance(specs, (str, Path)):
        return load_kb(specs)
    return copy.deepcopy(specs)

def _norm_drug_set(raw_items: Iterable[str], wanted: set[str] | None = None) -> list[str]:
    slugs = {_norm_drug_slug(d) for d in raw_items if _norm_drug_slug(d)}
    if exists(wanted):
        slugs &= wanted
    return sorted(slugs)

def _strip_html(raw: str) -> str:
    cleaned = re.sub(r'<[^>]+>', ' ', raw)
    return re.sub(r'\s+', ' ', hmod.unescape(cleaned)).strip()

def _clean_fda_drug_cell(text: str) -> list[str]:
    clean = re.sub(r'\s*\([^)]*\)', '', text)
    clean = re.sub(r'(?<=[a-zA-Z])\s+\d+(?:\s*,\s*\d+)*\b', '', clean)
    clean = re.sub(r'[\*\u2020\u2021]+', '', clean).strip()
    if not clean:
        return []

    out: list[str] = []
    for part in re.split(r'\s*(?:/|;|\band\b)\s*', clean, flags = re.I):
        slug = _norm_drug_slug(part)
        slug = _FDA_DRUG_ALIASES.get(slug, slug)
        if slug and len(slug) >= MIN_DRUG_SLUG_LEN and not slug.isdigit() and slug not in _SKIP_FDA_DRUGS:
            out.append(slug)
    return list(dict.fromkeys(out))

def _extract_cyps(cell_text: str) -> list[str]:
    return list(dict.fromkeys(
        _CYP_CANON[tok.upper()]
        for tok in _CYP_TOKEN_RE.findall(cell_text)
        if tok.upper() in _CYP_CANON
    ))

def _extract_transporters(cell_text: str) -> list[str]:
    found: list[str] = []
    for pattern, slugs in _TRNSP_PATTERNS:
        if pattern.search(cell_text):
            found.extend(slugs)
    return list(dict.fromkeys(found))

# data container & FDA HTML parser

@dataclass
class FDACYPTransporterData:
    version: str = 'fda-2026'
    drug_names: dict[str, str] = field(default_factory = dict)
    strong_inhibitors: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    moderate_inhibitors: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    weak_inhibitors: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    strong_inducers: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    moderate_inducers: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    weak_inducers: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    sensitive_substrates: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    moderate_sensitive_substrates: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    transporter_inhibitors: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    transporter_inducers: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))
    transporter_substrates: dict[str, set[str]] = field(default_factory = lambda: defaultdict(set))

    def role_tables(self) -> dict[str, dict[str, set[str]]]:
        return dict(
            strong_inhibitor = self.strong_inhibitors,
            moderate_inhibitor = self.moderate_inhibitors,
            weak_inhibitor = self.weak_inhibitors,
            strong_inducer = self.strong_inducers,
            moderate_inducer = self.moderate_inducers,
            weak_inducer = self.weak_inducers,
            sensitive_substrate = self.sensitive_substrates,
            moderate_sensitive_substrate = self.moderate_sensitive_substrates,
            transporter_inhibitor = self.transporter_inhibitors,
            transporter_inducer = self.transporter_inducers,
            transporter_substrate = self.transporter_substrates,
        )

    def all_drugs(self) -> set[str]:
        out: set[str] = set()
        for key, tbl in self.role_tables().items():
            if key in ('weak_inhibitor', 'weak_inducer'):
                continue
            for vals in tbl.values():
                out.update(vals)
        return out

    def stats(self) -> dict[str, int]:
        return dict(
            drugs = len(self.all_drugs()),
            strong_inhibitors = sum(len(v) for v in self.strong_inhibitors.values()),
            moderate_inhibitors = sum(len(v) for v in self.moderate_inhibitors.values()),
            strong_inducers = sum(len(v) for v in self.strong_inducers.values()),
            moderate_inducers = sum(len(v) for v in self.moderate_inducers.values()),
            sensitive_substrates = sum(len(v) for v in self.sensitive_substrates.values()),
            moderate_sensitive_substrates = sum(len(v) for v in self.moderate_sensitive_substrates.values()),
            transporter_inhibitors = sum(len(v) for v in self.transporter_inhibitors.values()),
            transporter_inducers = sum(len(v) for v in self.transporter_inducers.values()),
            transporter_substrates = sum(len(v) for v in self.transporter_substrates.values()),
        )

def download_fda_cyp_html(
    dest_path: str | Path,
    *,
    url: str = FDA_CYP_CLINICAL_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _match_fda_header_role(header: str) -> str:
    low = ' '.join(header.lower().split())
    for needle, role in _FDA_HEADER_TO_ROLE:
        if needle in low:
            return role
    return ''

def parse_fda_cyp_html(
    source: str | Path | bytes,
    *,
    salt_to_base: dict[str, str] | None = None,
    include_supplemental: bool = True,
    specs_path: str | Path = PK_PD_BURDEN_SPECS_PATH,
) -> FDACYPTransporterData:
    if isinstance(source, bytes):
        raw_html = source.decode('utf-8', errors = 'replace')
    elif isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith('<')):
        raw_html = Path(source).read_text(encoding = 'utf-8', errors = 'replace')
    else:
        raw_html = source

    m_ver = re.search(r'Content current as of:\s*([0-9/.\-]+)', raw_html, re.I)
    version = f'fda-{m_ver.group(1).strip()}' if exists(m_ver) else 'fda-clinical'
    salt_map = default(salt_to_base, {})
    data = FDACYPTransporterData(version = version)
    role_tables = data.role_tables()

    drug_col = 0
    col_roles: list[tuple[int, str]] = []
    for row_html in re.findall(r'<tr\b[^>]*>(.*?)</tr>', raw_html, flags = re.I | re.S):
        cells = [_strip_html(c) for c in re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>', row_html, flags = re.I | re.S)]
        if not cells:
            continue
        if any('drug or other substance' in c.lower() for c in cells):
            drug_col = next((i for i, c in enumerate(cells) if 'drug' in c.lower()), 0)
            col_roles = [(i, role) for i, c in enumerate(cells) if (role := _match_fda_header_role(c))]
            continue
        if not col_roles or len(cells) <= drug_col:
            continue

        for raw_slug in _clean_fda_drug_cell(cells[drug_col]):
            slug = salt_map.get(raw_slug, raw_slug)
            data.drug_names.setdefault(slug, slug.replace('_', ' '))
            for col_idx, role_name in col_roles:
                if col_idx >= len(cells) or not cells[col_idx]:
                    continue
                bucket = role_tables[role_name]
                extractor = _extract_transporters if role_name.startswith('transporter_') else _extract_cyps
                for target in extractor(cells[col_idx]):
                    bucket[target].add(slug)

    if include_supplemental and Path(specs_path).exists():
        specs = load_kb(specs_path)
        role_map = data.role_tables()
        for raw_drug, roles in (specs.get('supplemental_pk_roles') or {}).items():
            dslug = salt_map.get(_norm_drug_slug(raw_drug), _norm_drug_slug(raw_drug))
            if not dslug:
                continue
            data.drug_names.setdefault(dslug, dslug.replace('_', ' '))
            for role_name, targets in (roles or {}).items():
                bucket = role_map.get(role_name)
                if exists(bucket):
                    for target in targets or ():
                        bucket[str(target).strip().lower()].add(dslug)

    return data

# compiler emitters

def _emit_cyp_rules(
    data: FDACYPTransporterData,
    spec_doc: dict[str, Any],
    keep_pair: Callable[[str, str], bool],
    disp: Callable[[str], str],
    add: Callable[[dict[str, Any], str], None],
    used_drugs: set[str],
):
    cyp_tiers = (
        (
            'AVOID_INH', SALIENCE_PK_AVOID, 'pk_avoid', 'cyp_inh',
            data.strong_inhibitors, data.sensitive_substrates,
            'Strong {enz} inhibitor ({perp}) increases AUC of sensitive {enz} substrate ({vic}) >=5-fold; avoid combination or choose non-{enz} alternative.',
            'AVOID: Strong {enz} inhibition (>=5x AUC increase expected)',
        ),
        (
            'DOSE_INH_MS', SALIENCE_PK_DOSE_ADJUST, 'pk_dose_adjust', 'cyp_inh',
            data.strong_inhibitors, data.moderate_sensitive_substrates,
            'Strong {enz} inhibitor ({perp}) increases AUC of moderately sensitive {enz} substrate ({vic}) 2-5-fold; reduce dose and monitor for toxicity.',
            'DOSE_REDUCE: Strong {enz} inhibition (2-5x AUC increase expected)',
        ),
        (
            'DOSE_MOD_INH', SALIENCE_PK_DOSE_ADJUST, 'pk_dose_adjust', 'cyp_inh',
            data.moderate_inhibitors, data.sensitive_substrates,
            'Moderate {enz} inhibitor ({perp}) increases AUC of sensitive {enz} substrate ({vic}) 2-5-fold; reduce dose or monitor closely.',
            'DOSE_REDUCE: Moderate {enz} inhibition (2-5x AUC increase expected)',
        ),
        (
            'AVOID_IND', SALIENCE_PK_INDUCER_LOE, 'pk_avoid', 'cyp_ind',
            data.strong_inducers, data.sensitive_substrates,
            'Strong {enz} inducer ({perp}) decreases AUC of sensitive {enz} substrate ({vic}) by >=80% (loss of therapeutic efficacy); avoid combination.',
            'AVOID: Strong {enz} induction (>=80% AUC loss / treatment failure)',
        ),
        (
            'AVOID_IND_MS', SALIENCE_PK_INDUCER_LOE, 'pk_avoid', 'cyp_ind',
            data.strong_inducers, data.moderate_sensitive_substrates,
            'Strong {enz} inducer ({perp}) markedly decreases exposure of moderately sensitive {enz} substrate ({vic}); avoid or substitute.',
            'AVOID: Strong {enz} induction (marked loss of efficacy)',
        ),
        (
            'DOSE_MOD_IND', SALIENCE_PK_DOSE_ADJUST, 'pk_dose_adjust', 'cyp_ind',
            data.moderate_inducers, data.sensitive_substrates,
            'Moderate {enz} inducer ({perp}) decreases AUC of sensitive {enz} substrate ({vic}) by 50-80%; increase dose or monitor therapeutic response.',
            'DOSE_ADJUST: Moderate {enz} induction (50-80% AUC decrease)',
        ),
    )

    emitted: set[tuple[str, str, str]] = set()
    for tag, sal, alert_pfx, kind_pfx, perp_tbl, vic_tbl, quote_tmpl, out_tmpl in cyp_tiers:
        for enz in sorted(set(perp_tbl) & set(vic_tbl)):
            enz_lbl = _CYP_LABELS.get(enz, enz.upper())
            for perp in sorted(perp_tbl[enz]):
                for vic in sorted(vic_tbl[enz]):
                    if not keep_pair(perp, vic) or (vic, perp, enz) in emitted:
                        continue
                    emitted.add((vic, perp, enz))
                    used_drugs.update((perp, vic))
                    mech = f'{enz}_{kind_pfx}'
                    asserts = [f'pk_ddi:{vic}:{perp}:{mech}']
                    if alert_pfx == 'pk_avoid':
                        asserts.append(f'pk_avoid:{vic}')

                    if kind_pfx == 'cyp_inh' and (vic, enz) in _CYP_PRODRUG_SUBSTRATES:
                        strength = 'Strong' if perp_tbl is data.strong_inhibitors else 'Moderate'
                        quote_text = (
                            f'{strength} {enz_lbl} inhibitor ({disp(perp)}) blocks {enz_lbl} bioactivation '
                            f'of prodrug {disp(vic)}, causing loss of therapeutic efficacy; '
                            f'avoid combination or choose non-{enz_lbl}-dependent alternative.'
                        )
                        out_text = (
                            f'{"AVOID" if alert_pfx == "pk_avoid" else "DOSE_ADJUST/SUBSTITUTE"}: '
                            f'{strength} {enz_lbl} inhibition blocks prodrug bioactivation (loss of efficacy)'
                        )
                    else:
                        quote_text = quote_tmpl.format(enz = enz_lbl, perp = disp(perp), vic = disp(vic))
                        out_text = out_tmpl.format(enz = enz_lbl)

                    add(_rule(
                        f'PK_DDI_{tag}_{vic}__{perp}__{enz}', sal,
                        **_pairwise_conds(vic, perp),
                        assert_facts = asserts,
                        alerts = [f'{alert_pfx}:{vic}:{mech}:{perp}'],
                        outputs = [dict(name = f'pk_ddi:{vic}__{perp}__{enz}', value = out_text)],
                        citation = f'FDA Clinical Drug Interaction Table ({data.version}, {enz_lbl})',
                        quote = quote_text,
                    ), 'cyp_ddi_rules')

    # narrow therapeutic index CYP substrates x moderate inhibitors
    for enz_raw, nti_list in sorted((spec_doc.get('nti_cyp_substrates') or {}).items()):
        enz = str(enz_raw).strip().lower()
        enz_lbl = _CYP_LABELS.get(enz, enz.upper())
        for perp in sorted(data.moderate_inhibitors.get(enz, ())):
            for vic in _norm_drug_set(nti_list or ()):
                if not keep_pair(perp, vic) or (vic, perp, enz) in emitted:
                    continue
                emitted.add((vic, perp, enz))
                used_drugs.update((perp, vic))
                mech = f'{enz}_cyp_inh'
                add(_rule(
                    f'PK_DDI_DOSE_NTI_{vic}__{perp}__{enz}', SALIENCE_PK_DOSE_ADJUST,
                    **_pairwise_conds(vic, perp),
                    assert_facts = [f'pk_ddi:{vic}:{perp}:{mech}'],
                    alerts = [f'pk_dose_adjust:{vic}:{mech}:{perp}'],
                    outputs = [dict(
                        name = f'pk_ddi:{vic}__{perp}__{enz}',
                        value = f'DOSE_REDUCE/MONITOR: Moderate {enz_lbl} inhibitor markedly raises narrow-therapeutic-index {disp(vic)} exposure (bleeding/toxicity risk)',
                    )],
                    citation = f'FDA Prescribing Information & Clinical DDI Guidance ({data.version}, {enz_lbl} NTI)',
                    quote = (
                        f'Moderate {enz_lbl} inhibitor ({disp(perp)}) significantly impairs clearance of narrow therapeutic index '
                        f'substrate {disp(vic)}, elevating severe bleeding/toxicity risk; reduce dose empirically and monitor INR/levels closely.'
                    ),
                ), 'cyp_ddi_rules')

def _emit_transporter_and_special_rules(
    data: FDACYPTransporterData,
    spec_doc: dict[str, Any],
    keep_pair: Callable[[str, str], bool],
    disp: Callable[[str], str],
    add: Callable[[dict[str, Any], str], None],
    seen_ids: set[str],
    used_drugs: set[str],
    *,
    include_transporter_ddi: bool,
):
    if include_transporter_ddi:
        for tr in sorted(set(data.transporter_inhibitors) & set(data.transporter_substrates)):
            tr_lbl = _TRNSP_LABELS.get(tr, tr.upper())
            for perp in sorted(data.transporter_inhibitors[tr]):
                for vic in sorted(data.transporter_substrates[tr]):
                    if not keep_pair(perp, vic):
                        continue
                    used_drugs.update((perp, vic))
                    mech = f'{tr}_inh'
                    add(_rule(
                        f'PK_DDI_TRNSP_{vic}__{perp}__{tr}', SALIENCE_PK_TRANSPORTER,
                        **_pairwise_conds(vic, perp),
                        assert_facts = [f'pk_ddi:{vic}:{perp}:{mech}'],
                        alerts = [f'pk_dose_adjust:{vic}:{mech}:{perp}'],
                        outputs = [dict(
                            name = f'pk_ddi:{vic}__{perp}__{tr}',
                            value = f'DOSE_ADJUST/MONITOR: {tr_lbl} transporter inhibition increases {disp(vic)} systemic exposure',
                        )],
                        citation = f'FDA Clinical Drug Interaction Table ({data.version}, {tr_lbl} Transporter)',
                        quote = (
                            f'{disp(perp)} inhibits {tr_lbl} transport of {disp(vic)}, '
                            f'increasing systemic exposure (>=1.5-2x AUC); monitor toxicity or adjust dose.'
                        ),
                    ), 'transporter_ddi_rules')

        pgp_avoid_subs = set(_norm_drug_set(spec_doc.get('pgp_inducer_avoid_substrates') or ()))
        for tr in sorted(set(data.transporter_inducers) & set(data.transporter_substrates)):
            tr_lbl = _TRNSP_LABELS.get(tr, tr.upper())
            for perp in sorted(data.transporter_inducers[tr]):
                for vic in sorted(data.transporter_substrates[tr]):
                    if not keep_pair(perp, vic):
                        continue
                    used_drugs.update((perp, vic))
                    mech = f'{tr}_ind'
                    is_avoid = tr == 'p_gp' and vic in pgp_avoid_subs
                    alert_pfx = 'pk_avoid' if is_avoid else 'pk_dose_adjust'
                    sal = SALIENCE_PK_INDUCER_LOE if is_avoid else SALIENCE_PK_TRANSPORTER
                    asserts = [f'pk_ddi:{vic}:{perp}:{mech}']
                    if is_avoid:
                        asserts.append(f'pk_avoid:{vic}')
                    add(_rule(
                        f'PK_DDI_TRNSP_IND_{vic}__{perp}__{tr}', sal,
                        **_pairwise_conds(vic, perp),
                        assert_facts = asserts,
                        alerts = [f'{alert_pfx}:{vic}:{mech}:{perp}'],
                        outputs = [dict(
                            name = f'pk_ddi_ind:{vic}__{perp}__{tr}',
                            value = (
                                f'AVOID: {tr_lbl} induction markedly lowers {disp(vic)} exposure (therapeutic failure/thrombosis risk)'
                                if is_avoid else f'DOSE_ADJUST/MONITOR: {tr_lbl} induction decreases {disp(vic)} systemic exposure'
                            ),
                        )],
                        citation = f'FDA Clinical Drug Interaction Table & Prescribing Information ({data.version}, {tr_lbl} Induction)',
                        quote = (
                            f'{disp(perp)} is a strong {tr_lbl} inducer that markedly reduces {disp(vic)} systemic exposure '
                            f'(risking therapeutic failure/stroke/graft rejection); avoid concomitant use.'
                            if is_avoid else f'{disp(perp)} induces {tr_lbl} efflux of {disp(vic)}, lowering exposure; monitor response/levels.'
                        ),
                    ), 'transporter_ddi_rules')

        dual_perps = data.strong_inhibitors.get('cyp3a4', set()) & data.transporter_inhibitors.get('p_gp', set())
        for raw_vic, dspec in sorted((spec_doc.get('dual_cyp3a4_pgp_avoid_substrates') or {}).items()):
            vic = _norm_drug_slug(raw_vic)
            if not vic:
                continue
            cite = str(dspec.get('citation', f'FDA Prescribing Information ({data.version}, Dual CYP3A4/P-gp Inhibition)'))
            q_tmpl = str(dspec.get('quote', 'Combined P-gp and strong CYP3A4 inhibitor ({perp}) increases exposure; avoid concomitant use.'))
            for perp in sorted(dual_perps):
                if not keep_pair(perp, vic):
                    continue
                used_drugs.update((perp, vic))
                dual_rule = _rule(
                    f'PK_DDI_DUAL_CYP3A4_PGP_{vic}__{perp}', SALIENCE_PK_AVOID,
                    **_pairwise_conds(vic, perp),
                    assert_facts = [f'pk_ddi:{vic}:{perp}:cyp3a4_pgp_dual_inh', f'pk_avoid:{vic}'],
                    alerts = [f'pk_avoid:{vic}:cyp3a4_pgp_dual_inh:{perp}'],
                    outputs = [dict(
                        name = f'pk_ddi_dual:{vic}__{perp}',
                        value = f'AVOID: Combined strong CYP3A4 + P-gp inhibition by {disp(perp)} markedly elevates {disp(vic)} bleeding risk',
                    )],
                    citation = cite,
                    quote = q_tmpl.format(perp = disp(perp), vic = disp(vic)),
                )
                sup = [
                    rid for rid in (
                        f'PK_DDI_DOSE_INH_MS_{vic}__{perp}__cyp3a4',
                        f'PK_DDI_TRNSP_{vic}__{perp}__p_gp',
                    )
                    if rid in seen_ids
                ]
                if sup:
                    dual_rule['supersedes'] = sup
                add(dual_rule, 'cyp_ddi_rules')

    for nc_spec in (spec_doc.get('non_cyp_pk_avoid') or ()):
        nc_mech = slugify_label(nc_spec.get('mechanism', 'non_cyp_pk'))
        is_avoid = str(nc_spec.get('severity', 'avoid')).lower() != 'dose_adjust'
        sal = SALIENCE_PK_AVOID if is_avoid else SALIENCE_PK_DOSE_ADJUST
        alert_pfx = 'pk_avoid' if is_avoid else 'pk_dose_adjust'
        cite = str(nc_spec.get('citation', 'FDA Prescribing Information (Non-CYP PK Interaction)'))
        q_tmpl = str(nc_spec.get('quote', 'Severe non-CYP pharmacokinetic interaction between {perp} and {vic}; adjust or avoid combination.'))
        for vic in _norm_drug_set(nc_spec.get('victims') or ()):
            for perp in _norm_drug_set(nc_spec.get('perpetrators') or ()):
                if not keep_pair(perp, vic):
                    continue
                used_drugs.update((perp, vic))
                asserts = [f'pk_ddi:{vic}:{perp}:{nc_mech}']
                if is_avoid:
                    asserts.append(f'pk_avoid:{vic}')
                action_lbl = 'AVOID' if is_avoid else 'DOSE_REDUCE/MONITOR'
                add(_rule(
                    f'PK_DDI_NONCYP_{vic}__{perp}', sal,
                    **_pairwise_conds(vic, perp),
                    assert_facts = asserts,
                    alerts = [f'{alert_pfx}:{vic}:{nc_mech}:{perp}'],
                    outputs = [dict(
                        name = f'pk_ddi_noncyp:{vic}__{perp}',
                        value = f'{action_lbl}: {disp(perp)} + {disp(vic)} ({nc_mech.replace("_", " ")})',
                    )],
                    citation = cite,
                    quote = q_tmpl.format(perp = disp(perp), vic = disp(vic)),
                ), 'cyp_ddi_rules')

def _emit_phenoconversion_rules(
    data: FDACYPTransporterData,
    spec_doc: dict[str, Any],
    keep_pair: Callable[[str, str], bool],
    disp: Callable[[str], str],
    add: Callable[[dict[str, Any], str], None],
    used_drugs: set[str],
):
    for enz_key, pspec in sorted((spec_doc.get('phenoconversion') or {}).items()):
        gene = slugify_label(pspec.get('gene', enz_key))
        state = slugify_label(pspec.get('state', 'poor_metabolizer'))
        perps = sorted(
            set(data.strong_inhibitors.get(enz_key, ()))
            | set(_norm_drug_set(pspec.get('extra_perpetrators') or ()))
        )
        victims = _norm_drug_set(pspec.get('victims') or ())
        cite = str(pspec.get('citation', f'FDA {gene.upper()} Phenoconversion Bridge'))
        guidance = str(pspec.get('guidance', ''))

        for perp in perps:
            for vic in victims:
                if not keep_pair(perp, vic):
                    continue
                used_drugs.update((perp, vic))
                add(_rule(
                    f'PK_PHENO_{gene.upper()}_{vic}__{perp}', SALIENCE_PK_PHENOCONVERSION,
                    **_pairwise_conds(perp, vic),
                    assert_facts = [
                        f'phenoconversion:{gene}:{state}',
                        f'pgx:{gene}:{state}',
                        f'cpic_pgx:{gene}:{state}',
                    ],
                    alerts = [f'pk_phenoconversion:{vic}:{gene}_{state}:{perp}'],
                    outputs = [dict(
                        name = f'pk_phenoconversion:{vic}__{perp}__{gene}',
                        value = f'PHENOCONVERSION ({gene.upper()} {state}): {disp(perp)} converts {disp(vic)} metabolism to functional {state.replace("_", " ")}',
                    )],
                    citation = cite,
                    quote = f'{disp(perp)} + {disp(vic)}: {guidance}',
                ), 'phenoconversion_rules')

def _emit_pd_burden_rules(
    pd_cfg: dict[str, Any],
    wanted_drugs: set[str] | None,
    keep_pair: Callable[[str, str], bool],
    disp: Callable[[str], str],
    add: Callable[[dict[str, Any], str], None],
    used_drugs: set[str],
):
    # contiguous age partition + cognitive vulnerability gate
    geriatric_age = pd_cfg.get('geriatric_age_threshold')
    if exists(geriatric_age):
        age_thr = float(geriatric_age)
        age_lbl = int(age_thr) if age_thr.is_integer() else age_thr
        add(_rule(
            f'PK_AGE_ADULT_LT_{age_lbl}', SALIENCE_PK_AGE_GATE,
            conditions = [_cmp('age_years', 'lt', age_thr)],
            assert_facts = [f'pk_age_band:lt_{age_lbl}'],
            citation = f'AGS Geriatric Pharmacotherapy Age Partition (age < {age_lbl}y)',
            quote = f'Adult patient under {age_lbl} years old (below geriatric anticholinergic risk threshold).',
        ), 'pd_gate_rules')
        add(_rule(
            f'PK_AGE_GERIATRIC_GTE_{age_lbl}', SALIENCE_PK_AGE_GATE,
            conditions = [_cmp('age_years', 'gte', age_thr)],
            assert_facts = [f'pk_age_band:geriatric_gte_{age_lbl}', 'pk_elderly_or_delirium'],
            citation = f'AGS Beers Criteria Age Threshold (age >= {age_lbl}y)',
            quote = f'Older adult (>= {age_lbl} years) with elevated anticholinergic delirium and fall risk.',
        ), 'pd_gate_rules')
    add(_rule(
        'PK_COGNITIVE_VULNERABILITY', SALIENCE_PK_AGE_GATE,
        any_conditions = [_present(k) for k in (
            'condition:delirium', 'condition:dementia', 'chronic:dementia',
            'finding:altered_mental_status', 'symptom:delirium', 'patient_state:delirium',
        )],
        assert_facts = ['pk_elderly_or_delirium'],
        citation = 'AGS Beers Criteria Cognitive Vulnerability Gate',
        quote = 'Active delirium, dementia, or altered mental status magnifies anticholinergic cognitive toxicity.',
    ), 'pd_gate_rules')

    # triple whammy AKI (RAAS + NSAID + diuretic)
    tw = pd_cfg.get('triple_whammy') or {}
    tw_classes = (('raas_inhibitor', 'raas_inhibitors'), ('nsaid', 'nsaids'), ('diuretic', 'diuretics'))
    tw_avail: list[str] = []
    for gname, key in tw_classes:
        members = _norm_drug_set(tw.get(key) or (), wanted_drugs)
        if members:
            used_drugs.update(members)
            tw_avail.append(gname)
            add(_rule(
                f'PD_CLASS_TW_{gname.upper()}', SALIENCE_BRAND_BRIDGE,
                any_conditions = [_present(f'pk_present:{m}') for m in members],
                assert_facts = [f'pd_class:{gname}'],
                citation = 'BMJ / KDIGO Triple Whammy Nephrotoxicity Class Bridge',
                quote = f'Active/proposed medication belongs to Triple Whammy {gname.replace("_", " ")} class.',
            ), 'pd_gate_rules')
    if len(tw_avail) == len(tw_classes):
        add(_rule(
            'PD_BURDEN_TRIPLE_WHAMMY_AKI', SALIENCE_PD_BURDEN_HIGH,
            conditions = [_present(f'pd_class:{g}') for g in tw_avail],
            assert_facts = ['pd_burden:triple_whammy_aki'],
            alerts = ['pd_burden:triple_whammy_aki:renal:avoid'],
            outputs = [dict(
                name = 'pd_burden:triple_whammy_aki',
                value = 'AVOID TRIPLE WHAMMY (RAAS inhibitor + NSAID + Diuretic): severe hemodynamic AKI risk — discontinue NSAID and check SCr/K+.',
            )],
            citation = 'Lapi et al. BMJ 2013 & KDIGO AKI Prevention Guidelines (Triple Whammy)',
            quote = 'Concurrent ACEi/ARB + NSAID + diuretic ("Triple Whammy") impairs glomerular autoregulation and markedly increases acute kidney injury risk.',
        ), 'pd_burden_rules')

    # anticholinergic cognitive burden (ACB-3 in elderly/delirious + stacking)
    acb3 = _norm_drug_set(pd_cfg.get('anticholinergic_acb3') or (), wanted_drugs)
    for drug in acb3:
        used_drugs.add(drug)
        add(_rule(
            f'PD_ACB3_ELDERLY_{drug}', SALIENCE_PD_BURDEN_HIGH,
            conditions = [_present(f'pk_present:{drug}'), _present('pk_elderly_or_delirium')],
            assert_facts = [f'pd_burden:acb3_elderly:{drug}'],
            alerts = [f'pd_burden:{drug}:anticholinergic_acb3:elderly_avoid'],
            outputs = [dict(
                name = f'pd_acb:{drug}',
                value = f'AVOID in older/delirious patient: {disp(drug)} has strong anticholinergic burden (ACB=3; delirium, falls, urinary retention).',
            )],
            citation = 'Anticholinergic Cognitive Burden (ACB) Scale (Score 3) & Geriatric Delirium Safety',
            quote = f'{disp(drug)} is a strong anticholinergic (ACB score 3); avoid in patients >=65 years or with delirium/dementia.',
        ), 'pd_burden_rules')

    def add_pair(
        rule_id: str, sal: int, d1: str, d2: str,
        *, asserts: list[str], alert: str, out_name: str, out_val: str,
        citation: str, quote: str, bucket: str = 'pd_burden_rules',
    ):
        used_drugs.update((d1, d2))
        add(_rule(
            rule_id, sal, **_pairwise_conds(d1, d2),
            assert_facts = asserts, alerts = [alert],
            outputs = [dict(name = out_name, value = out_val)],
            citation = citation, quote = quote,
        ), bucket)

    for d1, d2 in _unique_pairs(acb3):
        if keep_pair(d1, d2):
            add_pair(
                f'PD_ACB_STACK_{d1}__{d2}', SALIENCE_PD_BURDEN_HIGH, d1, d2,
                asserts = [f'pd_burden:anticholinergic_stack:{d1}:{d2}'],
                alert = f'pd_burden:{d1}:anticholinergic_stack:{d2}',
                out_name = f'pd_acb_stack:{d1}__{d2}',
                out_val = f'AVOID STACKING: {disp(d1)} + {disp(d2)} (cumulative ACB >= 6; high anticholinergic toxicity/delirium risk).',
                citation = 'Anticholinergic Cognitive Burden (ACB) Scale Cumulative Load (>=6)',
                quote = f'Concurrent strong anticholinergics {disp(d1)} + {disp(d2)} yield cumulative ACB >= 6 with severe delirium, ileus, and tachycardia risk.',
            )

    # serotonergic stacking (MAOI/linezolid + serotonergics; serotonergic opioids + SSRI/SNRI)
    sero = pd_cfg.get('serotonergic') or {}
    for m_drug in _norm_drug_set(sero.get('maoi_class') or ()):
        for s_drug in _norm_drug_set(sero.get('serotonergic_agents') or ()):
            if keep_pair(m_drug, s_drug):
                add_pair(
                    f'PD_SEROTONIN_MAOI_{s_drug}__{m_drug}', SALIENCE_PK_AVOID, m_drug, s_drug,
                    asserts = [f'pk_avoid:{m_drug}', f'pk_avoid:{s_drug}', f'pd_burden:serotonin:{m_drug}:{s_drug}'],
                    alert = f'pk_avoid:{m_drug}:serotonin_syndrome:{s_drug}',
                    out_name = f'pd_serotonin:{m_drug}__{s_drug}',
                    out_val = f'CONTRAINDICATED / AVOID: {disp(m_drug)} (MAOI activity) + {disp(s_drug)} carries severe serotonin syndrome risk.',
                    citation = 'FDA Linezolid/MAOI Boxed Warning & Hunter Serotonin Toxicity Criteria',
                    quote = f'Concurrent {disp(m_drug)} and {disp(s_drug)} carries high risk of potentially fatal serotonin syndrome; avoid.',
                )

    for op_d in _norm_drug_set(sero.get('opioid_serotonergics') or ()):
        for ss_d in _norm_drug_set(sero.get('ssri_snri') or ()):
            if keep_pair(op_d, ss_d):
                add_pair(
                    f'PD_SEROTONIN_OPIOID_{op_d}__{ss_d}', SALIENCE_PD_BURDEN_WARN, op_d, ss_d,
                    asserts = [f'pd_burden:serotonin:{op_d}:{ss_d}'],
                    alert = f'pd_burden:{op_d}:serotonin_stack:{ss_d}',
                    out_name = f'pd_serotonin:{op_d}__{ss_d}',
                    out_val = f'CAUTION: {disp(op_d)} + {disp(ss_d)} increases serotonin syndrome (and seizure for tramadol) risk; prefer non-serotonergic opioid.',
                    citation = 'FDA Opioid-Serotonergic Safety Communication (2016)',
                    quote = f'Concurrent serotonergic opioid {disp(op_d)} with SSRI/SNRI {disp(ss_d)} increases serotonin syndrome risk.',
                )

    # cumulative QTc-prolonging stacking
    for q1, q2 in _unique_pairs(_norm_drug_set(pd_cfg.get('qtc_known_tdp') or (), wanted_drugs)):
        if keep_pair(q1, q2):
            add_pair(
                f'PD_QTC_STACK_{q1}__{q2}', SALIENCE_PD_BURDEN_HIGH, q1, q2,
                asserts = [f'pd_burden:qtc_stack:{q1}:{q2}'],
                alert = f'pd_burden:{q1}:qtc_stack:{q2}',
                out_name = f'pd_qtc:{q1}__{q2}',
                out_val = f'QTc STACKING: {disp(q1)} + {disp(q2)} — obtain baseline/serial ECG and keep K+ >4.0, Mg2+ >2.0; substitute non-QT agent if QTc >=500 ms.',
                citation = 'AHA/ACC Torsades de Pointes Prevention Scientific Statement & FDA QTc Labeling',
                quote = f'Concurrent QT-prolonging drugs {disp(q1)} and {disp(q2)} have additive Torsades de Pointes risk.',
            )

    # nephrotoxin stacking
    for raw_a, raw_b, reason in (pd_cfg.get('nephrotoxin_pairs') or ()):
        d1, d2 = sorted((_norm_drug_slug(raw_a), _norm_drug_slug(raw_b)))
        if d1 and d2 and keep_pair(d1, d2):
            add_pair(
                f'PD_NEPHRO_STACK_{d1}__{d2}', SALIENCE_PD_BURDEN_HIGH, d1, d2,
                asserts = [f'pd_burden:nephrotoxin_stack:{d1}:{d2}'],
                alert = f'pd_burden:{d1}:nephrotoxin_stack:{d2}',
                out_name = f'pd_nephro:{d1}__{d2}',
                out_val = str(reason),
                citation = 'KDIGO AKI Prevention & Inpatient Antimicrobial Nephrotoxicity Stewardship',
                quote = str(reason),
            )

    # therapeutic duplication
    for dup_id, dspec in sorted((pd_cfg.get('therapeutic_duplication') or {}).items()):
        sal = SALIENCE_PD_BURDEN_HIGH if str(dspec.get('severity', 'warn')).lower() == 'avoid' else SALIENCE_PD_BURDEN_WARN
        cite = str(dspec.get('citation', 'Clinical Medication Reconciliation'))
        quote = str(dspec.get('quote', f'Therapeutic duplication in class {dup_id}.'))

        groups = dspec.get('groups')
        flat = sorted({m for grp in groups for m in _norm_drug_set(grp)}) if groups else _norm_drug_set(dspec.get('members') or ())
        for d1, d2 in _unique_pairs(flat):
            if keep_pair(d1, d2):
                add_pair(
                    f'PD_DUP_{dup_id.upper()}_{d1}__{d2}', sal, d1, d2,
                    asserts = [f'pd_burden:therapeutic_duplication:{dup_id}:{d1}:{d2}'],
                    alert = f'pd_burden:{d1}:dup_{dup_id}:{d2}',
                    out_name = f'pd_dup:{dup_id}:{d1}__{d2}',
                    out_val = f'THERAPEUTIC DUPLICATION ({dspec.get("label", dup_id)}): {disp(d1)} + {disp(d2)}',
                    citation = cite, quote = quote, bucket = 'duplication_rules',
                )

def _emit_pk_drug_and_brand_bridges(
    data: FDACYPTransporterData,
    used_drugs: set[str],
    ndc: OpenFDANDCData | None,
    disp: Callable[[str], str],
    add: Callable[[dict[str, Any], str], None],
    *,
    include_brand_bridges: bool,
) -> dict[str, list[str]]:
    eval_prefixes = ('drug', 'proposed_drug', 'active_intervention', 'therapy.regimen')
    comed_prefixes = ('home_med', 'co_med')
    canonical_synonyms: dict[str, list[str]] = defaultdict(list)
    for synonym, canonical in DRUG_SYNONYM_TO_CANONICAL.items():
        canonical_synonyms[canonical].append(synonym)

    for drug in sorted(used_drugs):
        aliases = list(dict.fromkeys((drug, *canonical_synonyms.get(drug, ()))))
        add(_rule(
            f'PK_DRUG_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(f'{pfx}:{alias}') for alias in aliases for pfx in eval_prefixes],
            assert_facts = [f'pk_drug:{drug}', f'pk_present:{drug}'],
            citation = f'FDA Clinical Drug Interaction Table ({data.version})',
            quote = f'Normalize evaluated medication {disp(drug)} for CYP/transporter PK and PD burden screening.',
        ), 'drug_norm_rules')
        add(_rule(
            f'PK_PRESENT_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(f'{pfx}:{alias}') for alias in aliases for pfx in comed_prefixes],
            assert_facts = [f'pk_present:{drug}'],
            citation = f'FDA Clinical Drug Interaction Table ({data.version})',
            quote = f'Normalize concomitant/home medication {disp(drug)} for PK/PD interaction screening.',
        ), 'drug_norm_rules')

    if not include_brand_bridges:
        return {}

    raw_brands: dict[str, list[str]] = dict(ndc.brand_to_ingredients) if exists(ndc) else {}
    raw_disp: dict[str, str] = dict(ndc.brand_display) if exists(ndc) else {}
    for bslug, ings in SUPPLEMENTAL_BRAND_TO_INGREDIENTS.items():
        raw_brands.setdefault(bslug, list(ings))
        raw_disp.setdefault(bslug, bslug.replace('_', ' ').title())
    raw_brands.setdefault('paxlovid', ['nirmatrelvir', 'ritonavir'])
    raw_disp.setdefault('paxlovid', 'Paxlovid')

    brand_rules, brand_map = compile_brand_bridge_rules(
        raw_brands, used_drugs,
        version = ndc.version if exists(ndc) else 'supplemental',
        brand_display = raw_disp,
        include_eval_bridges = True,
        include_comed_bridges = True,
        include_exposed_bridges = False,
    )
    for br in brand_rules:
        add(br, 'brand_rules')
    return brand_map

# compiler

def compile_pk_ddi_kb(
    data: FDACYPTransporterData,
    *,
    specs: dict[str, Any] | str | Path | None = None,
    ndc: OpenFDANDCData | None = None,
    drug_filter: Iterable[str] | None = None,
    include_cyp_ddi: bool = True,
    include_transporter_ddi: bool = True,
    include_phenoconversion: bool = True,
    include_pd_burden: bool = True,
    include_brand_bridges: bool = True,
) -> dict[str, Any]:
    spec_doc = _load_spec_doc(specs)
    wanted_drugs = set(_norm_drug_set(drug_filter)) if exists(drug_filter) else None

    def keep_pair(a: str, b: str) -> bool:
        return a != b and (not exists(wanted_drugs) or a in wanted_drugs or b in wanted_drugs)

    def disp(drug: str) -> str:
        return data.drug_names.get(drug, drug.replace('_', ' '))

    rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    used_drugs: set[str] = set()
    counts: dict[str, int] = defaultdict(int)

    def add(rule: dict[str, Any], bucket: str = ''):
        if rule['id'] in seen_ids:
            return
        seen_ids.add(rule['id'])
        rules.append(rule)
        if bucket:
            counts[bucket] += 1

    if include_cyp_ddi:
        _emit_cyp_rules(data, spec_doc, keep_pair, disp, add, used_drugs)

    _emit_transporter_and_special_rules(
        data, spec_doc, keep_pair, disp, add, seen_ids, used_drugs,
        include_transporter_ddi = include_transporter_ddi,
    )

    if include_phenoconversion:
        _emit_phenoconversion_rules(data, spec_doc, keep_pair, disp, add, used_drugs)

    if include_pd_burden:
        _emit_pd_burden_rules(spec_doc.get('pd_burden') or {}, wanted_drugs, keep_pair, disp, add, used_drugs)

    brand_map = _emit_pk_drug_and_brand_bridges(
        data, used_drugs, ndc, disp, add, include_brand_bridges = include_brand_bridges,
    )

    return dict(
        name = f'Public FDA CYP/Transporter PK DDI, Phenoconversion & PD Burden KB ({data.version})',
        version = data.version,
        source = dict(
            database = 'FDA Clinical CYP & Transporter Drug Interaction Tables + CPIC Phenoconversion + Clinical PD Burden',
            authority = 'US FDA (Public Domain) + openFDA NDC (Public Domain)',
            urls = dict(fda_cyp_clinical = FDA_CYP_CLINICAL_URL, openfda_ndc = OPENFDA_NDC_ZIP_URL),
            release = data.version,
        ),
        provenance = dict(
            stats = dict(
                total_rules = len(rules),
                drugs = len(used_drugs),
                cyp_ddi_rules = counts['cyp_ddi_rules'],
                transporter_ddi_rules = counts['transporter_ddi_rules'],
                phenoconversion_rules = counts['phenoconversion_rules'],
                pd_burden_rules = counts['pd_burden_rules'],
                duplication_rules = counts['duplication_rules'],
                brand_mappings = len(brand_map),
            ),
            brand_to_ingredients = brand_map,
        ),
        reactive = dict(binds = [], rules = rules),
    )

def _collect_spec_drugs(spec_doc: dict[str, Any]) -> set[str]:
    known: set[str] = set()
    for grp in (spec_doc.get('phenoconversion') or {}).values():
        known.update(_norm_drug_set((*(grp.get('extra_perpetrators') or ()), *(grp.get('victims') or ()))))
    for nti in (spec_doc.get('nti_cyp_substrates') or {}).values():
        known.update(_norm_drug_set(nti or ()))
    for nc in (spec_doc.get('non_cyp_pk_avoid') or ()):
        known.update(_norm_drug_set((*(nc.get('victims') or ()), *(nc.get('perpetrators') or ()))))
    pd_cfg = spec_doc.get('pd_burden') or {}
    for lst in (
        *(pd_cfg.get('triple_whammy') or {}).values(),
        *(pd_cfg.get('serotonergic') or {}).values(),
        pd_cfg.get('anticholinergic_acb3') or (),
        pd_cfg.get('qtc_known_tdp') or (),
    ):
        known.update(_norm_drug_set(lst))
    for raw_a, raw_b, *_ in (pd_cfg.get('nephrotoxin_pairs') or ()):
        known.update(_norm_drug_set((raw_a, raw_b)))
    for dspec in (pd_cfg.get('therapeutic_duplication') or {}).values():
        known.update(_norm_drug_set(dspec.get('members') or ()))
        for grp in (dspec.get('groups') or ()):
            known.update(_norm_drug_set(grp))
    return known

def build_and_save_pk_ddi_kb(
    output_path: str | Path = DEFAULT_PK_DDI_KB_PATH,
    *,
    fda_html_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    specs_path: str | Path = PK_PD_BURDEN_SPECS_PATH,
    include_brand_bridges: bool = True,
    drug_filter: Iterable[str] | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> dict[str, Any]:
    html_src = Path(fda_html_path) if exists(fda_html_path) else _fetch_bytes(FDA_CYP_CLINICAL_URL, timeout)
    data = parse_fda_cyp_html(html_src, specs_path = specs_path)

    ndc_data = None
    if include_brand_bridges:
        known = set(data.all_drugs()) | _collect_spec_drugs(load_kb(specs_path))
        ndc_src = Path(ndc_path) if exists(ndc_path) else _fetch_bytes(OPENFDA_NDC_ZIP_URL, timeout)
        ndc_data = parse_openfda_ndc_json(ndc_src, known_drugs = known)

    kb = compile_pk_ddi_kb(
        data, specs = specs_path, ndc = ndc_data, drug_filter = drug_filter,
        include_brand_bridges = include_brand_bridges,
    )
    save_kb(kb, output_path, json_indent = None)
    return kb

# loading, composition & screening

_CACHED_PK_KB: dict[str, Any] | None = None
_CACHED_PK_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}

def load_pk_ddi_kb(path: str | Path = DEFAULT_PK_DDI_KB_PATH) -> dict[str, Any]:
    global _CACHED_PK_KB
    kb_path = Path(path)
    if kb_path == DEFAULT_PK_DDI_KB_PATH:
        if not exists(_CACHED_PK_KB):
            _CACHED_PK_KB = load_kb(kb_path)
        return copy.deepcopy(_CACHED_PK_KB)
    return load_kb(kb_path)

def build_pk_ddi_engine(path: str | Path = DEFAULT_PK_DDI_KB_PATH, *, backend: Any = None) -> ExpertEngine:
    kb_path = Path(path)
    if kb_path == DEFAULT_PK_DDI_KB_PATH:
        ckey = engine_backend_cache_key(backend)
        if ckey not in _CACHED_PK_ENGINES:
            _CACHED_PK_ENGINES[ckey] = ExpertEngine.from_dict(load_pk_ddi_kb(kb_path), backend = backend)
        return _CACHED_PK_ENGINES[ckey]
    return ExpertEngine.from_file(kb_path, backend = backend)

def _filter_pk_ddi_rules(rules: list[dict[str, Any]], wanted_drugs: set[str]) -> list[dict[str, Any]]:
    main_pfx = (
        'PK_DDI_', 'PK_PHENO_', 'PD_ACB3_ELDERLY_', 'PD_ACB_STACK_',
        'PD_SEROTONIN_', 'PD_QTC_STACK_', 'PD_NEPHRO_STACK_', 'PD_DUP_',
    )
    gate_pfx = ('PK_AGE_', 'PK_COGNITIVE_', 'PD_CLASS_TW_', 'PD_BURDEN_TRIPLE_WHAMMY_')
    needed_drugs = set(wanted_drugs)
    kept: list[dict[str, Any]] = []

    for rule in rules:
        rid = rule['id']
        if rid.startswith(gate_pfx):
            kept.append(rule)
            continue
        if not rid.startswith(main_pfx):
            continue
        all_conds = (*rule.get('conditions', ()), *rule.get('any_conditions', ()))
        rule_drugs = {
            c['key'].split(':', 1)[1]
            for c in all_conds
            if isinstance(c.get('key'), str) and c['key'].startswith(('pk_present:', 'pk_drug:'))
        }
        if rule_drugs & wanted_drugs:
            kept.append(rule)
            needed_drugs.update(rule_drugs)

    for rule in rules:
        rid = rule['id']
        if (rid.startswith('PK_DRUG_') and rid.removeprefix('PK_DRUG_') in needed_drugs) or (
            rid.startswith('PK_PRESENT_') and rid.removeprefix('PK_PRESENT_') in needed_drugs
        ):
            kept.append(rule)
        elif rid.startswith(('NDC_BRAND_', 'NDC_COMED_')):
            asserts = rule.get('assert_facts') or ()
            if any(isinstance(a, str) and ':' in a and a.split(':', 1)[1] in needed_drugs for a in asserts):
                kept.append(rule)
    return kept

def compose_with_pk_ddi(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    pk_kb: dict[str, Any] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    include_phenoconversion: bool = True,
    include_pd_burden: bool = True,
    auto_bridge_regimens: bool = True,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(pk_kb):
        kb = load_pk_ddi_kb()
    elif isinstance(pk_kb, (str, Path)):
        kb = load_kb(pk_kb)
    else:
        kb = copy.deepcopy(pk_kb)

    version = str(kb.get('version', 'fda-pk'))
    brand_map = (kb.get('provenance') or {}).get('brand_to_ingredients') or {}
    rules = list((kb.get('reactive') or {}).get('rules', ()))

    if not include_phenoconversion:
        rules = [r for r in rules if not r['id'].startswith('PK_PHENO_')]
    if not include_pd_burden:
        rules = [r for r in rules if not r['id'].startswith(('PD_', 'PK_AGE_', 'PK_COGNITIVE_'))]
    if exists(drug_filter):
        rules = _filter_pk_ddi_rules(rules, set(expand_drug_inputs(drug_filter, brand_map)))

    avail_drugs = {r['id'].removeprefix('PK_DRUG_') for r in rules if r['id'].startswith('PK_DRUG_')}
    bridges: list[dict[str, Any]] = []
    if auto_bridge_regimens:
        bridges.extend(_auto_regimen_bridges(
            bundle, avail_drugs,
            rule_prefix = 'PK_BRIDGE_REGIMEN',
            target_fact_prefix = 'pk_drug',
            citation = f'FDA PK/PD ({version}) Clinical Bridge',
        ))
        for br in bridges:
            extra = [f'pk_present:{f.split(":", 1)[1]}' for f in br.get('assert_facts', ()) if f.startswith('pk_drug:')]
            br['assert_facts'] = list(dict.fromkeys([*br.get('assert_facts', ()), *extra]))

    return _merge_reactive_rules(bundle, (*rules, *bridges))

def attach_pk_ddi(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    pk_kb = None,
    drug_filter = None,
    include_phenoconversion: bool = True,
    include_pd_burden: bool = True,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_pk_ddi(
        base_kb, pk_kb = pk_kb, drug_filter = drug_filter,
        include_phenoconversion = include_phenoconversion,
        include_pd_burden = include_pd_burden,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

def _resolve_pk_rule_id(kind: str, subject: str, mech: str, other: str, active_set: set[str]) -> str:
    if kind == 'pk_phenoconversion':
        cand = f'PK_PHENO_{mech.split("_", 1)[0].upper()}_{subject}__{other}'
        return cand if cand in active_set else ''

    cands: tuple[str, ...] = ()
    if kind in ('pk_avoid', 'pk_dose_adjust'):
        if mech in ('serotonin_syndrome', 'serotonin_syndrome_maoi'):
            cands = (f'PD_SEROTONIN_MAOI_{other}__{subject}', f'PD_SEROTONIN_MAOI_{subject}__{other}')
        elif mech == 'cyp3a4_pgp_dual_inh':
            cands = (f'PK_DDI_DUAL_CYP3A4_PGP_{subject}__{other}',)
        elif mech.endswith(('_cyp_inh', '_cyp_ind')):
            enz = mech.removesuffix('_cyp_inh').removesuffix('_cyp_ind')
            tags = (
                ('AVOID_INH', 'AVOID_IND', 'AVOID_IND_MS') if kind == 'pk_avoid'
                else ('DOSE_INH_MS', 'DOSE_MOD_INH', 'DOSE_MOD_IND', 'DOSE_NTI')
            )
            cands = tuple(f'PK_DDI_{t}_{subject}__{other}__{enz}' for t in tags)
        elif mech.endswith('_inh'):
            cands = (f'PK_DDI_TRNSP_{subject}__{other}__{mech.removesuffix("_inh")}',)
        elif mech.endswith('_ind'):
            cands = (f'PK_DDI_TRNSP_IND_{subject}__{other}__{mech.removesuffix("_ind")}',)
        else:
            cands = (f'PK_DDI_NONCYP_{subject}__{other}',)
    elif kind == 'pd_burden':
        a, b = sorted((subject, other))
        if subject == 'triple_whammy_aki':
            cands = ('PD_BURDEN_TRIPLE_WHAMMY_AKI',)
        elif mech == 'anticholinergic_acb3':
            cands = (f'PD_ACB3_ELDERLY_{subject}',)
        elif mech == 'anticholinergic_stack':
            cands = (f'PD_ACB_STACK_{a}__{b}',)
        elif mech == 'serotonin_stack':
            cands = (f'PD_SEROTONIN_OPIOID_{subject}__{other}', f'PD_SEROTONIN_OPIOID_{other}__{subject}')
        elif mech == 'qtc_stack':
            cands = (f'PD_QTC_STACK_{a}__{b}',)
        elif mech == 'nephrotoxin_stack':
            cands = (f'PD_NEPHRO_STACK_{a}__{b}',)
        elif mech.startswith('dup_'):
            dup_key = mech.removeprefix('dup_').upper()
            cands = (f'PD_DUP_{dup_key}_{a}__{b}', f'PD_DUP_{dup_key}_{subject}__{other}')

    return next((c for c in cands if c in active_set), '')

def check_pk_ddi(
    drugs: str | Iterable[str],
    *,
    home_medications: Iterable[str] = (),
    conditions: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    pk_engine = engine if exists(engine) else build_pk_ddi_engine()
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    drug_slugs = [_norm_drug_slug(d) for d in drug_list if _norm_drug_slug(d)]
    home_slugs = [_norm_drug_slug(d) for d in home_medications if _norm_drug_slug(d)]

    profile = copy.deepcopy(dict(patient_profile or {}))
    if home_slugs:
        profile['home_medications'] = [*profile.get('home_medications', ()), *home_slugs]

    reactive_facts = [
        *(f'drug:{d}' for d in drug_slugs),
        *(f'condition:{slugify_label(raw)}' for raw in conditions if slugify_label(raw)),
    ]

    out = pk_engine.run(
        patient_profile = profile or None,
        measurements = measurements,
        reactive_facts = reactive_facts,
    )
    reactive_out = out['reactive']
    provenance = reactive_out.get('active_rule_provenance') or {}
    active_set = set(reactive_out.get('active_rules') or ())
    raw_outputs = {k: v['value'] for k, v in (reactive_out.get('outputs') or {}).items()}
    derived_facts = reactive_out.get('derived_facts') or {}

    alert_prefixes = ('pk_avoid:', 'pk_dose_adjust:', 'pk_phenoconversion:', 'pd_burden:')
    records: list[dict[str, Any]] = []
    alerts: list[str] = []
    avoid_drugs: set[str] = set()
    phenoconversions: list[dict[str, str]] = []
    pd_burdens: list[dict[str, Any]] = []
    fired_rules: set[str] = set()

    for alert in reactive_out.get('alerts') or ():
        if not alert.startswith(alert_prefixes):
            continue
        try:
            kind, subject, mech, *rest = alert.split(':')
        except ValueError:
            continue
        if not rest:
            continue
        other = ':'.join(rest)
        alerts.append(alert)

        matched_rid = _resolve_pk_rule_id(kind, subject, mech, other, active_set)
        prov = provenance.get(matched_rid, {}) if matched_rid else {}
        if matched_rid:
            fired_rules.add(matched_rid)
        if kind == 'pk_avoid':
            avoid_drugs.add(subject)

        rec = dict(
            kind = kind,
            drug = subject,
            mechanism = mech,
            perpetrator = other,
            alert = alert,
            rule_id = matched_rid,
            citation = prov.get('citation', ''),
            quote = prov.get('quote', ''),
        )
        records.append(rec)
        if kind == 'pk_phenoconversion':
            phenoconversions.append(dict(victim = subject, phenotype = mech, perpetrator = other, quote = rec['quote']))
        elif kind == 'pd_burden':
            pd_burdens.append(rec)

    return dict(
        queried_drugs = drug_slugs,
        actionable = bool(records),
        avoid_drugs = sorted(avoid_drugs),
        interactions = records,
        phenoconversions = phenoconversions,
        derived_pgx_phenotypes = sorted(k.removeprefix('cpic_pgx:') for k in derived_facts if k.startswith('cpic_pgx:')),
        pd_burdens = pd_burdens,
        outputs = raw_outputs,
        alerts = sorted(alerts),
        fired_pk_rules = sorted(fired_rules),
        kb_version = pk_engine.metadata.get('version', ''),
        last_reactive_stats = reactive_out.get('alpha_stats', {}),
    )
