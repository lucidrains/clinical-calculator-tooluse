import copy
import csv
from collections import defaultdict
from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import Any, Callable, Iterable

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, default, engine_backend_cache_key, exists, load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import (
    DRUG_SYNONYM_TO_CANONICAL,
    KB_DIR,
    OPENFDA_NDC_ZIP_URL,
    SALIENCE_NORM_BRIDGE,
    SUPPLEMENTAL_BRAND_TO_INGREDIENTS,
    OpenFDANDCData,
    _auto_regimen_bridges,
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

DEFAULT_AMR_KB_PATH = KB_DIR / 'amr_eucast_ncbi.json.gz'
AMR_EUCAST_SPECS_PATH = KB_DIR / 'amr_eucast_specs.yml'
NCBI_AMR_HIERARCHY_URL = (
    'https://ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/AMRFinderPlus/database/latest/ReferenceGeneHierarchy.txt'
)
NCBI_AMR_CATALOG_URL = (
    'https://ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/AMRFinderPlus/database/latest/ReferenceGeneCatalog.txt'
)

DEFAULT_HTTP_TIMEOUT = 60.
MAX_GENE_SYMBOL_LEN = 32
MIN_FAMILY_SLUG_LEN = 2

SALIENCE_AMR_PROFILE = 94
SALIENCE_AMR_INTRINSIC = 58
SALIENCE_AMR_GENE = 57

# beta-lactamase family prefixes (Ambler class precision on top of NCBI AMRFinderPlus)

_MBL_PREFIXES = (
    'blandm', 'blavim', 'blaimp', 'blaspm', 'blagim', 'blasim', 'bladim', 'blaind', 'blacpha',
    'blal1', 'blagob', 'blafez', 'blatmb', 'blakhm', 'blafim', 'blahmb', 'blapfm',
)
_OXA48_PREFIXES = ('blaoxa_48', 'blaoxa48', 'blaoxa_181', 'blaoxa_232', 'blaoxa_162', 'blaoxa_204', 'blaoxa_244')
_OXA_ACINETO_PREFIXES = ('blaoxa_23', 'blaoxa_24', 'blaoxa_40', 'blaoxa_51', 'blaoxa_58', 'blaoxa_143', 'blaoxa_235')
_AMPC_PREFIXES = ('blacmy', 'bladha', 'blaact', 'blamir', 'blafox', 'blaacc', 'blalat', 'blamox', 'blaadc', 'blapdc', 'blaec')
_ESBL_PREFIXES = ('blactx_m', 'blactxm', 'blaper', 'blaveb', 'blabel', 'blages')
_KPC_PREFIXES = ('blakpc', 'blasme', 'blaimi', 'blanmc', 'blafri', 'blabkc')
_RRNA_METHYLASE_PREFIXES = ('arma', 'rmta', 'rmtb', 'rmtc', 'rmtd', 'rmte', 'rmtf', 'rmtg', 'rmth', 'npma')

_SIMPLE_CLASS_PROFILES = (
    (('COLISTIN',), 'colistin_mcr'),
    (('OXAZOLIDINONE', 'LINEZOLID'), 'oxazolidinone_res'),
    (('LIPOPEPTIDE', 'DAPTOMYCIN'), 'daptomycin_res'),
    (('QUINOLONE',), 'fluoroquinolone_res'),
    (('TRIMETHOPRIM',), 'trimethoprim_res'),
    (('SULFONAMIDE',), 'sulfonamide_res'),
    (('FOSFOMYCIN',), 'fosfomycin_res'),
    (('RIFAMYCIN', 'RIFAMPIN'), 'rifampin_res'),
    (('NITROFURAN', 'NITROFURANTOIN'), 'nitrofurantoin_res'),
)

_DEFAULT_PROFILE_PRIORITY_ORDER = (
    'mbl_carbapenemase', 'oxa_acinetobacter_carbapenemase', 'kpc_carbapenemase', 'oxa48_carbapenemase',
    'mrsa_pbp2a', 'vre_vana', 'vre_vanb', 'colistin_mcr',
    'oxazolidinone_res', 'daptomycin_res', 'esbl', 'ampc_beta_lactamase',
    'aminoglycoside_pan', 'tigecycline_res', 'mlsb_res',
)

def _profile_priority_rank(specs_path: str | Path = AMR_EUCAST_SPECS_PATH) -> dict[str, int]:
    order = _DEFAULT_PROFILE_PRIORITY_ORDER
    if Path(specs_path).exists():
        cfg_order = (load_kb(specs_path) or {}).get('profile_priority_order')
        if cfg_order:
            order = tuple(str(p) for p in cfg_order)
    return {prof: len(order) - idx for idx, prof in enumerate(order)}

# beta-lactam + BLI pair collapsing so openFDA NDC never strips a BLI into a naked beta-lactam

_BLI_COMBO_PAIRS: dict[tuple[str, str], str] = {
    ('avibactam', 'ceftazidime'): 'ceftazidime_avibactam',
    ('meropenem', 'vaborbactam'): 'meropenem_vaborbactam',
    ('imipenem', 'relebactam'): 'imipenem_relebactam',
    ('ceftolozane', 'tazobactam'): 'ceftolozane_tazobactam',
    ('piperacillin', 'tazobactam'): 'piperacillin_tazobactam',
    ('ampicillin', 'sulbactam'): 'ampicillin_sulbactam',
    ('amoxicillin', 'clavulanate'): 'amoxicillin_clavulanate',
    ('amoxicillin', 'clavulanic_acid'): 'amoxicillin_clavulanate',
    ('avibactam', 'aztreonam'): 'aztreonam_avibactam',
}

_BLI_TOKENS = frozenset({'avibactam', 'vaborbactam', 'relebactam', 'tazobactam', 'sulbactam', 'clavulanate', 'clavulanic_acid'})

_COMBO_ALIASES = {
    'piperacillin_tazobactam': ('pip_tazo',),
    'ampicillin_sulbactam': ('amp_sulb',),
    'amoxicillin_clavulanate': ('amox_clav',),
    'ceftazidime_avibactam': ('ceftaz_avi',),
    'meropenem_vaborbactam': ('mero_vabo',),
    'aztreonam_avibactam': ('aztreonam_avi',),
}

# data containers & NCBI AMRFinderPlus parser

@dataclass
class NCBIGeneFamilyRecord:
    family_slug: str
    symbol: str
    node_id: str
    amr_class: str
    amr_subclass: str
    product_name: str
    profile: str
    aliases: list[str] = field(default_factory = list)

@dataclass
class NCBIAMRData:
    version: str = 'ncbi-amr'
    families: dict[str, NCBIGeneFamilyRecord] = field(default_factory = dict)
    total_rows: int = 0

    def stats(self) -> dict[str, int]:
        return dict(
            total_rows = self.total_rows,
            gene_families = len(self.families),
            profiles_covered = len({rec.profile for rec in self.families.values()}),
        )

def download_ncbi_amr_hierarchy(
    dest_path: str | Path,
    *,
    url: str = NCBI_AMR_HIERARCHY_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_ncbi_amr_catalog(
    dest_path: str | Path,
    *,
    url: str = NCBI_AMR_CATALOG_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _canonical_gene_family_slug(raw_symbol: str) -> str:
    s = raw_symbol.strip()
    if not s:
        return ''
    low = s.lower()

    for pattern in (
        r'^(blaoxa-?(?:48|181|232|23|24|40|51|58|143|162|204|244))\b',
        r'^(mcr-\d+)',
        r'^(van[a-z]|mec[a-z])',
    ):
        match = re.match(pattern, low)
        if exists(match):
            return slugify_label(match.group(1))

    if re.match(r'^blactx-?m', low):
        return 'bla_ctx_m'
    if re.match(r'^bla[a-z]{2,5}-\d+', low):
        return slugify_label(re.sub(r'-\d+[a-z0-9_.]*$', '', low))
    return slugify_label(s)

def _classify_ncbi_profile(symbol: str, amr_class: str, amr_subclass: str, name: str) -> str:
    cls_u = amr_class.upper().strip()
    sub_u = amr_subclass.upper().strip()
    combined = f'{cls_u} {sub_u}'
    sym = re.sub(r'[^a-z0-9_]', '', symbol.lower().replace('-', '_'))
    name_low = name.lower()

    if cls_u == 'BETA-LACTAM':
        if 'METHICILLIN' in sub_u or sym.startswith(('meca', 'mecc', 'mecb')):
            return 'mrsa_pbp2a'
        if 'CARBAPENEM' in sub_u:
            if sym.startswith(_MBL_PREFIXES) or 'metallo' in name_low or 'subclass b' in name_low:
                return 'mbl_carbapenemase'
            if sym.startswith(_OXA48_PREFIXES) or 'oxa-48' in name_low:
                return 'oxa48_carbapenemase'
            if sym.startswith(_OXA_ACINETO_PREFIXES) or 'oxa' in sym or 'class d' in name_low:
                return 'oxa_acinetobacter_carbapenemase'
            if sym.startswith(_KPC_PREFIXES) or 'class a' in name_low:
                return 'kpc_carbapenemase'
            return 'kpc_carbapenemase'
        if 'CEPHALOSPORIN' in sub_u:
            if sym.startswith(_AMPC_PREFIXES) or 'class c' in name_low or 'ampc' in name_low:
                return 'ampc_beta_lactamase'
            return 'esbl'
        return 'beta_lactamase_narrow'

    if cls_u == 'GLYCOPEPTIDE' or 'VANCOMYCIN' in sub_u:
        return 'vre_vana' if sym.startswith('vana') else 'vre_vanb'

    if 'AMINOGLYCOSIDE' in cls_u:
        if '16s rrna' in name_low or sym.startswith(_RRNA_METHYLASE_PREFIXES) or sub_u == 'AMINOGLYCOSIDE':
            return 'aminoglycoside_pan'
        if 'AMIKACIN' in sub_u:
            return 'aminoglycoside_amik_tobra'
        if 'GENTAMICIN' in sub_u and 'TOBRAMYCIN' in sub_u:
            return 'aminoglycoside_gent_tobra'
        return 'aminoglycoside_gent' if 'GENTAMICIN' in sub_u else ''

    if 'MACROLIDE' in cls_u and 'LINCOSAMIDE' in cls_u:
        return 'mlsb_res'
    if 'MACROLIDE' in cls_u or 'AZITHROMYCIN' in sub_u or 'ERYTHROMYCIN' in sub_u:
        return 'macrolide_res'
    if 'LINCOSAMIDE' in cls_u or 'CLINDAMYCIN' in sub_u:
        return 'lincosamide_res'
    if 'TIGECYCLINE' in sub_u:
        return 'tigecycline_res'
    if 'TETRACYCLINE' in cls_u:
        return 'tetracycline_res'
    if sym.startswith('mcr'):
        return 'colistin_mcr'

    for tokens, profile in _SIMPLE_CLASS_PROFILES:
        if any(tok in combined for tok in tokens):
            return profile
    return ''

def _read_tsv_rows(source: str | Path | bytes) -> list[dict[str, str]]:
    if isinstance(source, bytes):
        text = source.decode('utf-8', errors = 'replace')
    elif isinstance(source, Path) or (isinstance(source, str) and '\t' not in source.split('\n', 1)[0]):
        text = Path(source).read_text(encoding = 'utf-8', errors = 'replace')
    else:
        text = source
    return list(csv.DictReader(io.StringIO(text), delimiter = '\t'))

def _gene_aliases(fslug: str, raw_sym: str) -> list[str]:
    aliases = [fslug]
    clean_sym = raw_sym.strip()
    if clean_sym and clean_sym not in aliases:
        aliases.append(clean_sym)
    raw_slug = slugify_label(raw_sym)
    if raw_slug and raw_slug not in aliases:
        aliases.append(raw_slug)
    if fslug.startswith('bla_'):
        stem = fslug.removeprefix('bla_')
        if stem:
            aliases.extend((stem, f'bla{stem}'))
    elif fslug.startswith('bla') and '_' not in fslug:
        stem = fslug.removeprefix('bla')
        if stem:
            aliases.extend((stem, f'bla_{stem}'))
    return list(dict.fromkeys(aliases))

def parse_ncbi_amr_tsv(
    source: str | Path | bytes,
    *,
    max_families: int | None = None,
    specs_path: str | Path = AMR_EUCAST_SPECS_PATH,
) -> NCBIAMRData:
    rows = _read_tsv_rows(source)
    priority_rank = _profile_priority_rank(specs_path)
    version = 'ncbi-amr'
    out = NCBIAMRData(total_rows = len(rows))

    for row in rows:
        if (row.get('type') or '').strip().upper() != 'AMR':
            continue
        db_ver = (row.get('db_version') or '').strip()
        if db_ver:
            version = db_ver
        amr_cls = (row.get('class') or '').strip()
        amr_sub = (row.get('subclass') or '').strip()
        raw_sym = (row.get('symbol') or row.get('gene_family') or row.get('allele') or '').strip()
        if not amr_cls or not raw_sym or len(raw_sym) > MAX_GENE_SYMBOL_LEN:
            continue

        prod_name = (row.get('name') or row.get('product_name') or raw_sym).strip()
        prof = _classify_ncbi_profile(raw_sym, amr_cls, amr_sub, prod_name)
        fslug = _canonical_gene_family_slug(raw_sym)
        if not prof or len(fslug) < MIN_FAMILY_SLUG_LEN:
            continue

        short_aliases = _gene_aliases(fslug, raw_sym)
        prev = out.families.get(fslug)
        if not exists(prev):
            out.families[fslug] = NCBIGeneFamilyRecord(
                family_slug = fslug,
                symbol = raw_sym,
                node_id = (row.get('node_id') or row.get('hierarchy_node') or raw_sym).strip(),
                amr_class = amr_cls,
                amr_subclass = amr_sub,
                product_name = prod_name,
                profile = prof,
                aliases = short_aliases,
            )
            continue

        if priority_rank.get(prof, 0) > priority_rank.get(prev.profile, 0):
            prev.profile = prof
            prev.amr_subclass = amr_sub
            prev.product_name = prod_name
        for al in short_aliases:
            if al not in prev.aliases:
                prev.aliases.append(al)

    out.version = version
    if exists(max_families) and len(out.families) > max_families:
        ranked = sorted(
            out.families.items(),
            key = lambda kv: (-priority_rank.get(kv[1].profile, 0), kv[0]),
        )[:max_families]
        out.families = dict(ranked)
    return out

# compiler

def _collapse_bli_ingredients(ings: Iterable[str]) -> list[str]:
    norm = sorted({_norm_drug_slug(i) for i in ings if _norm_drug_slug(i)})
    out: list[str] = []
    consumed: set[str] = set()
    for i, a in enumerate(norm):
        for b in norm[i + 1:]:
            if (a, b) in _BLI_COMBO_PAIRS:
                out.append(_BLI_COMBO_PAIRS[(a, b)])
                consumed.update((a, b))
    for item in norm:
        if item not in consumed and item not in _BLI_TOKENS:
            out.append(item)
    return list(dict.fromkeys(out))

def _expand_class_drugs(
    drug_classes: dict[str, list[str]],
    classes: Iterable[str] = (),
    extra_drugs: Iterable[str] = (),
) -> list[str]:
    drugs = [
        _norm_drug_slug(d)
        for d in (*(m for cls in classes for m in drug_classes.get(cls, ())), *extra_drugs)
        if _norm_drug_slug(d)
    ]
    return list(dict.fromkeys(drugs))

def _emit_eucast_intrinsic_rules(
    eucast_orgs: dict[str, dict[str, Any]],
    drug_classes: dict[str, list[str]],
    wanted_drugs: set[str] | None,
    add: Callable[[dict[str, Any], str], None],
    used_drugs: set[str],
    used_orgs: set[str],
):
    for org_slug, ospec in sorted(eucast_orgs.items()):
        res_drugs = _expand_class_drugs(
            drug_classes, ospec.get('resistant_classes') or (), ospec.get('resistant_drugs') or (),
        )
        if exists(wanted_drugs):
            res_drugs = [d for d in res_drugs if d in wanted_drugs]
        if not res_drugs:
            continue

        org_name = str(ospec.get('name', org_slug.replace('_', ' ').title()))
        cite = str(ospec.get('citation', 'EUCAST Expected Resistant Phenotypes v1.2 (2023)'))
        quote = str(ospec.get('quote', f'{org_name} intrinsic antimicrobial resistance.'))
        used_orgs.add(org_slug)

        org_aliases = list(dict.fromkeys((org_slug, *(slugify_label(a) for a in (ospec.get('aliases') or ())))))
        add(_rule(
            f'AMR_ORG_{org_slug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [
                _present(f'{pfx}:{al}')
                for al in org_aliases if al
                for pfx in ('organism', 'organism.identity', 'amr_organism', 'pathogen')
            ],
            assert_facts = [f'amr_org:{org_slug}'],
            citation = cite,
            quote = f'Normalize isolated/suspected pathogen to EUCAST organism {org_name}.',
        ), 'org_norm_rules')

        for drug in res_drugs:
            used_drugs.add(drug)
            add(_rule(
                f'AMR_INTRINSIC_{org_slug}__{drug}', SALIENCE_AMR_INTRINSIC,
                conditions = [_present(f'amr_org:{org_slug}'), _present(f'amr_drug:{drug}')],
                assert_facts = [f'amr_resistant:{drug}', f'amr_intrinsic:{org_slug}:{drug}'],
                alerts = [f'amr_resistant:{drug}:intrinsic:{org_slug}'],
                outputs = [dict(
                    name = f'amr_status:{drug}:intrinsic_{org_slug}',
                    value = f'RESISTANT (EUCAST intrinsic — {org_name}): avoid {drug.replace("_", " ")}',
                )],
                citation = cite,
                quote = quote,
            ), 'intrinsic_rules')

def _emit_ncbi_acquired_rules(
    ncbi_data: NCBIAMRData,
    profiles_spec: dict[str, dict[str, Any]],
    drug_classes: dict[str, list[str]],
    wanted_drugs: set[str] | None,
    add: Callable[[dict[str, Any], str], None],
    used_drugs: set[str],
    used_profiles: set[str],
):
    for prof_id, pspec in sorted(profiles_spec.items()):
        res_drugs = _expand_class_drugs(
            drug_classes, pspec.get('resistant_classes') or (), pspec.get('resistant_drugs') or (),
        )
        if exists(wanted_drugs):
            res_drugs = [d for d in res_drugs if d in wanted_drugs]
        if not res_drugs:
            continue

        used_profiles.add(prof_id)
        cite = str(pspec.get('citation', f'NCBI AMRFinderPlus ({ncbi_data.version})'))
        quote = str(pspec.get('quote', pspec.get('label', prof_id)))
        extra_facts = list(pspec.get('extra_facts') or ())
        if extra_facts:
            add(_rule(
                f'AMR_PROF_BRIDGE_{prof_id}', SALIENCE_AMR_PROFILE,
                any_conditions = [_present(k) for k in extra_facts],
                assert_facts = [f'amr_profile:{prof_id}'],
                citation = cite,
                quote = f'Bridge clinical PCR/MYCIN resistance fact to AMR profile {pspec.get("label", prof_id)}.',
            ), 'gene_bridge_rules')

        for drug in res_drugs:
            used_drugs.add(drug)
            add(_rule(
                f'AMR_GENE_{prof_id}__{drug}', SALIENCE_AMR_GENE,
                conditions = [_present(f'amr_profile:{prof_id}'), _present(f'amr_drug:{drug}')],
                assert_facts = [f'amr_resistant:{drug}', f'amr_acquired:{prof_id}:{drug}'],
                alerts = [f'amr_resistant:{drug}:acquired:{prof_id}'],
                outputs = [dict(
                    name = f'amr_status:{drug}:acquired_{prof_id}',
                    value = f'RESISTANT ({pspec.get("label", prof_id)}): {drug.replace("_", " ")} inactivated — choose active alternative',
                )],
                citation = cite,
                quote = quote,
            ), 'acquired_drug_rules')

    for fslug, rec in sorted(ncbi_data.families.items()):
        if rec.profile not in used_profiles:
            continue
        add(_rule(
            f'AMR_NCBI_FAM_{fslug}', SALIENCE_AMR_PROFILE,
            any_conditions = [
                _present(f'{pfx}:{al}')
                for al in rec.aliases
                for pfx in ('amr_gene', 'resistance_gene', 'gene', 'pcr')
            ],
            assert_facts = [f'amr_profile:{rec.profile}', f'amr_gene_detected:{fslug}'],
            citation = f'NCBI AMRFinderPlus ({ncbi_data.version}, node:{rec.node_id}, {rec.amr_class}/{rec.amr_subclass})',
            quote = f'{rec.symbol} ({rec.product_name}) confers {rec.amr_subclass.lower()} resistance (profile: {rec.profile}).',
        ), 'ncbi_gene_rules')

def _emit_site_and_context_rules(
    spec_doc: dict[str, Any],
    wanted_drugs: set[str] | None,
    used_profiles: set[str],
    has_ncbi_profiles: bool,
    add: Callable[[dict[str, Any], str], None],
    used_drugs: set[str],
):
    for site_key, sspec in sorted((spec_doc.get('site_inactivation') or {}).items()):
        site_drugs = [_norm_drug_slug(d) for d in (sspec.get('drugs') or ()) if _norm_drug_slug(d)]
        if exists(wanted_drugs):
            site_drugs = [d for d in site_drugs if d in wanted_drugs]
        cond_facts = list(sspec.get('condition_facts') or ())
        if not site_drugs or not cond_facts:
            continue
        cite = str(sspec.get('citation', 'FDA Prescribing Information & IDSA Guidelines'))
        quote = str(sspec.get('quote', sspec.get('label', site_key)))
        for drug in site_drugs:
            used_drugs.add(drug)
            add(_rule(
                f'AMR_SITE_{site_key}__{drug}', SALIENCE_AMR_INTRINSIC,
                conditions = [_present(f'amr_drug:{drug}')],
                any_conditions = [_present(k) for k in cond_facts],
                assert_facts = [f'amr_resistant:{drug}', f'amr_site_inactivation:{site_key}:{drug}'],
                alerts = [f'amr_resistant:{drug}:site_inactivation:{site_key}'],
                outputs = [dict(
                    name = f'amr_status:{drug}:site_{site_key}',
                    value = f'INACTIVE AT SITE ({sspec.get("label", site_key)}): avoid {drug.replace("_", " ")}',
                )],
                citation = cite,
                quote = quote,
            ), 'site_inactivation_rules')

    for gate_key, gspec in sorted((spec_doc.get('context_gated_resistance') or {}).items()):
        prof_id = str(gspec.get('profile', '')).strip()
        if not prof_id or (has_ncbi_profiles and prof_id not in used_profiles):
            continue
        gate_drugs = [_norm_drug_slug(d) for d in (gspec.get('drugs') or ()) if _norm_drug_slug(d)]
        if exists(wanted_drugs):
            gate_drugs = [d for d in gate_drugs if d in wanted_drugs]
        cond_facts = list(gspec.get('condition_facts') or ())
        if not gate_drugs or not cond_facts:
            continue
        cite = str(gspec.get('citation', 'IDSA 2024 AMR Guidance'))
        quote = str(gspec.get('quote', gspec.get('label', gate_key)))
        for drug in gate_drugs:
            used_drugs.add(drug)
            add(_rule(
                f'AMR_GENE_{gate_key}__{drug}', SALIENCE_AMR_GENE,
                conditions = [_present(f'amr_profile:{prof_id}'), _present(f'amr_drug:{drug}')],
                any_conditions = [_present(k) for k in cond_facts],
                assert_facts = [f'amr_resistant:{drug}', f'amr_acquired:{gate_key}:{drug}'],
                alerts = [f'amr_resistant:{drug}:acquired:{gate_key}'],
                outputs = [dict(
                    name = f'amr_status:{drug}:acquired_{gate_key}',
                    value = f'AVOID ({gspec.get("label", gate_key)}): avoid {drug.replace("_", " ")} — carbapenem preferred',
                )],
                citation = cite,
                quote = quote,
            ), 'acquired_drug_rules')

def _emit_amr_drug_and_brand_bridges(
    spec_doc: dict[str, Any],
    used_drugs: set[str],
    ncbi_ver: str,
    ndc: OpenFDANDCData | None,
    add: Callable[[dict[str, Any], str], None],
    *,
    include_brand_bridges: bool,
) -> dict[str, list[str]]:
    drug_prefixes = ('drug', 'proposed_drug', 'active_intervention', 'therapy.regimen', 'home_med', 'co_med')
    canonical_synonyms: dict[str, list[str]] = defaultdict(list)
    for synonym, canonical in DRUG_SYNONYM_TO_CANONICAL.items():
        canonical_synonyms[canonical].append(synonym)

    for drug in sorted(used_drugs):
        aliases = list(dict.fromkeys((drug, *canonical_synonyms.get(drug, ()), *_COMBO_ALIASES.get(drug, ()))))
        add(_rule(
            f'AMR_DRUG_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(f'{pfx}:{al}') for al in aliases for pfx in drug_prefixes],
            assert_facts = [f'amr_drug:{drug}'],
            citation = f'EUCAST v1.2 + NCBI AMRFinderPlus ({ncbi_ver})',
            quote = f'Normalize antimicrobial {drug.replace("_", " ")} for intrinsic & genotypic resistance screening.',
        ), 'drug_norm_rules')

    if not include_brand_bridges:
        return {}

    raw_brands: dict[str, list[str]] = {}
    raw_disp: dict[str, str] = {}
    if exists(ndc):
        for bslug, ings in ndc.brand_to_ingredients.items():
            collapsed = _collapse_bli_ingredients(ings)
            if collapsed:
                raw_brands[bslug] = collapsed
                raw_disp[bslug] = ndc.brand_display.get(bslug, bslug.replace('_', ' ').title())
    for bslug, ings in SUPPLEMENTAL_BRAND_TO_INGREDIENTS.items():
        collapsed = _collapse_bli_ingredients(ings)
        if collapsed:
            raw_brands.setdefault(bslug, collapsed)
            raw_disp.setdefault(bslug, bslug.replace('_', ' ').title())
    for bslug, ings in (spec_doc.get('supplemental_amr_brands') or {}).items():
        key = slugify_label(bslug)
        raw_brands[key] = [_norm_drug_slug(i) for i in ings if _norm_drug_slug(i)]
        raw_disp[key] = bslug.replace('_', ' ').title()
    for bslug in list(raw_brands):
        if any(tok in bslug for tok in _BLI_TOKENS) and all('_' not in ing for ing in raw_brands[bslug]):
            del raw_brands[bslug]

    brand_rules, brand_map = compile_brand_bridge_rules(
        raw_brands, used_drugs,
        version = ndc.version if exists(ndc) else 'supplemental',
        brand_display = raw_disp,
        include_eval_bridges = True,
        include_comed_bridges = False,
        include_exposed_bridges = False,
    )
    for br in brand_rules:
        add(br, 'brand_rules')
    return brand_map

def compile_amr_kb(
    ncbi_data: NCBIAMRData | None = None,
    *,
    specs: dict[str, Any] | str | Path | None = None,
    ndc: OpenFDANDCData | None = None,
    drug_filter: Iterable[str] | None = None,
    include_eucast_intrinsic: bool = True,
    include_ncbi_genes: bool = True,
    include_brand_bridges: bool = True,
) -> dict[str, Any]:
    if not exists(specs):
        spec_doc = load_kb(AMR_EUCAST_SPECS_PATH)
    elif isinstance(specs, (str, Path)):
        spec_doc = load_kb(specs)
    else:
        spec_doc = copy.deepcopy(specs)

    drug_classes: dict[str, list[str]] = spec_doc.get('drug_classes') or {}
    wanted_drugs = (
        {_norm_drug_slug(d) for d in drug_filter if _norm_drug_slug(d)}
        if exists(drug_filter) else None
    )

    rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    used_drugs: set[str] = set()
    used_orgs: set[str] = set()
    used_profiles: set[str] = set()
    counts: dict[str, int] = defaultdict(int)

    def add(rule: dict[str, Any], bucket: str = ''):
        if rule['id'] in seen_ids:
            return
        seen_ids.add(rule['id'])
        rules.append(rule)
        if bucket:
            counts[bucket] += 1

    if include_eucast_intrinsic:
        _emit_eucast_intrinsic_rules(
            spec_doc.get('eucast_organisms') or {}, drug_classes, wanted_drugs,
            add, used_drugs, used_orgs,
        )

    has_ncbi = include_ncbi_genes and exists(ncbi_data)
    if has_ncbi:
        _emit_ncbi_acquired_rules(
            ncbi_data, spec_doc.get('resistance_profiles') or {}, drug_classes, wanted_drugs,
            add, used_drugs, used_profiles,
        )

    _emit_site_and_context_rules(spec_doc, wanted_drugs, used_profiles, has_ncbi, add, used_drugs)

    ncbi_ver = ncbi_data.version if exists(ncbi_data) else 'eucast'
    brand_map = _emit_amr_drug_and_brand_bridges(
        spec_doc, used_drugs, ncbi_ver, ndc, add, include_brand_bridges = include_brand_bridges,
    )

    return dict(
        name = f'Public EUCAST Intrinsic & NCBI AMRFinderPlus Genotypic Resistance KB ({ncbi_ver})',
        version = f'eucast-1.2+ncbi-{ncbi_ver}',
        source = dict(
            database = 'EUCAST Expected Resistant Phenotypes v1.2 + NCBI AMRFinderPlus Reference Gene Hierarchy + openFDA NDC',
            authority = 'EUCAST (Open Clinical Standards) + US NIH/NCBI (Public Domain) + openFDA NDC (Public Domain)',
            urls = dict(ncbi_hierarchy = NCBI_AMR_HIERARCHY_URL, ncbi_catalog = NCBI_AMR_CATALOG_URL),
            release = ncbi_ver,
        ),
        provenance = dict(
            stats = dict(
                total_rules = len(rules),
                organisms = len(used_orgs),
                ncbi_gene_families = counts['ncbi_gene_rules'],
                resistance_profiles = len(used_profiles),
                antimicrobials = len(used_drugs),
                intrinsic_rules = counts['intrinsic_rules'],
                acquired_drug_rules = counts['acquired_drug_rules'],
                site_inactivation_rules = counts['site_inactivation_rules'],
                brand_mappings = len(brand_map),
            ),
            brand_to_ingredients = brand_map,
        ),
        reactive = dict(binds = [], rules = rules),
    )

def build_and_save_amr_kb(
    output_path: str | Path = DEFAULT_AMR_KB_PATH,
    *,
    ncbi_hierarchy_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    specs_path: str | Path = AMR_EUCAST_SPECS_PATH,
    include_brand_bridges: bool = True,
    drug_filter: Iterable[str] | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> dict[str, Any]:
    ncbi_src = Path(ncbi_hierarchy_path) if exists(ncbi_hierarchy_path) else _fetch_bytes(NCBI_AMR_HIERARCHY_URL, timeout)
    ncbi_data = parse_ncbi_amr_tsv(ncbi_src, specs_path = specs_path)

    ndc_data = None
    if include_brand_bridges:
        spec_doc = load_kb(specs_path)
        known = {
            _norm_drug_slug(d)
            for members in (spec_doc.get('drug_classes') or {}).values()
            for d in members
        } | _BLI_TOKENS
        ndc_src = Path(ndc_path) if exists(ndc_path) else _fetch_bytes(OPENFDA_NDC_ZIP_URL, timeout)
        ndc_data = parse_openfda_ndc_json(ndc_src, known_drugs = known)

    kb = compile_amr_kb(
        ncbi_data, specs = specs_path, ndc = ndc_data, drug_filter = drug_filter,
        include_brand_bridges = include_brand_bridges,
    )
    save_kb(kb, output_path, json_indent = None)
    return kb

# loading, composition & screening

_CACHED_AMR_KB: dict[str, Any] | None = None
_CACHED_AMR_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}

def load_amr_kb(path: str | Path = DEFAULT_AMR_KB_PATH) -> dict[str, Any]:
    global _CACHED_AMR_KB
    kb_path = Path(path)
    if kb_path == DEFAULT_AMR_KB_PATH:
        if not exists(_CACHED_AMR_KB):
            _CACHED_AMR_KB = load_kb(kb_path)
        return copy.deepcopy(_CACHED_AMR_KB)
    return load_kb(kb_path)

def build_amr_engine(path: str | Path = DEFAULT_AMR_KB_PATH, *, backend: Any = None) -> ExpertEngine:
    kb_path = Path(path)
    if kb_path == DEFAULT_AMR_KB_PATH:
        ckey = engine_backend_cache_key(backend)
        if ckey not in _CACHED_AMR_ENGINES:
            _CACHED_AMR_ENGINES[ckey] = ExpertEngine.from_dict(load_amr_kb(kb_path), backend = backend)
        return _CACHED_AMR_ENGINES[ckey]
    return ExpertEngine.from_file(kb_path, backend = backend)

def _filter_amr_rules(rules: list[dict[str, Any]], wanted_drugs: set[str]) -> list[dict[str, Any]]:
    wanted_keys = {f'amr_drug:{d}' for d in wanted_drugs}
    needed_orgs: set[str] = set()
    needed_profs: set[str] = set()
    kept: list[dict[str, Any]] = []

    for rule in rules:
        if not rule['id'].startswith(('AMR_INTRINSIC_', 'AMR_GENE_', 'AMR_SITE_')):
            continue
        conds = rule.get('conditions', ())
        if any(c.get('key') in wanted_keys for c in conds):
            kept.append(rule)
            for c in conds:
                key = c.get('key', '')
                if key.startswith('amr_org:'):
                    needed_orgs.add(key.removeprefix('amr_org:'))
                elif key.startswith('amr_profile:'):
                    needed_profs.add(key.removeprefix('amr_profile:'))

    for rule in rules:
        rid = rule['id']
        if (
            (rid.startswith('AMR_DRUG_') and rid.removeprefix('AMR_DRUG_') in wanted_drugs)
            or (rid.startswith('AMR_ORG_') and rid.removeprefix('AMR_ORG_') in needed_orgs)
            or (rid.startswith('AMR_PROF_BRIDGE_') and rid.removeprefix('AMR_PROF_BRIDGE_') in needed_profs)
        ):
            kept.append(rule)
        elif rid.startswith('AMR_NCBI_FAM_'):
            asserts = rule.get('assert_facts') or ()
            if any(isinstance(a, str) and a.startswith('amr_profile:') and a.removeprefix('amr_profile:') in needed_profs for a in asserts):
                kept.append(rule)
        elif rid.startswith('NDC_BRAND_'):
            asserts = rule.get('assert_facts') or ()
            if any(isinstance(a, str) and ':' in a and a.split(':', 1)[1] in wanted_drugs for a in asserts):
                kept.append(rule)
    return kept

def compose_with_amr(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    amr_kb: dict[str, Any] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    auto_bridge_regimens: bool = True,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(amr_kb):
        kb = load_amr_kb()
    elif isinstance(amr_kb, (str, Path)):
        kb = load_kb(amr_kb)
    else:
        kb = copy.deepcopy(amr_kb)

    version = str(kb.get('version', 'amr'))
    brand_map = (kb.get('provenance') or {}).get('brand_to_ingredients') or {}
    rules = list((kb.get('reactive') or {}).get('rules', ()))

    if exists(drug_filter):
        rules = _filter_amr_rules(rules, set(expand_drug_inputs(drug_filter, brand_map)))

    avail_drugs = {r['id'].removeprefix('AMR_DRUG_') for r in rules if r['id'].startswith('AMR_DRUG_')}
    bridges: list[dict[str, Any]] = []
    if auto_bridge_regimens:
        bridges.extend(_auto_regimen_bridges(
            bundle, avail_drugs,
            rule_prefix = 'AMR_BRIDGE_REGIMEN',
            target_fact_prefix = 'amr_drug',
            citation = f'EUCAST/NCBI AMR ({version}) Clinical Bridge',
        ))
        backward_kb = bundle.get('backward')
        if isinstance(backward_kb, dict):
            regimens = {
                str(concl['value'])
                for r in backward_kb.get('rules', ())
                for concl in r.get('conclusions', ())
                if concl.get('context') == 'therapy' and concl.get('param') == 'regimen'
            }
            for reg in sorted(regimens):
                rslug = slugify_label(reg)
                compound_hits = [d for d in sorted(avail_drugs) if '_' in d and d in rslug]
                if compound_hits:
                    bridges.append(_rule(
                        f'AMR_BRIDGE_COMPOUND_{rslug}', SALIENCE_NORM_BRIDGE,
                        conditions = [_present(f'therapy.regimen:{reg}')],
                        assert_facts = [f'amr_drug:{d}' for d in compound_hits],
                        citation = f'EUCAST/NCBI AMR ({version}) Compound Regimen Bridge',
                        quote = f'Bridge compound regimen {reg} to antimicrobial(s) {", ".join(compound_hits)}.',
                    ))

    return _merge_reactive_rules(bundle, (*rules, *bridges))

def attach_amr(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    amr_kb = None,
    drug_filter = None,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_amr(base_kb, amr_kb = amr_kb, drug_filter = drug_filter)
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

def _resolve_amr_rule_id(mech_type: str, source: str, drug: str) -> str:
    prefix_map = dict(intrinsic = 'AMR_INTRINSIC', site_inactivation = 'AMR_SITE')
    return f'{prefix_map.get(mech_type, "AMR_GENE")}_{source}__{drug}'

def check_antimicrobial_resistance(
    drugs: str | Iterable[str],
    *,
    organism: str | None = None,
    organisms: Iterable[str] = (),
    resistance_genes: Iterable[str] = (),
    conditions: Iterable[str] = (),
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    amr_engine = engine if exists(engine) else build_amr_engine()
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    drug_slugs = [_norm_drug_slug(d) for d in drug_list if _norm_drug_slug(d)]
    org_list = ([organism] if exists(organism) and organism else []) + list(organisms)

    reactive_facts = [
        *(f'drug:{d}' for d in drug_slugs),
        *(f'organism:{slugify_label(o)}' for o in org_list if slugify_label(o)),
        *(f'condition:{slugify_label(c)}' for c in conditions if slugify_label(c)),
    ]
    for raw_gene in resistance_genes:
        gslug = slugify_label(raw_gene)
        if gslug:
            reactive_facts.append(f'amr_gene:{gslug}')
            fam = _canonical_gene_family_slug(raw_gene)
            if fam and fam != gslug:
                reactive_facts.append(f'amr_gene:{fam}')

    out = amr_engine.run(reactive_facts = reactive_facts)
    reactive_out = out['reactive']
    provenance = reactive_out.get('active_rule_provenance') or {}
    active_rules = set(reactive_out.get('active_rules') or ())
    raw_outputs = {k: v['value'] for k, v in (reactive_out.get('outputs') or {}).items()}
    derived_facts = reactive_out.get('derived_facts') or {}

    records: list[dict[str, Any]] = []
    alerts: list[str] = []
    resistant_drugs: set[str] = set()
    fired_rules: set[str] = set()

    for alert in reactive_out.get('alerts') or ():
        try:
            prefix, drug, mech_type, *rest = alert.split(':')
        except ValueError:
            continue
        if prefix != 'amr_resistant' or not rest:
            continue
        source = ':'.join(rest)
        rid = _resolve_amr_rule_id(mech_type, source, drug)
        prov = provenance.get(rid, {}) if rid in active_rules else {}
        alerts.append(alert)
        resistant_drugs.add(drug)
        if rid in active_rules:
            fired_rules.add(rid)
        records.append(dict(
            drug = drug,
            resistance_type = mech_type,
            source = source,
            alert = alert,
            rule_id = rid if rid in active_rules else '',
            citation = prov.get('citation', ''),
            quote = prov.get('quote', ''),
        ))

    brand_map = (amr_engine.metadata.get('provenance') or {}).get('brand_to_ingredients') or {}
    expanded_queried = expand_drug_inputs(drug_slugs, brand_map)

    return dict(
        queried_drugs = drug_slugs,
        organisms = [slugify_label(o) for o in org_list if slugify_label(o)],
        resistance_genes = [slugify_label(g) for g in resistance_genes if slugify_label(g)],
        detected_gene_families = sorted(k.removeprefix('amr_gene_detected:') for k in derived_facts if k.startswith('amr_gene_detected:')),
        active_resistance_profiles = sorted(k.removeprefix('amr_profile:') for k in derived_facts if k.startswith('amr_profile:')),
        any_resistant = bool(resistant_drugs),
        resistant_drugs = sorted(resistant_drugs),
        potentially_active_drugs = sorted(d for d in expanded_queried if d not in resistant_drugs),
        findings = records,
        outputs = raw_outputs,
        alerts = sorted(alerts),
        fired_amr_rules = sorted(fired_rules),
        kb_version = amr_engine.metadata.get('version', ''),
        last_reactive_stats = reactive_out.get('alpha_stats', {}),
    )
