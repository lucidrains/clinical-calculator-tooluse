import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, compose_expert_kbs, default, engine_backend_cache_key, exists,
    load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.nephro_kb import (
    UniToxRecord,
    _cmp,
    _present,
    _rule,
    download_unitox_csv,
    parse_unitox_csv,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    OpenFDANDCData,
    _download_file,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_DERM_KB_PATH = KB_DIR / 'derm_clinical.json.gz'
DERM_SPECS_PATH = KB_DIR / 'derm_specs.yml'

DERMO_OBO_URL = 'https://raw.githubusercontent.com/obophenotype/dermo/master/dermatology.obo'
UCI_DERMATOLOGY_DATA_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/dermatology/dermatology.data'
UCI_DERMATOLOGY_NAMES_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/dermatology/dermatology.names'
UNITOX_DERM_CSV_URL = (
    'https://raw.githubusercontent.com/jsilbergDS/UniTox/main/Data/IndividualToxDatasets/DermatologicalToxicity_Upload.csv'
)

DERMO_CITATION = 'DERMO Human Dermatological Disease Ontology (OBO Foundry; 3,401 active dermatologic terms)'
UCI_DERM_CITATION = 'Guvenir HA, Demiroz G, Ilter N. Artif Intell Med 1998;13(3):147-165 (UCI Dermatology Erythemato-Squamous Dataset, n=366)'
UNITOX_DERM_CITATION = 'Silberg J et al., Stanford UniTox Dermatological Toxicity Dataset (FDA DailyMed SPL-derived)'
SCORTEN_CITATION = 'Bastuji-Garin S et al., J Invest Dermatol 2000;115(2):149-153 (SCORTEN Severity-of-Illness Score for TEN)'
REGISCAR_CITATION = 'Kardaun SH et al., Br J Dermatol 2007;156(3):609-611 & 2013;169(5):1071-1080 (RegiSCAR DRESS Scoring System)'
ALDEN_CITATION = 'Sassolas B et al., Clin Pharmacol Ther 2010;88(1):60-68 (ALDEN SJS/TEN Algorithm of Drug Causality)'
ALT70_CITATION = 'Raff AB et al., JAMA Dermatol 2017;153(7):675-680 (ALT-70 Cellulitis Diagnostic Model)'
AAD_PSORIASIS_CITATION = 'Menter A et al., J Am Acad Dermatol 2019;80(4):1029-1072 & 2020;82(6):1445-1486 (AAD-NPF Psoriasis Guidelines)'
AAD_AD_CITATION = 'Davis DMR et al., J Am Acad Dermatol 2024;90(2):e43-e56 (AAD 2024 Atopic Dermatitis Systemic Therapy Guideline)'
AAD_ACNE_CITATION = 'Reynolds RV et al., J Am Acad Dermatol 2024;90(5):1006.e1-1006.e30 (AAD 2024 Acne Guideline & FDA iPLEDGE REMS)'

DEFAULT_HTTP_TIMEOUT = 45.

UCI_FEATURE_NAMES: tuple[str, ...] = (
    # Clinical features (0..10)
    'erythema',
    'scaling',
    'definite_borders',
    'itching',
    'koebner_phenomenon',
    'polygonal_papules',
    'follicular_papules',
    'oral_mucosal_involvement',
    'knee_elbow_involvement',
    'scalp_involvement',
    'family_history_erythematosquamous',
    # Histopathologic features (11..32)
    'melanin_incontinence',
    'eosinophils_in_infiltrate',
    'pnl_infiltrate',
    'fibrosis_papillary_dermis',
    'exocytosis',
    'acanthosis',
    'hyperkeratosis',
    'parakeratosis',
    'clubbing_rete_ridges',
    'elongation_rete_ridges',
    'thinning_suprapapillary_epidermis',
    'spongiform_pustule',
    'munro_microabscess',
    'focal_hypergranulosis',
    'disappearance_granular_layer',
    'vacuolisation_basal_layer',
    'spongiosis',
    'saw_tooth_rete_ridges',
    'follicular_horn_plug',
    'perifollicular_parakeratosis',
    'inflammatory_mononuclear_infiltrate',
    'band_like_infiltrate',
)

UCI_FEATURE_LABELS: dict[str, str] = {
    'erythema': 'Erythema (clinical)',
    'scaling': 'Scaling (clinical)',
    'definite_borders': 'Well-demarcated / definite borders (clinical)',
    'itching': 'Pruritus / itching (clinical)',
    'koebner_phenomenon': 'Koebner isomorphic phenomenon (clinical)',
    'polygonal_papules': 'Violaceous polygonal flat-topped papules (clinical)',
    'follicular_papules': 'Follicular hyperkeratotic papules (clinical)',
    'oral_mucosal_involvement': 'Oral mucosal Wickham striae / involvement (clinical)',
    'knee_elbow_involvement': 'Extensor knee and elbow involvement (clinical)',
    'scalp_involvement': 'Scalp involvement (clinical)',
    'family_history_erythematosquamous': 'Family history of erythemato-squamous disorder',
    'melanin_incontinence': 'Melanin incontinence (histopath)',
    'eosinophils_in_infiltrate': 'Eosinophils in dermal infiltrate (histopath)',
    'pnl_infiltrate': 'Polymorphonuclear leukocyte infiltrate (histopath)',
    'fibrosis_papillary_dermis': 'Fibrosis of the papillary dermis (histopath)',
    'exocytosis': 'Epidermal exocytosis (histopath)',
    'acanthosis': 'Acanthosis (histopath)',
    'hyperkeratosis': 'Hyperkeratosis (histopath)',
    'parakeratosis': 'Parakeratosis (histopath)',
    'clubbing_rete_ridges': 'Clubbing of the rete ridges (histopath)',
    'elongation_rete_ridges': 'Regular elongation of the rete ridges (histopath)',
    'thinning_suprapapillary_epidermis': 'Thinning of suprapapillary epidermis (histopath)',
    'spongiform_pustule': 'Spongiform pustule of Kogoj (histopath)',
    'munro_microabscess': 'Munro microabscess in stratum corneum (histopath)',
    'focal_hypergranulosis': 'Wedge-shaped / focal hypergranulosis (histopath)',
    'disappearance_granular_layer': 'Hypogranulosis / disappearance of granular layer (histopath)',
    'vacuolisation_basal_layer': 'Vacuolar interface degeneration of basal layer (histopath)',
    'spongiosis': 'Epidermal spongiosis (histopath)',
    'saw_tooth_rete_ridges': 'Saw-tooth appearance of rete ridges (histopath)',
    'follicular_horn_plug': 'Follicular horn plugging (histopath)',
    'perifollicular_parakeratosis': 'Shoulder / perifollicular parakeratosis (histopath)',
    'inflammatory_mononuclear_infiltrate': 'Mononuclear dermal inflammatory infiltrate (histopath)',
    'band_like_infiltrate': 'Lichenoid band-like lymphocytic infiltrate (histopath)',
}

UCI_CLASS_MAP: dict[int, tuple[str, str]] = {
    1: ('psoriasis', 'Psoriasis'),
    2: ('seborrheic_dermatitis', 'Seborrheic Dermatitis'),
    3: ('lichen_planus', 'Lichen Planus'),
    4: ('pityriasis_rosea', 'Pityriasis Rosea'),
    5: ('chronic_dermatitis', 'Chronic Dermatitis (Eczematous / Lichen Simplex)'),
    6: ('pityriasis_rubra_pilaris', 'Pityriasis Rubra Pilaris'),
}

DERM_REGIMEN_COMPONENTS: dict[str, tuple[str, ...]] = {
    'prednisone': ('prednisone',),
    'methotrexate': ('methotrexate',),
    'adalimumab': ('adalimumab',),
    'secukinumab': ('secukinumab',),
    'risankizumab': ('risankizumab',),
    'cyclosporine': ('cyclosporine',),
    'upadacitinib': ('upadacitinib',),
    'dupilumab': ('dupilumab',),
    'isotretinoin': ('isotretinoin',),
    'spironolactone': ('spironolactone',),
    'azelaic_acid_topical': ('azelaic_acid',),
}

# data containers

@dataclass
class DERMOTerm:
    obo_id: str
    slug: str
    name: str
    parents: list[str] = field(default_factory = list)
    xrefs: list[str] = field(default_factory = list)

@dataclass
class DERMOData:
    terms: dict[str, DERMOTerm] = field(default_factory = dict)
    # deduplicated (child_slug, parent_slug, child_obo_id, parent_obo_id, child_name, parent_name, xrefs_summary)
    isa_edges: list[tuple[str, str, str, str, str, str, str]] = field(default_factory = list)

@dataclass
class UCIDermatologyData:
    n_cases: int = 0
    class_counts: dict[str, int] = field(default_factory = dict)
    # disease_slug -> list of (feature_name, evoking, frequency, p_pos, p_neg, lr_plus)
    empirical_profiles: dict[str, list[tuple[str, int, int, float, float, float]]] = field(default_factory = dict)

@dataclass
class DermReferenceData:
    version: str = 'derm-dermo-uci-unitox-aad-2024'
    dermo: DERMOData = field(default_factory = DERMOData)
    uci_derm: UCIDermatologyData = field(default_factory = UCIDermatologyData)
    unitox_derm: dict[str, UniToxRecord] = field(default_factory = dict)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            dermo_terms = len(self.dermo.terms),
            dermo_isa_edges = len(self.dermo.isa_edges),
            uci_derm_cases = self.uci_derm.n_cases,
            uci_derm_classes = len(self.uci_derm.empirical_profiles),
            unitox_derm_total = len(self.unitox_derm),
            unitox_derm_most = sum(r.tier == 'most' for r in self.unitox_derm.values()),
            unitox_derm_less = sum(r.tier == 'less' for r in self.unitox_derm.values()),
            unitox_derm_no = sum(r.tier == 'no' for r in self.unitox_derm.values()),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# upstream downloaders & parsers

def download_dermo_obo(dest_path: str | Path, *, url: str = DERMO_OBO_URL, timeout: float = DEFAULT_HTTP_TIMEOUT) -> Path:
    return _download_file(dest_path, url, timeout)

def download_uci_dermatology(dest_path: str | Path, *, url: str = UCI_DERMATOLOGY_DATA_URL, timeout: float = DEFAULT_HTTP_TIMEOUT) -> Path:
    return _download_file(dest_path, url, timeout)

def parse_dermo_obo(source: str | Path | bytes) -> DERMOData:
    """Parse DERMO OBO Foundry dermatological disease ontology into active terms and slugified is_a edges."""
    if isinstance(source, bytes):
        text = source.decode('utf-8', errors = 'replace')
    else:
        text = Path(source).read_text(encoding = 'utf-8', errors = 'replace')

    raw_terms: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None

    def _flush(stanza: dict[str, Any] | None) -> None:
        if stanza and stanza.get('id') and not stanza.get('obsolete'):
            raw_terms[stanza['id']] = stanza

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('['):
            _flush(cur)
            cur = dict(is_a = [], xrefs = [], obsolete = False) if line == '[Term]' else None
            continue
        if cur is None:
            continue
        if line.startswith('id: '):
            cur['id'] = line[4:].strip()
        elif line.startswith('name: '):
            cur['name'] = line[6:].strip()
        elif line.startswith('is_obsolete: true'):
            cur['obsolete'] = True
        elif line.startswith('is_a: '):
            pid = line[6:].split('!')[0].strip()
            if pid:
                cur['is_a'].append(pid)
        elif line.startswith('xref: '):
            xr = line[6:].split('!')[0].strip()
            if xr:
                cur['xrefs'].append(xr)
    _flush(cur)

    terms: dict[str, DERMOTerm] = {}
    for oid, st in raw_terms.items():
        name = st.get('name', '').strip()
        sl = slugify_label(name)
        if not sl:
            continue
        terms[oid] = DERMOTerm(
            obo_id = oid,
            slug = sl,
            name = name,
            parents = [p for p in st['is_a'] if p in raw_terms],
            xrefs = list(st['xrefs']),
        )

    seen_pairs: set[tuple[str, str]] = set()
    isa_edges: list[tuple[str, str, str, str, str, str, str]] = []
    for oid in sorted(terms):
        child = terms[oid]
        xref_str = ', '.join(child.xrefs[:3])
        for pid in child.parents:
            parent = terms.get(pid)
            if not exists(parent) or child.slug == parent.slug:
                continue
            pair = (child.slug, parent.slug)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            isa_edges.append((
                child.slug, parent.slug, child.obo_id, parent.obo_id,
                child.name, parent.name, xref_str,
            ))

    return DERMOData(terms = terms, isa_edges = isa_edges)

def parse_uci_dermatology(source: str | Path | bytes) -> UCIDermatologyData:
    """Parse UCI Dermatology dataset (n=366) and derive empirical Laplace-smoothed INTERNIST-1 profiles."""
    if isinstance(source, bytes):
        text = source.decode('utf-8', errors = 'replace')
    else:
        text = Path(source).read_text(encoding = 'utf-8', errors = 'replace')

    rows: list[tuple[list[int], int]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 35:
            continue
        feats = [int(p) for p in parts[:33]]
        cls_id = int(parts[34])
        if cls_id in UCI_CLASS_MAP:
            rows.append((feats, cls_id))

    if not rows:
        raise ValueError('UCI Dermatology dataset contains no valid rows')

    class_counts: dict[str, int] = {}
    empirical_profiles: dict[str, list[tuple[str, int, int, float, float, float]]] = {}

    for cls_id, (cls_slug, _) in UCI_CLASS_MAP.items():
        pos = [r[0] for r in rows if r[1] == cls_id]
        neg = [r[0] for r in rows if r[1] != cls_id]
        n_pos, n_neg = len(pos), len(neg)
        class_counts[cls_slug] = n_pos

        prof: list[tuple[str, int, int, float, float, float]] = []
        for fi, fname in enumerate(UCI_FEATURE_NAMES):
            c_pos = sum(1 for f in pos if f[fi] >= 1)
            c_neg = sum(1 for f in neg if f[fi] >= 1)
            p_pos = (c_pos + 0.5) / (n_pos + 1.0)
            p_neg = (c_neg + 0.5) / (n_neg + 1.0)
            lr_plus = p_pos / p_neg

            if p_pos >= 0.85:
                freq = 5
            elif p_pos >= 0.65:
                freq = 4
            elif p_pos >= 0.40:
                freq = 3
            elif p_pos >= 0.20:
                freq = 2
            else:
                freq = 1

            if lr_plus >= 8.0:
                evoking = 5
            elif lr_plus >= 4.0:
                evoking = 4
            elif lr_plus >= 2.2:
                evoking = 3
            elif lr_plus >= 1.35:
                evoking = 2
            else:
                evoking = 1

            if (p_pos >= 0.20 and lr_plus >= 1.35) or p_pos >= 0.70:
                prof.append((fname, evoking, freq, round(p_pos, 4), round(p_neg, 4), round(lr_plus, 3)))

        empirical_profiles[cls_slug] = prof

    return UCIDermatologyData(
        n_cases = len(rows),
        class_counts = class_counts,
        empirical_profiles = empirical_profiles,
    )

# compiler

def compile_derm_kb(
    data: DermReferenceData,
    *,
    specs_path: str | Path = DERM_SPECS_PATH,
) -> dict[str, Any]:
    """Compile DERMO ontology + UCI Dermatology + UniTox Derm + SCORTEN/RegiSCAR/ALT-70/ALDEN + AAD safety into a KB."""
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    kb_facts: list[dict[str, Any]] = []
    seen_kb_facts: set[str] = set()

    def _add_kb_fact(key: str, *, value: str = 'true', citation: str, quote: str) -> None:
        if key in seen_kb_facts:
            return
        seen_kb_facts.add(key)
        kb_facts.append(dict(key = key, value = value, citation = citation, quote = quote))

    # 1. Static r_kb_facts: DERMO ontology is_a edges (3,800+ edges across 3,401 active terms)
    for child_slug, parent_slug, child_id, parent_id, child_name, parent_name, xref_str in data.dermo.isa_edges:
        xref_suffix = f' [{xref_str}]' if xref_str else ''
        _add_kb_fact(
            f'derm_isa:{child_slug}:{parent_slug}',
            citation = DERMO_CITATION,
            quote = f'{child_name} ({child_id}) is_a {parent_name} ({parent_id}){xref_suffix}.',
        )

    # 2. Static r_kb_facts: Dermatologic drug classes & brand aliases
    relevant_generics: set[str] = set()
    for cls_name, members in sorted(drug_classes.items()):
        cls_slug = slugify_label(cls_name)
        for m in members:
            ds = slugify_label(m)
            if not ds:
                continue
            relevant_generics.add(ds)
            _add_kb_fact(
                f'derm_class:{ds}:{cls_slug}',
                citation = f'Declarative Dermatology Drug Class Membership ({cls_slug})',
                quote = f'{ds} belongs to dermatology pharmacologic/risk class {cls_slug}.',
            )

    for generic, aliases in sorted(drug_aliases.items()):
        gs = slugify_label(generic)
        if not gs:
            continue
        relevant_generics.add(gs)
        for al in aliases:
            als = slugify_label(al)
            if als and als != gs:
                _add_kb_fact(
                    f'derm_brand:{als}:{gs}',
                    citation = 'Curated Dermatology Brand-to-Generic Alias Map',
                    quote = f'Brand/synonym {als} resolves to canonical generic {gs}.',
                )

    # 3. Static r_kb_facts: Stanford UniTox Dermatological Toxicity (syndrome-gated SCAR attribution only!)
    for slug, rec in sorted(data.unitox_derm.items()):
        if rec.tier in ('most', 'less'):
            relevant_generics.add(slug)
        _add_kb_fact(
            f'unitox_derm:{slug}:{rec.tier}',
            citation = UNITOX_DERM_CITATION,
            quote = (
                f'UniTox Dermatological rating={rec.tier} (binary={rec.binary}, SPL={rec.spl_id}): {rec.reasoning}'
                if rec.reasoning else f'UniTox Dermatological rating={rec.tier} (binary={rec.binary}).'
            ),
        )

    # 4. Static r_kb_facts: OpenFDA NDC brand -> generic bridge for dermatology-relevant drugs
    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bs = slugify_label(brand)
        if not bs or len(bs) < 3:
            continue
        for g in generics:
            gs = slugify_label(g)
            if gs and gs != bs and gs in relevant_generics:
                _add_kb_fact(
                    f'derm_brand:{bs}:{gs}',
                    citation = 'OpenFDA NDC Directory Brand-to-Generic Bridge',
                    quote = f'NDC brand {bs} contains active ingredient {gs}.',
                )

    # 5. Engine-native reactive binds (SCORTEN + logistic mortality %, signed RegiSCAR DRESS, weighted ALT-70)
    binds: list[dict[str, Any]] = [
        dict(
            name = 'scorten_score',
            op = 'fact_agg',
            agg = 'sum',
            prefix = 'scorten_pt:',
            omit_if_empty = True,
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN sums 7 independent clinical/laboratory mortality risk factors in SJS/TEN (0 to 7 points).',
        ),
        dict(
            name = 'scorten_logit',
            op = 'linear',
            intercept = -4.448,
            terms = [dict(var = 'scorten_score', coef = 1.237)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN logistic regression linear predictor: logit(p) = -4.448 + 1.237 * SCORTEN.',
        ),
        dict(
            name = 'scorten_odds',
            op = 'exp',
            var = 'scorten_logit',
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN mortality odds = exp(-4.448 + 1.237 * SCORTEN).',
        ),
        dict(
            name = 'scorten_denom',
            op = 'linear',
            intercept = 1.0,
            terms = [dict(var = 'scorten_odds', coef = 1.0)],
            citation = SCORTEN_CITATION,
            quote = 'Logistic denominator 1 + exp(logit).',
        ),
        dict(
            name = 'scorten_mortality_pct',
            op = 'div',
            numerator = 'scorten_odds',
            denominator = 'scorten_denom',
            scale = 100.0,
            citation = SCORTEN_CITATION,
            quote = 'Predicted SJS/TEN hospital mortality (%) = 100 * exp(logit) / (1 + exp(logit)).',
        ),
        dict(
            name = 'regiscar_dress_score',
            op = 'fact_agg',
            agg = 'sum',
            prefix = 'regiscar_pt:',
            omit_if_empty = True,
            citation = REGISCAR_CITATION,
            quote = 'Signed RegiSCAR DRESS score (-4 to +9) aggregating positive diagnostic features and negative exclusion points.',
        ),
        dict(
            name = 'alt70_score',
            op = 'fact_agg',
            agg = 'sum',
            prefix = 'alt70_pt:',
            omit_if_empty = True,
            citation = ALT70_CITATION,
            quote = 'ALT-70 cellulitis score (0 to 7): asymmetry (+3), age >= 70 (+2), WBC >= 10k (+1), HR >= 90 (+1).',
        ),
    ]

    reactive_rules: list[dict[str, Any]] = []

    # 6. Polymorphic normalization, DERMO ontology transitive closure, & drug/brand resolution
    reactive_rules.extend([
        _rule(
            'DERM_BRIDGE_COND', 96, ['condition:{c}'],
            assert_facts = ['derm_cond:{c}'],
            citation = DERMO_CITATION,
            quote = 'Bridge patient condition fact into DERMO ontology namespace.',
        ),
        _rule(
            'DERM_BRIDGE_CHRONIC', 96, ['chronic:{c}'],
            assert_facts = ['derm_cond:{c}'],
            citation = DERMO_CITATION,
            quote = 'Bridge chronic condition fact into DERMO ontology namespace.',
        ),
        _rule(
            'DERM_BRIDGE_HYP', 96, ['hypothesis:{c}'],
            assert_facts = ['derm_cond:{c}'],
            citation = DERMO_CITATION,
            quote = 'Bridge concluded dermatology hypothesis into DERMO ontology namespace.',
        ),
        _rule(
            'DERM_ONTOLOGY_ISA', 94, ['derm_cond:{c}', 'derm_isa:{c}:{p}'],
            assert_facts = ['derm_cond:{p}'],
            citation = DERMO_CITATION,
            quote = 'Multi-hop recursive DERMO is_a ontology transitive closure (e.g., chronic_plaque_psoriasis -> psoriasis -> papulosquamous_disorder).',
        ),
        # Drug exposure hygiene: candidate drugs vs active/home exposed drugs
        _rule(
            'DERM_NORM_DRUG', 96, ['drug:{d}'],
            assert_facts = ['derm_drug:{d}', 'derm_any_med:{d}'],
            citation = 'Dermatology Medication Normalization',
            quote = 'Normalize candidate ordered drug token for dermatology safety screening.',
        ),
        _rule(
            'DERM_BRIDGE_THERAPY_REGIMEN', 96, ['therapy.regimen:{d}'],
            assert_facts = ['derm_drug:{d}', 'derm_any_med:{d}'],
            citation = f'{AAD_PSORIASIS_CITATION} & {AAD_AD_CITATION}',
            quote = 'Bridge MYCIN backward therapy.regimen candidate directly into dermatology drug safety screening.',
        ),
        _rule(
            'DERM_NORM_HOME_MED', 96, ['home_med:{d}'],
            assert_facts = ['derm_exposed:{d}', 'derm_any_med:{d}'],
            citation = 'Dermatology Medication Exposure Normalization',
            quote = 'Normalize home medication as exposed agent for SCAR attribution and class interaction screening.',
        ),
        _rule(
            'DERM_NORM_ACTIVE_INTERVENTION', 96, ['active_intervention:{d}'],
            assert_facts = ['derm_exposed:{d}', 'derm_any_med:{d}'],
            citation = 'Dermatology Medication Exposure Normalization',
            quote = 'Normalize active intervention as exposed agent for SCAR attribution and class interaction screening.',
        ),
        _rule(
            'DERM_NORM_COMED', 96, ['co_med:{d}'],
            assert_facts = ['derm_exposed:{d}', 'derm_any_med:{d}'],
            citation = 'Dermatology Co-Medication Normalization',
            quote = 'Normalize co-medication for drug interaction and SCAR attribution screening.',
        ),
        _rule(
            'DERM_RESOLVE_BRAND_DRUG', 95, ['derm_drug:{b}', 'derm_brand:{b}:{g}'],
            assert_facts = ['derm_drug:{g}', 'derm_any_med:{g}'],
            citation = 'OpenFDA NDC & Curated Dermatology Brand Resolution',
            quote = 'Resolve brand name ordered medication to canonical active generic ingredient.',
        ),
        _rule(
            'DERM_RESOLVE_BRAND_EXPOSED', 95, ['derm_exposed:{b}', 'derm_brand:{b}:{g}'],
            assert_facts = ['derm_exposed:{g}', 'derm_any_med:{g}'],
            citation = 'OpenFDA NDC & Curated Dermatology Brand Resolution',
            quote = 'Resolve brand name exposed medication to canonical active generic ingredient.',
        ),
        _rule(
            'DERM_TRACK_ACTIVE_CLASS', 93, ['derm_any_med:{d}', 'derm_class:{d}:{cls}'],
            assert_facts = ['derm_class_active:{cls}'],
            citation = 'Dermatology Pharmacologic Class Activity Tracking',
            quote = 'Track active dermatologic pharmacologic class across candidate and concurrent medications (e.g., tetracycline + isotretinoin).',
        ),
    ])

    # 7. Active SCAR & SJS/TEN / DRESS / Cellulitis syndrome activation gates
    reactive_rules.extend([
        _rule(
            'DERM_ACTIVATE_SJS_TEN', 91, [],
            any_conditions = [
                'derm_cond:stevens_johnson_syndrome',
                'derm_cond:toxic_epidermal_necrolysis',
                'condition:sjs_ten',
                'condition:stevens_johnson_syndrome_ten',
                'hypothesis:stevens_johnson_syndrome_ten',
                'derm_state:sjs_ten',
            ],
            assert_facts = [
                'derm_state:sjs_ten',
                'derm_state:active_scar',
                dict(key = 'scorten_pt:baseline_sjs_ten', value = 0),
            ],
            citation = SCORTEN_CITATION,
            quote = 'Activate SJS/TEN SCORTEN scoring and active SCAR culprit attribution when SJS or TEN is present.',
        ),
        _rule(
            'DERM_ACTIVATE_DRESS_EVAL', 91, [],
            any_conditions = [
                'derm_cond:drug_reaction_with_eosinophilia_and_systemic_symptoms',
                'derm_cond:drug_induced_hypersensitivity_syndrome',
                'condition:dress_syndrome',
                'condition:suspected_dress',
                'hypothesis:dress_syndrome',
                'derm_state:suspected_dress',
            ],
            assert_facts = [
                'derm_state:suspected_dress',
                dict(key = 'regiscar_pt:baseline_dress', value = 0),
            ],
            citation = REGISCAR_CITATION,
            quote = 'Activate RegiSCAR DRESS scoring when DRESS / DIHS is suspected or diagnosed.',
        ),
        _rule(
            'DERM_ACTIVATE_AGEP_SCAR', 91, [],
            any_conditions = [
                'derm_cond:acute_generalized_exanthematous_pustulosis',
                'condition:agep',
                'hypothesis:agep',
            ],
            assert_facts = ['derm_state:active_scar'],
            citation = ALDEN_CITATION,
            quote = 'Activate SCAR culprit attribution when AGEP is present.',
        ),
        _rule(
            'DERM_ACTIVATE_CELLULITIS_EVAL', 91, [],
            any_conditions = [
                'derm_cond:cellulitis',
                'condition:suspected_cellulitis',
                'condition:bacterial_cellulitis',
                'hypothesis:bacterial_cellulitis',
                'derm_state:suspected_cellulitis',
            ],
            assert_facts = [
                'derm_state:suspected_cellulitis',
                dict(key = 'alt70_pt:baseline_cellulitis', value = 0),
            ],
            citation = ALT70_CITATION,
            quote = 'Activate ALT-70 lower-extremity cellulitis vs pseudocellulitis scoring.',
        ),
    ])

    # 8. Engine-native SCORTEN criteria & severity tiers
    reactive_rules.extend([
        _rule(
            'SCORTEN_CRIT_AGE', 88, ['derm_state:sjs_ten', _cmp('age_years', 'gte', 40.0)],
            assert_facts = [dict(key = 'scorten_pt:age_ge_40', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Age >= 40 years.',
        ),
        _rule(
            'SCORTEN_CRIT_HR', 88, ['derm_state:sjs_ten', _cmp('heart_rate', 'gte', 120.0)],
            assert_facts = [dict(key = 'scorten_pt:hr_ge_120', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Heart rate >= 120 bpm.',
        ),
        _rule(
            'SCORTEN_CRIT_BUN', 88, ['derm_state:sjs_ten', _cmp('bun_mg_dl', 'gt', 28.0)],
            assert_facts = [dict(key = 'scorten_pt:bun_gt_28', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Serum urea / BUN > 28 mg/dL (>10 mmol/L).',
        ),
        _rule(
            'SCORTEN_CRIT_GLUCOSE', 88, ['derm_state:sjs_ten', _cmp('glucose_mg_dl', 'gt', 252.0)],
            assert_facts = [dict(key = 'scorten_pt:glucose_gt_252', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Serum glucose > 252 mg/dL (>14 mmol/L).',
        ),
        _rule(
            'SCORTEN_CRIT_BICARB', 88, ['derm_state:sjs_ten', _cmp('bicarbonate_meq_l', 'lt', 20.0)],
            assert_facts = [dict(key = 'scorten_pt:bicarb_lt_20', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Serum bicarbonate < 20 mEq/L.',
        ),
        _rule(
            'SCORTEN_CRIT_BSA', 88, ['derm_state:sjs_ten', _cmp('bsa_detached_pct', 'gt', 10.0)],
            assert_facts = [dict(key = 'scorten_pt:bsa_gt_10', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Epidermal detachment > 10% body surface area on day 1.',
        ),
        _rule(
            'SCORTEN_CRIT_MALIGNANCY', 88, ['derm_state:sjs_ten'],
            any_conditions = ['condition:active_malignancy', 'chronic:active_malignancy', 'condition:malignancy', 'condition:cancer'],
            assert_facts = [dict(key = 'scorten_pt:malignancy', value = 1)],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN +1: Associated active malignancy.',
        ),
        _rule(
            'SCORTEN_TIER_LOW', 72, ['derm_state:sjs_ten', _cmp('scorten_score', 'lt', 2.0)],
            outputs = [dict(name = 'scorten_triage', value = 'low_risk_specialized_monitoring')],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN 0-1: Predicted mortality ~3.2%; stop culprit drug immediately and monitor in specialized dermatology/burn unit.',
        ),
        _rule(
            'SCORTEN_TIER_MOD', 72, ['derm_state:sjs_ten', _cmp('scorten_score', 'gte', 2.0), _cmp('scorten_score', 'lt', 3.0)],
            alerts = ['derm_scorten_moderate_risk:burn_stepdown'],
            outputs = [dict(name = 'scorten_triage', value = 'moderate_risk_burn_stepdown')],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN 2: Predicted mortality ~12.1%; transfer to burn or high-dependency dermatology unit.',
        ),
        _rule(
            'SCORTEN_TIER_HIGH', 74, ['derm_state:sjs_ten', _cmp('scorten_score', 'gte', 3.0), _cmp('scorten_score', 'lt', 4.0)],
            alerts = ['derm_scorten_high_risk:burn_icu_recommended'],
            outputs = [dict(name = 'scorten_triage', value = 'high_risk_burn_icu_recommended')],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN 3: Predicted mortality ~35.3%; Burn ICU transfer and ophthalmology/mucosal consult recommended.',
        ),
        _rule(
            'SCORTEN_TIER_VERY_HIGH', 76, ['derm_state:sjs_ten', _cmp('scorten_score', 'gte', 4.0), _cmp('scorten_score', 'lt', 5.0)],
            alerts = ['derm_scorten_very_high_risk:burn_icu_mandatory'],
            outputs = [dict(name = 'scorten_triage', value = 'very_high_risk_burn_icu_mandatory')],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN 4: Predicted mortality ~58.3%; Burn ICU admission mandatory with multidisciplinary critical care.',
        ),
        _rule(
            'SCORTEN_TIER_CRITICAL', 78, ['derm_state:sjs_ten', _cmp('scorten_score', 'gte', 5.0)],
            alerts = ['derm_scorten_critical_risk:burn_icu_emergent'],
            outputs = [dict(name = 'scorten_triage', value = 'critical_burn_icu_emergent')],
            citation = SCORTEN_CITATION,
            quote = 'SCORTEN >= 5: Predicted mortality >= 90%; emergent Burn ICU resuscitation, fluid/thermoregulation protocol, and culprit cessation.',
        ),
    ])

    # 9. Engine-native Signed RegiSCAR DRESS criteria (including -1 exclusion points!) & tiers
    reactive_rules.extend([
        _rule(
            'REGISCAR_FEVER_ABSENT', 88, ['derm_state:suspected_dress', 'regiscar_flag:fever_absent'],
            assert_facts = [dict(key = 'regiscar_pt:fever', value = -1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS -1: Absence of fever >= 38.5 C reduces DRESS likelihood.',
        ),
        _rule(
            'REGISCAR_LYMPHADENOPATHY', 88, ['derm_state:suspected_dress', 'regiscar_flag:lymphadenopathy'],
            assert_facts = [dict(key = 'regiscar_pt:lymphadenopathy', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: Enlarged lymph nodes >= 1 cm at >= 2 anatomical sites.',
        ),
        _rule(
            'REGISCAR_ATYPICAL_LYMPHS', 88, ['derm_state:suspected_dress', 'regiscar_flag:atypical_lymphocytes'],
            assert_facts = [dict(key = 'regiscar_pt:atypical_lymphs', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: Circulating atypical lymphocytes on peripheral smear.',
        ),
        _rule(
            'REGISCAR_EOS_MOD', 88,
            ['derm_state:suspected_dress', _cmp('blood_eosinophils', 'gte', 700.0), _cmp('blood_eosinophils', 'lt', 1500.0)],
            assert_facts = [dict(key = 'regiscar_pt:eosinophilia', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: Blood eosinophils 700-1499 cells/uL.',
        ),
        _rule(
            'REGISCAR_EOS_HIGH', 88,
            ['derm_state:suspected_dress', _cmp('blood_eosinophils', 'gte', 1500.0)],
            assert_facts = [dict(key = 'regiscar_pt:eosinophilia', value = 2)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +2: Marked eosinophilia >= 1500 cells/uL.',
        ),
        _rule(
            'REGISCAR_RASH_EXTENT', 88, ['derm_state:suspected_dress', 'regiscar_flag:rash_gt_50_bsa'],
            assert_facts = [dict(key = 'regiscar_pt:rash_extent', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: Skin eruption covering > 50% BSA.',
        ),
        _rule(
            'REGISCAR_RASH_SUGGESTIVE', 88, ['derm_state:suspected_dress', 'regiscar_flag:rash_suggestive_dress'],
            assert_facts = [dict(key = 'regiscar_pt:rash_morph', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: >= 2 suggestive morphology features (facial edema, infiltration, purpura, scaling).',
        ),
        _rule(
            'REGISCAR_RASH_INCOMPATIBLE', 88, ['derm_state:suspected_dress', 'regiscar_flag:rash_incompatible_dress'],
            assert_facts = [dict(key = 'regiscar_pt:rash_incompat', value = -1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS -1: Rash morphology clinically incompatible with DRESS.',
        ),
        _rule(
            'REGISCAR_BIOPSY_NEGATIVE', 88, ['derm_state:suspected_dress', 'regiscar_flag:biopsy_negative_dress'],
            assert_facts = [dict(key = 'regiscar_pt:biopsy_neg', value = -1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS -1: Skin biopsy suggesting an alternative non-DRESS etiology.',
        ),
        _rule(
            'REGISCAR_ORGAN_1', 88, ['derm_state:suspected_dress', 'regiscar_flag:organ_involvement_1'],
            assert_facts = [dict(key = 'regiscar_pt:organ', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: Single internal organ involvement (liver, kidney, lung, heart, or pancreas).',
        ),
        _rule(
            'REGISCAR_ORGAN_2PLUS', 88, ['derm_state:suspected_dress', 'regiscar_flag:organ_involvement_2plus'],
            assert_facts = [dict(key = 'regiscar_pt:organ', value = 2)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +2: >= 2 internal organs involved.',
        ),
        _rule(
            'REGISCAR_FAST_RESOLUTION', 88, ['derm_state:suspected_dress', 'regiscar_flag:resolution_lt_15d'],
            assert_facts = [dict(key = 'regiscar_pt:resolution', value = -1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS -1: Resolution in < 15 days argues against DRESS.',
        ),
        _rule(
            'REGISCAR_EXCLUSION_WORKUP', 88, ['derm_state:suspected_dress', 'regiscar_flag:other_causes_excluded'],
            assert_facts = [dict(key = 'regiscar_pt:exclusion', value = 1)],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR DRESS +1: >= 3 negative biological investigations excluding alternative infections/autoimmune causes.',
        ),
        _rule(
            'REGISCAR_TIER_NO', 72, ['derm_state:suspected_dress', _cmp('regiscar_dress_score', 'lt', 2.0)],
            outputs = [dict(name = 'regiscar_dress_class', value = 'no_dress_excluded')],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR < 2: DRESS excluded; evaluate alternative drug eruption or viral exanthem.',
        ),
        _rule(
            'REGISCAR_TIER_POSSIBLE', 72,
            ['derm_state:suspected_dress', _cmp('regiscar_dress_score', 'gte', 2.0), _cmp('regiscar_dress_score', 'lt', 4.0)],
            outputs = [dict(name = 'regiscar_dress_class', value = 'possible_dress')],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR 2-3: Possible DRESS; review medication timeline (2-8 week latency) and monitor LFTs/creatinine.',
        ),
        _rule(
            'REGISCAR_TIER_PROBABLE', 75,
            ['derm_state:suspected_dress', _cmp('regiscar_dress_score', 'gte', 4.0), _cmp('regiscar_dress_score', 'lt', 6.0)],
            assert_facts = ['derm_state:active_scar'],
            alerts = ['derm_regiscar_probable_dress:stop_culprit_and_evaluate_steroids'],
            outputs = [dict(name = 'regiscar_dress_class', value = 'probable_dress')],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR 4-5: Probable DRESS; stop offending agent immediately and initiate organ-directed systemic therapy.',
        ),
        _rule(
            'REGISCAR_TIER_DEFINITE', 78,
            ['derm_state:suspected_dress', _cmp('regiscar_dress_score', 'gte', 6.0)],
            assert_facts = ['derm_state:active_scar'],
            alerts = ['derm_regiscar_definite_dress:urgent_culprit_withdrawal_and_systemic_steroid'],
            outputs = [dict(name = 'regiscar_dress_class', value = 'definite_dress')],
            citation = REGISCAR_CITATION,
            quote = 'RegiSCAR >= 6: Definite DRESS; immediately discontinue culprit drug, monitor hepatic/renal/cardiac toxicity, and start slow-taper systemic corticosteroids.',
        ),
    ])

    # 10. Engine-native weighted ALT-70 Cellulitis criteria & tiers
    reactive_rules.extend([
        _rule(
            'ALT70_CRIT_ASYMMETRY', 88, ['derm_state:suspected_cellulitis', 'alt70_flag:asymmetry'],
            assert_facts = [dict(key = 'alt70_pt:asymmetry', value = 3)],
            citation = ALT70_CITATION,
            quote = 'ALT-70 +3: Unilateral (asymmetric) lower extremity involvement.',
        ),
        _rule(
            'ALT70_CRIT_AGE', 88, ['derm_state:suspected_cellulitis', _cmp('age_years', 'gte', 70.0)],
            assert_facts = [dict(key = 'alt70_pt:age_ge_70', value = 2)],
            citation = ALT70_CITATION,
            quote = 'ALT-70 +2: Age >= 70 years.',
        ),
        _rule(
            'ALT70_CRIT_WBC', 88, ['derm_state:suspected_cellulitis', _cmp('wbc_k', 'gte', 10.0)],
            assert_facts = [dict(key = 'alt70_pt:wbc_ge_10', value = 1)],
            citation = ALT70_CITATION,
            quote = 'ALT-70 +1: Leukocytosis WBC >= 10,000/uL (10 x 10^9/L).',
        ),
        _rule(
            'ALT70_CRIT_HR', 88, ['derm_state:suspected_cellulitis', _cmp('heart_rate', 'gte', 90.0)],
            assert_facts = [dict(key = 'alt70_pt:hr_ge_90', value = 1)],
            citation = ALT70_CITATION,
            quote = 'ALT-70 +1: Tachycardia HR >= 90 bpm.',
        ),
        _rule(
            'ALT70_TIER_LOW', 72, ['derm_state:suspected_cellulitis', _cmp('alt70_score', 'lt', 3.0)],
            alerts = ['derm_alt70_low_probability_pseudocellulitis:avoid_unnecessary_antibiotics'],
            outputs = [dict(name = 'alt70_management', value = 'low_probability_pseudocellulitis_avoid_abx')],
            citation = ALT70_CITATION,
            quote = 'ALT-70 0-2 (<18% probability): Likely pseudocellulitis (venous stasis, lipodermatosclerosis, contact dermatitis); avoid unnecessary antibiotics.',
        ),
        _rule(
            'ALT70_TIER_INDETERMINATE', 72,
            ['derm_state:suspected_cellulitis', _cmp('alt70_score', 'gte', 3.0), _cmp('alt70_score', 'lt', 5.0)],
            outputs = [dict(name = 'alt70_management', value = 'indeterminate_dermatology_consult')],
            citation = ALT70_CITATION,
            quote = 'ALT-70 3-4: Indeterminate cellulitis probability; request dermatology consultation before prolonged empiric antibiotics.',
        ),
        _rule(
            'ALT70_TIER_HIGH', 74, ['derm_state:suspected_cellulitis', _cmp('alt70_score', 'gte', 5.0)],
            outputs = [dict(name = 'alt70_management', value = 'high_probability_treat_empiric_cellulitis')],
            citation = ALT70_CITATION,
            quote = 'ALT-70 >= 5 (>=82% probability): High probability of true bacterial cellulitis; initiate targeted empiric antimicrobial therapy.',
        ),
    ])

    # 11. Syndrome-gated SCAR culprit attribution (ALDEN High-Notoriety + UniTox Derm Most) with templated outputs
    reactive_rules.extend([
        _rule(
            'DERM_ALDEN_SCAR_CULPRIT', 82,
            ['derm_exposed:{d}', 'derm_class:{d}:alden_high_notoriety_scar', 'derm_state:active_scar'],
            alerts = ['derm_suspect_scar_culprit:{d}:alden_high_notoriety:stop_immediately'],
            outputs = [dict(name = 'scar_culprit_{d}', value = 'alden_high_notoriety_stop_immediately')],
            citation = ALDEN_CITATION,
            quote = 'ALDEN high-notoriety SCAR culprit drug exposed during active SJS/TEN, DRESS, or AGEP — discontinue immediately.',
        ),
        _rule(
            'DERM_UNITOX_SCAR_CULPRIT', 76,
            ['derm_exposed:{d}', 'unitox_derm:{d}:most', 'derm_state:active_scar'],
            alerts = ['derm_suspect_scar_culprit:{d}:unitox_derm_most'],
            outputs = [dict(name = 'unitox_scar_flag_{d}', value = 'unitox_derm_most')],
            citation = UNITOX_DERM_CITATION,
            quote = 'Syndrome-gated Stanford UniTox Dermatological Most-concern drug exposed during active SCAR.',
        ),
    ])

    # 12. Declarative safety rules from derm_specs.yml (polymorphic class pattern + propositional gate)
    for spec in safety_specs:
        rid = str(spec['id'])
        sev = str(spec.get('severity', 'avoid'))
        hazard = slugify_label(str(spec['hazard']))
        gate = slugify_label(str(spec['gate']))
        cit = str(spec.get('citation', AAD_PSORIASIS_CITATION))
        quote = str(spec.get('quote', ''))
        req_facts = list(spec.get('require_facts') or ())
        any_conds = list(spec.get('any_conditions') or ())
        prefix = 'derm_avoid' if sev == 'avoid' else 'derm_caution'

        if 'class' in spec:
            cls_slug = slugify_label(str(spec['class']))
            gate_fact = f'derm_gate:{slugify_label(rid)}'
            reactive_rules.append(_rule(
                f'{rid}_GATE', 84, req_facts,
                any_conditions = any_conds or None,
                assert_facts = [gate_fact],
                citation = cit,
                quote = quote,
            ))
            reactive_rules.append(_rule(
                rid, 68,
                ['derm_drug:{d}', f'derm_class:{{d}}:{cls_slug}', gate_fact],
                alerts = [f'{prefix}:{{d}}:{hazard}:{gate}'],
                outputs = [dict(name = f'derm_safety_{{d}}', value = f'{sev}_{hazard}')],
                citation = cit,
                quote = quote,
            ))
        else:
            for d in spec.get('drugs') or ():
                ds = slugify_label(str(d))
                r_name = rid if len(spec.get('drugs') or ()) == 1 else f'{rid}_{ds.upper()}'
                reactive_rules.append(_rule(
                    r_name, 68,
                    [f'derm_drug:{ds}', *req_facts],
                    any_conditions = any_conds or None,
                    alerts = [f'{prefix}:{ds}:{hazard}:{gate}'],
                    outputs = [dict(name = f'derm_safety_{ds}', value = f'{sev}_{hazard}')],
                    citation = cit,
                    quote = quote,
                ))

    # 13. INTERNIST-1 Dermatology Differential (6 empirical UCI erythemato-squamous + 6 acute emergencies)
    hyp_findings: list[dict[str, Any]] = []
    seen_fids: set[str] = set()

    def _add_finding(fid: str, name: str, imp: int = 3) -> None:
        if fid in seen_fids:
            return
        seen_fids.add(fid)
        hyp_findings.append(dict(id = fid, name = name, import_score = imp))

    hyp_profiles: list[dict[str, Any]] = []

    # 6 empirical UCI erythemato-squamous profiles (+ textbook clinical pathognomonic anchors)
    uci_clinical_anchors: dict[str, list[tuple[str, str, int, int, str, str]]] = {
        'pityriasis_rosea': [(
            'herald_patch_christmas_tree',
            'Solitary scaly herald patch followed by Christmas-tree truncal collarette plaques',
            5, 4, DERMO_CITATION,
            'Herald patch with peripheral collarette scale in Langer cleavage lines distinguishes pityriasis rosea clinically.',
        )],
        'chronic_dermatitis': [(
            'chronic_lichenification_plaque',
            'Thickened hyperpigmented lichenified plaques with accentuated skin markings',
            4, 4, DERMO_CITATION,
            'Chronic rubbing/scratching produces lichenification and papillary dermal fibrosis characteristic of chronic dermatitis.',
        )],
    }
    for cls_id, (cls_slug, cls_label) in UCI_CLASS_MAP.items():
        emp = data.uci_derm.empirical_profiles.get(cls_slug) or []
        prof_entries = []
        for fname, ev, freq, p_pos, p_neg, lr_plus in emp:
            _add_finding(fname, UCI_FEATURE_LABELS.get(fname, fname), imp = 3)
            prof_entries.append(dict(
                finding_id = fname,
                evoking = ev,
                frequency = freq,
                citation = UCI_DERM_CITATION,
                quote = f'Empirical UCI Dermatology (n={data.uci_derm.class_counts.get(cls_slug, 0)}/{data.uci_derm.n_cases}): P(f|{cls_slug})={p_pos:.3f}, P(f|~d)={p_neg:.3f}, LR+={lr_plus:.2f}.',
            ))
        for afid, alabel, aev, afreq, acit, aquote in uci_clinical_anchors.get(cls_slug, ()):
            _add_finding(afid, alabel, imp = 4)
            prof_entries.append(dict(
                finding_id = afid,
                evoking = aev,
                frequency = afreq,
                citation = acit,
                quote = aquote,
            ))
        hyp_profiles.append(dict(
            id = cls_slug,
            name = cls_label,
            category = 'erythemato_squamous_uci_empirical',
            citation = UCI_DERM_CITATION,
            quote = f'Empirical INTERNIST-1 profile learned from UCI Dermatology dataset (n={data.uci_derm.class_counts.get(cls_slug, 0)} cases).',
            profile = prof_entries,
        ))

    # 6 acute / emergency dermatologic diagnoses
    emergency_findings = [
        ('epidermal_detachment_nikolsky', 'Epidermal detachment / positive Nikolsky sign', 5),
        ('hemorrhagic_mucosal_erosions', 'Hemorrhagic mucositis (>=2 mucosal surfaces: oral/ocular/genital)', 5),
        ('dusky_atypical_targetoid_macules', 'Dusky purpuric atypical targetoid macules / confluent erythema', 4),
        ('painful_skin_tenderness', 'Severe acute cutaneous tenderness / burning pain', 4),
        ('recent_high_risk_drug_exposure', 'New drug exposure within 4-56 days prior to eruption', 4),
        ('facial_edema_morbilliform_rash', 'Facial edema with widespread morbilliform eruption (>50% BSA)', 4),
        ('peripheral_eosinophilia_high', 'Marked peripheral eosinophilia (>=700-1500 cells/uL)', 4),
        ('systemic_organ_injury_transaminitis_aki', 'Internal organ involvement (hepatitis/transaminitis or AKI)', 5),
        ('high_fever_38_5', 'High fever >= 38.5 C', 3),
        ('nonfollicular_sterile_pustules', 'Pinhead non-follicular sterile pustules on edematous erythema (flexural)', 5),
        ('neutrophilic_leukocytosis', 'Marked neutrophilic leukocytosis (>7 x 10^9/L)', 4),
        ('acute_onset_within_48h_drug', 'Rapid eruption onset within 24-72 hours of antibiotic/drug start', 4),
        ('unilateral_lower_extremity_erythema', 'Unilateral warm tender expanding erythema of lower extremity', 4),
        ('flaccid_intraepidermal_bullae', 'Flaccid cutaneous bullae with fragile roofs and weeping erosions', 5),
        ('positive_desmoglein_dif_netlike', 'Intercellular IgG/C3 net-like direct immunofluorescence / anti-Dsg1/3', 5),
        ('generalized_erythema_gt_90_bsa', 'Generalized erythema and scaling covering >= 90% BSA (erythroderma)', 5),
        ('thermoregulatory_instability_edema', 'Hypothermia/chills, peripheral edema, and high-output fluid loss', 4),
    ]
    for fid, label, imp in emergency_findings:
        _add_finding(fid, label, imp = imp)

    emergency_specs = [
        (
            'stevens_johnson_syndrome_ten',
            'Stevens-Johnson Syndrome / Toxic Epidermal Necrolysis (SJS/TEN)',
            'dermatologic_emergency_scar',
            SCORTEN_CITATION,
            'Life-threatening mucocutaneous epidermal necrolysis requiring immediate culprit withdrawal and SCORTEN Burn ICU triage.',
            [
                ('epidermal_detachment_nikolsky', 5, 5),
                ('hemorrhagic_mucosal_erosions', 5, 5),
                ('dusky_atypical_targetoid_macules', 4, 5),
                ('painful_skin_tenderness', 4, 4),
                ('recent_high_risk_drug_exposure', 3, 5),
                ('high_fever_38_5', 2, 4),
            ],
        ),
        (
            'dress_syndrome',
            'Drug Reaction with Eosinophilia and Systemic Symptoms (DRESS)',
            'dermatologic_emergency_scar',
            REGISCAR_CITATION,
            'Delayed systemic hypersensitivity reaction (2-8 wk latency) with facial edema, eosinophilia, and internal organ injury.',
            [
                ('facial_edema_morbilliform_rash', 5, 5),
                ('peripheral_eosinophilia_high', 5, 5),
                ('systemic_organ_injury_transaminitis_aki', 5, 5),
                ('high_fever_38_5', 3, 5),
                ('recent_high_risk_drug_exposure', 3, 5),
            ],
        ),
        (
            'agep',
            'Acute Generalized Exanthematous Pustulosis (AGEP)',
            'dermatologic_emergency_scar',
            ALDEN_CITATION,
            'Rapid-onset sterile non-follicular pustulosis with neutrophilia typically triggered within 48h of beta-lactams/macrolides/diltiazem.',
            [
                ('nonfollicular_sterile_pustules', 5, 5),
                ('neutrophilic_leukocytosis', 4, 5),
                ('acute_onset_within_48h_drug', 5, 5),
                ('high_fever_38_5', 3, 4),
            ],
        ),
        (
            'bacterial_cellulitis',
            'Acute Bacterial Cellulitis',
            'infectious_dermatology',
            ALT70_CITATION,
            'Acute spreading dermal/subcutaneous streptococcal or staphylococcal infection; distinguish from bilateral venous stasis pseudocellulitis via ALT-70.',
            [
                ('unilateral_lower_extremity_erythema', 5, 5),
                ('painful_skin_tenderness', 4, 5),
                ('neutrophilic_leukocytosis', 3, 4),
                ('high_fever_38_5', 3, 3),
            ],
        ),
        (
            'pemphigus_vulgaris',
            'Pemphigus Vulgaris',
            'autoimmune_blistering',
            DERMO_CITATION,
            'Autoimmune intraepidermal blistering disorder mediated by anti-desmoglein 3/1 antibodies with painful mucosal erosions and flaccid bullae.',
            [
                ('flaccid_intraepidermal_bullae', 5, 5),
                ('positive_desmoglein_dif_netlike', 5, 5),
                ('epidermal_detachment_nikolsky', 4, 4),
                ('oral_mucosal_involvement', 4, 5),
            ],
        ),
        (
            'erythroderma',
            'Erythroderma (Exfoliative Dermatitis, >=90% BSA)',
            'dermatologic_emergency',
            DERMO_CITATION,
            'Diffuse exfoliative erythema (>=90% BSA) secondary to psoriasis, atopic dermatitis, drug eruption, or Sezary syndrome risking hypothermia and fluid loss.',
            [
                ('generalized_erythema_gt_90_bsa', 5, 5),
                ('thermoregulatory_instability_edema', 5, 5),
                ('erythema', 2, 5),
                ('scaling', 2, 5),
                ('itching', 2, 4),
            ],
        ),
    ]
    for hid, hname, hcat, hcit, hquote, edges in emergency_specs:
        hyp_profiles.append(dict(
            id = hid,
            name = hname,
            category = hcat,
            critical = hid in ('stevens_johnson_syndrome_ten', 'dress_syndrome', 'agep', 'erythroderma'),
            citation = hcit,
            quote = hquote,
            profile = [dict(finding_id = f, evoking = e, frequency = fr) for f, e, fr in edges],
        ))

    # 14. MYCIN Backward Dermatology Therapy Ladders (vetoed dynamically by derm_avoid:* reactive safety rules!)
    backward_kb = dict(
        name = 'Dermatology Systemic & Biologic Therapy Selection (AAD-NPF Psoriasis, AAD 2024 AD & Acne)',
        version = data.version,
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'psoriasis_systemic', kind = 'bool'),
            dict(context = 'patient', name = 'atopic_dermatitis_systemic', kind = 'bool'),
            dict(context = 'patient', name = 'acne_severe', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Moderate-to-severe Psoriasis ladder:
            # prednisone (vetoed: pustular rebound) -> methotrexate (vetoed: preg/CKD/cirrhosis)
            # -> adalimumab (vetoed: MS/HF/TB) -> secukinumab (vetoed: IBD) -> risankizumab (IL-23i)
            dict(
                id = 'DERM_PSO_STEROID', cf = 0.94,
                premises = [dict(context = 'patient', param = 'psoriasis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'prednisone')],
                citation = AAD_PSORIASIS_CITATION,
                quote = 'Systemic steroids are strictly vetoed in plaque psoriasis due to generalized pustular psoriasis rebound.',
            ),
            dict(
                id = 'DERM_PSO_MTX', cf = 0.90,
                premises = [dict(context = 'patient', param = 'psoriasis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'methotrexate')],
                citation = AAD_PSORIASIS_CITATION,
                quote = 'Methotrexate is a traditional systemic option for psoriasis unless pregnancy, cirrhosis, or eGFR < 30 contraindicates it.',
            ),
            dict(
                id = 'DERM_PSO_ADALIMUMAB', cf = 0.87,
                premises = [dict(context = 'patient', param = 'psoriasis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'adalimumab')],
                citation = AAD_PSORIASIS_CITATION,
                quote = 'TNF-alpha inhibitor (adalimumab) for moderate-to-severe psoriasis unless MS, NYHA III/IV HF, or untreated TB is present.',
            ),
            dict(
                id = 'DERM_PSO_SECUKINUMAB', cf = 0.84,
                premises = [dict(context = 'patient', param = 'psoriasis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'secukinumab')],
                citation = AAD_PSORIASIS_CITATION,
                quote = 'IL-17 inhibitor (secukinumab) offers high PASI-90 clearance unless personal history of IBD contraindicates IL-17 blockade.',
            ),
            dict(
                id = 'DERM_PSO_RISANKIZUMAB', cf = 0.80,
                premises = [dict(context = 'patient', param = 'psoriasis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'risankizumab')],
                citation = AAD_PSORIASIS_CITATION,
                quote = 'IL-23p19 inhibitor (risankizumab) is preferred when IBD, CKD, demyelinating disease, or heart failure precludes IL-17i/TNFi/MTX.',
            ),
            # Moderate-to-severe Atopic Dermatitis ladder:
            # cyclosporine (vetoed: CKD/HTN) -> upadacitinib (vetoed: prior VTE/malignancy) -> dupilumab
            dict(
                id = 'DERM_AD_CYCLOSPORINE', cf = 0.90,
                premises = [dict(context = 'patient', param = 'atopic_dermatitis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'cyclosporine')],
                citation = AAD_AD_CITATION,
                quote = 'Short-term cyclosporine for refractory atopic dermatitis unless eGFR < 60 or uncontrolled hypertension.',
            ),
            dict(
                id = 'DERM_AD_UPADACITINIB', cf = 0.86,
                premises = [dict(context = 'patient', param = 'atopic_dermatitis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'upadacitinib')],
                citation = AAD_AD_CITATION,
                quote = 'Oral JAK1 inhibitor (upadacitinib) for severe atopic dermatitis unless prior VTE, malignancy, or serious infection risk.',
            ),
            dict(
                id = 'DERM_AD_DUPILUMAB', cf = 0.82,
                premises = [dict(context = 'patient', param = 'atopic_dermatitis_systemic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'dupilumab')],
                citation = AAD_AD_CITATION,
                quote = 'Dupilumab (IL-4R-alpha antagonist) is first-line systemic biologic for moderate-to-severe AD with strong safety in CKD and VTE history.',
            ),
            # Severe Nodulocystic Acne ladder:
            # isotretinoin (vetoed: pregnancy iPLEDGE or concurrent tetracycline) -> azelaic_acid_topical
            dict(
                id = 'DERM_ACNE_ISOTRETINOIN', cf = 0.92,
                premises = [dict(context = 'patient', param = 'acne_severe', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'isotretinoin')],
                citation = AAD_ACNE_CITATION,
                quote = 'Oral isotretinoin is first-line for severe nodulocystic acne unless pregnancy (iPLEDGE) or concurrent tetracycline exists.',
            ),
            dict(
                id = 'DERM_ACNE_AZELAIC_ACID', cf = 0.78,
                premises = [dict(context = 'patient', param = 'acne_severe', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'azelaic_acid_topical')],
                citation = AAD_ACNE_CITATION,
                quote = 'Topical azelaic acid is a pregnancy-safe non-teratogenic alternative when systemic retinoids and tetracyclines are contraindicated.',
            ),
        ],
    )

    units = dict(
        bun_mg_dl = dict(canonical = 'mg/dL', analyte = 'bun'),
        glucose_mg_dl = dict(canonical = 'mg/dL', analyte = 'glucose'),
        bicarbonate_meq_l = dict(canonical = 'mEq/L', analyte = 'electrolyte'),
        wbc_k = dict(canonical = '10^9/L', analyte = 'wbc'),
        blood_eosinophils = dict(canonical = 'cells/uL', analyte = 'eosinophils'),
        serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine'),
    )

    return dict(
        name = 'Dermatology Clinical Safety, DERMO Ontology, UCI Erythemato-Squamous, SCORTEN/RegiSCAR/ALT-70 & ALDEN/UniTox KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Dermatology Empirical UCI Erythemato-Squamous & Acute Emergencies Differential',
            version = data.version,
            findings = hyp_findings,
            hypotheses = hyp_profiles,
            rules = [],
        ),
        reactive = dict(
            binds = binds,
            facts = kb_facts,
            rules = reactive_rules,
        ),
        provenance = dict(
            sources = dict(
                dermo = DERMO_CITATION,
                uci_dermatology = UCI_DERM_CITATION,
                unitox_derm = UNITOX_DERM_CITATION,
                scorten = SCORTEN_CITATION,
                regiscar = REGISCAR_CITATION,
                alden = ALDEN_CITATION,
                alt70 = ALT70_CITATION,
                aad_psoriasis = AAD_PSORIASIS_CITATION,
                aad_ad = AAD_AD_CITATION,
                aad_acne = AAD_ACNE_CITATION,
            ),
            urls = dict(
                dermo_obo = DERMO_OBO_URL,
                uci_dermatology = UCI_DERMATOLOGY_DATA_URL,
                unitox_derm = UNITOX_DERM_CSV_URL,
            ),
            stats = dict(
                **data.stats(),
                reactive_binds = len(binds),
                reactive_facts = len(kb_facts),
                reactive_rules = len(reactive_rules),
                hypotheses = len(hyp_profiles),
                backward_rules = len(backward_kb['rules']),
            ),
        ),
    )

# build / load / cache / high-level consultation helpers

_DERM_KB_CACHE: dict[str, dict[str, Any]] = {}
_DERM_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_derm_kb(
    output_path: str | Path = DEFAULT_DERM_KB_PATH,
    *,
    dermo_obo_path: str | Path | None = None,
    uci_derm_path: str | Path | None = None,
    unitox_derm_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/derm',
    specs_path: str | Path = DERM_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)

    obo_p = Path(dermo_obo_path) if exists(dermo_obo_path) else cdir / 'dermatology.obo'
    if not obo_p.exists():
        download_dermo_obo(obo_p)

    uci_p = Path(uci_derm_path) if exists(uci_derm_path) else cdir / 'uci_dermatology.data'
    if not uci_p.exists():
        download_uci_dermatology(uci_p)

    u_p = Path(unitox_derm_path) if exists(unitox_derm_path) else cdir / 'unitox_dermatological.csv'
    if not u_p.exists():
        download_unitox_csv(u_p, url = UNITOX_DERM_CSV_URL)

    ndc_map: dict[str, list[str]] = {}
    cand_ndc = Path(ndc_path) if exists(ndc_path) else Path('/tmp/clinical-kb-cache/drug-ndc-0001-of-0001.json.zip')
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}

    ref = DermReferenceData(
        dermo = parse_dermo_obo(obo_p),
        uci_derm = parse_uci_dermatology(uci_p),
        unitox_derm = parse_unitox_csv(u_p),
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_derm_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _DERM_KB_CACHE.clear()
    _DERM_ENGINE_CACHE.clear()
    return kb

def load_derm_kb(path: str | Path = DEFAULT_DERM_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _DERM_KB_CACHE:
        _DERM_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_DERM_KB_CACHE[key])

def build_derm_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_DERM_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_derm_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _DERM_ENGINE_CACHE:
        _DERM_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_derm_kb(path), backend = backend)
    return _DERM_ENGINE_CACHE[ckey]

def compose_with_derm(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    derm_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    dkb = derm_kb if exists(derm_kb) else load_derm_kb()
    return compose_expert_kbs(
        base_kb, dkb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_derm(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    derm_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_derm(
        base_kb, derm_kb = derm_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def check_derm_safety(
    drugs: str | Iterable[str] = (),
    *,
    conditions: Iterable[str] = (),
    home_medications: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    present: Iterable[str] = (),
    absent: Iterable[str] = (),
    reactive_facts: Iterable[str] = (),
    engine: ExpertEngine | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_derm_engine(backend = backend)
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    rf: list[str] = list(reactive_facts)
    for d in drug_list:
        sl = slugify_label(d)
        if sl:
            rf.append(f'drug:{sl}')
    for m in home_medications:
        sl = slugify_label(m)
        if sl:
            rf.append(f'home_med:{sl}')
    for c in conditions:
        sl = slugify_label(c)
        if sl:
            rf.append(f'condition:{sl}')

    out = eng.run(
        patient_profile = patient_profile,
        measurements = measurements,
        present = list(present),
        absent = list(absent),
        reactive_facts = rf,
    )
    r_out = out.get('reactive') or {}
    alerts = list(r_out.get('alerts') or ())
    prov = r_out.get('active_rule_provenance') or {}
    dm = r_out.get('derived_measurements') or {}
    outputs = r_out.get('outputs') or {}
    facts_live = set(r_out.get('facts') or ())
    avoid = [a for a in alerts if a.startswith('derm_avoid:')]
    caution = [a for a in alerts if a.startswith('derm_caution:')]
    scar_culprits = [a for a in alerts if a.startswith('derm_suspect_scar_culprit:')]
    derm_ancestors = sorted(f.split(':', 1)[1] for f in facts_live if f.startswith('derm_cond:'))

    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        scar_culprit_alerts = scar_culprits,
        alerts = alerts,
        scorten_score = dm.get('scorten_score'),
        scorten_mortality_pct = round(dm['scorten_mortality_pct'], 2) if 'scorten_mortality_pct' in dm else None,
        regiscar_dress_score = dm.get('regiscar_dress_score'),
        alt70_score = dm.get('alt70_score'),
        derm_ontology_closure = derm_ancestors,
        outputs = outputs,
        active_rule_provenance = prov,
        hypotheses = out.get('hypotheses'),
    )
