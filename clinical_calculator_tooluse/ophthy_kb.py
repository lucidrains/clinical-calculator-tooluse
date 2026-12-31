import copy
import csv
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
from typing import Any, Iterable
import zipfile

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, compose_expert_kbs, default, engine_backend_cache_key, exists,
    load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.gastro_kb import (
    DOIDSubtreeData,
    OnSIDESSpecialtyRecord,
    parse_doid_subtrees_obo,
    parse_onsides_specialty_ades,
)
from clinical_calculator_tooluse.id_kb import (
    DOID_OBO_URL,
    download_doid_obo,
)
from clinical_calculator_tooluse.nephro_kb import (
    _cmp,
    _not_present,
    _present,
    _rule,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    ONSIDES_ZIP_URL,
    OpenFDANDCData,
    _download_file,
    download_onsides_zip,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_OPHTHY_KB_PATH = KB_DIR / 'ophthy_clinical.json.gz'
OPHTHY_SPECS_PATH = KB_DIR / 'ophthy_specs.yml'

EYEG2P_CSV_URL = 'https://www.ebi.ac.uk/gene2phenotype/api/panel/Eye/download'
OCDO_OWL_URL = (
    'https://raw.githubusercontent.com/Buffalo-Ontology-Group/Ocular-Disease-Ontology/master/src/ontology/ocdo-edit.owl'
)

OPHTHY_DOID_ROOTS: tuple[str, ...] = (
    'DOID:5614',  # eye disease
    'DOID:2174',  # ocular cancer
)

DOID_OPHTHY_CITATION = 'Human Disease Ontology (DOID:5614 Eye Disease & DOID:2174 Ocular Cancer — OBO Foundry)'
OCDO_CITATION = 'Buffalo Ocular Disease Ontology (OCDO; Buffalo-Ontology-Group/Ocular-Disease-Ontology)'
EYEG2P_CITATION = 'EMBL-EBI Gene2Phenotype Eye Disorders Panel (EyeG2P; Curated Inherited Ophthalmic Gene-Disease Records)'
ONSIDES_OCULAR_CITATION = 'OnSIDES v3.1.1 US FDA SPL Boxed Warnings & Warnings/Precautions (Ocular & Visual Toxicities)'
OPENFDA_OPHTHY_CITATION = 'OpenFDA NDC Directory (FDA-Approved Ophthalmic Route Formulations & Brand-to-Generic Mapping)'
AAO_HCQ_CITATION = 'Marmor MF et al., Ophthalmology 2016;123(6):1386-1394 (AAO 2016 Revised Hydroxychloroquine Retinal Toxicity Guideline)'
OTS_CITATION = 'Kuhn F et al., Ophthalmol Clin North Am 2002;15(2):163-165 (Ocular Trauma Score)'
AREDS_CITATION = 'Ferris FL et al., Arch Ophthalmol 2005;123(11):1570-1574 & AREDS2 JAMA 2013'
AAO_GLAUCOMA_CITATION = 'AAO Primary Open-Angle & Primary Angle-Closure Glaucoma Preferred Practice Patterns (2020)'
AAO_KERATITIS_CITATION = 'AAO 2024 Bacterial, Fungal & Herpes Simplex Keratitis Preferred Practice Patterns'

DEFAULT_HTTP_TIMEOUT = 60.

# OnSIDES Ocular MedDRA PT category patterns (US FDA SPL Boxed Warnings & Warnings/Precautions)
_ONSIDES_OCULAR_PATTERNS: dict[str, re.Pattern[str]] = {
    'glaucoma_or_iop': re.compile(
        r'glaucoma|angle[- ]closure|intraocular pressure|ocular hypertension',
        re.IGNORECASE,
    ),
    'retinopathy_or_maculopathy': re.compile(
        r'retinopathy|maculopathy|macular (?:oedema|edema|degeneration)|retinal (?:detach|toxic|haem|hemorrh|degen|vascular|vein|artery)|vision loss|visual field defect|blindness',
        re.IGNORECASE,
    ),
    'optic_neuropathy': re.compile(
        r'optic neuropath|optic neurit|optic disc|optic atrophy|papilloedem|papilledem',
        re.IGNORECASE,
    ),
    'cataract_or_cornea_uveitis': re.compile(
        r'cataract|corneal (?:deposit|opacity|ulcer|oedema|edema)|keratopath|keratitis|uveitis|endophthalmitis|floppy iris|iridocyclitis',
        re.IGNORECASE,
    ),
}

# data containers

@dataclass
class G2PRecord:
    g2p_id: str
    gene_symbol: str
    gene_slug: str
    disease_name: str
    disease_slug: str
    allelic_requirement: str = ''
    confidence: str = ''
    mondo_id: str = ''
    disease_mim: str = ''

@dataclass
class OCDOData:
    terms: dict[str, tuple[str, str]] = field(default_factory = dict)  # ocdo_id -> (slug, label)
    isa_edges: list[tuple[str, str, str, str, str, str]] = field(default_factory = list)

@dataclass
class OphthyReferenceData:
    version: str = 'ophthy-doid-ocdo-eyeg2p-onsides-aao-2024'
    doid: DOIDSubtreeData = field(default_factory = DOIDSubtreeData)
    ocdo: OCDOData = field(default_factory = OCDOData)
    eyeg2p: list[G2PRecord] = field(default_factory = list)
    onsides_ocular: list[OnSIDESSpecialtyRecord] = field(default_factory = list)
    ophthalmic_ndc_ingredients: set[str] = field(default_factory = set)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            doid_terms = len(self.doid.terms),
            doid_isa_edges = len(self.doid.isa_edges),
            ocdo_terms = len(self.ocdo.terms),
            ocdo_isa_edges = len(self.ocdo.isa_edges),
            eyeg2p_records = len(self.eyeg2p),
            eyeg2p_genes = len({r.gene_slug for r in self.eyeg2p}),
            onsides_ocular_edges = len(self.onsides_ocular),
            onsides_ocular_bw = sum(r.section == 'BW' for r in self.onsides_ocular),
            ophthalmic_ndc_ingredients = len(self.ophthalmic_ndc_ingredients),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# upstream downloaders & parsers (also reusable by head_and_neck_kb)

def download_eyeg2p_csv(
    dest_path: str | Path, *, url: str = EYEG2P_CSV_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_ocdo_owl(
    dest_path: str | Path, *, url: str = OCDO_OWL_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def parse_g2p_csv(source: str | Path | bytes) -> list[G2PRecord]:
    """Parse EMBL-EBI Gene2Phenotype panel CSV (EyeG2P or EarG2P) into canonical gene-disease records."""
    text = source.decode('utf-8-sig', errors = 'replace') if isinstance(source, bytes) else Path(source).read_text(encoding = 'utf-8-sig', errors = 'replace')
    records: list[G2PRecord] = []
    seen: set[tuple[str, str]] = set()
    for row in csv.DictReader(io.StringIO(text)):
        gene = (row.get('gene symbol') or '').strip()
        disease = (row.get('disease name') or '').strip()
        if not gene or not disease:
            continue
        gslug = slugify_label(gene)
        dslug = slugify_label(disease)
        if not gslug or not dslug:
            continue
        pair = (gslug, dslug)
        if pair in seen:
            continue
        seen.add(pair)
        records.append(G2PRecord(
            g2p_id = (row.get('g2p id') or '').strip(),
            gene_symbol = gene,
            gene_slug = gslug,
            disease_name = disease,
            disease_slug = dslug,
            allelic_requirement = (row.get('allelic requirement') or '').strip(),
            confidence = (row.get('confidence') or '').strip().lower(),
            mondo_id = (row.get('disease MONDO') or '').strip(),
            disease_mim = (row.get('disease mim') or '').strip(),
        ))
    return records

def parse_ocdo_owl(source: str | Path | bytes) -> OCDOData:
    """Parse Buffalo Ocular Disease Ontology (ocdo-edit.owl) Functional Syntax classes & SubClassOf edges."""
    text = source.decode('utf-8', errors = 'replace') if isinstance(source, bytes) else Path(source).read_text(encoding = 'utf-8', errors = 'replace')

    label_re = re.compile(r'AnnotationAssertion\(rdfs:label\s+<([^>]+)>\s+"([^"]+)"')
    sub_re = re.compile(r'SubClassOf\(<([^>]+)>\s+<([^>]+)>\)')

    uri_to_info: dict[str, tuple[str, str, str]] = {}  # uri -> (short_id, slug, label)
    terms: dict[str, tuple[str, str]] = {}
    for uri, label in label_re.findall(text):
        short_id = uri.rsplit('/', 1)[-1]
        if not short_id.startswith(('OCDO_', 'DOID_', 'OGMS_')):
            continue
        sl = slugify_label(label)
        if not sl:
            continue
        uri_to_info[uri] = (short_id, sl, label.strip())
        terms[short_id] = (sl, label.strip())

    seen_pairs: set[tuple[str, str]] = set()
    isa_edges: list[tuple[str, str, str, str, str, str]] = []
    for ch_uri, par_uri in sub_re.findall(text):
        ch = uri_to_info.get(ch_uri)
        par = uri_to_info.get(par_uri)
        if not exists(ch) or not exists(par):
            continue
        ch_id, ch_sl, ch_lbl = ch
        par_id, par_sl, par_lbl = par
        if ch_sl == par_sl:
            continue
        pair = (ch_sl, par_sl)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        isa_edges.append((ch_sl, par_sl, ch_id, par_id, ch_lbl, par_lbl))

    return OCDOData(terms = terms, isa_edges = isa_edges)

def parse_ndc_route_ingredients(ndc_zip_path: str | Path, target_routes: Iterable[str]) -> set[str]:
    """Extract canonical single-word/multi-word FDA-approved active ingredients for specific NDC routes."""
    targets = {r.upper() for r in target_routes}
    found: set[str] = set()
    with zipfile.ZipFile(ndc_zip_path) as zf:
        raw = json.loads(zf.read(zf.namelist()[0]))
    for item in raw.get('results') or ():
        routes = {str(r).upper() for r in (item.get('route') or ())}
        if not (routes & targets):
            continue
        for ai in item.get('active_ingredients') or ():
            nm = str(ai.get('name') or '').strip()
            sl = slugify_label(nm)
            if sl and len(sl) >= 3:
                found.add(sl)
    return found

# kb compiler

def _compile_ophthy_clinical_binds_and_rules() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile engine-native HCQ mg/kg/day dosing, OTS trauma score, AREDS AMD score & IOP emergencies."""
    binds: list[dict[str, Any]] = [
        # 1. AAO 2016 Hydroxychloroquine real-body-weight daily dose (mg/kg/day)
        dict(name = 'hcq_mg_kg_day', op = 'div', numerator = 'hcq_daily_mg', denominator = 'weight_kg'),
        # 2. Ocular Trauma Score (Kuhn 2002: initial VA base 60..100 + negative injury penalties)
        dict(name = 'ots_raw_score', op = 'fact_agg', prefix = 'ots_pt:', agg = 'sum', default = 0.0),
        # 3. AREDS Simplified Severity Scale (0..4)
        dict(name = 'areds_score', op = 'fact_agg', prefix = 'areds_pt:', agg = 'sum', default = 0.0),
    ]

    rules: list[dict[str, Any]] = [
        # AAO 2016 Hydroxychloroquine retinal toxicity surveillance & overdose alert
        _rule(
            'OPHTHY_HCQ_DOSE_EXCESS', 78,
            ['ophthy_drug:hydroxychloroquine', _cmp('hcq_mg_kg_day', 'gt', 5.0)],
            assert_facts = ['ophthy_state:hcq_high_retinal_risk'],
            outputs = [
                dict(name = 'hcq_mg_kg_day', from_bind = 'hcq_mg_kg_day', unit = 'mg/kg/day'),
                dict(name = 'hcq_retinal_risk', value = 'high_risk_reduce_dose_below_5mg_kg'),
            ],
            alerts = ['ophthy_alert:hcq:dose_gt_5mg_kg:reduce_dose_and_urgent_sd_oct_10_2_vf'],
            citation = AAO_HCQ_CITATION,
            quote = 'AAO 2016: Hydroxychloroquine > 5.0 mg/kg/day real body weight sharply increases irreversible bull\'s-eye maculopathy risk; reduce dose and perform SD-OCT + 10-2 visual field.',
        ),
        _rule(
            'OPHTHY_HCQ_DURATION_OR_CKD_TAMOXIFEN', 70,
            ['ophthy_drug:hydroxychloroquine'],
            any_conditions = [_cmp('hcq_duration_years', 'gt', 5.0), _cmp('egfr', 'lt', 60.0), 'ophthy_drug:tamoxifen'],
            assert_facts = ['ophthy_state:hcq_annual_screening_required'],
            alerts = ['ophthy_alert:hcq:annual_retinal_screening_required'],
            citation = AAO_HCQ_CITATION,
            quote = 'AAO 2016: Duration > 5 years, eGFR < 60, or concurrent tamoxifen mandates annual SD-OCT and automated 10-2 visual field screening.',
        ),
        # IOP & Acute Angle-Closure Glaucoma emergencies
        _rule(
            'OPHTHY_IOP_ELEVATED_30_39', 70,
            [_cmp('iop_mmhg', 'gte', 30.0), _cmp('iop_mmhg', 'lt', 40.0)],
            assert_facts = ['ophthy_state:active_glaucoma_iop_spike'],
            outputs = [dict(name = 'iop_status', value = 'markedly_elevated_urgent_ophthy')],
            alerts = ['ophthy_alert:iop:gte_30_mmhg:urgent_glaucoma_evaluation'],
            citation = AAO_GLAUCOMA_CITATION,
            quote = 'IOP 30-39 mmHg warrants urgent ophthalmic evaluation for secondary/angle-closure glaucoma and aqueous suppression.',
        ),
        _rule(
            'OPHTHY_IOP_CRITICAL_GTE_40', 78,
            [_cmp('iop_mmhg', 'gte', 40.0)],
            assert_facts = ['ophthy_state:active_glaucoma_iop_spike', 'ophthy_state:iop_crisis'],
            outputs = [dict(name = 'iop_status', value = 'emergent_angle_closure_crisis')],
            alerts = ['ophthy_alert:iop:gte_40_mmhg:emergent_angle_closure_vision_threat'],
            citation = AAO_GLAUCOMA_CITATION,
            quote = 'IOP >= 40 mmHg is an ophthalmic emergency threatening irreversible optic nerve ischemia; initiate immediate IOP lowering and gonioscopy/LPI evaluation.',
        ),
        # Ocular Trauma Score (Kuhn 2002) declarative feeders & prognosis tiers
        _rule('OTS_GATE', 92, [], any_conditions = ['condition:ocular_trauma', 'condition:open_globe_injury', 'ots_flag:va_nlp', 'ots_flag:va_lp_hm', 'ots_flag:va_cf', 'ots_flag:va_20_200_20_50', 'ots_flag:va_gte_20_40'], assert_facts = ['ophthy_state:ocular_trauma_eval'], citation = OTS_CITATION, quote = 'Activate Ocular Trauma Score (Kuhn 2002) evaluation.'),
        _rule('OTS_VA_NLP', 86, ['ots_flag:va_nlp'], assert_facts = [dict(key = 'ots_pt:va', value = 60)], citation = OTS_CITATION, quote = 'OTS Initial VA NLP (60 pts).'),
        _rule('OTS_VA_LP_HM', 86, ['ots_flag:va_lp_hm'], assert_facts = [dict(key = 'ots_pt:va', value = 70)], citation = OTS_CITATION, quote = 'OTS Initial VA LP/HM (70 pts).'),
        _rule('OTS_VA_CF', 86, ['ots_flag:va_cf'], assert_facts = [dict(key = 'ots_pt:va', value = 80)], citation = OTS_CITATION, quote = 'OTS Initial VA 1/200-19/200 / CF (80 pts).'),
        _rule('OTS_VA_20_200', 86, ['ots_flag:va_20_200_20_50'], assert_facts = [dict(key = 'ots_pt:va', value = 90)], citation = OTS_CITATION, quote = 'OTS Initial VA 20/200-20/50 (90 pts).'),
        _rule('OTS_VA_GTE_20_40', 86, ['ots_flag:va_gte_20_40'], assert_facts = [dict(key = 'ots_pt:va', value = 100)], citation = OTS_CITATION, quote = 'OTS Initial VA >= 20/40 (100 pts).'),
        _rule('OTS_PENALTY_RUPTURE', 85, ['ots_flag:globe_rupture'], assert_facts = [dict(key = 'ots_pt:rupture', value = -23)], alerts = ['ophthy_alert:open_globe:shield_eye_no_tonometry_npo_iv_abx'], citation = OTS_CITATION, quote = 'OTS Globe rupture (-23): apply rigid Fox shield, avoid all pressure/tonometry, IV antibiotics, emergent surgical repair.'),
        _rule('OTS_PENALTY_ENDOPHTHALMITIS', 85, ['ots_flag:endophthalmitis'], assert_facts = [dict(key = 'ots_pt:endo', value = -17)], citation = OTS_CITATION, quote = 'OTS Endophthalmitis (-17).'),
        _rule('OTS_PENALTY_PERFORATING', 85, ['ots_flag:perforating_injury'], assert_facts = [dict(key = 'ots_pt:perf', value = -14)], citation = OTS_CITATION, quote = 'OTS Perforating injury (-14).'),
        _rule('OTS_PENALTY_RD', 85, ['ots_flag:retinal_detachment'], assert_facts = [dict(key = 'ots_pt:rd', value = -11)], citation = OTS_CITATION, quote = 'OTS Retinal detachment (-11).'),
        _rule('OTS_PENALTY_RAPD', 85, ['ots_flag:rapd'], assert_facts = [dict(key = 'ots_pt:rapd', value = -10)], citation = OTS_CITATION, quote = 'OTS Relative afferent pupillary defect (-10).'),
        _rule('OTS_OUT_CAT1', 78, ['ophthy_state:ocular_trauma_eval', _cmp('ots_raw_score', 'gt', 0.0), _cmp('ots_raw_score', 'lte', 44.0)], outputs = [dict(name = 'ots_category', value = 'OTS_1_severe_74pct_nlp')], alerts = ['ophthy_alert:ots:category_1_poor_visual_prognosis'], citation = OTS_CITATION, quote = 'OTS Category 1 (0-44): 74% 6-month NLP risk; emergent vitreoretinal/oculoplastic repair.'),
        _rule('OTS_OUT_CAT2', 75, ['ophthy_state:ocular_trauma_eval', _cmp('ots_raw_score', 'gt', 44.0), _cmp('ots_raw_score', 'lte', 65.0)], outputs = [dict(name = 'ots_category', value = 'OTS_2_guarded_27pct_nlp')], citation = OTS_CITATION, quote = 'OTS Category 2 (45-65): guarded visual prognosis.'),
        _rule('OTS_OUT_CAT3', 72, ['ophthy_state:ocular_trauma_eval', _cmp('ots_raw_score', 'gt', 65.0), _cmp('ots_raw_score', 'lte', 80.0)], outputs = [dict(name = 'ots_category', value = 'OTS_3_intermediate_41pct_20_40')], citation = OTS_CITATION, quote = 'OTS Category 3 (66-80): 41% chance of >= 20/40 final acuity.'),
        _rule('OTS_OUT_CAT4', 69, ['ophthy_state:ocular_trauma_eval', _cmp('ots_raw_score', 'gt', 80.0), _cmp('ots_raw_score', 'lte', 91.0)], outputs = [dict(name = 'ots_category', value = 'OTS_4_favorable_73pct_20_40')], citation = OTS_CITATION, quote = 'OTS Category 4 (81-91): 73% chance of >= 20/40 final acuity.'),
        _rule('OTS_OUT_CAT5', 66, ['ophthy_state:ocular_trauma_eval', _cmp('ots_raw_score', 'gt', 91.0)], outputs = [dict(name = 'ots_category', value = 'OTS_5_excellent_94pct_20_40')], citation = OTS_CITATION, quote = 'OTS Category 5 (92-100): 94% chance of >= 20/40 final acuity.'),
        # AREDS Simplified AMD Severity Scale (0..4)
        _rule('AREDS_OD_DRUSEN', 85, ['areds_flag:od_large_drusen'], assert_facts = [dict(key = 'areds_pt:od_drusen', value = 1)], citation = AREDS_CITATION, quote = 'AREDS Right eye large drusen >= 125 um (+1).'),
        _rule('AREDS_OD_PIGMENT', 85, ['areds_flag:od_pigment'], assert_facts = [dict(key = 'areds_pt:od_pigment', value = 1)], citation = AREDS_CITATION, quote = 'AREDS Right eye pigment abnormalities (+1).'),
        _rule('AREDS_OS_DRUSEN', 85, ['areds_flag:os_large_drusen'], assert_facts = [dict(key = 'areds_pt:os_drusen', value = 1)], citation = AREDS_CITATION, quote = 'AREDS Left eye large drusen >= 125 um (+1).'),
        _rule('AREDS_OS_PIGMENT', 85, ['areds_flag:os_pigment'], assert_facts = [dict(key = 'areds_pt:os_pigment', value = 1)], citation = AREDS_CITATION, quote = 'AREDS Left eye pigment abnormalities (+1).'),
        _rule(
            'AREDS2_INDICATED_GTE_2', 70,
            [_cmp('areds_score', 'gte', 2.0)],
            outputs = [dict(name = 'areds_score', from_bind = 'areds_score', unit = 'pts'), dict(name = 'areds2_status', value = 'areds2_lutein_zeaxanthin_indicated')],
            alerts = ['ophthy_alert:areds:score_gte_2:initiate_areds2_supplementation'],
            citation = AREDS_CITATION,
            quote = 'AREDS Simplified Score >= 2 (12-50% 5-year advanced AMD risk): initiate AREDS2 supplementation (lutein/zeaxanthin; avoid beta-carotene in smokers).',
        ),
        # Actionable EyeG2P precision ophthalmology rules
        _rule(
            'OPHTHY_EYEG2P_RPE65_GENE_THERAPY', 76,
            ['gene:rpe65'],
            assert_facts = ['ophthy_g2p_gene_hit:rpe65'],
            outputs = [dict(name = 'rpe65_targeted_therapy', value = 'voretigene_neparvovec_luxturna_eligible')],
            alerts = ['ophthy_alert:eyeg2p:rpe65_biallelic_eval_voretigene_neparvovec'],
            citation = f'{EYEG2P_CITATION} & FDA Voretigene Neparvovec-rzyl (Luxturna) SPL',
            quote = 'Confirmed biallelic RPE65 mutation-associated retinal dystrophy is eligible for subretinal AAV2-hRPE65v2 gene therapy (voretigene neparvovec).',
        ),
        _rule(
            'OPHTHY_EYEG2P_ABCA4_STARGARDT_FLAG', 84,
            ['gene:abca4'],
            assert_facts = ['ophthy_g2p_gene_hit:abca4', 'ophthy_cond:stargardt_disease'],
            citation = EYEG2P_CITATION,
            quote = 'ABCA4 pathogenic variants cause Stargardt macular dystrophy; avoid high-dose vitamin A supplementation.',
        ),
        _rule(
            'OPHTHY_EYEG2P_RB1_SURVEILLANCE', 76,
            ['gene:rb1'],
            assert_facts = ['ophthy_g2p_gene_hit:rb1'],
            alerts = ['ophthy_alert:eyeg2p:rb1_retinoblastoma_urgent_ocular_oncology'],
            citation = EYEG2P_CITATION,
            quote = 'RB1 pathogenic variant confers high risk of bilateral retinoblastoma and pineoblastoma; urgent ocular oncology surveillance required.',
        ),
    ]
    return binds, rules

def compile_ophthy_kb(
    data: OphthyReferenceData,
    *,
    specs_path: str | Path = OPHTHY_SPECS_PATH,
) -> dict[str, Any]:
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    regimen_components: dict[str, list[str]] = specs.get('regimen_components') or {}
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    binds, reactive_rules = _compile_ophthy_clinical_binds_and_rules()
    kb_facts: list[dict[str, Any]] = []
    seen_facts: set[str] = set()

    def _add_fact(key: str, value: str = 'true', citation: str = '', quote: str = ''):
        if key in seen_facts:
            return
        seen_facts.add(key)
        f: dict[str, Any] = dict(key = key, value = value)
        if citation:
            f['citation'] = citation
        if quote:
            f['quote'] = quote
        kb_facts.append(f)

    # 1. Unified Ocular Disease Ontology is_a hierarchy (DOID Eye + Buffalo OCDO)
    for ch_slug, par_slug, ch_id, par_id, ch_nm, par_nm, xrefs in data.doid.isa_edges:
        qt = f'{ch_nm} ({ch_id}) is_a {par_nm} ({par_id})' + (f' [{xrefs}]' if xrefs else '')
        _add_fact(f'ophthy_isa:{ch_slug}:{par_slug}', ch_id, DOID_OPHTHY_CITATION, qt)

    for ch_slug, par_slug, ch_id, par_id, ch_nm, par_nm in data.ocdo.isa_edges:
        qt = f'{ch_nm} ({ch_id}) is_a {par_nm} ({par_id})'
        _add_fact(f'ophthy_isa:{ch_slug}:{par_slug}', ch_id, OCDO_CITATION, qt)

    # 2. EMBL-EBI Gene2Phenotype Eye Panel (789 gene-disease associations)
    for rec in data.eyeg2p:
        cite = f'{EYEG2P_CITATION} ({rec.g2p_id or "EyeG2P"}; MONDO:{rec.mondo_id or "NA"})'
        qt = f'{rec.gene_symbol} ({rec.allelic_requirement or "NA"}, confidence={rec.confidence or "NA"}) -> {rec.disease_name}.'
        _add_fact(f'eyeg2p_gene:{rec.gene_slug}:{rec.disease_slug}', rec.confidence or 'curated', cite, qt)

    # 3. OnSIDES v3.1.1 US FDA SPL Ocular Boxed Warnings & Warnings/Precautions
    for rec in data.onsides_ocular:
        sec_lbl = 'bw' if rec.section == 'BW' else 'wp'
        qt = f'{rec.drug_name}: US FDA SPL {rec.section} ocular toxicity ({rec.category}): {", ".join(rec.meddra_terms)}.'
        _add_fact(f'onsides_ocular:{rec.drug_slug}:{rec.category}:{sec_lbl}', rec.section, ONSIDES_OCULAR_CITATION, qt)

    # 4. OpenFDA NDC Ophthalmic route approved active ingredients
    for ing_slug in sorted(data.ophthalmic_ndc_ingredients):
        _add_fact(
            f'ophthy_fda_formulation:{ing_slug}:ophthalmic', 'ophthalmic',
            OPENFDA_OPHTHY_CITATION,
            f'{ing_slug.replace("_", " ").title()} is an FDA NDC-listed ophthalmic route active ingredient.',
        )

    # 5. Drug classes, aliases, OpenFDA NDC brand bridge, and regimens
    known_ophthy_drugs: set[str] = (
        set(data.ophthalmic_ndc_ingredients) | {r.drug_slug for r in data.onsides_ocular}
    )
    for cls_name, members in sorted(drug_classes.items()):
        cslug = slugify_label(cls_name)
        for m in members:
            dslug = slugify_label(m)
            if dslug:
                known_ophthy_drugs.add(dslug)
                _add_fact(f'ophthy_class:{dslug}:{cslug}', 'true', AAO_GLAUCOMA_CITATION)

    for canon, aliases in sorted(drug_aliases.items()):
        cslug = slugify_label(canon)
        known_ophthy_drugs.add(cslug)
        for al in aliases:
            aslug = slugify_label(al)
            if aslug and aslug != cslug:
                _add_fact(f'ophthy_brand:{aslug}:{cslug}', 'true', 'Ophthalmology Brand/Generic Alias Bridge')

    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bslug = slugify_label(brand)
        if not bslug:
            continue
        for g in generics:
            gslug = slugify_label(g)
            if gslug and gslug != bslug and gslug in known_ophthy_drugs:
                _add_fact(f'ophthy_brand:{bslug}:{gslug}', 'true', OPENFDA_OPHTHY_CITATION)

    for reg, comps in sorted(regimen_components.items()):
        rslug = slugify_label(reg)
        for c in comps:
            cslug = slugify_label(c)
            if cslug:
                _add_fact(f'ophthy_regimen_drug:{rslug}:{cslug}', 'true', AAO_GLAUCOMA_CITATION)

    # 6. Polymorphic pattern rules: normalization, DOID+OCDO closure, EyeG2P inference, syndrome-gated ocular culprits
    reactive_rules.extend([
        _rule('OPHTHY_NORM_DRUG', 96, ['drug:{d}'], assert_facts = ['ophthy_drug:{d}'], citation = AAO_GLAUCOMA_CITATION, quote = 'Normalize ordered drug into ophthalmology safety namespace.'),
        _rule('OPHTHY_NORM_HOME_MED', 96, ['home_med:{d}'], assert_facts = ['ophthy_drug:{d}'], citation = AAO_GLAUCOMA_CITATION, quote = 'Normalize home medication into ophthalmology safety namespace.'),
        _rule('OPHTHY_NORM_ACTIVE_IV', 96, ['active_intervention:{d}'], assert_facts = ['ophthy_drug:{d}'], citation = AAO_GLAUCOMA_CITATION, quote = 'Normalize active intervention into ophthalmology safety namespace.'),
        _rule('OPHTHY_NORM_COND', 96, ['condition:{c}'], assert_facts = ['ophthy_cond:{c}'], citation = DOID_OPHTHY_CITATION, quote = 'Normalize condition into DOID+OCDO ocular ontology namespace.'),
        _rule('OPHTHY_NORM_CHRONIC', 96, ['chronic:{c}'], assert_facts = ['ophthy_cond:{c}'], citation = DOID_OPHTHY_CITATION, quote = 'Normalize chronic condition into DOID+OCDO ocular ontology namespace.'),
        _rule('OPHTHY_ONTOLOGY_CLOSURE', 95, ['ophthy_cond:{c}', 'ophthy_isa:{c}:{p}'], assert_facts = ['ophthy_cond:{p}'], citation = f'{DOID_OPHTHY_CITATION} & {OCDO_CITATION}', quote = 'Transitive DOID Eye + Buffalo OCDO ocular disease superclass closure.'),
        _rule('OPHTHY_BRAND_EXPAND', 95, ['ophthy_drug:{b}', 'ophthy_brand:{b}:{g}'], assert_facts = ['ophthy_drug:{g}'], citation = OPENFDA_OPHTHY_CITATION, quote = 'Expand ophthalmic brand or synonym into canonical generic ingredient.'),
        _rule('OPHTHY_CLASS_EXPAND', 94, ['ophthy_drug:{d}', 'ophthy_class:{d}:{cls}'], assert_facts = ['ophthy_class_active:{cls}'], citation = AAO_GLAUCOMA_CITATION, quote = 'Derive active ophthalmic pharmacologic class membership.'),
        _rule('OPHTHY_REGIMEN_DECOMPOSE', 95, ['therapy.regimen:{r}', 'ophthy_regimen_drug:{r}:{d}'], assert_facts = ['ophthy_drug:{d}'], citation = AAO_GLAUCOMA_CITATION, quote = 'Decompose backward ophthalmic therapy regimen into component drugs.'),
        _rule('OPHTHY_EYEG2P_GENE_TO_DISEASE', 90, ['gene:{g}', 'eyeg2p_gene:{g}:{d}'], assert_facts = ['ophthy_g2p_disease:{d}'], outputs = [dict(name = 'eyeg2p_{g}_{d}', value = 'curated_eye_gene_disease')], citation = EYEG2P_CITATION, quote = 'Infer inherited ophthalmic disorder from EMBL-EBI EyeG2P curated gene-disease panel.'),
        # Syndrome-gated OnSIDES FDA SPL ocular culprit attribution
        _rule(
            'OPHTHY_CULPRIT_GLAUCOMA_ONSIDES', 62,
            ['ophthy_drug:{d}', 'onsides_ocular:{d}:glaucoma_or_iop:wp', 'ophthy_state:active_glaucoma_iop_spike'],
            alerts = ['ophthy_suspect_ocular_culprit:{d}:fda_spl_glaucoma_iop'],
            citation = ONSIDES_OCULAR_CITATION,
            quote = 'During elevated IOP / acute glaucoma, flag concomitant drugs with US FDA SPL Warnings/Precautions for glaucoma or elevated IOP.',
        ),
        _rule(
            'OPHTHY_CULPRIT_RETINOPATHY_ONSIDES_BW', 66,
            ['ophthy_drug:{d}', 'onsides_ocular:{d}:retinopathy_or_maculopathy:bw'],
            alerts = ['ophthy_suspect_ocular_culprit:{d}:fda_boxed_warning_vision_loss'],
            citation = ONSIDES_OCULAR_CITATION,
            quote = 'Flag active medication carrying a US FDA Boxed Warning for permanent vision loss / retinal toxicity.',
        ),
        _rule(
            'OPHTHY_CULPRIT_RETINOPATHY_ONSIDES_WP', 60,
            ['ophthy_drug:{d}', 'onsides_ocular:{d}:retinopathy_or_maculopathy:wp', 'ophthy_cond:retinal_disease'],
            alerts = ['ophthy_suspect_ocular_culprit:{d}:fda_spl_retinopathy_maculopathy'],
            citation = ONSIDES_OCULAR_CITATION,
            quote = 'In retinal disease/maculopathy, flag concomitant drugs with US FDA SPL Warnings/Precautions for retinopathy/maculopathy.',
        ),
        _rule(
            'OPHTHY_CULPRIT_OPTIC_NEUROPATHY_ONSIDES', 60,
            ['ophthy_drug:{d}', 'onsides_ocular:{d}:optic_neuropathy:wp', 'ophthy_cond:optic_neuropathy'],
            alerts = ['ophthy_suspect_ocular_culprit:{d}:fda_spl_optic_neuropathy'],
            citation = ONSIDES_OCULAR_CITATION,
            quote = 'In optic neuropathy, flag concomitant drugs with US FDA SPL Warnings/Precautions for optic neuropathy/neuritis.',
        ),
    ])

    for single_reg in ('latanoprost', 'timolol_ophthalmic', 'brimonidine', 'dorzolamide', 'prednisolone_acetate_ophthalmic', 'ganciclovir_ophthalmic', 'areds1_beta_carotene', 'areds2_lutein_zeaxanthin', 'pilocarpine', 'acetazolamide', 'mannitol_iv'):
        reactive_rules.append(_rule(
            f'OPHTHY_BRIDGE_REG_{single_reg}', 95,
            [f'therapy.regimen:{single_reg}'],
            assert_facts = [f'ophthy_drug:{single_reg}'],
            citation = AAO_GLAUCOMA_CITATION,
            quote = f'Bridge backward therapy candidate {single_reg} into ophthalmology safety screening.',
        ))

    # 7. Declarative safety rules from ophthy_specs.yml
    for rspec in safety_specs:
        rid = str(rspec['id'])
        sev = str(rspec.get('severity', 'avoid')).lower()
        apfx = 'ophthy_avoid' if sev == 'avoid' else 'ophthy_caution'
        hazard = slugify_label(rspec['hazard'])
        gate = slugify_label(rspec['gate'])
        sal = 72 if sev == 'avoid' else 62
        cite = str(rspec.get('citation') or AAO_GLAUCOMA_CITATION)
        qt = str(rspec.get('quote') or '')

        base_conds: list[str | dict[str, Any]] = []
        for f in rspec.get('require_facts') or ():
            base_conds.append(str(f))
        for nf in rspec.get('require_not_facts') or ():
            base_conds.append(_not_present(str(nf)))
        for mc in rspec.get('require_meas') or ():
            base_conds.append(dict(mc))
        any_c = list(rspec.get('any_conditions') or ())

        if 'class' in rspec:
            cslug = slugify_label(rspec['class'])
            if any_c:
                gate_fact = f'ophthy_gate:{slugify_label(rid)}'
                reactive_rules.append(_rule(
                    f'{rid}_GATE', 84,
                    base_conds if base_conds else [],
                    any_conditions = any_c,
                    assert_facts = [gate_fact],
                    citation = cite, quote = qt,
                ))
                pat_conds: list[str | dict[str, Any]] = ['ophthy_drug:{d}', f'ophthy_class:{{d}}:{cslug}', gate_fact]
            else:
                pat_conds = ['ophthy_drug:{d}', f'ophthy_class:{{d}}:{cslug}', *base_conds]
            reactive_rules.append(_rule(
                rid, sal, pat_conds,
                assert_facts = [f'{apfx}_hit:{{d}}:{hazard}'],
                alerts = [f'{apfx}:{{d}}:{hazard}:{gate}'],
                citation = cite, quote = qt,
            ))
        else:
            for d in rspec.get('drugs') or ():
                dslug = slugify_label(d)
                d_rid = rid if len(rspec['drugs']) == 1 else f'{rid}_{dslug}'
                reactive_rules.append(_rule(
                    d_rid, sal, [f'ophthy_drug:{dslug}', *base_conds],
                    any_conditions = any_c or None,
                    assert_facts = [f'{apfx}_hit:{dslug}:{hazard}'],
                    alerts = [f'{apfx}:{dslug}:{hazard}:{gate}'],
                    citation = cite, quote = qt,
                ))

    # 8. INTERNIST-1 Ophthalmology Acute & Vision-Threatening Differential (10 syndromes)
    hyp_findings = [
        dict(id = 'severe_eye_pain_halos_nv', name = 'Severe unilateral eye pain, colored halos around lights, headache, and nausea/vomiting', category = 'glaucoma', import_level = 5, cost = 1),
        dict(id = 'mid_dilated_fixed_pupil_steamy_cornea', name = 'Mid-dilated fixed non-reactive pupil with corneal edema and stony-hard globe (IOP > 40)', category = 'exam', import_level = 5, cost = 1),
        dict(id = 'sudden_painless_monocular_vision_loss', name = 'Abrupt severe painless monocular vision loss (seconds to minutes)', category = 'retina', import_level = 5, cost = 1),
        dict(id = 'cherry_red_spot_retinal_whitening', name = 'Pale edematous retina with foveal cherry-red spot and boxcarring on fundoscopy', category = 'fundus', import_level = 5, cost = 2),
        dict(id = 'rapd_present', name = 'Relative afferent pupillary defect (Marcus Gunn pupil)', category = 'exam', import_level = 4, cost = 1),
        dict(id = 'age_gte_50_jaw_claudication_headache', name = 'Age >= 50 with jaw claudication, temporal headache, scalp tenderness, or PMR', category = 'vasculitis', import_level = 5, cost = 1),
        dict(id = 'chalky_pale_swollen_disc_high_esr_crp', name = 'Chalky-white swollen optic disc with markedly elevated ESR/CRP', category = 'fundus', import_level = 5, cost = 2),
        dict(id = 'flashes_new_floaters_curtain', name = 'Acute photopsia (flashes), shower of new floaters, and progressive visual field curtain/shadow', category = 'retina', import_level = 5, cost = 1),
        dict(id = 'shafer_sign_detached_retina', name = 'Tobacco dust in anterior vitreous (Shafer sign) or elevated bullous retina on exam/B-scan', category = 'fundus', import_level = 5, cost = 2),
        dict(id = 'recent_intraocular_surgery_or_injection', name = 'Recent cataract surgery, intravitreal anti-VEGF injection, or penetrating ocular trauma', category = 'history', import_level = 4, cost = 1),
        dict(id = 'hypopyon_vitritis_severe_pain', name = 'Hypopyon, marked vitritis/lost red reflex, chemosis, and rapidly worsening visual acuity', category = 'exam', import_level = 5, cost = 2),
        dict(id = 'proptosis_painful_ophthalmoplegia', name = 'Proptosis, painful restricted extraocular motility, and eyelid erythema/edema', category = 'orbit', import_level = 5, cost = 1),
        dict(id = 'fever_sinusitis_decreased_va_color', name = 'Fever, concurrent ethmoid/maxillary sinusitis, and decreased VA or red desaturation', category = 'orbit', import_level = 4, cost = 2),
        dict(id = 'dendritic_fluorescein_ulcer', name = 'Branching dendritic corneal ulcer with terminal bulbs on fluorescein staining', category = 'cornea', import_level = 5, cost = 2),
        dict(id = 'reduced_corneal_sensation', name = 'Decreased corneal sensation in affected eye with recurrent unilateral red eye', category = 'cornea', import_level = 4, cost = 1),
        dict(id = 'contact_lens_corneal_infiltrate', name = 'Contact lens wear (especially overnight) with focal white corneal stromal infiltrate/ulcer', category = 'cornea', import_level = 5, cost = 1),
        dict(id = 'ciliary_flush_photophobia_cells_flare', name = 'Perilimbal ciliary flush, consensual photophobia, miosis, and anterior chamber cells & flare', category = 'uvea', import_level = 5, cost = 2),
        dict(id = 'hla_b27_or_spondyloarthritis', name = 'HLA-B27 positivity, ankylosing spondylitis, IBD, or sarcoidosis', category = 'systemic', import_level = 3, cost = 1),
        dict(id = 'subacute_monocular_loss_pain_eom', name = 'Subacute monocular vision loss over days with pain worsened by eye movement', category = 'neuro_ophthy', import_level = 5, cost = 1),
        dict(id = 'dyschromatopsia_young_adult_ms', name = 'Marked red-green dyschromatopsia in young adult (20-45y) or demyelinating lesions on MRI', category = 'neuro_ophthy', import_level = 4, cost = 2),
    ]
    hyp_profiles = [
        dict(
            id = 'acute_angle_closure_glaucoma', name = 'Acute Angle-Closure Glaucoma Crisis', category = 'glaucoma', critical = True,
            profile = [
                dict(finding_id = 'severe_eye_pain_halos_nv', evoking = 5, frequency = 5),
                dict(finding_id = 'mid_dilated_fixed_pupil_steamy_cornea', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'central_retinal_artery_occlusion', name = 'Central Retinal Artery Occlusion (CRAO — Ocular Stroke)', category = 'retina_vascular', critical = True,
            profile = [
                dict(finding_id = 'sudden_painless_monocular_vision_loss', evoking = 4, frequency = 5),
                dict(finding_id = 'cherry_red_spot_retinal_whitening', evoking = 5, frequency = 5),
                dict(finding_id = 'rapd_present', evoking = 3, frequency = 5),
            ],
        ),
        dict(
            id = 'giant_cell_arteritis_aion', name = 'Arteritic Anterior Ischemic Optic Neuropathy (Giant Cell Arteritis)', category = 'neuro_ophthy', critical = True,
            profile = [
                dict(finding_id = 'age_gte_50_jaw_claudication_headache', evoking = 5, frequency = 5),
                dict(finding_id = 'chalky_pale_swollen_disc_high_esr_crp', evoking = 5, frequency = 5),
                dict(finding_id = 'sudden_painless_monocular_vision_loss', evoking = 3, frequency = 5),
                dict(finding_id = 'rapd_present', evoking = 3, frequency = 4),
            ],
        ),
        dict(
            id = 'rhegmatogenous_retinal_detachment', name = 'Rhegmatogenous Retinal Detachment', category = 'retina', critical = True,
            profile = [
                dict(finding_id = 'flashes_new_floaters_curtain', evoking = 5, frequency = 5),
                dict(finding_id = 'shafer_sign_detached_retina', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'acute_bacterial_endophthalmitis', name = 'Acute Post-Procedural / Traumatic Bacterial Endophthalmitis', category = 'infection', critical = True,
            profile = [
                dict(finding_id = 'recent_intraocular_surgery_or_injection', evoking = 4, frequency = 5),
                dict(finding_id = 'hypopyon_vitritis_severe_pain', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'orbital_cellulitis', name = 'Orbital Cellulitis (Post-Septal)', category = 'orbit', critical = True,
            profile = [
                dict(finding_id = 'proptosis_painful_ophthalmoplegia', evoking = 5, frequency = 5),
                dict(finding_id = 'fever_sinusitis_decreased_va_color', evoking = 4, frequency = 5),
                dict(finding_id = 'rapd_present', evoking = 3, frequency = 3),
            ],
        ),
        dict(
            id = 'hsv_epithelial_keratitis', name = 'Herpes Simplex Virus (HSV) Epithelial Dendritic Keratitis', category = 'cornea',
            profile = [
                dict(finding_id = 'dendritic_fluorescein_ulcer', evoking = 5, frequency = 5),
                dict(finding_id = 'reduced_corneal_sensation', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'microbial_bacterial_keratitis', name = 'Microbial / Contact-Lens-Associated Bacterial Keratitis', category = 'cornea', critical = True,
            profile = [
                dict(finding_id = 'contact_lens_corneal_infiltrate', evoking = 5, frequency = 5),
                dict(finding_id = 'ciliary_flush_photophobia_cells_flare', evoking = 2, frequency = 4),
            ],
        ),
        dict(
            id = 'acute_anterior_uveitis', name = 'Acute Anterior Uveitis (Iritis / Iridocyclitis)', category = 'uvea',
            profile = [
                dict(finding_id = 'ciliary_flush_photophobia_cells_flare', evoking = 5, frequency = 5),
                dict(finding_id = 'hla_b27_or_spondyloarthritis', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'demyelinating_optic_neuritis', name = 'Acute Demyelinating Optic Neuritis', category = 'neuro_ophthy',
            profile = [
                dict(finding_id = 'subacute_monocular_loss_pain_eom', evoking = 5, frequency = 5),
                dict(finding_id = 'dyschromatopsia_young_adult_ms', evoking = 5, frequency = 5),
                dict(finding_id = 'rapd_present', evoking = 3, frequency = 5),
            ],
        ),
    ]

    # 9. MYCIN Backward Ophthalmology Pharmacotherapy Ladders (4 closed-loop ladders)
    backward_kb = dict(
        name = 'Ophthalmology Pharmacotherapy Ladders',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'glaucoma_first_line_tx', kind = 'bool'),
            dict(context = 'patient', name = 'keratitis_empiric_tx', kind = 'bool'),
            dict(context = 'patient', name = 'amd_supplementation', kind = 'bool'),
            dict(context = 'patient', name = 'angle_closure_acute_tx', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Ladder 1: Glaucoma drop: latanoprost (vetoed in uveitis/CME/HSV) -> timolol_ophthalmic (vetoed in asthma/bradycardia) -> brimonidine (vetoed in infant<2y/MAOI) -> dorzolamide (cleared!)
            dict(
                id = 'OPHTHY_GLAUCOMA_LATANOPROST', cf = 0.94,
                premises = [dict(context = 'patient', param = 'glaucoma_first_line_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'latanoprost')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'Prostaglandin analogs (latanoprost) are first-line for POAG unless active uveitis, CME, or HSV keratitis is present.',
            ),
            dict(
                id = 'OPHTHY_GLAUCOMA_TIMOLOL', cf = 0.88,
                premises = [dict(context = 'patient', param = 'glaucoma_first_line_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'timolol_ophthalmic')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'Ophthalmic timolol is an effective aqueous suppressant except in asthma, severe COPD, or bradycardia/AV block.',
            ),
            dict(
                id = 'OPHTHY_GLAUCOMA_BRIMONIDINE', cf = 0.82,
                premises = [dict(context = 'patient', param = 'glaucoma_first_line_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'brimonidine')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'Brimonidine lowers IOP without bronchospasm but is contraindicated in children < 2 years or concurrent MAO inhibitors.',
            ),
            dict(
                id = 'OPHTHY_GLAUCOMA_DORZOLAMIDE', cf = 0.76,
                premises = [dict(context = 'patient', param = 'glaucoma_first_line_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'dorzolamide')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'Topical carbonic anhydrase inhibitor (dorzolamide) is a safe aqueous suppressant when PGAs, beta-blockers, and brimonidine are contraindicated.',
            ),
            # Ladder 2: Keratitis empiric therapy: prednisolone_acetate_ophthalmic (vetoed in HSV dendritic!) -> ganciclovir_ophthalmic (cleared!)
            dict(
                id = 'OPHTHY_KERATITIS_STEROID', cf = 0.90,
                premises = [dict(context = 'patient', param = 'keratitis_empiric_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'prednisolone_acetate_ophthalmic')],
                citation = AAO_KERATITIS_CITATION,
                quote = 'Topical steroids are contraindicated in active HSV epithelial dendritic keratitis or fungal keratitis.',
            ),
            dict(
                id = 'OPHTHY_KERATITIS_GANCICLOVIR', cf = 0.82,
                premises = [dict(context = 'patient', param = 'keratitis_empiric_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ganciclovir_ophthalmic')],
                citation = AAO_KERATITIS_CITATION,
                quote = 'Topical ganciclovir 0.15% ophthalmic gel (or oral acyclovir/valacyclovir) is targeted antiviral therapy for HSV epithelial keratitis.',
            ),
            # Ladder 3: AMD Supplementation: areds1_beta_carotene (vetoed in smokers!) -> areds2_lutein_zeaxanthin (cleared!)
            dict(
                id = 'OPHTHY_AMD_AREDS1', cf = 0.90,
                premises = [dict(context = 'patient', param = 'amd_supplementation', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'areds1_beta_carotene')],
                citation = AREDS_CITATION,
                quote = 'Original AREDS1 contains beta-carotene and is contraindicated in current or former smokers due to lung cancer risk.',
            ),
            dict(
                id = 'OPHTHY_AMD_AREDS2', cf = 0.84,
                premises = [dict(context = 'patient', param = 'amd_supplementation', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'areds2_lutein_zeaxanthin')],
                citation = AREDS_CITATION,
                quote = 'AREDS2 replaces beta-carotene with lutein/zeaxanthin and is safe and effective for smokers and non-smokers.',
            ),
            # Ladder 4: Acute Angle-Closure Glaucoma: pilocarpine (vetoed in topiramate/uveitic!) -> acetazolamide (vetoed in sulfa/CKD/cirrhosis!) -> mannitol_iv (cleared!)
            dict(
                id = 'OPHTHY_AACG_PILOCARPINE', cf = 0.92,
                premises = [dict(context = 'patient', param = 'angle_closure_acute_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'pilocarpine')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'Pilocarpine relieves pupillary-block angle closure but is contraindicated in topiramate ciliochoroidal effusion or uveitic glaucoma.',
            ),
            dict(
                id = 'OPHTHY_AACG_ACETAZOLAMIDE', cf = 0.86,
                premises = [dict(context = 'patient', param = 'angle_closure_acute_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'acetazolamide')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'Systemic acetazolamide rapidly lowers IOP unless severe sulfonamide anaphylaxis, cirrhosis, or severe CKD precludes use.',
            ),
            dict(
                id = 'OPHTHY_AACG_MANNITOL', cf = 0.78,
                premises = [dict(context = 'patient', param = 'angle_closure_acute_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'mannitol_iv')],
                citation = AAO_GLAUCOMA_CITATION,
                quote = 'IV osmotic hyperosmolar therapy (mannitol) plus cycloplegia/aqueous suppression lowers IOP when pilocarpine and acetazolamide are contraindicated.',
            ),
        ],
    )

    units = dict(
        iop_mmhg = dict(canonical = 'mmHg', analyte = 'pressure'),
        weight_kg = dict(canonical = 'kg', analyte = 'weight'),
    )

    return dict(
        name = 'Ophthalmology Clinical Safety, DOID+OCDO Ontology, EyeG2P Genetics, HCQ/OTS/AREDS & OnSIDES KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Ophthalmology Acute & Vision-Threatening Syndromic Differential',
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
                doid_ophthy = DOID_OPHTHY_CITATION,
                ocdo = OCDO_CITATION,
                eyeg2p = EYEG2P_CITATION,
                onsides_ocular = ONSIDES_OCULAR_CITATION,
                openfda_ophthalmic = OPENFDA_OPHTHY_CITATION,
                aao_hcq = AAO_HCQ_CITATION,
                ots = OTS_CITATION,
                areds = AREDS_CITATION,
                aao_glaucoma = AAO_GLAUCOMA_CITATION,
            ),
            urls = dict(
                doid_obo = DOID_OBO_URL,
                ocdo_owl = OCDO_OWL_URL,
                eyeg2p_csv = EYEG2P_CSV_URL,
                onsides = ONSIDES_ZIP_URL,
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

# build / load / cache / consultation helpers

_OPHTHY_KB_CACHE: dict[str, dict[str, Any]] = {}
_OPHTHY_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_ophthy_kb(
    output_path: str | Path = DEFAULT_OPHTHY_KB_PATH,
    *,
    doid_path: str | Path | None = None,
    ocdo_path: str | Path | None = None,
    eyeg2p_path: str | Path | None = None,
    onsides_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/ophthy',
    specs_path: str | Path = OPHTHY_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)
    parent_cache = cdir.parent

    doid_cand = Path(doid_path) if exists(doid_path) else (
        parent_cache / 'id' / 'doid.obo' if (parent_cache / 'id' / 'doid.obo').exists() else cdir / 'doid.obo'
    )
    if not doid_cand.exists():
        download_doid_obo(doid_cand)

    ocdo_cand = Path(ocdo_path) if exists(ocdo_path) else cdir / 'ocdo-edit.owl'
    if not ocdo_cand.exists():
        download_ocdo_owl(ocdo_cand)

    g2p_cand = Path(eyeg2p_path) if exists(eyeg2p_path) else cdir / 'eyeg2p.csv'
    if not g2p_cand.exists():
        download_eyeg2p_csv(g2p_cand)

    ons_cand = Path(onsides_path) if exists(onsides_path) else (
        parent_cache / 'onsides-v3.1.1.zip' if (parent_cache / 'onsides-v3.1.1.zip').exists() else cdir / 'onsides-v3.1.1.zip'
    )
    if not ons_cand.exists():
        download_onsides_zip(ons_cand)

    ndc_map: dict[str, list[str]] = {}
    ophthy_ings: set[str] = set()
    cand_ndc = Path(ndc_path) if exists(ndc_path) else parent_cache / 'drug-ndc-0001-of-0001.json.zip'
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}
        ophthy_ings = parse_ndc_route_ingredients(cand_ndc, ('OPHTHALMIC',))

    ref = OphthyReferenceData(
        doid = parse_doid_subtrees_obo(doid_cand, OPHTHY_DOID_ROOTS),
        ocdo = parse_ocdo_owl(ocdo_cand),
        eyeg2p = parse_g2p_csv(g2p_cand),
        onsides_ocular = parse_onsides_specialty_ades(ons_cand, _ONSIDES_OCULAR_PATTERNS),
        ophthalmic_ndc_ingredients = ophthy_ings,
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_ophthy_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _OPHTHY_KB_CACHE.clear()
    _OPHTHY_ENGINE_CACHE.clear()
    return kb

def load_ophthy_kb(path: str | Path = DEFAULT_OPHTHY_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _OPHTHY_KB_CACHE:
        _OPHTHY_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_OPHTHY_KB_CACHE[key])

def build_ophthy_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_OPHTHY_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_ophthy_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _OPHTHY_ENGINE_CACHE:
        _OPHTHY_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_ophthy_kb(path), backend = backend)
    return _OPHTHY_ENGINE_CACHE[ckey]

def compose_with_ophthy(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    ophthy_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    okb = ophthy_kb if exists(ophthy_kb) else load_ophthy_kb()
    return compose_expert_kbs(
        base_kb, okb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_ophthy(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    ophthy_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_ophthy(
        base_kb, ophthy_kb = ophthy_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def check_ophthy_safety(
    drugs: str | Iterable[str] = (),
    *,
    conditions: Iterable[str] = (),
    genes: Iterable[str] = (),
    home_medications: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    present: Iterable[str] = (),
    engine: ExpertEngine | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_ophthy_engine(backend = backend)
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    rf: list[str] = []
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
    for g in genes:
        sl = slugify_label(g)
        if sl:
            rf.append(f'gene:{sl}')

    out = eng.run(
        patient_profile = patient_profile,
        measurements = measurements,
        present = list(present),
        reactive_facts = rf,
    )
    r_out = out.get('reactive') or {}
    alerts = list(r_out.get('alerts') or ())
    prov = r_out.get('active_rule_provenance') or {}
    dm = r_out.get('derived_measurements') or {}
    outputs = r_out.get('outputs') or {}
    avoid = [a for a in alerts if a.startswith('ophthy_avoid:')]
    caution = [a for a in alerts if a.startswith('ophthy_caution:')]
    culprits = [a for a in alerts if a.startswith('ophthy_suspect_ocular_culprit:')]
    g2p_diseases = sorted(f.split(':', 1)[1] for f in (r_out.get('facts') or ()) if str(f).startswith('ophthy_g2p_disease:'))
    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        ocular_suspect_alerts = culprits,
        g2p_diseases = g2p_diseases,
        alerts = alerts,
        hcq_mg_kg_day = dm.get('hcq_mg_kg_day'),
        ots_raw_score = int(round(dm.get('ots_raw_score', 0.0))),
        areds_score = int(round(dm.get('areds_score', 0.0))),
        outputs = outputs,
        active_rule_provenance = prov,
        hypotheses = out.get('hypotheses'),
    )
