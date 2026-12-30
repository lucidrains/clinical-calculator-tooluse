import copy
import csv
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import re
from typing import Any, Iterable
import xml.etree.ElementTree as ET
import zipfile

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, compose_expert_kbs, default, engine_backend_cache_key, exists,
    load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    OpenFDANDCData,
    _download_file,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_NEPHRO_KB_PATH = KB_DIR / 'nephro_clinical.json.gz'
NEPHRO_SPECS_PATH = KB_DIR / 'nephro_specs.yml'

FDA_DIRIL_XLSX_URL = 'https://www.fda.gov/media/178824/download?attachment'
UNITOX_RENAL_CSV_URL = (
    'https://raw.githubusercontent.com/jsilbergDS/UniTox/main/Data/IndividualToxDatasets/RenalToxicity_Upload.csv'
)

FDA_DIRIL_CITATION = 'FDA NCTR Drug-Induced Renal Injury List (DIRIL; Shi Q et al., FDA NCTR Benchmark, 317 drugs)'
UNITOX_RENAL_CITATION = 'Silberg J et al., Stanford UniTox Renal Toxicity Dataset (FDA DailyMed SPL-derived)'
KDIGO_AKI_CITATION = 'KDIGO 2012 Clinical Practice Guideline for Acute Kidney Injury (Kidney Int Suppl 2012;2:1-138)'
KDIGO_CKD_CITATION = 'KDIGO 2024 Clinical Practice Guideline for Evaluation and Management of CKD (Kidney Int 2024;105(4S):S117-S314)'
KFRE_CITATION = 'Tangri N et al., JAMA 2016;315(2):164-174 (4-Variable Kidney Failure Risk Equation, North America)'
NINJA_CITATION = 'Goldstein SL et al., Pediatrics 2013 & Kidney Int 2016 (NINJA Nephrotoxin Burden >= 3 Concurrent Agents)'

DEFAULT_HTTP_TIMEOUT = 45.
_XLSX_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'

# Reusable UniTox single-ingredient cleaner (shared by nephro, pulm, derm KBs)

_UNITOX_STRIP_TOKENS = (
    'hydrochloride', 'hcl', 'hci', 'sodium', 'potassium', 'calcium', 'magnesium',
    'acetate', 'sulfate', 'sulphate', 'maleate', 'tartrate', 'mesylate', 'besylate',
    'phosphate', 'citrate', 'succinate', 'fumarate', 'gluconate', 'lactate', 'nitrate',
    'chloride', 'bromide', 'iodide', 'carbonate', 'bicarbonate', 'hydroxide', 'oxide',
    'benzoate', 'propionate', 'valerate', 'dipropionate', 'butyrate', 'furoate',
    'acetonide', 'palmitate', 'stearate', 'hemifumarate', 'monohydrate', 'dihydrate',
    'trihydrate', 'anhydrous', 'tromethamine', 'olamine', 'meglumine', 'disodium',
    'injection', 'injectable', 'tablet', 'tablets', 'capsule', 'capsules', 'solution',
    'suspension', 'syrup', 'elixir', 'cream', 'ointment', 'lotion', 'gel', 'foam',
    'spray', 'drops', 'ophthalmic', 'otic', 'nasal', 'topical', 'oral', 'intravenous',
    'iv', 'im', 'sc', 'usp', 'nf', 'er', 'xr', 'sr', 'cr', 'dr', 'ec', 'la',
)
_UNITOX_STRIP_RE = re.compile(r'\b(?:' + '|'.join(_UNITOX_STRIP_TOKENS) + r')\b', re.IGNORECASE)
_UNITOX_EXCLUDED_SLUGS = frozenset({
    '', 'water', 'sterile_water', 'bacteriostatic_water', 'dextrose', 'glucose',
    'saline', 'normal_saline', 'lactated_ringers', 'ringers', 'electrolyte',
    'electrolytes', 'oxygen', 'nitrogen', 'helium', 'carbon_dioxide', 'air',
    'glycerin', 'alcohol', 'ethanol', 'isopropyl_alcohol', 'petrolatum', 'lanolin',
    'mineral_oil', 'zinc', 'iron', 'folic_acid', 'ascorbic_acid', 'niacin',
    'pyridoxine', 'thiamine', 'riboflavin', 'cyanocobalamin', 'cholecalciferol',
})
_UNITOX_TIER_RANK = {'most': 3, 'less': 2, 'no': 1}

NEPHRO_REGIMEN_COMPONENTS: dict[str, tuple[str, ...]] = {
    'lisinopril_plus_losartan': ('lisinopril', 'losartan'),
    'lisinopril_plus_dapagliflozin': ('lisinopril', 'dapagliflozin'),
    'vancomycin_plus_piperacillin_tazobactam': ('vancomycin', 'piperacillin_tazobactam'),
    'vancomycin_plus_cefepime': ('vancomycin', 'cefepime'),
}

# data containers

@dataclass
class DIRILRecord:
    slug: str
    name: str
    toxicity: str  # 'nephrotoxic' | 'non_nephrotoxic'
    drugbank_id: str = ''
    pubchem_cid: str = ''
    label_gong: str = ''
    label_shi: str = ''
    atc_name: str = ''
    fda_link: str = ''

@dataclass
class UniToxRecord:
    slug: str
    raw_name: str
    tier: str  # 'most' | 'less' | 'no'
    binary: str = ''
    spl_id: str = ''
    reasoning: str = ''

@dataclass
class NephroReferenceData:
    version: str = 'nephro-diril-unitox-kdigo-2024'
    diril: dict[str, DIRILRecord] = field(default_factory = dict)
    unitox_renal: dict[str, UniToxRecord] = field(default_factory = dict)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            diril_total = len(self.diril),
            diril_nephrotoxic = sum(r.toxicity == 'nephrotoxic' for r in self.diril.values()),
            diril_non_nephrotoxic = sum(r.toxicity == 'non_nephrotoxic' for r in self.diril.values()),
            unitox_renal_total = len(self.unitox_renal),
            unitox_renal_most = sum(r.tier == 'most' for r in self.unitox_renal.values()),
            unitox_renal_less = sum(r.tier == 'less' for r in self.unitox_renal.values()),
            unitox_renal_no = sum(r.tier == 'no' for r in self.unitox_renal.values()),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# helpers

def _present(key: str) -> dict[str, str]:
    return dict(key = key, op = 'present')

def _not_present(key: str) -> dict[str, str]:
    return dict(key = key, op = 'not_present')

def _cmp(key: str, op: str, value: float) -> dict[str, Any]:
    return dict(key = key, op = op, value = float(value))

def _rule(
    rule_id: str,
    salience: int,
    conditions: list[str | dict[str, Any]],
    *,
    any_conditions: list[str | dict[str, Any]] | None = None,
    assert_facts: list[str | dict[str, Any]] | None = None,
    alerts: list[str] | None = None,
    outputs: list[dict[str, Any] | str] | None = None,
    supersedes: list[str] | None = None,
    supersedes_if_present: list[str] | None = None,
    citation: str = '',
    quote: str = '',
) -> dict[str, Any]:
    norm_c = [_present(c) if isinstance(c, str) else c for c in conditions]
    out: dict[str, Any] = dict(id = rule_id, salience = salience, conditions = norm_c)
    if any_conditions:
        out['any_conditions'] = [_present(c) if isinstance(c, str) else c for c in any_conditions]
    if assert_facts:
        out['assert_facts'] = list(assert_facts)
    if alerts:
        out['alerts'] = list(alerts)
    if outputs:
        out['outputs'] = list(outputs)
    if supersedes:
        out['supersedes'] = list(supersedes)
    if supersedes_if_present:
        out['supersedes_if_present'] = list(supersedes_if_present)
    if citation:
        out['citation'] = citation
    if quote:
        out['quote'] = quote
    return out

def clean_unitox_drug_slug(raw_name: str) -> str:
    """Normalize noisy FDA SPL Generic Name from UniTox into a clean single-ingredient canonical slug."""
    s = str(raw_name or '').strip()
    if not s:
        return ''
    # Drop obvious multi-ingredient combinations and percentages/electrolyte bags
    if any(sep in s for sep in ('/', ';', ',', '+')) or ' and ' in s.lower() or '%' in s:
        return ''
    s = re.sub(r'^[^A-Za-z]+', '', s)
    s = re.sub(r'\([^)]*\)', ' ', s)
    s = re.sub(r'\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|l|meq|iu|units?)\b', ' ', s, flags = re.IGNORECASE)
    # Preserve key multi-word canonical drugs before stripping salt words
    pre_slug = slugify_label(s)
    for keep in (
        'sodium_zirconium_cyclosilicate', 'sodium_polystyrene_sulfonate',
        'amphotericin_b', 'polymyxin_b', 'valproic_acid', 'mycophenolic_acid',
        'tranexamic_acid', 'ursodeoxycholic_acid', 'zoledronic_acid', 'alendronic_acid',
        'tenofovir_disoproxil', 'tenofovir_alafenamide', 'piperacillin_tazobactam',
        'trimethoprim_sulfamethoxazole', 'amoxicillin_clavulanate',
        'lithium_carbonate', 'potassium_citrate', 'sodium_bicarbonate',
    ):
        if pre_slug.startswith(keep):
            return 'lithium' if keep == 'lithium_carbonate' else keep

    cleaned = _UNITOX_STRIP_RE.sub(' ', s)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    slug = slugify_label(cleaned)
    if not slug or len(slug) < 3 or slug in _UNITOX_EXCLUDED_SLUGS or slug[0].isdigit():
        return ''
    # Drop overly long product descriptions (>3 words after stripping)
    if slug.count('_') > 2:
        return ''
    return slug

# upstream parsers & downloaders

def download_fda_diril_xlsx(dest_path: str | Path, *, url: str = FDA_DIRIL_XLSX_URL, timeout: float = DEFAULT_HTTP_TIMEOUT) -> Path:
    return _download_file(dest_path, url, timeout)

def download_unitox_csv(dest_path: str | Path, *, url: str = UNITOX_RENAL_CSV_URL, timeout: float = DEFAULT_HTTP_TIMEOUT) -> Path:
    return _download_file(dest_path, url, timeout)

def parse_fda_diril_xlsx(source: str | Path | bytes) -> dict[str, DIRILRecord]:
    """Streaming XML parser for FDA NCTR DIRIL XLSX (avoids 1M trailing empty Excel rows)."""
    zf_src = io.BytesIO(source) if isinstance(source, bytes) else Path(source)
    rows: list[list[str]] = []
    with zipfile.ZipFile(zf_src) as zf:
        ss: list[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            ss_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in ss_root.findall(f'{_XLSX_NS}si'):
                ss.append(''.join(t.text or '' for t in si.iter(f'{_XLSX_NS}t')))
        sheet_name = 'xl/worksheets/sheet1.xml'
        if sheet_name not in zf.namelist():
            sheet_name = next(n for n in zf.namelist() if n.startswith('xl/worksheets/sheet') and n.endswith('.xml'))

        with zf.open(sheet_name) as fh:
            empty_run = 0
            for _, elem in ET.iterparse(fh, events = ('end',)):
                if elem.tag != f'{_XLSX_NS}row':
                    continue
                vals: list[str] = []
                for cell in elem:
                    ctype = cell.attrib.get('t', '')
                    v_el = cell.find(f'{_XLSX_NS}v')
                    if exists(v_el) and exists(v_el.text):
                        vals.append(ss[int(v_el.text)] if ctype == 's' else v_el.text)
                    else:
                        is_el = cell.find(f'{_XLSX_NS}is')
                        vals.append(''.join(t.text or '' for t in is_el.iter(f'{_XLSX_NS}t')) if exists(is_el) else '')
                if any(v.strip() for v in vals):
                    rows.append(vals)
                    empty_run = 0
                else:
                    empty_run += 1
                    if empty_run > 20:
                        break
                elem.clear()

    if len(rows) < 2:
        raise ValueError('FDA DIRIL spreadsheet contains no data rows')

    header = [h.strip() for h in rows[0]]
    col_idx = {h.lower(): i for i, h in enumerate(header)}

    def _col(row: list[str], *names: str) -> str:
        for nm in names:
            idx = col_idx.get(nm.lower())
            if exists(idx) and idx < len(row):
                return row[idx].strip()
        return ''

    records: dict[str, DIRILRecord] = {}
    for row in rows[1:]:
        name = _col(row, 'name')
        raw_tox = _col(row, 'my findings  (toxicity)', 'my findings (toxicity)', 'toxicity')
        if not name or not raw_tox:
            continue
        slug = slugify_label(name)
        if not slug:
            continue
        low_tox = raw_tox.lower()
        tox = 'non_nephrotoxic' if 'non' in low_tox else ('nephrotoxic' if 'nephro' in low_tox else '')
        if not tox:
            continue
        records[slug] = DIRILRecord(
            slug = slug,
            name = name,
            toxicity = tox,
            drugbank_id = _col(row, 'drugbank_id'),
            pubchem_cid = _col(row, 'pubchem_cid'),
            label_gong = _col(row, 'label_gong'),
            label_shi = _col(row, 'label_shi'),
            atc_name = _col(row, '2023 atc level name', '2023 atc search name'),
            fda_link = _col(row, 'fda label & other document links'),
        )
    return records

def parse_unitox_csv(source: str | Path | bytes) -> dict[str, UniToxRecord]:
    """Parse Stanford UniTox organ-toxicity CSV into clean canonical single-ingredient records."""
    if isinstance(source, bytes):
        text = source.decode('utf-8-sig', errors = 'replace')
    else:
        text = Path(source).read_text(encoding = 'utf-8-sig', errors = 'replace')

    records: dict[str, UniToxRecord] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        raw_name = (row.get('Generic Name') or '').strip()
        tier_raw = (row.get('Ternary Rating') or '').strip().lower()
        if tier_raw not in _UNITOX_TIER_RANK:
            continue
        slug = clean_unitox_drug_slug(raw_name)
        if not slug:
            continue
        reasoning = re.sub(r'\s+', ' ', (row.get('Reasoning') or '').strip())[:220]
        rec = UniToxRecord(
            slug = slug,
            raw_name = raw_name,
            tier = tier_raw,
            binary = (row.get('Binary Rating') or '').strip(),
            spl_id = (row.get('SPL ID') or '').strip(),
            reasoning = reasoning,
        )
        prev = records.get(slug)
        if not exists(prev) or _UNITOX_TIER_RANK[rec.tier] > _UNITOX_TIER_RANK[prev.tier]:
            records[slug] = rec
    return records

# kb compiler

def _compile_kdigo_aki_and_ckd_rules() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile engine-native KDIGO 2012 AKI (fact_agg max), KDIGO 2024 CKD CGA, and Tangri 2016 KFRE binds + rules."""
    binds: list[dict[str, Any]] = [
        # Unified eGFR preference cascade: 2021 Cr-CysC -> 2021 Cr -> Pediatric Schwartz -> explicit eGFR
        dict(
            name = 'nephro_egfr',
            op = 'coalesce',
            vars = ['ckd_epi_cr_cysc_egfr', 'ckd_epi_egfr', 'bedside_schwartz_egfr', 'egfr'],
        ),
        # KDIGO 2012 AKI Stage = max over active SCr / UO / RRT staging criteria
        dict(
            name = 'kdigo_aki_stage',
            op = 'fact_agg',
            prefix = 'kdigo_aki_pt:',
            agg = 'max',
            default = 0.0,
        ),
        # NINJA concurrent nephrotoxin count
        dict(
            name = 'ninja_nephrotoxin_count',
            op = 'fact_agg',
            prefix = 'nephro_active_toxin:',
            agg = 'count',
        ),
        # Declarative Tangri JAMA 2016 4-variable KFRE (North America)
        dict(name = 'kfre_ln_uacr', op = 'ln', var = 'uacr'),
        dict(
            name = 'kfre_lp',
            op = 'linear',
            terms = [
                dict(var = 'age_years', coef = -0.02201),
                dict(var = 'sex_female', coef = -0.2467),
                dict(var = 'nephro_egfr', coef = -0.11134),
                dict(var = 'kfre_ln_uacr', coef = 0.4510),
            ],
            offset = 3.35983586,
        ),
        dict(name = 'kfre_hr', op = 'exp', var = 'kfre_lp'),
        dict(name = 'kfre_surv_2yr', op = 'pow', base = 0.9832, exponent = 'kfre_hr'),
        dict(name = 'kfre_2yr_pct', op = 'linear', terms = [dict(var = 'kfre_surv_2yr', coef = -100.0)], offset = 100.0),
        dict(name = 'kfre_surv_5yr', op = 'pow', base = 0.9365, exponent = 'kfre_hr'),
        dict(name = 'kfre_5yr_pct', op = 'linear', terms = [dict(var = 'kfre_surv_5yr', coef = -100.0)], offset = 100.0),
    ]

    rules: list[dict[str, Any]] = [
        # KDIGO 2012 AKI criterion feeders (assert numeric stage points -> aggregated by fact_agg max)
        _rule(
            'KDIGO_AKI_SCR_STAGE1_DELTA', 85,
            [_cmp('scr_delta_48h', 'gte', 0.3)],
            assert_facts = [dict(key = 'kdigo_aki_pt:scr_delta', value = 1)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 1: serum creatinine rise >= 0.3 mg/dL within 48 hours.',
        ),
        _rule(
            'KDIGO_AKI_SCR_STAGE1_RATIO', 85,
            [_cmp('serum_creatinine_ratio_to_baseline', 'gte', 1.5), _cmp('serum_creatinine_ratio_to_baseline', 'lt', 2.0)],
            assert_facts = [dict(key = 'kdigo_aki_pt:scr_ratio', value = 1)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 1: serum creatinine 1.5 to 1.9 times baseline.',
        ),
        _rule(
            'KDIGO_AKI_SCR_STAGE2_RATIO', 86,
            [_cmp('serum_creatinine_ratio_to_baseline', 'gte', 2.0), _cmp('serum_creatinine_ratio_to_baseline', 'lt', 3.0)],
            assert_facts = [dict(key = 'kdigo_aki_pt:scr_ratio', value = 2)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 2: serum creatinine 2.0 to 2.9 times baseline.',
        ),
        _rule(
            'KDIGO_AKI_SCR_STAGE3_RATIO', 87,
            [_cmp('serum_creatinine_ratio_to_baseline', 'gte', 3.0)],
            assert_facts = [dict(key = 'kdigo_aki_pt:scr_ratio', value = 3)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 3: serum creatinine >= 3.0 times baseline.',
        ),
        _rule(
            'KDIGO_AKI_SCR_STAGE3_ABS', 87,
            [_cmp('serum_creatinine', 'gte', 4.0)],
            any_conditions = [
                _cmp('scr_delta_48h', 'gte', 0.3),
                _cmp('serum_creatinine_ratio_to_baseline', 'gte', 1.5),
                'condition:acute_kidney_injury',
                'condition:aki',
            ],
            assert_facts = [dict(key = 'kdigo_aki_pt:scr_abs', value = 3)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 3: acute increase in serum creatinine to >= 4.0 mg/dL.',
        ),
        _rule(
            'KDIGO_AKI_UO_STAGE1', 85,
            [_cmp('urine_output_ml_kg_h', 'lt', 0.5), _cmp('oliguria_hours', 'gte', 6.0), _cmp('oliguria_hours', 'lt', 12.0)],
            assert_facts = [dict(key = 'kdigo_aki_pt:uo', value = 1)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 1: urine output < 0.5 mL/kg/h for 6-12 hours.',
        ),
        _rule(
            'KDIGO_AKI_UO_STAGE2', 86,
            [_cmp('urine_output_ml_kg_h', 'lt', 0.5), _cmp('oliguria_hours', 'gte', 12.0), _cmp('oliguria_hours', 'lt', 24.0)],
            assert_facts = [dict(key = 'kdigo_aki_pt:uo', value = 2)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 2: urine output < 0.5 mL/kg/h for >= 12 hours.',
        ),
        _rule(
            'KDIGO_AKI_UO_STAGE3', 87,
            [_cmp('urine_output_ml_kg_h', 'lt', 0.3), _cmp('oliguria_hours', 'gte', 24.0)],
            assert_facts = [dict(key = 'kdigo_aki_pt:uo', value = 3)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 3: urine output < 0.3 mL/kg/h for >= 24 hours.',
        ),
        _rule(
            'KDIGO_AKI_ANURIA_STAGE3', 87,
            ['nephro_state:anuria_12h'],
            assert_facts = [dict(key = 'kdigo_aki_pt:anuria', value = 3)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 3: anuria for >= 12 hours.',
        ),
        _rule(
            'KDIGO_AKI_RRT_STAGE3', 88,
            ['nephro_state:acute_rrt'],
            assert_facts = [dict(key = 'kdigo_aki_pt:rrt', value = 3)],
            citation = KDIGO_AKI_CITATION,
            quote = 'AKI Stage 3: initiation of renal replacement therapy.',
        ),
        # KDIGO AKI Stage output & alert classifiers (non-overlapping half-open intervals)
        _rule(
            'KDIGO_AKI_OUT_STAGE1', 70,
            [_cmp('kdigo_aki_stage', 'gte', 1.0), _cmp('kdigo_aki_stage', 'lt', 2.0)],
            assert_facts = ['nephro_aki:active', 'nephro_aki:stage_1'],
            outputs = [dict(name = 'kdigo_aki_stage', value = 'Stage 1')],
            alerts = ['nephro_alert:kdigo_aki:stage_1:active'],
            citation = KDIGO_AKI_CITATION,
            quote = 'KDIGO AKI Stage 1: stop nephrotoxins, ensure volume status, monitor SCr and urine output.',
        ),
        _rule(
            'KDIGO_AKI_OUT_STAGE2', 75,
            [_cmp('kdigo_aki_stage', 'gte', 2.0), _cmp('kdigo_aki_stage', 'lt', 3.0)],
            assert_facts = ['nephro_aki:active', 'nephro_aki:stage_2'],
            outputs = [dict(name = 'kdigo_aki_stage', value = 'Stage 2')],
            alerts = ['nephro_alert:kdigo_aki:stage_2:active'],
            citation = KDIGO_AKI_CITATION,
            quote = 'KDIGO AKI Stage 2: check renal drug dosing, avoid nephrotoxins, consider ICU/nephrology consult.',
        ),
        _rule(
            'KDIGO_AKI_OUT_STAGE3', 80,
            [_cmp('kdigo_aki_stage', 'gte', 3.0)],
            assert_facts = ['nephro_aki:active', 'nephro_aki:stage_3'],
            outputs = [dict(name = 'kdigo_aki_stage', value = 'Stage 3')],
            alerts = ['nephro_alert:kdigo_aki:stage_3:urgent_nephrology'],
            citation = KDIGO_AKI_CITATION,
            quote = 'KDIGO AKI Stage 3: urgent nephrology consultation, avoid subclavian access, evaluate KRT indications.',
        ),
        # KDIGO 2024 CKD G-categories (non-overlapping half-open intervals)
        _rule('KDIGO_CKD_G1', 65, [_cmp('nephro_egfr', 'gte', 90.0)], assert_facts = ['ckd_g:g1'], outputs = [dict(name = 'ckd_g_stage', value = 'G1')], citation = KDIGO_CKD_CITATION, quote = 'G1: eGFR >= 90 mL/min/1.73m2.'),
        _rule('KDIGO_CKD_G2', 65, [_cmp('nephro_egfr', 'gte', 60.0), _cmp('nephro_egfr', 'lt', 90.0)], assert_facts = ['ckd_g:g2'], outputs = [dict(name = 'ckd_g_stage', value = 'G2')], citation = KDIGO_CKD_CITATION, quote = 'G2: eGFR 60-89 mL/min/1.73m2.'),
        _rule('KDIGO_CKD_G3A', 65, [_cmp('nephro_egfr', 'gte', 45.0), _cmp('nephro_egfr', 'lt', 60.0)], assert_facts = ['ckd_g:g3a'], outputs = [dict(name = 'ckd_g_stage', value = 'G3a')], citation = KDIGO_CKD_CITATION, quote = 'G3a: eGFR 45-59 mL/min/1.73m2.'),
        _rule('KDIGO_CKD_G3B', 65, [_cmp('nephro_egfr', 'gte', 30.0), _cmp('nephro_egfr', 'lt', 45.0)], assert_facts = ['ckd_g:g3b'], outputs = [dict(name = 'ckd_g_stage', value = 'G3b')], citation = KDIGO_CKD_CITATION, quote = 'G3b: eGFR 30-44 mL/min/1.73m2.'),
        _rule('KDIGO_CKD_G4', 65, [_cmp('nephro_egfr', 'gte', 15.0), _cmp('nephro_egfr', 'lt', 30.0)], assert_facts = ['ckd_g:g4'], outputs = [dict(name = 'ckd_g_stage', value = 'G4')], citation = KDIGO_CKD_CITATION, quote = 'G4: eGFR 15-29 mL/min/1.73m2.'),
        _rule('KDIGO_CKD_G5', 65, [_cmp('nephro_egfr', 'lt', 15.0)], assert_facts = ['ckd_g:g5'], outputs = [dict(name = 'ckd_g_stage', value = 'G5')], citation = KDIGO_CKD_CITATION, quote = 'G5: eGFR < 15 mL/min/1.73m2 (Kidney Failure).'),
        # KDIGO 2024 CKD A-categories (uACR mg/g)
        _rule('KDIGO_CKD_A1', 65, [_cmp('uacr', 'lt', 30.0)], assert_facts = ['ckd_a:a1'], outputs = [dict(name = 'ckd_a_stage', value = 'A1')], citation = KDIGO_CKD_CITATION, quote = 'A1: uACR < 30 mg/g (normal to mildly increased).'),
        _rule('KDIGO_CKD_A2', 65, [_cmp('uacr', 'gte', 30.0), _cmp('uacr', 'lt', 300.0)], assert_facts = ['ckd_a:a2'], outputs = [dict(name = 'ckd_a_stage', value = 'A2')], citation = KDIGO_CKD_CITATION, quote = 'A2: uACR 30-299 mg/g (moderately increased).'),
        _rule('KDIGO_CKD_A3', 65, [_cmp('uacr', 'gte', 300.0)], assert_facts = ['ckd_a:a3'], outputs = [dict(name = 'ckd_a_stage', value = 'A3')], citation = KDIGO_CKD_CITATION, quote = 'A3: uACR >= 300 mg/g (severely increased).'),
        # KDIGO 2024 CGA Risk Matrix (salience-ordered: Very High > High > Moderate > Low)
        _rule(
            'KDIGO_CGA_RISK_LOW', 50,
            ['ckd_a:a1'], any_conditions = ['ckd_g:g1', 'ckd_g:g2'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'Low')],
            citation = KDIGO_CKD_CITATION, quote = 'G1-G2 with A1: low risk if no other markers of kidney disease.',
        ),
        _rule(
            'KDIGO_CGA_RISK_MOD_A2', 52,
            ['ckd_a:a2'], any_conditions = ['ckd_g:g1', 'ckd_g:g2'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'Moderately Increased')],
            citation = KDIGO_CKD_CITATION, quote = 'G1-G2 with A2: moderately increased CKD progression risk.',
        ),
        _rule(
            'KDIGO_CGA_RISK_MOD_G3A', 52,
            ['ckd_g:g3a', 'ckd_a:a1'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'Moderately Increased')],
            citation = KDIGO_CKD_CITATION, quote = 'G3a with A1: moderately increased CKD risk.',
        ),
        _rule(
            'KDIGO_CGA_RISK_HIGH_A3', 55,
            ['ckd_a:a3'], any_conditions = ['ckd_g:g1', 'ckd_g:g2'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'High')],
            citation = KDIGO_CKD_CITATION, quote = 'G1-G2 with A3: high risk; nephrology/SGLT2i+RASi indicated.',
        ),
        _rule(
            'KDIGO_CGA_RISK_HIGH_G3A_A2', 55,
            ['ckd_g:g3a', 'ckd_a:a2'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'High')],
            citation = KDIGO_CKD_CITATION, quote = 'G3a with A2: high risk.',
        ),
        _rule(
            'KDIGO_CGA_RISK_HIGH_G3B_A1', 55,
            ['ckd_g:g3b', 'ckd_a:a1'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'High')],
            citation = KDIGO_CKD_CITATION, quote = 'G3b with A1: high risk.',
        ),
        _rule(
            'KDIGO_CGA_RISK_VERY_HIGH_G3A_A3', 58,
            ['ckd_g:g3a', 'ckd_a:a3'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'Very High')],
            alerts = ['nephro_alert:kdigo_ckd:very_high_risk:g3a_a3'],
            citation = KDIGO_CKD_CITATION, quote = 'G3a with A3: very high risk of progression and CV events.',
        ),
        _rule(
            'KDIGO_CGA_RISK_VERY_HIGH_G3B_A2_A3', 58,
            ['ckd_g:g3b'], any_conditions = ['ckd_a:a2', 'ckd_a:a3'],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'Very High')],
            alerts = ['nephro_alert:kdigo_ckd:very_high_risk:g3b_albuminuria'],
            citation = KDIGO_CKD_CITATION, quote = 'G3b with A2-A3: very high risk.',
        ),
        _rule(
            'KDIGO_CGA_RISK_VERY_HIGH_G4_G5', 60,
            [_cmp('nephro_egfr', 'lt', 30.0)],
            outputs = [dict(name = 'kdigo_ckd_risk', value = 'Very High')],
            alerts = ['nephro_alert:kdigo_ckd:very_high_risk:g4_g5_nephrology_referral'],
            citation = KDIGO_CKD_CITATION, quote = 'G4-G5 (eGFR < 30): very high risk; nephrology referral recommended.',
        ),
        # KDIGO 2024 KFRE-driven referral thresholds (adult CKD G3-G5, eGFR < 60)
        _rule(
            'KFRE_REFERRAL_5YR_GTE_5PCT', 62,
            [_cmp('nephro_egfr', 'lt', 60.0), _cmp('kfre_5yr_pct', 'gte', 5.0)],
            outputs = [
                dict(name = 'kfre_5yr_risk_pct', from_bind = 'kfre_5yr_pct', unit = '%'),
                dict(name = 'kfre_2yr_risk_pct', from_bind = 'kfre_2yr_pct', unit = '%'),
            ],
            alerts = ['nephro_alert:kfre:nephrology_referral_5yr_gte_5pct'],
            citation = f'{KFRE_CITATION} & {KDIGO_CKD_CITATION}',
            quote = 'KDIGO 2024: Refer adults with CKD G3-G5 to nephrology when 5-year kidney failure risk (KFRE) >= 3-5%.',
        ),
        _rule(
            'KFRE_MULTIDISCIPLINARY_2YR_GTE_10PCT', 64,
            [_cmp('nephro_egfr', 'lt', 60.0), _cmp('kfre_2yr_pct', 'gte', 10.0)],
            alerts = ['nephro_alert:kfre:multidisciplinary_care_2yr_gte_10pct'],
            citation = f'{KFRE_CITATION} & {KDIGO_CKD_CITATION}',
            quote = 'KDIGO 2024: Initiate multidisciplinary CKD care when 2-year KFRE >= 10%.',
        ),
        _rule(
            'KFRE_KRT_PLANNING_2YR_GTE_40PCT', 66,
            [_cmp('nephro_egfr', 'lt', 60.0), _cmp('kfre_2yr_pct', 'gte', 40.0)],
            alerts = ['nephro_alert:kfre:krt_planning_2yr_gte_40pct'],
            citation = f'{KFRE_CITATION} & {KDIGO_CKD_CITATION}',
            quote = 'KDIGO 2024: Initiate modality education, transplant evaluation, and vascular access planning when 2-year KFRE >= 40%.',
        ),
        # NINJA high nephrotoxin burden (>= 3 concurrent DIRIL/NINJA nephrotoxins)
        _rule(
            'NEPHRO_NINJA_BURDEN_GTE_3', 68,
            [_cmp('ninja_nephrotoxin_count', 'gte', 3.0)],
            outputs = [
                dict(name = 'ninja_nephrotoxin_count', from_bind = 'ninja_nephrotoxin_count', unit = 'agents'),
                dict(name = 'ninja_burden_status', value = 'HIGH_BURDEN_DAILY_SCR_REQUIRED'),
            ],
            alerts = ['nephro_alert:ninja:high_nephrotoxin_burden:gte_3_agents'],
            citation = NINJA_CITATION,
            quote = 'NINJA program: exposure to >= 3 concurrent nephrotoxic medications triggers daily serum creatinine surveillance and pharmacist substitution review.',
        ),
    ]
    return binds, rules

def compile_nephro_kb(
    data: NephroReferenceData,
    *,
    specs_path: str | Path = NEPHRO_SPECS_PATH,
) -> dict[str, Any]:
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    ninja_supp: list[str] = specs.get('ninja_supplemental_nephrotoxins') or []
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    binds, reactive_rules = _compile_kdigo_aki_and_ckd_rules()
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

    # 1. Polymorphic static facts: FDA NCTR DIRIL (317 drugs) + NINJA supplemental nephrotoxins
    for slug, rec in sorted(data.diril.items()):
        cite = f'{FDA_DIRIL_CITATION} (DrugBank:{rec.drugbank_id or "NA"} PubChem:{rec.pubchem_cid or "NA"})'
        qt = f'{rec.name} is classified {rec.toxicity} in FDA NCTR DIRIL (Gong={rec.label_gong or "NA"}, Shi={rec.label_shi or "NA"}, ATC={rec.atc_name or "NA"}).'
        _add_fact(f'diril_status:{slug}:{rec.toxicity}', rec.toxicity, cite, qt)
        if rec.toxicity == 'nephrotoxic':
            _add_fact(f'diril_nephrotoxin:{slug}', 'diril', cite, qt)

    for slug in sorted({slugify_label(d) for d in ninja_supp if d}):
        _add_fact(
            f'diril_nephrotoxin:{slug}', 'ninja', NINJA_CITATION,
            f'{slug.replace("_", " ").title()} is a high-risk NINJA nephrotoxin requiring renal surveillance.',
        )

    # 2. Polymorphic static facts: Stanford UniTox Renal (cleaned canonical single ingredients)
    for slug, rec in sorted(data.unitox_renal.items()):
        cite = f'{UNITOX_RENAL_CITATION} (FDA SPL:{rec.spl_id or "NA"})'
        qt = rec.reasoning or f'{rec.raw_name}: UniTox renal toxicity tier = {rec.tier}.'
        _add_fact(f'unitox_renal:{slug}:{rec.tier}', rec.tier, cite, qt)

    # 3. Drug class & brand-to-generic polymorphic facts
    known_nephro_drugs: set[str] = set(data.diril) | set(data.unitox_renal) | {slugify_label(d) for d in ninja_supp}
    for cls_name, members in sorted(drug_classes.items()):
        cslug = slugify_label(cls_name)
        for m in members:
            dslug = slugify_label(m)
            if dslug:
                known_nephro_drugs.add(dslug)
                _add_fact(f'nephro_class:{dslug}:{cslug}', 'true', KDIGO_CKD_CITATION)

    for canon, aliases in sorted(drug_aliases.items()):
        cslug = slugify_label(canon)
        known_nephro_drugs.add(cslug)
        for al in aliases:
            aslug = slugify_label(al)
            if aslug and aslug != cslug:
                _add_fact(f'nephro_brand:{aslug}:{cslug}', 'true', 'Nephrology Brand/Generic Alias Bridge')

    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bslug = slugify_label(brand)
        if not bslug:
            continue
        for g in generics:
            gslug = slugify_label(g)
            if gslug and gslug != bslug and gslug in known_nephro_drugs:
                _add_fact(f'nephro_brand:{bslug}:{gslug}', 'true', 'OpenFDA NDC Directory')

    # 4. Polymorphic pattern rules for drug normalization, class expansion, DIRIL & syndrome-gated UniTox attribution
    reactive_rules.extend([
        _rule('NEPHRO_NORM_DRUG', 96, ['drug:{d}'], assert_facts = ['nephro_drug:{d}'], citation = KDIGO_CKD_CITATION, quote = 'Normalize ordered drug into nephrology screening namespace.'),
        _rule('NEPHRO_NORM_HOME_MED', 96, ['home_med:{d}'], assert_facts = ['nephro_drug:{d}'], citation = KDIGO_CKD_CITATION, quote = 'Normalize home medication into nephrology screening namespace.'),
        _rule('NEPHRO_NORM_ACTIVE_IV', 96, ['active_intervention:{d}'], assert_facts = ['nephro_drug:{d}'], citation = KDIGO_CKD_CITATION, quote = 'Normalize active intervention into nephrology screening namespace.'),
        _rule('NEPHRO_BRAND_EXPAND', 95, ['nephro_drug:{b}', 'nephro_brand:{b}:{g}'], assert_facts = ['nephro_drug:{g}'], citation = 'OpenFDA NDC / Brand Bridge', quote = 'Expand brand or synonym medication into canonical nephrology generic ingredient.'),
        _rule('NEPHRO_CLASS_EXPAND', 94, ['nephro_drug:{d}', 'nephro_class:{d}:{cls}'], assert_facts = ['nephro_class_active:{cls}'], citation = KDIGO_CKD_CITATION, quote = 'Derive active nephrology pharmacologic class membership for synergy/interaction gating.'),
        _rule(
            'NEPHRO_MARK_DIRIL_TOXIN', 88,
            ['nephro_drug:{d}', 'diril_nephrotoxin:{d}'],
            assert_facts = ['nephro_active_toxin:{d}'],
            outputs = [dict(name = 'diril_nephrotoxin_{d}', value = 'nephrotoxic')],
            citation = FDA_DIRIL_CITATION,
            quote = 'Active medication is classified nephrotoxic in FDA NCTR DIRIL / NINJA; counts toward concurrent nephrotoxin burden.',
        ),
        _rule(
            'NEPHRO_AKI_CULPRIT_UNITOX', 58,
            ['nephro_drug:{d}', 'unitox_renal:{d}:most', 'nephro_aki:active'],
            assert_facts = ['nephro_aki_culprit:{d}'],
            outputs = [dict(name = 'aki_culprit_{d}', value = 'unitox_most_renal_toxicity')],
            alerts = ['nephro_suspect_aki_culprit:{d}:unitox_renal:most'],
            citation = UNITOX_RENAL_CITATION,
            quote = 'During active KDIGO AKI, flag concomitant medications rated Most-Renal-Toxicity in Stanford UniTox (FDA SPL) for culprit review.',
        ),
    ])

    # 5. Regimen bridges for MYCIN backward ladders
    for reg, comps in sorted(NEPHRO_REGIMEN_COMPONENTS.items()):
        reactive_rules.append(_rule(
            f'NEPHRO_BRIDGE_REGIMEN_{slugify_label(reg)}', 95,
            [f'therapy.regimen:{reg}'],
            assert_facts = [f'nephro_drug:{c}' for c in comps],
            citation = KDIGO_CKD_CITATION,
            quote = f'Bridge regimen {reg} into nephrology drugs: {", ".join(comps)}.',
        ))
    for single_reg in ('indomethacin', 'colchicine', 'prednisone', 'ketorolac', 'ibuprofen', 'acetaminophen',
                       'sodium_polystyrene_sulfonate', 'sodium_zirconium_cyclosilicate', 'patiromer',
                       'lisinopril', 'losartan', 'dapagliflozin', 'empagliflozin', 'finerenone'):
        reactive_rules.append(_rule(
            f'NEPHRO_BRIDGE_REG_{single_reg}', 95,
            [f'therapy.regimen:{single_reg}'],
            assert_facts = [f'nephro_drug:{single_reg}'],
            citation = KDIGO_CKD_CITATION,
            quote = f'Bridge backward therapy candidate {single_reg} into nephrology safety screening.',
        ))

    # 6. Declarative safety rules from nephro_specs.yml (gates + polymorphic class rules or drug rules)
    for rspec in safety_specs:
        rid = str(rspec['id'])
        sev = str(rspec.get('severity', 'avoid')).lower()
        apfx = 'nephro_avoid' if sev == 'avoid' else 'nephro_caution'
        hazard = slugify_label(rspec['hazard'])
        gate = slugify_label(rspec['gate'])
        sal = 72 if sev == 'avoid' else 62
        cite = str(rspec.get('citation') or KDIGO_CKD_CITATION)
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
                # Emit propositional gate rule so the class safety rule stays a single polymorphic pattern rule
                gate_fact = f'nephro_gate:{slugify_label(rid)}'
                reactive_rules.append(_rule(
                    f'{rid}_GATE', 84,
                    base_conds if base_conds else [],
                    any_conditions = any_c,
                    assert_facts = [gate_fact],
                    citation = cite, quote = qt,
                ))
                pat_conds: list[str | dict[str, Any]] = ['nephro_drug:{d}', f'nephro_class:{{d}}:{cslug}', gate_fact]
            else:
                pat_conds = ['nephro_drug:{d}', f'nephro_class:{{d}}:{cslug}', *base_conds]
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
                    d_rid, sal, [f'nephro_drug:{dslug}', *base_conds],
                    any_conditions = any_c or None,
                    assert_facts = [f'{apfx}_hit:{dslug}:{hazard}'],
                    alerts = [f'{apfx}:{dslug}:{hazard}:{gate}'],
                    citation = cite, quote = qt,
                ))

    # 7. INTERNIST-1 Nephrology Syndromic Differential (8 calibrated kidney syndromes)
    hyp_findings = [
        dict(id = 'aki_present', name = 'Acute kidney injury (KDIGO SCr rise or oliguria)', category = 'renal', import_level = 3, cost = 1),
        dict(id = 'volume_depletion', name = 'Hypovolemia / dehydration / orthostasis / GI loss', category = 'hemodynamic', import_level = 3, cost = 1),
        dict(id = 'fena_lt_1pct', name = 'Low fractional excretion of sodium (FENa < 1%)', category = 'urinalysis', import_level = 4, cost = 2),
        dict(id = 'bland_urine_sediment', name = 'Bland urine sediment without cellular casts', category = 'urinalysis', import_level = 3, cost = 1),
        dict(id = 'muddy_brown_casts', name = 'Muddy brown granular / renal tubular epithelial casts', category = 'urinalysis', import_level = 5, cost = 2),
        dict(id = 'fena_gt_2pct', name = 'Elevated fractional excretion of sodium (FENa > 2%)', category = 'urinalysis', import_level = 4, cost = 2),
        dict(id = 'ischemic_or_nephrotoxin_insult', name = 'Prolonged hypotension, sepsis, or nephrotoxin exposure', category = 'history', import_level = 4, cost = 1),
        dict(id = 'recent_culprit_drug_exposure', name = 'Recent beta-lactam, PPI, NSAID, sulfonamide, or ICI exposure', category = 'history', import_level = 3, cost = 1),
        dict(id = 'fever_rash_eosinophilia', name = 'Drug hypersensitivity triad (fever, rash, peripheral eosinophilia)', category = 'systemic', import_level = 5, cost = 2),
        dict(id = 'sterile_pyuria_wbc_casts', name = 'Sterile pyuria and/or WBC casts on urine microscopy', category = 'urinalysis', import_level = 4, cost = 2),
        dict(id = 'dysmorphic_rbc_or_rbc_casts', name = 'Dysmorphic RBCs / acanthocytes or RBC casts', category = 'urinalysis', import_level = 5, cost = 2),
        dict(id = 'acute_hypertension_hematuria', name = 'New-onset hypertension with microscopic/gross hematuria', category = 'clinical', import_level = 4, cost = 1),
        dict(id = 'hypocomplementemia_or_anca', name = 'Low C3/C4, positive ANCA, or anti-GBM antibody', category = 'serology', import_level = 5, cost = 3),
        dict(id = 'nephrotic_range_proteinuria', name = 'Nephrotic-range proteinuria (uPCR >= 3.5 g/g or >= 3.5 g/24h)', category = 'urinalysis', import_level = 5, cost = 2),
        dict(id = 'hypoalbuminemia_edema', name = 'Hypoalbuminemia (< 3.0 g/dL) with anasarca/periorbital edema', category = 'clinical', import_level = 4, cost = 1),
        dict(id = 'hyperlipidemia_oval_fat_bodies', name = 'Hyperlipidemia with oval fat bodies / Maltese crosses', category = 'urinalysis', import_level = 4, cost = 2),
        dict(id = 'decompensated_cirrhosis_ascites', name = 'Decompensated cirrhosis with ascites and portal hypertension', category = 'hepatic', import_level = 4, cost = 1),
        dict(id = 'no_response_albumin_challenge', name = 'No SCr improvement after 48h diuretic withdrawal + IV albumin', category = 'therapeutic', import_level = 5, cost = 3),
        dict(id = 'hydronephrosis_or_bladder_distension', name = 'Bilateral hydronephrosis on ultrasound or post-void residual > 400 mL', category = 'imaging', import_level = 5, cost = 2),
        dict(id = 'suprapubic_fullness_or_anuria', name = 'Suprapubic fullness, hesitancy, or abrupt anuria', category = 'clinical', import_level = 4, cost = 1),
        dict(id = 'hematologic_malignancy_chemo', name = 'High-grade hematologic malignancy / recent cytotoxic chemotherapy', category = 'oncology', import_level = 4, cost = 1),
        dict(id = 'hyperuricemia_hyperphos_hyperk_hypoca', name = 'Cairo-Bishop triad/tetrad (hyperuricemia, hyperphosphatemia, hyperkalemia, hypocalcemia)', category = 'labs', import_level = 5, cost = 2),
    ]
    hyp_profiles = [
        dict(
            id = 'prerenal_aki', name = 'Prerenal Azotemia / Volume-Responsive AKI', category = 'aki_prerenal',
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 5),
                dict(finding_id = 'volume_depletion', evoking = 4, frequency = 5),
                dict(finding_id = 'fena_lt_1pct', evoking = 4, frequency = 4),
                dict(finding_id = 'bland_urine_sediment', evoking = 3, frequency = 5),
            ],
        ),
        dict(
            id = 'acute_tubular_necrosis', name = 'Acute Tubular Necrosis (Ischemic or Nephrotoxic ATN)', category = 'aki_intrinsic', critical = True,
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 5),
                dict(finding_id = 'muddy_brown_casts', evoking = 5, frequency = 4),
                dict(finding_id = 'fena_gt_2pct', evoking = 4, frequency = 4),
                dict(finding_id = 'ischemic_or_nephrotoxin_insult', evoking = 4, frequency = 5),
            ],
        ),
        dict(
            id = 'acute_interstitial_nephritis', name = 'Drug-Induced Acute Interstitial Nephritis (AIN)', category = 'aki_intrinsic',
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 5),
                dict(finding_id = 'recent_culprit_drug_exposure', evoking = 4, frequency = 5),
                dict(finding_id = 'fever_rash_eosinophilia', evoking = 5, frequency = 3),
                dict(finding_id = 'sterile_pyuria_wbc_casts', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'glomerulonephritis_nephritic', name = 'Acute Glomerulonephritis / Rapidly Progressive GN (Nephritic Syndrome)', category = 'glomerular', critical = True,
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 4),
                dict(finding_id = 'dysmorphic_rbc_or_rbc_casts', evoking = 5, frequency = 5),
                dict(finding_id = 'acute_hypertension_hematuria', evoking = 4, frequency = 5),
                dict(finding_id = 'hypocomplementemia_or_anca', evoking = 5, frequency = 4),
            ],
        ),
        dict(
            id = 'nephrotic_syndrome', name = 'Nephrotic Syndrome', category = 'glomerular',
            profile = [
                dict(finding_id = 'nephrotic_range_proteinuria', evoking = 5, frequency = 5),
                dict(finding_id = 'hypoalbuminemia_edema', evoking = 4, frequency = 5),
                dict(finding_id = 'hyperlipidemia_oval_fat_bodies', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'hepatorenal_syndrome_aki', name = 'Hepatorenal Syndrome (HRS-AKI)', category = 'aki_cirrhosis', critical = True,
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 5),
                dict(finding_id = 'decompensated_cirrhosis_ascites', evoking = 4, frequency = 5),
                dict(finding_id = 'no_response_albumin_challenge', evoking = 5, frequency = 5),
                dict(finding_id = 'bland_urine_sediment', evoking = 2, frequency = 4),
                dict(finding_id = 'fena_lt_1pct', evoking = 3, frequency = 4),
            ],
        ),
        dict(
            id = 'postrenal_obstruction', name = 'Postrenal Obstructive Uropathy', category = 'aki_postrenal', critical = True,
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 5),
                dict(finding_id = 'hydronephrosis_or_bladder_distension', evoking = 5, frequency = 5),
                dict(finding_id = 'suprapubic_fullness_or_anuria', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'tumor_lysis_syndrome', name = 'Tumor Lysis Syndrome (TLS-Associated AKI)', category = 'onconephrology', critical = True,
            profile = [
                dict(finding_id = 'aki_present', evoking = 2, frequency = 4),
                dict(finding_id = 'hematologic_malignancy_chemo', evoking = 4, frequency = 5),
                dict(finding_id = 'hyperuricemia_hyperphos_hyperk_hypoca', evoking = 5, frequency = 5),
            ],
        ),
    ]

    # 8. MYCIN Backward Nephrology Pharmacotherapy Ladders (for closed-loop safety backtracking)
    backward_kb = dict(
        name = 'Nephrology Pharmacotherapy Ladders',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'ckd_gout_flare', kind = 'bool'),
            dict(context = 'patient', name = 'ckd_analgesia', kind = 'bool'),
            dict(context = 'patient', name = 'hyperkalemia_binder', kind = 'bool'),
            dict(context = 'patient', name = 'ckd_albuminuria_tx', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Acute gout flare in CKD ladder: indomethacin (vetoed in CKD/AKI) -> colchicine (vetoed eGFR<30) -> prednisone (cleared)
            dict(
                id = 'NEPHRO_GOUT_INDOMETHACIN', cf = 0.92,
                premises = [dict(context = 'patient', param = 'ckd_gout_flare', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'indomethacin')],
                citation = 'ACR 2020 Gout Guideline (NSAID first-line only if renal function preserved)',
                quote = 'NSAIDs such as indomethacin are first-line for acute gout only in patients without CKD G3b-G5 or AKI.',
            ),
            dict(
                id = 'NEPHRO_GOUT_COLCHICINE', cf = 0.86,
                premises = [dict(context = 'patient', param = 'ckd_gout_flare', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'colchicine')],
                citation = 'ACR 2020 Gout Guideline & FDA Colchicine SPL (Avoid eGFR < 30)',
                quote = 'Colchicine is an acute gout option when eGFR >= 30 mL/min/1.73m2; avoid in CKD G4-G5/dialysis.',
            ),
            dict(
                id = 'NEPHRO_GOUT_PREDNISONE', cf = 0.80,
                premises = [dict(context = 'patient', param = 'ckd_gout_flare', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'prednisone')],
                citation = 'ACR 2020 Gout Guideline & KDIGO 2024 CKD Comorbidity Guidance',
                quote = 'Short-course oral corticosteroids (prednisone) are preferred for acute gout flares in CKD G4-G5 or AKI.',
            ),
            # CKD / Triple Whammy analgesia ladder: ketorolac -> ibuprofen -> acetaminophen
            dict(
                id = 'NEPHRO_ANALG_KETOROLAC', cf = 0.90,
                premises = [dict(context = 'patient', param = 'ckd_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ketorolac')],
                citation = 'FDA Ketorolac Boxed Warning (Contraindicated in CKD/AKI/Triple Whammy)',
                quote = 'Ketorolac is contraindicated in advanced renal impairment or volume-depleted/Triple Whammy patients.',
            ),
            dict(
                id = 'NEPHRO_ANALG_IBUPROFEN', cf = 0.84,
                premises = [dict(context = 'patient', param = 'ckd_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ibuprofen')],
                citation = KDIGO_CKD_CITATION,
                quote = 'Avoid NSAIDs in CKD G3b-G5, AKI, or concurrent ACEi/ARB + diuretic therapy.',
            ),
            dict(
                id = 'NEPHRO_ANALG_ACETAMINOPHEN', cf = 0.78,
                premises = [dict(context = 'patient', param = 'ckd_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'acetaminophen')],
                citation = KDIGO_CKD_CITATION,
                quote = 'Acetaminophen is preferred non-nephrotoxic first-line analgesia in CKD and AKI.',
            ),
            # Chronic hyperkalemia binder ladder: SPS (Kayexalate) -> SZC (Lokelma)
            dict(
                id = 'NEPHRO_HK_SPS', cf = 0.88,
                premises = [dict(context = 'patient', param = 'hyperkalemia_binder', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'sodium_polystyrene_sulfonate')],
                citation = 'FDA SPS Warning (Avoid in constipation/GI dysmotility/IBD)',
                quote = 'Sodium polystyrene sulfonate carries colonic necrosis risk in patients with GI motility risk factors.',
            ),
            dict(
                id = 'NEPHRO_HK_SZC', cf = 0.82,
                premises = [dict(context = 'patient', param = 'hyperkalemia_binder', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'sodium_zirconium_cyclosilicate')],
                citation = KDIGO_CKD_CITATION,
                quote = 'Sodium zirconium cyclosilicate (SZC) is a safer modern potassium binder for acute/chronic hyperkalemia.',
            ),
            # Albuminuric CKD cardiorenal ladder: dual RAS (vetoed) -> lisinopril + dapagliflozin (vetoed if K>=5.5) -> dapagliflozin
            dict(
                id = 'NEPHRO_CKD_DUAL_RAS', cf = 0.92,
                premises = [dict(context = 'patient', param = 'ckd_albuminuria_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'lisinopril_plus_losartan')],
                citation = 'KDIGO 2024 CKD Guideline Practice Point 3.6.3 (Avoid Dual RAS Blockade)',
                quote = 'Dual ACEi + ARB therapy increases AKI and hyperkalemia without renal benefit.',
            ),
            dict(
                id = 'NEPHRO_CKD_ACEI_SGLT2I', cf = 0.86,
                premises = [dict(context = 'patient', param = 'ckd_albuminuria_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'lisinopril_plus_dapagliflozin')],
                citation = KDIGO_CKD_CITATION,
                quote = 'Maximally tolerated RAS inhibitor plus SGLT2i is foundational therapy for albuminuric CKD when potassium < 5.5.',
            ),
            dict(
                id = 'NEPHRO_CKD_SGLT2I_ONLY', cf = 0.80,
                premises = [dict(context = 'patient', param = 'ckd_albuminuria_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'dapagliflozin')],
                citation = KDIGO_CKD_CITATION,
                quote = 'SGLT2i monotherapy provides cardiorenal protection without causing hyperkalemia when RASi is held for K+ >= 5.5.',
            ),
        ],
    )

    units = dict(
        serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine'),
        cystatin_c = dict(canonical = 'mg/L', analyte = 'cystatin_c'),
        uacr = dict(canonical = 'mg/g', analyte = 'uacr'),
        upcr = dict(canonical = 'mg/g', analyte = 'upcr'),
        potassium = dict(canonical = 'mEq/L', analyte = 'electrolyte'),
        phosphorus = dict(canonical = 'mg/dL', analyte = 'phosphorus'),
        calcium = dict(canonical = 'mg/dL', analyte = 'calcium'),
        albumin = dict(canonical = 'g/dL', analyte = 'albumin'),
        uric_acid = dict(canonical = 'mg/dL', analyte = 'uric_acid'),
    )

    return dict(
        name = 'Nephrology Clinical Safety, KDIGO AKI/CKD, KFRE & DIRIL/UniTox KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Nephrology Acute & Glomerular Syndromic Differential',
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
                fda_diril = FDA_DIRIL_CITATION,
                unitox_renal = UNITOX_RENAL_CITATION,
                kdigo_aki = KDIGO_AKI_CITATION,
                kdigo_ckd = KDIGO_CKD_CITATION,
                kfre = KFRE_CITATION,
                ninja = NINJA_CITATION,
            ),
            urls = dict(
                fda_diril = FDA_DIRIL_XLSX_URL,
                unitox_renal = UNITOX_RENAL_CSV_URL,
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

_NEPHRO_KB_CACHE: dict[str, dict[str, Any]] = {}
_NEPHRO_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_nephro_kb(
    output_path: str | Path = DEFAULT_NEPHRO_KB_PATH,
    *,
    diril_path: str | Path | None = None,
    unitox_renal_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/nephro',
    specs_path: str | Path = NEPHRO_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)

    d_path = Path(diril_path) if exists(diril_path) else cdir / 'fda_diril.xlsx'
    if not d_path.exists():
        download_fda_diril_xlsx(d_path)

    u_path = Path(unitox_renal_path) if exists(unitox_renal_path) else cdir / 'unitox_renal.csv'
    if not u_path.exists():
        download_unitox_csv(u_path, url = UNITOX_RENAL_CSV_URL)

    ndc_map: dict[str, list[str]] = {}
    cand_ndc = Path(ndc_path) if exists(ndc_path) else Path('/tmp/clinical-kb-cache/drug-ndc-0001-of-0001.json.zip')
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}

    ref = NephroReferenceData(
        diril = parse_fda_diril_xlsx(d_path),
        unitox_renal = parse_unitox_csv(u_path),
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_nephro_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _NEPHRO_KB_CACHE.clear()
    _NEPHRO_ENGINE_CACHE.clear()
    return kb

def load_nephro_kb(path: str | Path = DEFAULT_NEPHRO_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _NEPHRO_KB_CACHE:
        _NEPHRO_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_NEPHRO_KB_CACHE[key])

def build_nephro_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_NEPHRO_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_nephro_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _NEPHRO_ENGINE_CACHE:
        _NEPHRO_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_nephro_kb(path), backend = backend)
    return _NEPHRO_ENGINE_CACHE[ckey]

def compose_with_nephro(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    nephro_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    nkb = nephro_kb if exists(nephro_kb) else load_nephro_kb()
    return compose_expert_kbs(
        base_kb, nkb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_nephro(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    nephro_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_nephro(
        base_kb, nephro_kb = nephro_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def check_nephro_safety(
    drugs: str | Iterable[str] = (),
    *,
    conditions: Iterable[str] = (),
    home_medications: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    present: Iterable[str] = (),
    engine: ExpertEngine | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_nephro_engine(backend = backend)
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
    avoid = [a for a in alerts if a.startswith('nephro_avoid:')]
    caution = [a for a in alerts if a.startswith('nephro_caution:')]
    suspects = [a for a in alerts if a.startswith('nephro_suspect_aki_culprit:')]
    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        aki_suspect_alerts = suspects,
        alerts = alerts,
        nephro_egfr = dm.get('nephro_egfr'),
        kdigo_aki_stage = int(round(dm.get('kdigo_aki_stage', 0.0))),
        ninja_nephrotoxin_count = int(round(dm.get('ninja_nephrotoxin_count', 0.0))),
        kfre_2yr_pct = dm.get('kfre_2yr_pct'),
        kfre_5yr_pct = dm.get('kfre_5yr_pct'),
        outputs = outputs,
        active_rule_provenance = prov,
        hypotheses = out.get('hypotheses'),
    )
