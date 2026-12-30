import copy
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, default, engine_backend_cache_key, exists, load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    OPENFDA_LABEL_API_URL,
    OpenFDANDCData,
    _download_file,
    _fetch_bytes,
    _merge_reactive_rules,
    _resolve_base_bundle,
    compile_brand_bridge_rules,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_PEDS_KB_PATH = KB_DIR / 'peds_clinical.json.gz'
PEDS_SAFETY_SPECS_PATH = KB_DIR / 'peds_safety_specs.yml'

PEDBP_RAW_BASE_URL = 'https://raw.githubusercontent.com/dewittpe/pedbp/master/data-raw'
PHOENIX_PY_URL = 'https://raw.githubusercontent.com/CU-DBMI-Peds/phoenix/main/python/phoenix/phoenix.py'
FENTON_LMS_URL = 'https://raw.githubusercontent.com/devinem4/pretermgrowth/master/pretermgrowth/fentonlms.csv'

WHO_LMS_URLS: dict[tuple[str, str], str] = {
    ('wfa', 'male'): f'{PEDBP_RAW_BASE_URL}/who/wfa-boys-zscores.xlsx',
    ('wfa', 'female'): f'{PEDBP_RAW_BASE_URL}/who/wfa-girls-zscores.xlsx',
    ('lhfa', 'male'): f'{PEDBP_RAW_BASE_URL}/who/lhfa-boys-zscores.xlsx',
    ('lhfa', 'female'): f'{PEDBP_RAW_BASE_URL}/who/lhfa-girls-zscores.xlsx',
    ('hcfa', 'male'): f'{PEDBP_RAW_BASE_URL}/who/hcfa-boys-zscore.xlsx',
    ('hcfa', 'female'): f'{PEDBP_RAW_BASE_URL}/who/hcfa-girls-zscore.xlsx',
}

CDC_LMS_URLS: dict[str, str] = {
    'wtage': f'{PEDBP_RAW_BASE_URL}/cdc2000/wtage.csv',
    'statage': f'{PEDBP_RAW_BASE_URL}/cdc2000/statage.csv',
    'bmiagerev': f'{PEDBP_RAW_BASE_URL}/cdc2000/bmiagerev.csv',
    'wtageinf': f'{PEDBP_RAW_BASE_URL}/cdc2000/wtageinf.csv',
    'lenageinf': f'{PEDBP_RAW_BASE_URL}/cdc2000/lenageinf.csv',
    'hcageinf': f'{PEDBP_RAW_BASE_URL}/cdc2000/hcageinf.csv',
}

FLYNN_BP_URLS: dict[str, str] = {
    'male': f'{PEDBP_RAW_BASE_URL}/flynn2017_bp_boys.dat',
    'female': f'{PEDBP_RAW_BASE_URL}/flynn2017_bp_girls.dat',
}

GEMELLI_BP_URLS: dict[str, str] = {
    'male': f'{PEDBP_RAW_BASE_URL}/gemelli1990_male.csv',
    'female': f'{PEDBP_RAW_BASE_URL}/gemelli1990_female.csv',
}

WHO_GROWTH_CITATION = 'WHO Multicentre Growth Reference Study Group, Acta Paediatr Suppl 2006;450:76-85 (WHO Child Growth Standards 0-24m)'
CDC_GROWTH_CITATION = 'Kuczmarski RJ et al., Vital Health Stat 11 2002;(246):1-190 (NCHS/CDC 2000 Growth Charts 2-20y)'
FENTON_GROWTH_CITATION = 'Fenton TR & Kim JH, BMC Pediatrics 2013;13:59 (Fenton 2013 Preterm Growth Charts 22-50w PMA)'
PRETERM_AKI_CITATION = 'Jetton JG & Askenazi DJ, Semin Fetal Neonatal Med 2012;17(2):86-93 (Neonatal Modified KDIGO / Preterm GA-Stratified SCr Norms)'
OBESITY_DOSING_CITATION = 'Matson KL et al., JPPT 2017;22(1):81-83 & Kendrick JG et al., JPPT 2015;20(3):166-184 (PPAG Pediatric Obesity Dosing Consensus)'
FLYNN_BP_CITATION = 'Flynn JT et al., Pediatrics 2017;140(3):e20171904 (AAP 2017 Clinical Practice Guideline for Pediatric Hypertension)'
GEMELLI_BP_CITATION = 'Gemelli M et al., Eur J Pediatr 1990;149(5):318-320 (Infant Blood Pressure Norms <1y)'
PHOENIX_SEPSIS_CITATION = 'Schlapbach LJ et al. & Sanchez-Pinto LN et al., JAMA 2024;331(8):665-686 (SCCM Phoenix Pediatric Sepsis Criteria)'
KIDS_LIST_CITATION = 'Meyers RS et al., JPPT 2020;25(3):175-191; McPherson C et al., JPPT 2025;30(4):422-439 (PPA KIDs List) + FDA DailyMed SPL'

DEFAULT_HTTP_TIMEOUT = 45.
_XLSX_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
_FLYNN_HEIGHT_PCTS = (5, 10, 25, 50, 75, 90, 95)

# Multi-drug pediatric regimens expanded into single-ingredient drug facts for cross-KB screening
PEDS_REGIMEN_COMPONENTS: dict[str, tuple[str, ...]] = {
    'ampicillin_plus_ceftriaxone': ('ampicillin', 'ceftriaxone'),
    'ampicillin_plus_cefotaxime': ('ampicillin', 'cefotaxime'),
    'ampicillin_plus_gentamicin': ('ampicillin', 'gentamicin'),
    'ampicillin_plus_ceftazidime': ('ampicillin', 'ceftazidime'),
    'vancomycin_plus_cefepime': ('vancomycin', 'cefepime'),
    'vancomycin_plus_ceftriaxone': ('vancomycin', 'ceftriaxone'),
    'vancomycin_plus_ceftazidime': ('vancomycin', 'ceftazidime'),
    'ampicillin_plus_ceftriaxone_plus_iv_calcium': ('ampicillin', 'ceftriaxone', 'iv_calcium'),
}

# helpers

def _fnum(val: Any) -> float | None:
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def _norm_sex(sex: str) -> str:
    s = str(sex).strip().lower()
    if s in ('m', 'male', 'boy', '1'):
        return 'male'
    if s in ('f', 'female', 'girl', '2'):
        return 'female'
    raise ValueError(f'unsupported sex: {sex!r}; expected male/female')

def _resolve_peds_age(
    age_days: float | None = None,
    age_months: float | None = None,
    age_years: float | None = None,
) -> tuple[float | None, float | None, float | None]:
    if exists(age_days):
        ad = float(age_days)
        return ad, ad / 30.4375, ad / 365.25
    if exists(age_months):
        am = float(age_months)
        return am * 30.4375, am, am / 12.0
    if exists(age_years):
        ay = float(age_years)
        return ay * 365.25, ay * 12.0, ay
    return None, None, None

def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def _lms_zscore(val: float, l_val: float, m_val: float, s_val: float) -> float:
    if val <= 0.0 or m_val <= 0.0 or s_val <= 0.0:
        raise ValueError(f'invalid LMS inputs: x={val}, M={m_val}, S={s_val}')
    if abs(l_val) < 1e-8:
        return math.log(val / m_val) / s_val
    return (((val / m_val) ** l_val) - 1.0) / (l_val * s_val)

def _lms_value_at_z(z: float, l_val: float, m_val: float, s_val: float) -> float:
    if abs(l_val) < 1e-8:
        return m_val * math.exp(s_val * z)
    return m_val * ((1.0 + l_val * s_val * z) ** (1.0 / l_val))

def _interp_lms(table: Sequence[Sequence[float]], age_x: float) -> tuple[float, float, float]:
    """Linearly interpolate (L, M, S) along sorted [x, L, M, S] rows."""
    if not table:
        raise ValueError('empty LMS reference table')
    if age_x <= table[0][0]:
        return float(table[0][1]), float(table[0][2]), float(table[0][3])
    if age_x >= table[-1][0]:
        return float(table[-1][1]), float(table[-1][2]), float(table[-1][3])
    lo, hi = 0, len(table) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if table[mid][0] <= age_x:
            lo = mid
        else:
            hi = mid
    x0, l0, m0, s0 = table[lo]
    x1, l1, m1, s1 = table[hi]
    frac = 0.0 if x1 <= x0 else (age_x - x0) / (x1 - x0)
    return (
        l0 + frac * (l1 - l0),
        m0 + frac * (m1 - m0),
        s0 + frac * (s1 - s0),
    )

def _read_xlsx_sheet1_list_rows(xlsx_path: str | Path) -> list[list[str]]:
    with zipfile.ZipFile(xlsx_path) as zf:
        strings: list[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            ss_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            strings = [
                ''.join(t.text or '' for t in si.findall('.//m:t', _XLSX_NS))
                for si in ss_root.findall('m:si', _XLSX_NS)
            ]
        sheet_root = ET.fromstring(zf.read('xl/worksheets/sheet1.xml'))
        rows: list[list[str]] = []
        for row_el in sheet_root.findall('.//m:sheetData/m:row', _XLSX_NS):
            vals: list[str] = []
            for cell in row_el.findall('m:c', _XLSX_NS):
                t = cell.attrib.get('t')
                v = cell.find('m:v', _XLSX_NS)
                if not exists(v):
                    is_el = cell.find('m:is', _XLSX_NS)
                    val = ''.join(x.text or '' for x in is_el.findall('.//m:t', _XLSX_NS)) if exists(is_el) else ''
                elif t == 's':
                    val = strings[int(v.text)]
                else:
                    val = v.text or ''
                vals.append(val)
            if vals:
                rows.append(vals)
        return rows

# data containers & parsers

@dataclass
class PedsReferenceData:
    version: str = 'peds-who-cdc-aap2017-phoenix2024-fda'
    # WHO 0-731 days (0-24m): metric -> sex -> [[day, L, M, S], ...] (compact sampled every 7d + exact days 0..35 & 730)
    who_lms: dict[str, dict[str, list[list[float]]]] = field(default_factory = dict)
    # CDC 2000 (24-240 months): metric -> sex -> [[agemos, L, M, S], ...]
    cdc_lms: dict[str, dict[str, list[list[float]]]] = field(default_factory = dict)
    # Fenton 2013 Preterm (158-350 PMA days = 22w4d-50w0d): metric ('weight','length','hc') -> sex -> [[pma_day, L, M, S], ...]
    fenton_lms: dict[str, dict[str, list[list[float]]]] = field(default_factory = dict)
    # AAP 2017 Flynn BP (ages 1-17y): sex -> age_y(str) -> height_pct(str) -> {'50': [sbp, dbp], '90': ..., '95': ...}
    flynn_bp: dict[str, dict[str, dict[str, dict[str, list[int]]]]] = field(default_factory = dict)
    # Gemelli 1990 Infant BP (<1y): sex -> [[age_mo, sbp_mean, sbp_sd, dbp_mean, dbp_sd], ...]
    gemelli_bp: dict[str, list[list[float]]] = field(default_factory = dict)
    # Live OpenFDA verified pediatric SPL metadata: drug_slug -> {set_id, effective_time, generic_name, ...}
    openfda_peds_labels: dict[str, dict[str, Any]] = field(default_factory = dict)
    # Specs doc from kbs/peds_safety_specs.yml
    safety_specs: dict[str, Any] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        who_pts = sum(len(rows) for m in self.who_lms.values() for rows in m.values())
        cdc_pts = sum(len(rows) for m in self.cdc_lms.values() for rows in m.values())
        fenton_pts = sum(len(rows) for m in self.fenton_lms.values() for rows in m.values())
        flynn_cells = sum(
            len(bp_map)
            for s in self.flynn_bp.values()
            for a in s.values()
            for bp_map in a.values()
        )
        gemelli_rows = sum(len(rows) for rows in self.gemelli_bp.values())
        drugs = self.safety_specs.get('drugs') or {}
        n_safety_rules = sum(len(d.get('rules') or ()) for d in drugs.values())
        return dict(
            who_lms_points = who_pts,
            cdc_lms_points = cdc_pts,
            fenton_preterm_lms_points = fenton_pts,
            aap_flynn_bp_cells = flynn_cells,
            gemelli_infant_bp_rows = gemelli_rows,
            safety_drugs = len(drugs),
            safety_rules = n_safety_rules,
            openfda_verified_labels = len(self.openfda_peds_labels),
            weight_dosing_drugs = len(self.safety_specs.get('weight_dosing') or {}),
        )

def parse_who_lms_xlsx(
    xlsx_path: str | Path,
    *,
    max_day: int = 731,
    dense_neonatal_days: int = 35,
    stride_days: int = 7,
) -> list[list[float]]:
    """Parse WHO 2006 daily LMS .xlsx (Day, L, M, S) up to 24 months (day 731)."""
    rows = _read_xlsx_sheet1_list_rows(xlsx_path)
    if not rows:
        return []
    hdr = [h.strip().lower() for h in rows[0]]
    col_day = hdr.index('day') if 'day' in hdr else 0
    col_l = hdr.index('l') if 'l' in hdr else 1
    col_m = hdr.index('m') if 'm' in hdr else 2
    col_s = hdr.index('s') if 's' in hdr else 3

    all_pts: list[list[float]] = []
    for r in rows[1:]:
        if len(r) <= max(col_day, col_l, col_m, col_s):
            continue
        day = _fnum(r[col_day])
        lv, mv, sv = _fnum(r[col_l]), _fnum(r[col_m]), _fnum(r[col_s])
        if not (exists(day) and exists(lv) and exists(mv) and exists(sv)):
            continue
        if day < 0.0 or day > max_day:
            continue
        d_int = int(round(day))
        if d_int <= dense_neonatal_days or d_int % stride_days == 0 or d_int in (730, 731):
            all_pts.append([float(d_int), round(lv, 6), round(mv, 5), round(sv, 6)])
    all_pts.sort(key = lambda x: x[0])
    return all_pts

def parse_cdc_lms_csv(csv_path: str | Path) -> dict[str, list[list[float]]]:
    """Parse NCHS/CDC 2000 LMS CSV (Sex, Agemos, L, M, S, ...) into {'male': [...], 'female': [...]}."""
    out: dict[str, list[list[float]]] = {'male': [], 'female': []}
    with Path(csv_path).open('r', encoding = 'utf-8', errors = 'replace', newline = '') as f:
        for row in csv.DictReader(f):
            sex_raw = (row.get('Sex') or '').strip()
            if sex_raw not in ('1', '2'):
                continue
            sex = 'male' if sex_raw == '1' else 'female'
            agemos = _fnum(row.get('Agemos'))
            lv, mv, sv = _fnum(row.get('L')), _fnum(row.get('M')), _fnum(row.get('S'))
            if exists(agemos) and exists(lv) and exists(mv) and exists(sv):
                out[sex].append([round(agemos, 2), round(lv, 6), round(mv, 5), round(sv, 6)])
    for sex in out:
        out[sex].sort(key = lambda x: x[0])
    return out

def parse_fenton_lms_csv(csv_path: str | Path) -> dict[str, dict[str, list[list[float]]]]:
    """Parse Fenton 2013 preterm LMS CSV (metric, sex, gestational_age_in_days, l, m, s) into metric -> sex -> rows."""
    out: dict[str, dict[str, list[list[float]]]] = {}
    with Path(csv_path).open('r', encoding = 'utf-8', errors = 'replace', newline = '') as f:
        for row in csv.DictReader(f):
            metric = (row.get('metric') or '').strip().lower()
            sex_raw = (row.get('sex') or '').strip().lower()
            if metric not in ('weight', 'length', 'hc') or sex_raw not in ('m', 'f'):
                continue
            sex = 'male' if sex_raw == 'm' else 'female'
            day = _fnum(row.get('gestational_age_in_days'))
            lv, mv, sv = _fnum(row.get('l')), _fnum(row.get('m')), _fnum(row.get('s'))
            if all(exists(x) for x in (day, lv, mv, sv)):
                out.setdefault(metric, {}).setdefault(sex, []).append(
                    [float(int(round(day))), round(lv, 6), round(mv, 5), round(sv, 6)]
                )
    for m in out.values():
        for sex in m:
            m[sex].sort(key = lambda x: x[0])
    return out

def parse_flynn_bp_dat(dat_path: str | Path) -> dict[str, dict[str, dict[str, list[int]]]]:
    """Parse AAP 2017 Flynn et al. whitespace-delimited BP table into age_y -> height_pct -> bp_pct -> [sbp, dbp]."""
    out: dict[str, dict[str, dict[str, list[int]]]] = {}
    lines = Path(dat_path).read_text(encoding = 'utf-8', errors = 'replace').splitlines()
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 16:
            continue
        age_y = str(int(parts[0]))
        bp_pct = str(int(parts[1]))
        sbps = [int(x) for x in parts[2:9]]
        dbps = [int(x) for x in parts[9:16]]
        age_map = out.setdefault(age_y, {})
        for hpct, sbp, dbp in zip(_FLYNN_HEIGHT_PCTS, sbps, dbps):
            age_map.setdefault(str(hpct), {})[bp_pct] = [sbp, dbp]
    return out

def parse_gemelli_bp_csv(csv_path: str | Path) -> list[list[float]]:
    """Parse Gemelli 1990 infant BP CSV into [[age_mo, sbp_mean, sbp_sd, dbp_mean, dbp_sd], ...]."""
    rows: list[list[float]] = []
    with Path(csv_path).open('r', encoding = 'utf-8', errors = 'replace', newline = '') as f:
        for row in csv.DictReader(f):
            mo = _fnum(row.get('age_mo'))
            sm, ss = _fnum(row.get('SBP_mean')), _fnum(row.get('SBP_sd'))
            dm, ds = _fnum(row.get('DBP_mean')), _fnum(row.get('DBP_sd'))
            if all(exists(x) for x in (mo, sm, ss, dm, ds)):
                rows.append([float(mo), float(sm), float(ss), float(dm), float(ds)])
    rows.sort(key = lambda x: x[0])
    return rows

def fetch_openfda_peds_labels(
    dest_path: str | Path | None = None,
    *,
    specs_path: str | Path = PEDS_SAFETY_SPECS_PATH,
    timeout: float = 20.,
) -> dict[str, dict[str, Any]]:
    """Fetch live FDA SPL pediatric labeling provenance (set_id, effective_time, pediatric_use/boxed_warning)."""
    specs_doc = load_kb(specs_path)
    drugs_spec = specs_doc.get('drugs') or {}
    fetched: dict[str, dict[str, Any]] = {}

    def _score_rec(rec: dict[str, Any], target_query: str) -> int:
        ofda = rec.get('openfda') or {}
        gnames = [str(g).strip().lower() for g in (ofda.get('generic_name') or ())]
        if not gnames:
            return -999
        wants_combo = ' and ' in target_query.lower()
        gn0 = gnames[0]
        is_combo = (len(gnames) > 1) or (' and ' in gn0) or (',' in gn0)
        if is_combo and not wants_combo:
            return -999
        score = 50
        if gn0 == target_query.lower():
            score += 60
        elif target_query.lower() in gn0:
            score += 40
        if rec.get('pediatric_use'):
            score += 35
        if rec.get('boxed_warning'):
            score += 20
        if rec.get('contraindications') or rec.get('do_not_use'):
            score += 15
        if rec.get('warnings'):
            score += 10
        routes = {str(r).upper() for r in (ofda.get('route') or ())}
        if routes & {'ORAL', 'INTRAVENOUS', 'INTRAMUSCULAR', 'SUBCUTANEOUS'}:
            score += 25
        return score

    for slug, sp in sorted(drugs_spec.items()):
        queries = sp.get('openfda_queries') or []
        if not queries:
            continue
        best_rec = None
        best_score = -999
        for q in queries:
            for extra_filt in ('+AND+_exists_:pediatric_use', '+AND+_exists_:warnings', ''):
                filt = f'openfda.generic_name:"{q}"{extra_filt}'
                enc = urllib.parse.quote(filt, safe = ':+"()')
                url = f'{OPENFDA_LABEL_API_URL}?search={enc}&limit=10'
                try:
                    raw = json.loads(_fetch_bytes(url, timeout = timeout).decode('utf-8'))
                    for rec in raw.get('results') or ():
                        sc = _score_rec(rec, q)
                        if sc > best_score:
                            best_score = sc
                            best_rec = rec
                    if best_score >= 120:
                        break
                except Exception:
                    continue
            if best_score >= 120:
                break
        if exists(best_rec) and best_score > 0:
            ofda = best_rec.get('openfda') or {}
            pu_txt = ' '.join(best_rec.get('pediatric_use') or best_rec.get('warnings') or ())[:400].strip()
            bw_txt = ' '.join(best_rec.get('boxed_warning') or best_rec.get('do_not_use') or ())[:300].strip()
            fetched[slug] = dict(
                slug = slug,
                set_id = best_rec.get('set_id', ''),
                effective_time = best_rec.get('effective_time', ''),
                generic_name = (ofda.get('generic_name') or [slug.upper()])[0],
                route = ofda.get('route') or [],
                pediatric_use_excerpt = pu_txt,
                boxed_warning_excerpt = bw_txt,
            )

    if exists(dest_path):
        out_p = Path(dest_path)
        out_p.parent.mkdir(parents = True, exist_ok = True)
        out_p.write_text(json.dumps(fetched, indent = 2), encoding = 'utf-8')
    return fetched

# compiler -> ExpertEngine bundle

def _rule(
    rid: str, salience: int, conds: Sequence[str | dict[str, Any]],
    asserts: Sequence[str] = (), alerts: Sequence[str] = (),
    *, any_conds: Sequence[str | dict[str, Any]] = (),
    outputs: Sequence[dict[str, Any]] = (),
    citation: str = KIDS_LIST_CITATION, quote: str = '',
) -> dict[str, Any]:
    out: dict[str, Any] = dict(
        id = rid,
        salience = salience,
        conditions = [dict(key = c, op = 'present') if isinstance(c, str) else c for c in conds],
        assert_facts = list(asserts),
        alerts = list(alerts),
        citation = citation,
        quote = quote,
    )
    if any_conds:
        out['any_conditions'] = [dict(key = c, op = 'present') if isinstance(c, str) else c for c in any_conds]
    if outputs:
        out['outputs'] = list(outputs)
    return out

def _cmp(key: str, op: str, val: float) -> dict[str, Any]:
    return dict(key = key, op = op, value = float(val))

def _not_present(key: str) -> dict[str, Any]:
    return dict(key = key, op = 'not_present')

def _compile_phoenix_sepsis_rules() -> list[dict[str, Any]]:
    """
    Declarative JAMA 2024 Phoenix Pediatric Sepsis & Septic Shock rules (Schlapbach / Sanchez-Pinto, JAMA 2024).
    Evaluates cleanly on partial labs with zero missing-variable failures, full incremental TMS retraction,
    and 1:1 Nim == PostgreSQL parity.
    """
    rules: list[dict[str, Any]] = []
    cite = PHOENIX_SEPSIS_CITATION

    # 1. Age-stratified Cardiovascular MAP points (age_months in [0, 216) = strictly <18y per JAMA 2024)
    # Exact JAMA 2024 / CU-DBMI-Peds/phoenix cutoffs: (band_name, lo_mo, hi_mo, hi_op, map_pt2_lt, map_pt1_lt)
    map_bands = (
        ('lt_1m', 0.0, 1.0, 'lt', 17.0, 31.0),
        ('1_11m', 1.0, 12.0, 'lt', 25.0, 39.0),
        ('12_23m', 12.0, 24.0, 'lt', 31.0, 44.0),
        ('24_59m', 24.0, 60.0, 'lt', 32.0, 45.0),
        ('60_143m', 60.0, 144.0, 'lt', 36.0, 49.0),
        ('144_215m', 144.0, 216.0, 'lt', 38.0, 52.0),
    )
    for bname, lo_mo, hi_mo, hi_op, lt2, lt1 in map_bands:
        age_conds = [_cmp('age_months', 'gte', lo_mo), _cmp('age_months', hi_op, hi_mo)]
        rules.append(_rule(
            f'PEDS_PHOENIX_MAP2_{bname}', 86,
            [*age_conds, _cmp('map', 'lt', lt2)],
            ['phoenix_cv_map:2', 'phoenix_cv_ge_1', 'phoenix_cv_ge_2', 'phoenix_organ_cv'],
            citation = cite,
            quote = f'Phoenix CV +2 pts: pediatric MAP < {int(lt2)} mmHg in age band {bname}.',
        ))
        rules.append(_rule(
            f'PEDS_PHOENIX_MAP1_{bname}', 86,
            [*age_conds, _cmp('map', 'gte', lt2), _cmp('map', 'lt', lt1)],
            ['phoenix_cv_map:1', 'phoenix_cv_ge_1', 'phoenix_organ_cv'],
            citation = cite,
            quote = f'Phoenix CV +1 pt: pediatric MAP {int(lt2)}-{int(lt1) - 1} mmHg in age band {bname}.',
        ))

    # 2. Cardiovascular Lactate & Vasoactive points (restricted strictly to pediatric age_months < 216)
    ped_gate = [_cmp('age_months', 'gte', 0.0), _cmp('age_months', 'lt', 216.0)]
    rules.extend([
        _rule(
            'PEDS_PHOENIX_LAC2', 86,
            [*ped_gate, _cmp('lactate', 'gte', 11.0)],
            ['phoenix_cv_lac:2', 'phoenix_cv_ge_1', 'phoenix_cv_ge_2', 'phoenix_organ_cv'],
            citation = cite, quote = 'Phoenix CV +2 pts: blood lactate >= 11.0 mmol/L.',
        ),
        _rule(
            'PEDS_PHOENIX_LAC1', 86,
            [*ped_gate, _cmp('lactate', 'gte', 5.0), _cmp('lactate', 'lt', 11.0)],
            ['phoenix_cv_lac:1', 'phoenix_cv_ge_1', 'phoenix_organ_cv'],
            citation = cite, quote = 'Phoenix CV +1 pt: blood lactate 5.0-10.9 mmol/L.',
        ),
        _rule(
            'PEDS_PHOENIX_VASO2', 86,
            [*ped_gate, _cmp('vasoactives', 'gte', 2.0)],
            ['phoenix_cv_vaso:2', 'phoenix_cv_ge_1', 'phoenix_cv_ge_2', 'phoenix_organ_cv'],
            citation = cite, quote = 'Phoenix CV +2 pts: >=2 systemic vasoactive infusions.',
        ),
        _rule(
            'PEDS_PHOENIX_VASO1', 86,
            [*ped_gate, _cmp('vasoactives', 'gte', 1.0), _cmp('vasoactives', 'lt', 2.0)],
            ['phoenix_cv_vaso:1', 'phoenix_cv_ge_1', 'phoenix_organ_cv'],
            citation = cite, quote = 'Phoenix CV +1 pt: 1 systemic vasoactive infusion.',
        ),
        _rule(
            'PEDS_PHOENIX_VASO1_FROM_INFUSION', 86,
            [*ped_gate],
            ['phoenix_cv_vaso:1', 'phoenix_cv_ge_1', 'phoenix_organ_cv'],
            any_conds = [
                'active_intervention:epinephrine_drip', 'active_intervention:epinephrine',
                'active_intervention:norepinephrine', 'active_intervention:dopamine',
                'active_intervention:dobutamine', 'active_intervention:milrinone',
                'active_intervention:vasopressin',
            ],
            citation = cite, quote = 'Phoenix CV +1 pt: active systemic vasoactive infusion (epinephrine/norepinephrine/dopamine/dobutamine/milrinone/vasopressin).',
        ),
        # Any two CV +1 sub-criteria sum to CV >= 2
        _rule('PEDS_PHOENIX_CV2_MAP_LAC', 84, ['phoenix_cv_map:1', 'phoenix_cv_lac:1'], ['phoenix_cv_ge_2'], citation = cite, quote = 'Phoenix CV >= 2 pts (age-adjusted hypotension + lactate >= 5).'),
        _rule('PEDS_PHOENIX_CV2_MAP_VASO', 84, ['phoenix_cv_map:1', 'phoenix_cv_vaso:1'], ['phoenix_cv_ge_2'], citation = cite, quote = 'Phoenix CV >= 2 pts (age-adjusted hypotension + vasoactive).'),
        _rule('PEDS_PHOENIX_CV2_LAC_VASO', 84, ['phoenix_cv_lac:1', 'phoenix_cv_vaso:1'], ['phoenix_cv_ge_2'], citation = cite, quote = 'Phoenix CV >= 2 pts (lactate >= 5 + vasoactive).'),
    ])

    # 3. Respiratory dysfunction (PaO2/FiO2 or SpO2/FiO2 [ONLY valid when SpO2 <= 97% per JAMA 2024] + support/IMV)
    rules.extend([
        _rule(
            'PEDS_PHOENIX_SPO2_INVALID_HIGH', 89,
            [*ped_gate, _cmp('spo2', 'gt', 97.0)],
            ['phoenix_spo2_invalid_high'],
            citation = cite, quote = 'JAMA 2024 Phoenix caveat: SpO2/FiO2 ratio is invalid when SpO2 > 97% (flat top of oxyhemoglobin curve).',
        ),
        _rule(
            'PEDS_PHOENIX_RESP_SUPPORT_FROM_IMV', 88,
            [*ped_gate], ['phoenix_resp_support'],
            any_conds = ['condition:imv', 'patient_state:imv', 'condition:respiratory_support', 'patient_state:respiratory_support', 'active_intervention:cpap_o2', 'active_intervention:mechanical_ventilation'],
            citation = cite, quote = 'Patient receiving respiratory support (IMV or noninvasive/oxygen support).',
        ),
        _rule(
            'PEDS_PHOENIX_RESP_IMV_FLAG', 88,
            [*ped_gate], ['phoenix_imv'],
            any_conds = ['condition:imv', 'patient_state:imv', 'active_intervention:mechanical_ventilation'],
            citation = cite, quote = 'Patient receiving invasive mechanical ventilation (IMV).',
        ),
        _rule(
            'PEDS_PHOENIX_RESP1_PF', 86,
            ['phoenix_resp_support', _cmp('pf_ratio', 'lt', 400.0)],
            ['phoenix_resp_ge_1', 'phoenix_organ_resp'],
            citation = cite, quote = 'Phoenix Respiratory >= 1 pt: PaO2/FiO2 < 400 on respiratory support.',
        ),
        _rule(
            'PEDS_PHOENIX_RESP1_SF', 86,
            ['phoenix_resp_support', _cmp('sf_ratio', 'lt', 292.0), _not_present('phoenix_spo2_invalid_high')],
            ['phoenix_resp_ge_1', 'phoenix_organ_resp'],
            citation = cite, quote = 'Phoenix Respiratory >= 1 pt: SpO2/FiO2 < 292 (with SpO2 <= 97%) on respiratory support.',
        ),
        _rule(
            'PEDS_PHOENIX_RESP2_PF', 85,
            ['phoenix_imv', _cmp('pf_ratio', 'lt', 200.0)],
            ['phoenix_resp_ge_1', 'phoenix_resp_ge_2', 'phoenix_organ_resp'],
            citation = cite, quote = 'Phoenix Respiratory >= 2 pts: PaO2/FiO2 < 200 on IMV.',
        ),
        _rule(
            'PEDS_PHOENIX_RESP2_SF', 85,
            ['phoenix_imv', _cmp('sf_ratio', 'lt', 220.0), _not_present('phoenix_spo2_invalid_high')],
            ['phoenix_resp_ge_1', 'phoenix_resp_ge_2', 'phoenix_organ_resp'],
            citation = cite, quote = 'Phoenix Respiratory >= 2 pts: SpO2/FiO2 < 220 (with SpO2 <= 97%) on IMV.',
        ),
        _rule(
            'PEDS_PHOENIX_RESP3_PF', 85,
            ['phoenix_imv', _cmp('pf_ratio', 'lt', 100.0)],
            ['phoenix_resp_ge_1', 'phoenix_resp_ge_2', 'phoenix_resp_ge_3', 'phoenix_organ_resp'],
            citation = cite, quote = 'Phoenix Respiratory 3 pts: PaO2/FiO2 < 100 on IMV.',
        ),
        _rule(
            'PEDS_PHOENIX_RESP3_SF', 85,
            ['phoenix_imv', _cmp('sf_ratio', 'lt', 148.0), _not_present('phoenix_spo2_invalid_high')],
            ['phoenix_resp_ge_1', 'phoenix_resp_ge_2', 'phoenix_resp_ge_3', 'phoenix_organ_resp'],
            citation = cite, quote = 'Phoenix Respiratory 3 pts: SpO2/FiO2 < 148 (with SpO2 <= 97%) on IMV.',
        ),
    ])

    # 4. Coagulation dysfunction (0-2 pts: PLT<100, INR>1.3, D-dimer>2, Fibrinogen<100)
    coag_items = (
        ('plt', _cmp('platelets', 'lt', 100.0), 'platelets < 100 x10^3/uL'),
        ('inr', _cmp('inr', 'gt', 1.3), 'INR > 1.3'),
        ('ddimer', _cmp('d_dimer', 'gt', 2.0), 'D-dimer > 2 mg/L FEU'),
        ('fib', _cmp('fibrinogen', 'lt', 100.0), 'fibrinogen < 100 mg/dL'),
    )
    for cname, cond, desc in coag_items:
        rules.append(_rule(
            f'PEDS_PHOENIX_COAG1_{cname}', 86,
            [*ped_gate, cond],
            [f'phoenix_coag_hit:{cname}', 'phoenix_coag_ge_1', 'phoenix_organ_coag'],
            citation = cite, quote = f'Phoenix Coagulation +1 pt: {desc}.',
        ))
    cnames = [c[0] for c in coag_items]
    for i in range(len(cnames)):
        for j in range(i + 1, len(cnames)):
            rules.append(_rule(
                f'PEDS_PHOENIX_COAG2_{cnames[i]}_{cnames[j]}', 84,
                [f'phoenix_coag_hit:{cnames[i]}', f'phoenix_coag_hit:{cnames[j]}'],
                ['phoenix_coag_ge_2'],
                citation = cite, quote = f'Phoenix Coagulation 2 pts (max): {cnames[i]} + {cnames[j]}.',
            ))

    # 5. Neurologic dysfunction (GCS <= 10 -> 1 pt; bilaterally fixed pupils -> 2 pts)
    rules.extend([
        _rule(
            'PEDS_PHOENIX_NEURO1_GCS', 86,
            [*ped_gate, _cmp('gcs', 'lte', 10.0)],
            ['phoenix_neuro_ge_1', 'phoenix_organ_neuro'],
            citation = cite, quote = 'Phoenix Neurologic +1 pt: GCS <= 10.',
        ),
        _rule(
            'PEDS_PHOENIX_NEURO2_PUPILS', 86,
            [*ped_gate],
            ['phoenix_neuro_ge_1', 'phoenix_neuro_ge_2', 'phoenix_organ_neuro'],
            any_conds = ['condition:fixed_pupils', 'patient_state:fixed_pupils'],
            citation = cite, quote = 'Phoenix Neurologic 2 pts: bilaterally fixed pupils.',
        ),
    ])

    # 6. Phoenix Pediatric Sepsis (total >= 2 pts) & Septic Shock (sepsis + CV >= 1)
    # Require suspected/confirmed infection context (or septic presentation) so non-infectious hypoxia/trauma doesn't falsely fire sepsis
    infection_any = [
        'finding:suspected_infection', 'condition:suspected_infection', 'condition:sepsis',
        'condition:neonatal_sepsis', 'condition:bacteremia', 'condition:meningitis',
        'condition:pneumonia', 'patient_state:suspected_infection',
    ]
    rules.append(_rule(
        'PEDS_PHOENIX_INFECTION_CTX', 87,
        ped_gate, ['phoenix_infection_context'],
        any_conds = infection_any,
        citation = cite, quote = 'Suspected or confirmed pediatric infection prerequisite for Phoenix Sepsis Criteria.',
    ))

    # Single organ >= 2 points -> Phoenix Sepsis
    for organ in ('cv', 'resp', 'coag', 'neuro'):
        rules.append(_rule(
            f'PEDS_PHOENIX_SEPSIS_SINGLE_{organ}', 75,
            ['phoenix_infection_context', f'phoenix_{organ}_ge_2'],
            ['peds:phoenix_sepsis'],
            ['peds_alert:phoenix_sepsis:criteria_met:score_gte_2'],
            citation = cite,
            quote = f'Phoenix Pediatric Sepsis criteria met (>=2 pts via {organ} organ dysfunction with suspected infection).',
        ))

    # Any 2 distinct organs >= 1 point -> Phoenix Sepsis
    organs = ('cv', 'resp', 'coag', 'neuro')
    for i in range(len(organs)):
        for j in range(i + 1, len(organs)):
            o1, o2 = organs[i], organs[j]
            rules.append(_rule(
                f'PEDS_PHOENIX_SEPSIS_PAIR_{o1}_{o2}', 75,
                ['phoenix_infection_context', f'phoenix_organ_{o1}', f'phoenix_organ_{o2}'],
                ['peds:phoenix_sepsis'],
                ['peds_alert:phoenix_sepsis:criteria_met:score_gte_2'],
                citation = cite,
                quote = f'Phoenix Pediatric Sepsis criteria met (>=2 pts across {o1} + {o2} organ systems with suspected infection).',
            ))

    # Phoenix Septic Shock = Phoenix Sepsis + Cardiovascular >= 1 pt
    rules.append(_rule(
        'PEDS_PHOENIX_SEPTIC_SHOCK', 72,
        ['peds:phoenix_sepsis', 'phoenix_cv_ge_1'],
        ['peds:phoenix_septic_shock'],
        ['peds_alert:phoenix_septic_shock:criteria_met:cv_dysfunction'],
        outputs = [dict(name = 'phoenix_status', value = 'PHOENIX_PEDIATRIC_SEPTIC_SHOCK')],
        citation = cite,
        quote = 'Phoenix Pediatric Septic Shock: Phoenix Sepsis (>=2 pts) plus >=1 cardiovascular point (age-adjusted hypotension, lactate >=5, or vasoactive infusion).',
    ))

    # 7. Phoenix-8 age-stratified Pediatric Renal dysfunction alert
    #    Term neonates (<1m, NOT preterm) use JAMA 2024 Phoenix-8 SCr >= 0.8 mg/dL;
    #    Preterm neonates (<37w GA) use gestational-age-stratified modified neonatal KDIGO thresholds
    #    so physiologic maternal-transfer SCr (0.8-1.1 mg/dL in <32w preterm) is NOT falsely flagged as AKI.
    renal_bands = (
        ('lt_1m', 0.0, 1.0, 'lt', 0.8, True),
        ('1_11m', 1.0, 12.0, 'lt', 0.3, False),
        ('12_23m', 12.0, 24.0, 'lt', 0.4, False),
        ('24_59m', 24.0, 60.0, 'lt', 0.6, False),
        ('60_143m', 60.0, 144.0, 'lt', 0.7, False),
        ('144_215m', 144.0, 216.0, 'lt', 1.0, False),
    )
    for bname, lo_mo, hi_mo, hi_op, cr_thr, exclude_preterm in renal_bands:
        conds: list[str | dict[str, Any]] = [
            _cmp('age_months', 'gte', lo_mo), _cmp('age_months', hi_op, hi_mo),
            _cmp('serum_creatinine', 'gte', cr_thr),
        ]
        if exclude_preterm:
            conds.append(_not_present('peds_stage:preterm'))
        rules.append(_rule(
            f'PEDS_PHOENIX8_RENAL_{bname}', 80,
            conds,
            ['peds:phoenix8_renal_dysfunction'],
            [f'peds_alert:phoenix8_renal:aki_dysfunction:scr_gte_{str(cr_thr).replace(".", "_")}'],
            citation = cite,
            quote = f'Phoenix-8 Renal dysfunction in pediatric age band {bname}: SCr >= {cr_thr} mg/dL.',
        ))

    # Gestational-age-adjusted preterm neonatal (<1m) renal dysfunction thresholds
    preterm_renal_bands = (
        ('extremely_preterm_lt_28w', 'peds_preterm:extremely_preterm', 1.5),
        ('very_preterm_28_31w', 'peds_preterm:very_preterm', 1.2),
        ('moderate_late_preterm_32_36w', 'peds_preterm:moderate_late_preterm', 1.0),
    )
    for bname, stage_fact, cr_thr in preterm_renal_bands:
        rules.append(_rule(
            f'PEDS_PRETERM_RENAL_{bname}', 80,
            [_cmp('age_months', 'gte', 0.0), _cmp('age_months', 'lt', 1.0), stage_fact, _cmp('serum_creatinine', 'gte', cr_thr)],
            ['peds:preterm_renal_dysfunction', 'peds:phoenix8_renal_dysfunction'],
            [f'peds_alert:preterm_renal:aki_dysfunction:{bname}_scr_gte_{str(cr_thr).replace(".", "_")}'],
            citation = PRETERM_AKI_CITATION,
            quote = f'Preterm neonatal AKI ({bname}): SCr >= {cr_thr} mg/dL exceeds GA-adjusted neonatal threshold (Jetton/KDIGO modified).',
        ))

    # Preterm <34w gentamicin extended-interval dosing caution
    rules.append(_rule(
        'PEDS_CAUTION_PRETERM_GENTAMICIN_INTERVAL', 62,
        ['peds_med:gentamicin', 'peds_stage:preterm', _cmp('birth_gestational_age_weeks', 'lt', 34.0), _cmp('age_days', 'lte', 28.0)],
        ['peds_caution_hit:gentamicin:preterm_extended_interval'],
        ['peds_caution:gentamicin:preterm_extended_interval:ga_lt_34w'],
        citation = 'AAP Red Book / NeoFax Preterm Aminoglycoside Dosing',
        quote = 'Preterm neonates (<34w GA) have markedly reduced GFR; extend gentamicin interval to q36-48h with TDM trough <1 mcg/mL.',
    ))

    return rules

def compile_peds_kb(
    data: PedsReferenceData,
    *,
    ndc_data: OpenFDANDCData | None = None,
) -> dict[str, Any]:
    specs = data.safety_specs or {}
    drugs_spec: dict[str, dict[str, Any]] = specs.get('drugs') or {}

    reactive_rules: list[dict[str, Any]] = []
    kb_facts: list[dict[str, Any]] = []

    # 1. Polymorphic drug & condition normalization rules
    reactive_rules.extend([
        _rule('PEDS_NORM_DRUG', 96, ['drug:{d}'], ['peds_med:{d}'], quote = 'Normalize ordered drug for pediatric safety screening.'),
        _rule('PEDS_NORM_ACTIVE', 96, ['active_intervention:{d}'], ['peds_med:{d}'], quote = 'Normalize active intervention for pediatric safety screening.'),
        _rule('PEDS_NORM_REGIMEN', 96, ['therapy.regimen:{d}'], ['peds_med:{d}'], quote = 'Normalize candidate regimen for pediatric safety screening.'),
        _rule('PEDS_NORM_HOME', 96, ['home_med:{d}'], ['peds_med:{d}'], quote = 'Normalize home medication for pediatric safety screening.'),
        _rule('PEDS_NORM_COMED', 96, ['co_med:{d}'], ['peds_med:{d}'], quote = 'Normalize co-medication for pediatric safety screening.'),
        _rule('PEDS_NORM_CHRONIC_TO_COND', 96, ['chronic:{c}'], ['condition:{c}'], quote = 'Bridge chronic comorbidity tag into pediatric condition namespace.'),
        _rule('PEDS_NORM_STATE_TO_COND', 96, ['patient_state:{c}'], ['condition:{c}'], quote = 'Bridge patient_state tag into pediatric condition namespace.'),
        _rule('PEDS_NORM_FINDING_TO_COND', 96, ['finding:{c}'], ['condition:{c}'], quote = 'Bridge confirmed HypothesisEngine finding into pediatric condition namespace.'),
        _rule('PEDS_NORM_HYP_TO_COND', 96, ['hypothesis:{c}'], ['condition:{c}'], quote = 'Bridge concluded HypothesisEngine diagnosis into pediatric condition namespace.'),
    ])

    # 2. Multi-drug regimen component expansion -> peds_med + cross-KB drug facts (AMR/MED-RT/Organ/CPIC/PK)
    for reg_slug, comps in sorted(PEDS_REGIMEN_COMPONENTS.items()):
        asserts: list[str] = []
        for comp in comps:
            for pfx in ('peds_med', 'peds_drug', 'drug', 'amr_drug', 'medrt_drug', 'organ_drug', 'cpic_drug', 'pk_drug'):
                asserts.append(f'{pfx}:{comp}')
        reactive_rules.append(_rule(
            f'PEDS_REGIMEN_EXPAND_{reg_slug}', 95,
            [], asserts,
            any_conds = [f'therapy.regimen:{reg_slug}', f'drug:{reg_slug}', f'active_intervention:{reg_slug}'],
            citation = KIDS_LIST_CITATION,
            quote = f'Expand multi-drug pediatric regimen {reg_slug} into constituent ingredients ({", ".join(comps)}) for cross-KB safety & AMR screening.',
        ))

    # 3. Brand-name -> canonical ingredient bridge rules (explicit pediatric brands + openFDA NDC)
    peds_drug_set = set(drugs_spec.keys()) | set((specs.get('weight_dosing') or {}).keys())
    for dslug, dspec in sorted(drugs_spec.items()):
        for brand in dspec.get('brands') or ():
            bslug = slugify_label(brand)
            if not bslug or bslug == dslug:
                continue
            reactive_rules.append(_rule(
                f'PEDS_BRAND_{bslug}_TO_{dslug}', 95,
                [], [f'peds_med:{dslug}', f'drug:{dslug}'],
                any_conds = [f'peds_med:{bslug}', f'drug:{bslug}', f'home_med:{bslug}', f'active_intervention:{bslug}'],
                citation = 'FDA NDC Brand-to-Ingredient Pediatric Safety Bridge',
                quote = f'Resolve pediatric brand/alias {brand} -> {dslug}.',
            ))

    if exists(ndc_data):
        brand_rules, _ = compile_brand_bridge_rules(
            ndc_data.brand_to_ingredients,
            peds_drug_set,
            version = ndc_data.version,
            brand_display = ndc_data.brand_display,
        )
        seen_ids = {r['id'] for r in reactive_rules}
        for br in brand_rules:
            br = copy.deepcopy(br)
            br['id'] = f"PEDS_{br['id']}"
            if br['id'] not in seen_ids:
                seen_ids.add(br['id'])
                reactive_rules.append(br)

    # 4. Age-gated pediatric medication & excipient safety rules (PPA KIDs List + OpenFDA Pediatric SPL)
    for dslug, dspec in sorted(drugs_spec.items()):
        fda_rec = data.openfda_peds_labels.get(dslug) or {}
        fda_tag = f" [FDA SPL set_id={fda_rec['set_id']} eff={fda_rec['effective_time']}]" if fda_rec.get('set_id') else ''

        if dspec.get('kids_list_2020_2025'):
            rec_kind = 'avoid' if any(r.get('severity') == 'avoid' for r in (dspec.get('rules') or ())) else 'caution'
            kb_facts.append(dict(
                key = f'kids_list_entry:{dslug}:{rec_kind}',
                value = 'excipient' if dspec.get('excipient') else 'drug',
                citation = KIDS_LIST_CITATION + fda_tag,
                quote = (dspec.get('rules') or [{}])[0].get('quote', ''),
            ))

        for rspec in dspec.get('rules') or ():
            sev = str(rspec.get('severity', 'avoid')).strip().lower()
            alert_pfx = 'peds_avoid' if sev == 'avoid' else 'peds_caution'
            hazard = slugify_label(rspec['hazard'])
            gate = slugify_label(rspec['gate'])
            rid = f"PEDS_{sev.upper()}_{dslug}__{slugify_label(rspec['id_suffix'])}"

            conds: list[str | dict[str, Any]] = [f'peds_med:{dslug}']
            if exists(rspec.get('max_age_days')):
                conds.append(_cmp('age_days', 'lte', float(rspec['max_age_days'])))
            if exists(rspec.get('max_age_days_lt')):
                conds.append(_cmp('age_days', 'lt', float(rspec['max_age_days_lt'])))
            if exists(rspec.get('min_age_days_gte')):
                conds.append(_cmp('age_days', 'gte', float(rspec['min_age_days_gte'])))
            if exists(rspec.get('max_age_months_lt')):
                conds.append(_cmp('age_months', 'lt', float(rspec['max_age_months_lt'])))
            if exists(rspec.get('max_age_months')):
                conds.append(_cmp('age_months', 'lte', float(rspec['max_age_months'])))
            if exists(rspec.get('min_age_months_gte')):
                conds.append(_cmp('age_months', 'gte', float(rspec['min_age_months_gte'])))
            if exists(rspec.get('max_age_years_lt')):
                conds.append(_cmp('age_years', 'lt', float(rspec['max_age_years_lt'])))
            if exists(rspec.get('max_age_years')):
                conds.append(_cmp('age_years', 'lte', float(rspec['max_age_years'])))
            if exists(rspec.get('min_age_years_gte')):
                conds.append(_cmp('age_years', 'gte', float(rspec['min_age_years_gte'])))

            for req_c in rspec.get('require_context') or ():
                conds.append(str(req_c))
            for exc in rspec.get('exclude_conditions') or ():
                exc_slug = slugify_label(exc)
                conds.append(_not_present(f'condition:{exc_slug}'))

            any_ctx = [str(c) for c in (rspec.get('any_context') or ())]
            alert_str = f'{alert_pfx}:{dslug}:{hazard}:{gate}'
            cite_full = str(rspec.get('citation') or KIDS_LIST_CITATION) + fda_tag

            reactive_rules.append(_rule(
                rid,
                68 if sev == 'avoid' else 60,
                conds,
                asserts = [f'{alert_pfx}_hit:{dslug}:{hazard}'],
                alerts = [alert_str],
                any_conds = any_ctx,
                citation = cite_full,
                quote = str(rspec.get('quote') or ''),
            ))

    # 5. Declarative JAMA 2024 Phoenix Pediatric Sepsis & Septic Shock rules
    reactive_rules.extend(_compile_phoenix_sepsis_rules())

    # 6. Static polymorphic reference facts for AAP 2017 Flynn Pediatric BP 90th & 95th percentiles
    #    Queryable directly via SQL in PostgreSQL `r_kb_facts`!
    for sex, age_map in sorted(data.flynn_bp.items()):
        for age_y, h_map in sorted(age_map.items(), key = lambda kv: int(kv[0])):
            for hpct, bp_map in sorted(h_map.items(), key = lambda kv: int(kv[0])):
                for p_lbl in ('90', '95'):
                    if p_lbl in bp_map:
                        sbp_v, dbp_v = bp_map[p_lbl]
                        kb_facts.append(dict(
                            key = f'peds_bp_p{p_lbl}:{sex}:age_{age_y}:h{hpct}',
                            value = f'{sbp_v}/{dbp_v}',
                            citation = FLYNN_BP_CITATION,
                            quote = f'AAP 2017 {p_lbl}th percentile BP for {sex} age {age_y}y at height {hpct}th pct: {sbp_v}/{dbp_v} mmHg.',
                        ))

    # 7. MYCIN Backward Pediatric Therapy Ladders (for closed-loop safety backtracking)
    backward_kb = dict(
        name = 'Pediatric Empiric Pharmacotherapy Selection Ladders',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'neonatal_sepsis', kind = 'bool'),
            dict(context = 'patient', name = 'peds_analgesia', kind = 'bool'),
            dict(context = 'patient', name = 'peds_antiemetic', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Neonatal/Pediatric sepsis empiric ladder (starts with unsafe adult-reflex ceftriaxone so safety_backtrack catches & pivots!)
            dict(
                id = 'PEDS_SEPSIS_AMP_CEFTRIAXONE', cf = 0.92,
                premises = [dict(context = 'patient', param = 'neonatal_sepsis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ampicillin_plus_ceftriaxone')],
                citation = 'Pediatric Empiric Sepsis/Meningitis Candidate (>28d only; must be vetoed in neonates <=28d)',
                quote = 'Ampicillin + ceftriaxone provides GBS/Listeria/Gram-negative coverage in older infants (>28d) but is CONTRAINDICATED in neonates <=28d.',
            ),
            dict(
                id = 'PEDS_SEPSIS_AMP_CEFOTAXIME', cf = 0.88,
                premises = [dict(context = 'patient', param = 'neonatal_sepsis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ampicillin_plus_cefotaxime')],
                citation = 'AAP Red Book Neonatal Late-Onset Sepsis & Meningitis Guideline',
                quote = 'Ampicillin + cefotaxime is a preferred safe neonatal (<=28d) empiric sepsis/meningitis regimen without bilirubin displacement or Ca precipitation.',
            ),
            dict(
                id = 'PEDS_SEPSIS_AMP_GENTAMICIN', cf = 0.84,
                premises = [dict(context = 'patient', param = 'neonatal_sepsis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ampicillin_plus_gentamicin')],
                citation = 'AAP Red Book Neonatal Sepsis Guideline',
                quote = 'Ampicillin + gentamicin is first-line empiric therapy for neonatal sepsis without meningitis (adjust/avoid in severe AKI).',
            ),
            dict(
                id = 'PEDS_SEPSIS_AMP_CEFTAZIDIME', cf = 0.80,
                premises = [dict(context = 'patient', param = 'neonatal_sepsis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ampicillin_plus_ceftazidime')],
                citation = 'AAP Red Book Neonatal Sepsis & Meningitis Alternative',
                quote = 'Ampicillin + ceftazidime is an accepted neonatal meningitis alternative when cefotaxime is unavailable.',
            ),
            dict(
                id = 'PEDS_SEPSIS_MEROPENEM', cf = 0.72,
                premises = [dict(context = 'patient', param = 'neonatal_sepsis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'meropenem')],
                citation = 'AAP Red Book / FDA Meropenem Pediatric SPL (ESBL / AmpC / Refractory Meningitis)',
                quote = 'Meropenem provides broad Gram-negative/ESBL/AmpC CNS coverage in complicated or MDR neonatal sepsis/meningitis.',
            ),
            # Pediatric analgesia/antipyretic ladder
            dict(
                id = 'PEDS_ANALG_CODEINE', cf = 0.92,
                premises = [dict(context = 'patient', param = 'peds_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'codeine')],
                citation = 'Legacy Opioid Analgesic Candidate (Vetoed <12y / Post-T&A / CYP2D6 UM)',
                quote = 'Codeine is contraindicated in children <12y and post-tonsillectomy/adenoidectomy <18y.',
            ),
            dict(
                id = 'PEDS_ANALG_TRAMADOL', cf = 0.88,
                premises = [dict(context = 'patient', param = 'peds_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'tramadol')],
                citation = 'Legacy Weak Opioid Candidate (Vetoed <12y / Post-T&A / CYP2D6 UM)',
                quote = 'Tramadol is contraindicated in children <12y and post-tonsillectomy/adenoidectomy <18y.',
            ),
            dict(
                id = 'PEDS_ANALG_ASPIRIN', cf = 0.84,
                premises = [dict(context = 'patient', param = 'peds_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'aspirin')],
                citation = 'Salicylate Antipyretic/Analgesic (Vetoed in viral/febrile illness <18y; Kawasaki exception)',
                quote = 'Aspirin is avoided in children/adolescents with viral/febrile illness due to Reye syndrome.',
            ),
            dict(
                id = 'PEDS_ANALG_IBUPROFEN', cf = 0.80,
                premises = [dict(context = 'patient', param = 'peds_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ibuprofen')],
                citation = 'AAP Pediatric Fever/Analgesia Guideline (>=6 months, preserved renal function)',
                quote = 'Ibuprofen 10 mg/kg/dose q6-8h is safe in children >=6 months without AKI/dehydration/CKD.',
            ),
            dict(
                id = 'PEDS_ANALG_ACETAMINOPHEN', cf = 0.76,
                premises = [dict(context = 'patient', param = 'peds_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'acetaminophen')],
                citation = 'AAP Pediatric Fever/Analgesia Guideline (First-line safe across ages when liver intact)',
                quote = 'Acetaminophen 10-15 mg/kg/dose (max 75 mg/kg/day up to 4 g/day) is first-line antipyretic/analgesic in infants <6m and CKD.',
            ),
            # Pediatric antiemetic ladder
            dict(
                id = 'PEDS_ANTIEM_PROMETHAZINE', cf = 0.90,
                premises = [dict(context = 'patient', param = 'peds_antiemetic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'promethazine')],
                citation = 'Legacy Antiemetic Candidate (FDA Boxed Warning Contraindicated <2y)',
                quote = 'Promethazine is contraindicated in children <2y due to fatal respiratory depression.',
            ),
            dict(
                id = 'PEDS_ANTIEM_METOCLOPRAMIDE', cf = 0.84,
                premises = [dict(context = 'patient', param = 'peds_antiemetic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'metoclopramide')],
                citation = 'Prokinetic Antiemetic Candidate (Avoid <1y due to EPS & methemoglobinemia)',
                quote = 'Metoclopramide is avoided in infants <1y due to acute dystonic EPS and methemoglobinemia.',
            ),
            dict(
                id = 'PEDS_ANTIEM_ONDANSETRON', cf = 0.78,
                premises = [dict(context = 'patient', param = 'peds_antiemetic', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ondansetron')],
                citation = 'AAP / Pediatric Emergency Medicine Gastroenteritis Guideline',
                quote = 'Ondansetron 0.15 mg/kg (max 4 mg) is first-line pediatric antiemetic (watch QTc prolongation).',
            ),
        ],
    )

    # 8. INTERNIST-1 Pediatric Acute Syndromic Differential
    hyp_findings = [
        dict(id = 'temp_instability', name = 'Temperature instability / hypothermia or fever in neonate', category = 'neonatal', import_level = 4, cost = 1),
        dict(id = 'poor_feeding', name = 'Poor feeding / lethargy in infant', category = 'neonatal', import_level = 3, cost = 1),
        dict(id = 'neonatal_jaundice', name = 'Neonatal hyperbilirubinemia / jaundice', category = 'neonatal', import_level = 3, cost = 1),
        dict(id = 'suspected_infection', name = 'Suspected bacterial infection / positive SIRS', category = 'infectious', import_level = 3, cost = 1),
        dict(id = 'prolonged_fever_5d', name = 'Fever >= 5 days', category = 'inflammatory', import_level = 4, cost = 1),
        dict(id = 'bilateral_conjunctivitis', name = 'Bilateral non-exudative conjunctival injection', category = 'inflammatory', import_level = 4, cost = 1),
        dict(id = 'strawberry_tongue', name = 'Oral mucosal erythema / strawberry tongue / cracked lips', category = 'inflammatory', import_level = 4, cost = 1),
        dict(id = 'polymorphous_rash', name = 'Polymorphous maculopapular rash', category = 'inflammatory', import_level = 3, cost = 1),
        dict(id = 'extremity_edema_erythema', name = 'Erythema/edema of hands and feet', category = 'inflammatory', import_level = 4, cost = 1),
        dict(id = 'cervical_lymphadenopathy', name = 'Unilateral cervical lymphadenopathy >= 1.5 cm', category = 'inflammatory', import_level = 3, cost = 1),
        dict(id = 'projectile_nonbilious_emesis', name = 'Projectile non-bilious postprandial vomiting (2-8 weeks)', category = 'gi', import_level = 5, cost = 1),
        dict(id = 'olive_epigastric_mass', name = 'Palpable olive-shaped epigastric mass', category = 'gi', import_level = 5, cost = 1),
        dict(id = 'hypochloremic_metabolic_alkalosis', name = 'Hypochloremic hypokalemic metabolic alkalosis', category = 'gi', import_level = 4, cost = 2),
        dict(id = 'currant_jelly_stool', name = 'Currant-jelly bloody mucoid stool', category = 'gi', import_level = 5, cost = 1),
        dict(id = 'intermittent_severe_abdominal_pain', name = 'Intermittent colicky abdominal pain with legs drawn up', category = 'gi', import_level = 4, cost = 1),
        dict(id = 'target_sign_us', name = 'Target/doughnut sign on abdominal ultrasound', category = 'gi', import_level = 5, cost = 3),
        dict(id = 'viral_prodrome', name = 'Recent viral illness (influenza / varicella)', category = 'toxic', import_level = 2, cost = 1),
        dict(id = 'aspirin_exposure', name = 'Recent aspirin / salicylate exposure', category = 'toxic', import_level = 4, cost = 1),
        dict(id = 'acute_encephalopathy_vomiting', name = 'Intractable vomiting with acute encephalopathy', category = 'neuro', import_level = 5, cost = 1),
        dict(id = 'hyperammonemia_transaminitis', name = 'Marked hyperammonemia and transaminitis without jaundice', category = 'hepatic', import_level = 5, cost = 2),
    ]
    hyp_profiles = [
        dict(
            id = 'neonatal_late_onset_sepsis', name = 'Neonatal Late-Onset Sepsis (7-28d)', category = 'pediatric_infectious', critical = True,
            profile = [
                dict(finding_id = 'temp_instability', evoking = 4, frequency = 4),
                dict(finding_id = 'poor_feeding', evoking = 3, frequency = 5),
                dict(finding_id = 'suspected_infection', evoking = 4, frequency = 5),
                dict(finding_id = 'neonatal_jaundice', evoking = 2, frequency = 3),
            ],
        ),
        dict(
            id = 'kawasaki_disease', name = 'Kawasaki Disease (Mucocutaneous Lymph Node Syndrome)', category = 'pediatric_rheum_cardio', critical = True,
            profile = [
                dict(finding_id = 'prolonged_fever_5d', evoking = 4, frequency = 5),
                dict(finding_id = 'bilateral_conjunctivitis', evoking = 4, frequency = 4),
                dict(finding_id = 'strawberry_tongue', evoking = 5, frequency = 4),
                dict(finding_id = 'polymorphous_rash', evoking = 3, frequency = 4),
                dict(finding_id = 'extremity_edema_erythema', evoking = 4, frequency = 4),
                dict(finding_id = 'cervical_lymphadenopathy', evoking = 3, frequency = 3),
            ],
        ),
        dict(
            id = 'infantile_hypertrophic_pyloric_stenosis', name = 'Infantile Hypertrophic Pyloric Stenosis (IHPS)', category = 'pediatric_gi', critical = True,
            profile = [
                dict(finding_id = 'projectile_nonbilious_emesis', evoking = 5, frequency = 5),
                dict(finding_id = 'olive_epigastric_mass', evoking = 5, frequency = 3),
                dict(finding_id = 'hypochloremic_metabolic_alkalosis', evoking = 4, frequency = 4),
                dict(finding_id = 'poor_feeding', evoking = 1, frequency = 2),
            ],
        ),
        dict(
            id = 'intussusception', name = 'Ileocolic Intussusception', category = 'pediatric_gi', critical = True,
            profile = [
                dict(finding_id = 'intermittent_severe_abdominal_pain', evoking = 4, frequency = 5),
                dict(finding_id = 'currant_jelly_stool', evoking = 5, frequency = 3),
                dict(finding_id = 'target_sign_us', evoking = 5, frequency = 5),
                dict(finding_id = 'poor_feeding', evoking = 2, frequency = 3),
            ],
        ),
        dict(
            id = 'reye_syndrome', name = 'Reye Syndrome (Salicylate-Associated Hepatic Encephalopathy)', category = 'pediatric_toxic', critical = True,
            profile = [
                dict(finding_id = 'viral_prodrome', evoking = 2, frequency = 5),
                dict(finding_id = 'aspirin_exposure', evoking = 4, frequency = 5),
                dict(finding_id = 'acute_encephalopathy_vomiting', evoking = 4, frequency = 5),
                dict(finding_id = 'hyperammonemia_transaminitis', evoking = 5, frequency = 5),
            ],
        ),
    ]

    return dict(
        name = 'Pediatric Clinical Safety, Growth/BP Norms & Phoenix Sepsis KB',
        version = data.version,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Pediatric Acute Syndromic Differential',
            version = data.version,
            findings = hyp_findings,
            hypotheses = hyp_profiles,
            rules = [],
        ),
        reactive = dict(
            binds = [],
            facts = kb_facts,
            rules = reactive_rules,
        ),
        provenance = dict(
            sources = dict(
                who_growth = WHO_GROWTH_CITATION,
                cdc_growth = CDC_GROWTH_CITATION,
                fenton_preterm_growth = FENTON_GROWTH_CITATION,
                preterm_aki = PRETERM_AKI_CITATION,
                obesity_dosing = OBESITY_DOSING_CITATION,
                aap_flynn_bp = FLYNN_BP_CITATION,
                gemelli_infant_bp = GEMELLI_BP_CITATION,
                phoenix_sepsis = PHOENIX_SEPSIS_CITATION,
                kids_list_fda = KIDS_LIST_CITATION,
            ),
            urls = dict(
                who_lms = {f'{m}_{s}': u for (m, s), u in WHO_LMS_URLS.items()},
                cdc_lms = CDC_LMS_URLS,
                fenton_lms = FENTON_LMS_URL,
                flynn_bp = FLYNN_BP_URLS,
                gemelli_bp = GEMELLI_BP_URLS,
                phoenix_py = PHOENIX_PY_URL,
                openfda_label_api = OPENFDA_LABEL_API_URL,
            ),
            stats = data.stats(),
            who_lms = data.who_lms,
            cdc_lms = data.cdc_lms,
            fenton_lms = data.fenton_lms,
            flynn_bp = data.flynn_bp,
            gemelli_bp = data.gemelli_bp,
            openfda_peds_labels = data.openfda_peds_labels,
            weight_dosing = copy.deepcopy(specs.get('weight_dosing') or {}),
        ),
    )

# build / load / compose / attach API

_PEDS_KB_CACHE: dict[Path, dict[str, Any]] = {}
_PEDS_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_peds_kb(
    out_path: str | Path = DEFAULT_PEDS_KB_PATH,
    *,
    specs_path: str | Path = PEDS_SAFETY_SPECS_PATH,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/peds',
    ndc_zip_path: str | Path | None = '/tmp/clinical-kb-cache/drug-ndc-0001-of-0001.json.zip',
    fetch_openfda: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents = True, exist_ok = True)

    who_lms: dict[str, dict[str, list[list[float]]]] = {}
    for (metric, sex), url in WHO_LMS_URLS.items():
        local_p = cache_p / f'who_{metric}_{sex}.xlsx'
        if force_download or not local_p.exists():
            _download_file(local_p, url, DEFAULT_HTTP_TIMEOUT)
        who_lms.setdefault(metric, {})[sex] = parse_who_lms_xlsx(local_p)

    cdc_lms: dict[str, dict[str, list[list[float]]]] = {}
    for metric, url in CDC_LMS_URLS.items():
        local_p = cache_p / f'cdc_{metric}.csv'
        if force_download or not local_p.exists():
            _download_file(local_p, url, DEFAULT_HTTP_TIMEOUT)
        cdc_lms[metric] = parse_cdc_lms_csv(local_p)

    fenton_p = cache_p / 'fenton2013_lms.csv'
    if force_download or not fenton_p.exists():
        _download_file(fenton_p, FENTON_LMS_URL, DEFAULT_HTTP_TIMEOUT)
    fenton_lms = parse_fenton_lms_csv(fenton_p)

    flynn_bp: dict[str, dict[str, dict[str, dict[str, list[int]]]]] = {}
    for sex, url in FLYNN_BP_URLS.items():
        local_p = cache_p / f'flynn2017_{sex}.dat'
        if force_download or not local_p.exists():
            _download_file(local_p, url, DEFAULT_HTTP_TIMEOUT)
        flynn_bp[sex] = parse_flynn_bp_dat(local_p)

    gemelli_bp: dict[str, list[list[float]]] = {}
    for sex, url in GEMELLI_BP_URLS.items():
        local_p = cache_p / f'gemelli1990_{sex}.csv'
        if force_download or not local_p.exists():
            _download_file(local_p, url, DEFAULT_HTTP_TIMEOUT)
        gemelli_bp[sex] = parse_gemelli_bp_csv(local_p)

    openfda_cache = cache_p / 'openfda_peds_labels.json'
    openfda_labels: dict[str, dict[str, Any]] = {}
    if fetch_openfda:
        if openfda_cache.exists() and not force_download:
            openfda_labels = json.loads(openfda_cache.read_text(encoding = 'utf-8'))
        else:
            openfda_labels = fetch_openfda_peds_labels(openfda_cache, specs_path = specs_path)

    ndc_data: OpenFDANDCData | None = None
    if exists(ndc_zip_path) and Path(ndc_zip_path).exists():
        ndc_data = parse_openfda_ndc_json(ndc_zip_path)

    specs_doc = load_kb(specs_path)
    data = PedsReferenceData(
        who_lms = who_lms,
        cdc_lms = cdc_lms,
        fenton_lms = fenton_lms,
        flynn_bp = flynn_bp,
        gemelli_bp = gemelli_bp,
        openfda_peds_labels = openfda_labels,
        safety_specs = specs_doc,
    )
    kb = compile_peds_kb(data, ndc_data = ndc_data)
    out = Path(out_path)
    save_kb(kb, out)
    _PEDS_KB_CACHE[out.resolve()] = kb
    return kb

def load_peds_kb(kb_path: str | Path = DEFAULT_PEDS_KB_PATH) -> dict[str, Any]:
    p = Path(kb_path).resolve()
    cached = _PEDS_KB_CACHE.get(p)
    if exists(cached):
        return cached
    if not p.exists():
        raise FileNotFoundError(f'Pediatric clinical KB not found at {p}. Run build_and_save_peds_kb() first.')
    kb = load_kb(p)
    _PEDS_KB_CACHE[p] = kb
    return kb

def build_peds_engine(
    kb_path: str | Path = DEFAULT_PEDS_KB_PATH,
    *,
    backend: Any = None,
) -> ExpertEngine:
    p = Path(kb_path).resolve()
    cache_key = (p, engine_backend_cache_key(backend))
    cached = _PEDS_ENGINE_CACHE.get(cache_key)
    if exists(cached):
        return cached
    kb = load_peds_kb(p)
    eng = ExpertEngine(
        backward_kb = kb['backward'],
        hypothesis_kb = kb['hypotheses'],
        reactive_spec = kb['reactive'],
        metadata = dict(name = kb['name'], version = kb['version'], provenance = kb.get('provenance', {})),
        backend = backend,
    )
    _PEDS_ENGINE_CACHE[cache_key] = eng
    return eng

def compose_with_peds(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    peds_kb: dict[str, Any] | str | Path | None = None,
    include_hypotheses: bool = False,
    include_backward: bool = False,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(peds_kb):
        pkb = load_peds_kb()
    elif isinstance(peds_kb, (str, Path)):
        pkb = load_kb(peds_kb)
    else:
        pkb = copy.deepcopy(peds_kb)

    if include_hypotheses and not bundle.get('hypotheses') and pkb.get('hypotheses'):
        bundle['hypotheses'] = copy.deepcopy(pkb['hypotheses'])
    if include_backward and not bundle.get('backward') and pkb.get('backward'):
        bundle['backward'] = copy.deepcopy(pkb['backward'])

    p_reac = pkb.get('reactive') or {}
    base_reac = copy.deepcopy(bundle.get('reactive') or dict(binds = [], rules = []))
    base_facts = list(base_reac.get('facts', ()))
    seen_fkeys = {f['key'] if isinstance(f, dict) else str(f) for f in base_facts}
    for f in p_reac.get('facts', ()):
        fk = f['key'] if isinstance(f, dict) else str(f)
        if fk not in seen_fkeys:
            seen_fkeys.add(fk)
            base_facts.append(copy.deepcopy(f))
    if base_facts:
        base_reac['facts'] = base_facts
    bundle['reactive'] = base_reac
    return _merge_reactive_rules(bundle, copy.deepcopy(p_reac.get('rules', ())))

def attach_peds(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    peds_kb: dict[str, Any] | str | Path | None = None,
    include_hypotheses: bool = False,
    include_backward: bool = False,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_peds(
        base_kb,
        peds_kb = peds_kb,
        include_hypotheses = include_hypotheses,
        include_backward = include_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

# clinical consultation & normative reference APIs (WHO/CDC LMS, AAP 2017 BP, Weight Dosing, Safety)

def assess_pediatric_growth(
    *,
    sex: str,
    age_months: float | None = None,
    age_days: float | None = None,
    age_years: float | None = None,
    gestational_age_weeks: float | None = None,
    weight_kg: float | None = None,
    height_cm: float | None = None,
    head_circumference_cm: float | None = None,
    kb_path: str | Path = DEFAULT_PEDS_KB_PATH,
) -> dict[str, Any]:
    """
    Compute exact pediatric anthropometric Z-scores & percentiles:
      - Fenton 2013 Preterm Growth Charts when birth GA < 37w and postmenstrual age (PMA) <= 50w0d (350d)
      - WHO 2006 Child Growth Standards for < 24 months (automatically using AAP corrected age for preterm infants >50w PMA)
      - NCHS/CDC 2000 Growth Charts for 24-240 months (monthly LMS + % of 95th percentile BMI for severe obesity)
    """
    ad, am, _ = _resolve_peds_age(age_days, age_months, age_years)
    if not exists(ad) or not exists(am):
        raise ValueError('must provide one of age_days, age_months, or age_years')
    if am < 0.0 or am > 240.0:
        raise ValueError(f'pediatric growth standards apply to 0-240 months, got {am:.2f} months')

    sex_norm = _norm_sex(sex)
    prov = load_peds_kb(kb_path)['provenance']

    def _eval_lms(table: Sequence[Sequence[float]], x_age: float, val: float) -> dict[str, float]:
        lv, mv, sv = _interp_lms(table, x_age)
        z = _lms_zscore(val, lv, mv, sv)
        pct = 100.0 * _norm_cdf(z)
        return dict(value = round(val, 3), z_score = round(z, 3), percentile = round(pct, 2), median = round(mv, 3))

    # Preterm branch (<37w GA at birth): Fenton 2013 up to 50w0d PMA, then WHO 2006 with corrected age up to 24m
    is_preterm = exists(gestational_age_weeks) and float(gestational_age_weeks) < 37.0
    if is_preterm:
        ga_w = float(gestational_age_weeks)
        if ga_w < 22.0:
            raise ValueError(f'Fenton 2013 preterm charts apply to gestational age >= 22w, got {ga_w}')
        pma_days = ga_w * 7.0 + ad
        pma_weeks = pma_days / 7.0
        if pma_days <= 350.0 and prov.get('fenton_lms'):
            flms = prov['fenton_lms']
            metrics_pt: dict[str, dict[str, float]] = {}
            flags_pt: list[str] = ['preterm_infant']
            if exists(weight_kg) and float(weight_kg) > 0.0:
                m_w = _eval_lms(flms['weight'][sex_norm], pma_days, float(weight_kg) * 1000.0)
                m_w['unit'] = 'g'
                metrics_pt['weight_for_pma'] = m_w
                if m_w['percentile'] < 3.0:
                    flags_pt.append('severe_sga')
                elif m_w['percentile'] < 10.0:
                    flags_pt.append('sga')
                elif m_w['percentile'] > 90.0:
                    flags_pt.append('lga')
            if exists(height_cm) and float(height_cm) > 0.0 and pma_days >= 165.0:
                m_l = _eval_lms(flms['length'][sex_norm], pma_days, float(height_cm))
                metrics_pt['length_for_pma'] = m_l
                if m_l['z_score'] < -2.0:
                    flags_pt.append('preterm_stunting')
            if exists(head_circumference_cm) and float(head_circumference_cm) > 0.0 and pma_days >= 165.0:
                m_hc = _eval_lms(flms['hc'][sex_norm], pma_days, float(head_circumference_cm))
                metrics_pt['head_circumference_for_pma'] = m_hc
                if m_hc['z_score'] < -2.0:
                    flags_pt.append('microcephaly')
                elif m_hc['z_score'] > 2.0:
                    flags_pt.append('macrocephaly')
            return dict(
                standard = 'Fenton_2013_Preterm',
                citation = FENTON_GROWTH_CITATION,
                sex = sex_norm,
                chronological_age_days = round(ad, 2),
                age_months = round(am, 3),
                birth_gestational_age_weeks = round(ga_w, 2),
                postmenstrual_age_weeks = round(pma_weeks, 2),
                age_correction_applied = True,
                metrics = metrics_pt,
                flags = flags_pt,
            )

    age_correction_applied = False
    eval_ad, eval_am = ad, am
    if is_preterm and am < 24.0:
        eval_ad = max(0.0, ad - (40.0 - float(gestational_age_weeks)) * 7.0)
        eval_am = eval_ad / 30.4375
        age_correction_applied = True

    use_who = eval_am < 24.0
    standard = 'WHO_2006' if use_who else 'CDC_2000'
    citation = WHO_GROWTH_CITATION if use_who else CDC_GROWTH_CITATION

    metrics: dict[str, dict[str, float]] = {}
    flags: list[str] = []

    if exists(weight_kg) and float(weight_kg) > 0.0:
        tbl = prov['who_lms']['wfa'][sex_norm] if use_who else prov['cdc_lms']['wtage'][sex_norm]
        x_arg = eval_ad if use_who else eval_am
        m_w = _eval_lms(tbl, x_arg, float(weight_kg))
        metrics['weight_for_age'] = m_w
        if m_w['z_score'] < -3.0:
            flags.append('severe_underweight')
        elif m_w['z_score'] < -2.0:
            flags.append('underweight')

    if exists(height_cm) and float(height_cm) > 0.0:
        tbl = prov['who_lms']['lhfa'][sex_norm] if use_who else prov['cdc_lms']['statage'][sex_norm]
        x_arg = eval_ad if use_who else eval_am
        m_h = _eval_lms(tbl, x_arg, float(height_cm))
        metrics['length_or_height_for_age'] = m_h
        if m_h['z_score'] < -3.0:
            flags.append('severe_stunting')
        elif m_h['z_score'] < -2.0:
            flags.append('stunting')

    if exists(head_circumference_cm) and float(head_circumference_cm) > 0.0 and eval_am <= 36.0:
        if use_who:
            tbl = prov['who_lms']['hcfa'][sex_norm]
            x_arg = eval_ad
        else:
            tbl = prov['cdc_lms']['hcageinf'][sex_norm]
            x_arg = eval_am
        m_hc = _eval_lms(tbl, x_arg, float(head_circumference_cm))
        metrics['head_circumference_for_age'] = m_hc
        if m_hc['z_score'] < -2.0:
            flags.append('microcephaly')
        elif m_hc['z_score'] > 2.0:
            flags.append('macrocephaly')

    if not use_who and exists(weight_kg) and exists(height_cm) and float(weight_kg) > 0.0 and float(height_cm) > 0.0:
        bmi_val = float(weight_kg) / ((float(height_cm) / 100.0) ** 2)
        tbl = prov['cdc_lms']['bmiagerev'][sex_norm]
        lv, mv, sv = _interp_lms(tbl, eval_am)
        z_bmi = _lms_zscore(bmi_val, lv, mv, sv)
        pct_bmi = 100.0 * _norm_cdf(z_bmi)
        p95_bmi = _lms_value_at_z(1.6448536, lv, mv, sv)
        pct_of_95 = 100.0 * bmi_val / p95_bmi
        metrics['bmi_for_age'] = dict(
            value = round(bmi_val, 3),
            z_score = round(z_bmi, 3),
            percentile = round(pct_bmi, 2),
            median = round(mv, 3),
            p95 = round(p95_bmi, 3),
            pct_of_95th = round(pct_of_95, 2),
        )
        if pct_bmi < 5.0:
            flags.append('underweight_bmi')
        elif pct_of_95 >= 120.0 or bmi_val >= 35.0:
            flags.append('severe_pediatric_obesity')
        elif pct_bmi >= 95.0:
            flags.append('pediatric_obesity')
        elif pct_bmi >= 85.0:
            flags.append('pediatric_overweight')

    out: dict[str, Any] = dict(
        standard = standard,
        citation = citation,
        sex = sex_norm,
        age_months = round(eval_am, 3),
        age_correction_applied = age_correction_applied,
        metrics = metrics,
        flags = flags,
    )
    if age_correction_applied:
        out['chronological_age_months'] = round(am, 3)
        out['corrected_age_months'] = round(eval_am, 3)
        out['birth_gestational_age_weeks'] = round(float(gestational_age_weeks), 2)
    return out

_BP_STAGE_RANK = dict(normal = 0, elevated_bp = 1, stage_1_htn = 2, stage_2_htn = 3, hypertensive_crisis = 4)

def _stage_bp_single_visit(
    ay: float, sbp_f: float, dbp_f: float,
    sbp_p90: float, dbp_p90: float, sbp_p95: float, dbp_p95: float,
) -> str:
    if ay < 1.0:
        if sbp_f >= sbp_p95 + 30.0 or dbp_f >= dbp_p95 + 30.0:
            return 'hypertensive_crisis'
        if sbp_f >= sbp_p95 + 12.0 or dbp_f >= dbp_p95 + 12.0:
            return 'stage_2_htn'
        if sbp_f >= sbp_p95 or dbp_f >= dbp_p95:
            return 'stage_1_htn'
        if sbp_f >= sbp_p90 or dbp_f >= dbp_p90:
            return 'elevated_bp'
        return 'normal'
    if ay >= 13.0:
        if sbp_f >= 180.0 or dbp_f >= 120.0:
            return 'hypertensive_crisis'
        if sbp_f >= 140.0 or dbp_f >= 90.0:
            return 'stage_2_htn'
        if sbp_f >= 130.0 or dbp_f >= 80.0:
            return 'stage_1_htn'
        if sbp_f >= 120.0 and dbp_f < 80.0:
            return 'elevated_bp'
        return 'normal'
    # AAP 2017 Table 3 (1-12y): whichever is lower between age/height percentiles and adult-aligned cutoffs
    if sbp_f >= min(sbp_p95 + 30, 180) or dbp_f >= min(dbp_p95 + 30, 120):
        return 'hypertensive_crisis'
    if sbp_f >= min(sbp_p95 + 12, 140) or dbp_f >= min(dbp_p95 + 12, 90):
        return 'stage_2_htn'
    if sbp_f >= min(sbp_p95, 130) or dbp_f >= min(dbp_p95, 80):
        return 'stage_1_htn'
    if sbp_f >= min(sbp_p90, 120) or dbp_f >= min(dbp_p90, 80):
        return 'elevated_bp'
    return 'normal'

def _confirm_aap2017_bp_diagnosis(
    visit_stages: Sequence[str],
    *,
    symptomatic: bool = False,
    target_organ_damage: bool = False,
) -> tuple[str, bool, str]:
    """
    Apply AAP 2017 Table 4 / KAS 8 multi-visit confirmation rules:
      - Crisis or symptomatic/TOD Stage 2 HTN confirms immediately on Visit 1 (emergent evaluation).
      - Asymptomatic Stage 2 HTN requires recheck within 1 week (confirmed on >=2 visits).
      - Asymptomatic Stage 1 HTN & Elevated BP require confirmation across 3 separate visits (plus 24h ABPM for Stage 1).
    """
    cur = visit_stages[-1]
    n_visits = len(visit_stages)
    n_ge_s2 = sum(1 for st in visit_stages if _BP_STAGE_RANK[st] >= 3)
    n_ge_s1 = sum(1 for st in visit_stages if _BP_STAGE_RANK[st] >= 2)
    n_ge_el = sum(1 for st in visit_stages if _BP_STAGE_RANK[st] >= 1)

    if cur == 'hypertensive_crisis':
        return (
            'confirmed_hypertensive_crisis',
            False,
            'Immediate ED evaluation and controlled IV/oral antihypertensive therapy (AAP 2017 acute severe HTN).',
        )
    if cur == 'stage_2_htn' and (symptomatic or target_organ_damage):
        return (
            'confirmed_stage_2_htn_immediate',
            False,
            'Symptomatic or target-organ-damage Stage 2 HTN: immediate evaluation, initiate pharmacotherapy & subspecialty referral.',
        )
    if cur == 'stage_2_htn':
        if n_ge_s2 >= 2 or n_visits >= 3:
            return (
                'confirmed_stage_2_htn',
                True,
                'Confirmed Stage 2 pediatric HTN: initiate lifestyle + pharmacologic therapy, order 24h ABPM, renal/cardiac evaluation.',
            )
        return (
            'provisional_stage_2_htn_pending_1wk_confirmation',
            False,
            'Asymptomatic single-visit Stage 2 BP: repeat BP within 1 week (or refer within 1 week) to confirm before diagnosing HTN.',
        )
    if cur == 'stage_1_htn':
        if n_ge_s1 >= 3:
            return (
                'confirmed_stage_1_htn',
                True,
                'Confirmed Stage 1 pediatric HTN (3 separate visits): order 24h ABPM to rule out white-coat HTN, lifestyle therapy, evaluate secondary causes.',
            )
        return (
            'provisional_stage_1_htn_pending_3_visit_confirmation',
            False,
            f'Provisional Stage 1 BP ({n_ge_s1}/3 elevated visits): initiate lifestyle counseling and recheck BP in 1-2 weeks (3 separate visits required per AAP 2017).',
        )
    if cur == 'elevated_bp':
        if n_ge_el >= 3:
            return (
                'confirmed_elevated_bp',
                True,
                'Persistent Elevated BP (>=3 visits): reinforce lifestyle intervention and consider 24h ABPM if persistent >=1 year.',
            )
        return (
            'provisional_elevated_bp_pending_recheck',
            False,
            f'Single/early Elevated BP ({n_ge_el}/3 visits): lifestyle counseling and repeat BP in 6 months.',
        )
    return ('normotensive', False, 'Normal pediatric blood pressure: routine annual screening.')

def assess_pediatric_bp(
    *,
    sex: str,
    sbp: float,
    dbp: float,
    age_years: float | None = None,
    age_months: float | None = None,
    height_cm: float | None = None,
    height_percentile: float | None = None,
    prior_readings: Sequence[tuple[float, float]] = (),
    symptomatic: bool = False,
    target_organ_damage: bool = False,
    kb_path: str | Path = DEFAULT_PEDS_KB_PATH,
) -> dict[str, Any]:
    """
    Stage pediatric blood pressure per AAP 2017 Clinical Practice Guideline (Flynn et al., Pediatrics 2017)
    for ages 1-17y (using height-percentile-indexed tables <13y, fixed adult-aligned cutoffs >=13y,
    and AAP 2017 multi-visit confirmation rules), plus Gemelli 1990 Gaussian infant norms for <1y.
    """
    _, am, ay = _resolve_peds_age(None, age_months, age_years)
    if not exists(am) or not exists(ay):
        raise ValueError('must provide age_years or age_months')
    if ay < 0.0 or ay >= 18.0:
        raise ValueError(f'pediatric BP assessment applies to age < 18 years, got {ay:.2f} years')

    sex_norm = _norm_sex(sex)
    sbp_f, dbp_f = float(sbp), float(dbp)
    prov = load_peds_kb(kb_path)['provenance']

    # Infants < 1 year: Gemelli 1990 normative mean/SD
    if ay < 1.0:
        rows = prov['gemelli_bp'][sex_norm]
        nearest = min(rows, key = lambda r: abs(r[0] - am))
        _, sm, ss, dm, ds = nearest
        sbp_p90, sbp_p95 = round(sm + 1.28155 * ss, 1), round(sm + 1.64485 * ss, 1)
        dbp_p90, dbp_p95 = round(dm + 1.28155 * ds, 1), round(dm + 1.64485 * ds, 1)
        visit_stages = [
            _stage_bp_single_visit(ay, float(ps), float(pd), sbp_p90, dbp_p90, sbp_p95, dbp_p95)
            for ps, pd in prior_readings
        ]
        stage = _stage_bp_single_visit(ay, sbp_f, dbp_f, sbp_p90, dbp_p90, sbp_p95, dbp_p95)
        visit_stages.append(stage)
        confirmed_dx, abpm_rec, action = _confirm_aap2017_bp_diagnosis(
            visit_stages, symptomatic = symptomatic, target_organ_damage = target_organ_damage,
        )
        return dict(
            source = 'Gemelli_1990_Infant_BP',
            citation = GEMELLI_BP_CITATION,
            sex = sex_norm,
            age_months = round(am, 2),
            sbp = sbp_f, dbp = dbp_f,
            thresholds = dict(sbp_p90 = sbp_p90, sbp_p95 = sbp_p95, dbp_p90 = dbp_p90, dbp_p95 = dbp_p95),
            stage = stage,
            single_visit_stage = stage,
            visits_evaluated = len(visit_stages),
            visit_stages = visit_stages,
            confirmed_diagnosis = confirmed_dx,
            abpm_recommended = abpm_rec,
            recommended_action = action,
        )

    # Children & adolescents 1-17 years: AAP 2017 Flynn et al.
    hpct = float(height_percentile) if exists(height_percentile) else None
    if not exists(hpct) and exists(height_cm):
        g = assess_pediatric_growth(sex = sex_norm, age_months = am, height_cm = float(height_cm), kb_path = kb_path)
        hpct = g['metrics']['length_or_height_for_age']['percentile']
    if not exists(hpct):
        hpct = 50.0

    age_int = max(1, min(17, int(math.floor(ay))))
    nearest_hpct = min(_FLYNN_HEIGHT_PCTS, key = lambda p: abs(p - hpct))
    bp_cell = prov['flynn_bp'][sex_norm][str(age_int)][str(nearest_hpct)]
    sbp_p50, dbp_p50 = bp_cell['50']
    sbp_p90, dbp_p90 = bp_cell['90']
    sbp_p95, dbp_p95 = bp_cell['95']

    visit_stages = [
        _stage_bp_single_visit(ay, float(ps), float(pd), sbp_p90, dbp_p90, sbp_p95, dbp_p95)
        for ps, pd in prior_readings
    ]
    stage = _stage_bp_single_visit(ay, sbp_f, dbp_f, sbp_p90, dbp_p90, sbp_p95, dbp_p95)
    visit_stages.append(stage)
    confirmed_dx, abpm_rec, action = _confirm_aap2017_bp_diagnosis(
        visit_stages, symptomatic = symptomatic, target_organ_damage = target_organ_damage,
    )

    return dict(
        source = 'AAP_2017_Flynn',
        citation = FLYNN_BP_CITATION,
        sex = sex_norm,
        age_years = round(ay, 3),
        age_table_year = age_int,
        height_percentile = round(hpct, 2),
        height_percentile_bucket = nearest_hpct,
        sbp = sbp_f, dbp = dbp_f,
        thresholds = dict(
            sbp_p50 = sbp_p50, dbp_p50 = dbp_p50,
            sbp_p90 = sbp_p90, dbp_p90 = dbp_p90,
            sbp_p95 = sbp_p95, dbp_p95 = dbp_p95,
            sbp_p95_plus_12 = sbp_p95 + 12, dbp_p95_plus_12 = dbp_p95 + 12,
        ),
        stage = stage,
        single_visit_stage = stage,
        visits_evaluated = len(visit_stages),
        visit_stages = visit_stages,
        confirmed_diagnosis = confirmed_dx,
        abpm_recommended = abpm_rec,
        recommended_action = action,
    )

def compute_pediatric_weight_dose(
    drug: str,
    weight_kg: float,
    *,
    age_days: float | None = None,
    age_months: float | None = None,
    age_years: float | None = None,
    height_cm: float | None = None,
    sex: str | None = None,
    kb_path: str | Path = DEFAULT_PEDS_KB_PATH,
) -> dict[str, Any]:
    """
    Deterministic pediatric mg/kg weight-based dose calculation with:
      - Adult single & daily maximum dose caps
      - Age-floor contraindication guard & neonatal reduced daily limits
      - PPAG pediatric obesity weight-scalar routing (TBW vs CDC BMI-50th IBW vs AdjBW = IBW + 0.4*(TBW - IBW))
        when height_cm, sex, and age >= 2y are provided
    """
    wt = float(weight_kg)
    if wt <= 0.0:
        raise ValueError(f'weight_kg must be positive, got {weight_kg}')
    dslug = slugify_label(drug)
    prov = load_peds_kb(kb_path).get('provenance') or {}
    wd_map = prov.get('weight_dosing') or {}
    if dslug not in wd_map:
        raise ValueError(f'no pediatric weight-dosing spec for {drug!r}; available: {sorted(wd_map)}')
    sp = wd_map[dslug]

    ad, am, _ = _resolve_peds_age(age_days, age_months, age_years)

    min_ad = float(sp.get('min_age_days', 0.0))
    age_warning = None
    if exists(ad) and ad < min_ad:
        age_warning = f'{dslug} minimum pediatric age is {min_ad:.1f} days (patient is {ad:.1f} days) — DO NOT DOSE; check pediatric contraindication.'

    # Pediatric obesity dosing scalar (CDC BMI-50th IBW / AdjBW when age >= 2y, height_cm, and sex provided)
    scalar_pref = str(sp.get('obesity_weight_scalar') or 'tbw').strip().lower()
    dosing_wt = wt
    dosing_basis = 'tbw'
    ibw_kg: float | None = None
    adj_bw_kg: float | None = None
    bmi_pct: float | None = None
    is_obese = False

    if exists(am) and 24.0 <= am <= 240.0 and exists(height_cm) and float(height_cm) > 0.0 and exists(sex):
        sex_norm = _norm_sex(sex)
        ht_m = float(height_cm) / 100.0
        lv, mv, sv = _interp_lms(prov['cdc_lms']['bmiagerev'][sex_norm], am)
        bmi_val = wt / (ht_m * ht_m)
        z_bmi = _lms_zscore(bmi_val, lv, mv, sv)
        bmi_pct = round(100.0 * _norm_cdf(z_bmi), 2)
        ibw_kg = round(mv * ht_m * ht_m, 2)
        adj_bw_kg = round(wt if wt <= ibw_kg else (ibw_kg + 0.4 * (wt - ibw_kg)), 2)
        is_obese = (bmi_pct >= 95.0) or (wt > 1.2 * ibw_kg)
        if is_obese and scalar_pref == 'ibw':
            dosing_wt = min(wt, ibw_kg)
            dosing_basis = 'ibw'
        elif is_obese and scalar_pref == 'adj_bw':
            dosing_wt = min(wt, adj_bw_kg)
            dosing_basis = 'adj_bw'

    lo_mgkg, hi_mgkg = [float(x) for x in sp['mg_per_kg_per_dose']]
    max_single = float(sp['max_single_dose_mg'])
    raw_lo, raw_hi = lo_mgkg * dosing_wt, hi_mgkg * dosing_wt
    dose_lo = round(min(raw_lo, max_single), 2)
    dose_hi = round(min(raw_hi, max_single), 2)
    capped_single = raw_hi > max_single

    max_daily_mgkg = float(sp['max_daily_mg_per_kg'])
    if exists(ad) and ad <= 28.0 and exists(sp.get('neonatal_max_daily_mg_per_kg')):
        max_daily_mgkg = float(sp['neonatal_max_daily_mg_per_kg'])
    max_daily_cap = float(sp['max_daily_dose_mg'])
    raw_daily = max_daily_mgkg * dosing_wt
    max_daily_mg = round(min(raw_daily, max_daily_cap), 2)
    capped_daily = raw_daily > max_daily_cap

    return dict(
        drug = dslug,
        weight_kg = wt,
        dosing_weight_kg = round(dosing_wt, 2),
        dosing_weight_basis = dosing_basis,
        obesity_weight_scalar = scalar_pref,
        is_obese = is_obese,
        ibw_kg = ibw_kg,
        adj_bw_kg = adj_bw_kg,
        bmi_percentile = bmi_pct,
        route = sp.get('route', ''),
        interval_hours = float(sp['interval_hours']),
        single_dose_mg_range = [dose_lo, dose_hi],
        adult_single_cap_applied = capped_single,
        max_daily_dose_mg = max_daily_mg,
        adult_daily_cap_applied = capped_daily,
        age_contraindication_warning = age_warning,
        citation = sp.get('citation', ''),
    )

def check_pediatric_safety(
    drugs: str | Iterable[str] = (),
    *,
    age_years: float | None = None,
    age_months: float | None = None,
    age_days: float | None = None,
    sex: str | None = None,
    weight_kg: float | None = None,
    height_cm: float | None = None,
    conditions: Iterable[str] = (),
    findings: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    engine: ExpertEngine | None = None,
    kb_path: str | Path = DEFAULT_PEDS_KB_PATH,
    backend: Any = None,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_peds_engine(kb_path = kb_path, backend = backend)
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)

    prof = copy.deepcopy(patient_profile or {})
    if exists(age_days):
        prof['age_days'] = float(age_days)
    elif exists(age_months):
        prof['age_months'] = float(age_months)
    elif exists(age_years):
        prof['age_years'] = float(age_years)
    if exists(sex):
        prof['sex'] = sex
    if exists(weight_kg):
        prof['weight_kg'] = float(weight_kg)
    if exists(height_cm):
        prof['height_cm'] = float(height_cm)

    rfacts: list[str] = [f'drug:{slugify_label(d)}' for d in drug_list if slugify_label(d)]
    for c in conditions:
        cs = slugify_label(c)
        if cs:
            rfacts.append(f'condition:{cs}')
    for fn in findings:
        fs = slugify_label(fn)
        if fs:
            rfacts.append(f'finding:{fs}')

    out = eng.run(
        patient_profile = prof or None,
        reactive_facts = rfacts,
        measurements = dict(measurements or {}) or None,
    )
    reac = out['reactive']
    alerts = list(reac.get('alerts') or ())
    prov = reac.get('active_rule_provenance') or {}

    avoid_drugs: set[str] = set()
    caution_drugs: set[str] = set()
    recs: list[dict[str, Any]] = []
    for al in alerts:
        if al.startswith(('peds_avoid:', 'peds_caution:')):
            parts = al.split(':', 3)
            kind, drug, hazard, gate = parts[0], parts[1], parts[2], parts[3]
            if kind == 'peds_avoid':
                avoid_drugs.add(drug)
            else:
                caution_drugs.add(drug)
            rid = next(
                (r for r in sorted(reac.get('active_rules') or ()) if r.startswith('PEDS_') and drug in r),
                '',
            )
            rprov = prov.get(rid, {})
            recs.append(dict(
                alert = al, kind = kind, drug = drug, hazard = hazard, gate = gate,
                rule_id = rid, citation = rprov.get('citation', ''), quote = rprov.get('quote', ''),
            ))

    facts = set(reac.get('facts') or ())
    return dict(
        queried_drugs = drug_list,
        actionable = bool(avoid_drugs or caution_drugs or 'peds:phoenix_sepsis' in facts),
        avoid_drugs = sorted(avoid_drugs),
        caution_drugs = sorted(caution_drugs),
        recommendations = recs,
        phoenix_sepsis = 'peds:phoenix_sepsis' in facts,
        phoenix_septic_shock = 'peds:phoenix_septic_shock' in facts,
        alerts = alerts,
        fired_rules = sorted(r for r in (reac.get('active_rules') or ()) if r.startswith('PEDS_')),
        raw = out,
    )
