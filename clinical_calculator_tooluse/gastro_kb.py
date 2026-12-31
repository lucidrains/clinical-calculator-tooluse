import copy
import csv
from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import Any, Iterable
import xml.etree.ElementTree as ET
import zipfile

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, compose_expert_kbs, default, engine_backend_cache_key, exists,
    load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.id_kb import (
    DOID_OBO_URL,
    DOIDTerm,
    download_doid_obo,
)
from clinical_calculator_tooluse.nephro_kb import (
    UniToxRecord,
    _cmp,
    _not_present,
    _present,
    _rule,
    download_unitox_csv,
    parse_unitox_csv,
)
from clinical_calculator_tooluse.public_kbs import (
    FDA_DILIRANK_XLSX_URL,
    KB_DIR,
    ONSIDES_ZIP_URL,
    OpenFDANDCData,
    _download_file,
    download_fda_dilirank,
    download_onsides_zip,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_GASTRO_KB_PATH = KB_DIR / 'gastro_clinical.json.gz'
GASTRO_SPECS_PATH = KB_DIR / 'gastro_specs.yml'

FDA_DILIRANK_2_XLSX_URL = FDA_DILIRANK_XLSX_URL
FDA_DILIST_XLSX_URL = 'https://www.fda.gov/media/160597/download?attachment'
UNITOX_LIVER_CSV_URL = (
    'https://raw.githubusercontent.com/jsilbergDS/UniTox/main/Data/IndividualToxDatasets/LiverToxicity_Upload.csv'
)

GASTRO_DOID_ROOTS: tuple[str, ...] = (
    'DOID:77',    # gastrointestinal system disease
    'DOID:3118',  # hepatobiliary disease
    'DOID:3119',  # gastrointestinal system cancer
    'DOID:26',    # pancreas disease
)

FDA_DILIRANK_2_CITATION = 'FDA NCTR DILIrank 2.0 Dataset (1,336 FDA-Approved Drugs; Chen M et al., FDA LTKB)'
FDA_DILIST_CITATION = 'FDA NCTR DILIst Dataset (1,279 Drugs Binary Human Hepatotoxicity; Thakkar S et al., Chem Res Toxicol 2020)'
UNITOX_LIVER_CITATION = 'Silberg J et al., Stanford UniTox Liver Toxicity Dataset (FDA DailyMed SPL-derived)'
ONSIDES_GI_CITATION = 'OnSIDES v3.1.1 US FDA SPL Boxed Warnings & Warnings/Precautions (GI Hemorrhage, Perforation, Pancreatitis, Colitis)'
DOID_GASTRO_CITATION = 'Human Disease Ontology (DOID:77 GI, DOID:3118 Hepatobiliary, DOID:3119 GI Cancer, DOID:26 Pancreas — OBO Foundry)'
MELD3_CITATION = 'Kim WR et al., Gastroenterology 2021;161(6):1887-1895 & OPTN Policy 9.1.D (MELD 3.0)'
ACG_UGIB_CITATION = 'Laine L et al., Am J Gastroenterol 2021;116(5):899-917 (ACG Upper GI & Ulcer Bleeding Guideline; Blatchford Lancet 2000)'
ACG_PANCREATITIS_CITATION = 'Tenner S et al., Am J Gastroenterol 2024;119(3):419-437 & Wu BU et al., Gut 2008 (BISAP Acute Pancreatitis)'
ACG_DILI_CITATION = 'Chalasani NP et al., Am J Gastroenterol 2021;116(5):878-898 (ACG 2021 Drug-Induced Liver Injury Guideline)'
AASLD_AH_CITATION = 'Maddrey WC et al., Gastroenterology 1978 & AASLD Alcoholic Hepatitis Guidance'
SAAG_CITATION = 'Runyon BA et al., Ann Intern Med 1992;117(3):215-220 (Serum-Ascites Albumin Gradient)'
BAVENO_VII_CITATION = 'de Franchis R et al., J Hepatol 2022;76(4):959-974 (Baveno VII Portal Hypertension Consensus)'

DEFAULT_HTTP_TIMEOUT = 60.
_XLSX_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'

# OnSIDES GI MedDRA PT category patterns (US FDA SPL Boxed Warnings & Warnings/Precautions)
_ONSIDES_GI_PATTERNS: dict[str, re.Pattern[str]] = {
    'gi_bleed_or_ulcer': re.compile(
        r'gastrointestinal h(?:a)?emorrh|gastrointestinal bleed|gi bleed|peptic ulcer|gastric ulcer|duodenal ulcer|gastroduodenal ulcer|upper gastrointestinal h(?:a)?emorrh|melaena|melena|haematemesis|hematemesis',
        re.IGNORECASE,
    ),
    'gi_perforation': re.compile(
        r'gastrointestinal perfor|intestinal perfor|bowel perfor|gastric perfor|duodenal perfor|colonic perfor',
        re.IGNORECASE,
    ),
    'pancreatitis': re.compile(
        r'pancreatitis',
        re.IGNORECASE,
    ),
    'severe_colitis': re.compile(
        r'pseudomembranous colitis|clostridium difficile|clostridioides difficile|isch(?:a)?emic colitis|toxic megacolon|necrotising colitis|necrotizing colitis',
        re.IGNORECASE,
    ),
}

# data containers

@dataclass
class DILIrank2Record:
    slug: str
    name: str
    concern: str           # 'most' | 'less' | 'no' | 'ambiguous'
    severity_class: int
    label_section: str = ''
    ltkb_id: str = ''

@dataclass
class DILIstRecord:
    slug: str
    name: str
    positive: bool
    route: str = ''
    dilist_id: str = ''

@dataclass
class DOIDSubtreeData:
    terms: dict[str, DOIDTerm] = field(default_factory = dict)
    isa_edges: list[tuple[str, str, str, str, str, str, str]] = field(default_factory = list)

@dataclass
class OnSIDESSpecialtyRecord:
    drug_slug: str
    drug_name: str
    category: str
    section: str           # 'BW' | 'WP'
    meddra_terms: list[str] = field(default_factory = list)

@dataclass
class GastroReferenceData:
    version: str = 'gastro-dilirank2-dilist-unitox-onsides-doid-2024'
    dilirank2: dict[str, DILIrank2Record] = field(default_factory = dict)
    dilist: dict[str, DILIstRecord] = field(default_factory = dict)
    unitox_liver: dict[str, UniToxRecord] = field(default_factory = dict)
    onsides_gi: list[OnSIDESSpecialtyRecord] = field(default_factory = list)
    doid: DOIDSubtreeData = field(default_factory = DOIDSubtreeData)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            dilirank2_total = len(self.dilirank2),
            dilirank2_most = sum(r.concern == 'most' for r in self.dilirank2.values()),
            dilirank2_less = sum(r.concern == 'less' for r in self.dilirank2.values()),
            dilirank2_no = sum(r.concern == 'no' for r in self.dilirank2.values()),
            dilirank2_ambiguous = sum(r.concern == 'ambiguous' for r in self.dilirank2.values()),
            dilist_total = len(self.dilist),
            dilist_positive = sum(r.positive for r in self.dilist.values()),
            dilist_negative = sum(not r.positive for r in self.dilist.values()),
            unitox_liver_total = len(self.unitox_liver),
            unitox_liver_most = sum(r.tier == 'most' for r in self.unitox_liver.values()),
            unitox_liver_less = sum(r.tier == 'less' for r in self.unitox_liver.values()),
            onsides_gi_edges = len(self.onsides_gi),
            onsides_gi_bw = sum(r.section == 'BW' for r in self.onsides_gi),
            doid_terms = len(self.doid.terms),
            doid_isa_edges = len(self.doid.isa_edges),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# shared reusable upstream parsers (also reused by ophthy_kb & head_and_neck_kb)

def download_fda_dilist_xlsx(
    dest_path: str | Path, *, url: str = FDA_DILIST_XLSX_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _iter_xlsx_rows(source: str | Path | bytes, max_empty_run: int = 25) -> list[list[str]]:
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
                    if empty_run > max_empty_run:
                        break
                elem.clear()
    return rows

def _clean_dili_drug_slug(raw_name: str) -> str:
    s = re.sub(r'\([^)]*\)', ' ', str(raw_name or '')).strip()
    s = re.sub(
        r'\b(?:hydrochloride|hcl|sodium|potassium|calcium|sulfate|sulphate|maleate|tartrate|mesylate|besylate|acetate|phosphate|citrate|fumarate|succinate|chloride|nitrate|monohydrate|dihydrate|disodium|tromethamine|olamine)\b',
        ' ', s, flags = re.IGNORECASE,
    )
    return slugify_label(re.sub(r'\s+', ' ', s).strip())

def parse_fda_dilirank2_xlsx(source: str | Path | bytes) -> dict[str, DILIrank2Record]:
    """Parse full FDA NCTR DILIrank 2.0 XLSX (all 1,336 drugs across vMOST/vLESS/vNO/Ambiguous)."""
    rows = _iter_xlsx_rows(source)
    hdr_idx = -1
    for i, r in enumerate(rows[:6]):
        low = [c.strip().lower() for c in r]
        if any('compoundname' in c or 'compound name' in c for c in low):
            hdr_idx = i
            break
    if hdr_idx < 0:
        raise ValueError('FDA DILIrank 2.0 header row not found')

    header = [c.strip().lower() for c in rows[hdr_idx]]
    def _idx(*cands: str) -> int | None:
        for nm in cands:
            for j, h in enumerate(header):
                if nm in h:
                    return j
        return None

    i_id = _idx('ltkbid')
    i_name = _idx('compoundname', 'compound name')
    i_sev = _idx('severityclass', 'severity')
    i_sec = _idx('labelsection', 'label section')
    i_con = _idx('vdili-concern', 'dili-concern', 'concern')
    if not exists(i_name) or not exists(i_con):
        raise ValueError('FDA DILIrank 2.0 missing CompoundName or vDILI-Concern columns')

    rank = {'most': 4, 'less': 3, 'ambiguous': 2, 'no': 1}
    records: dict[str, DILIrank2Record] = {}
    for row in rows[hdr_idx + 1:]:
        if i_name >= len(row) or i_con >= len(row):
            continue
        name = row[i_name].strip()
        raw_con = row[i_con].strip().lower()
        if not name or not raw_con:
            continue
        if 'most' in raw_con:
            con = 'most'
        elif 'less' in raw_con:
            con = 'less'
        elif 'no-dili' in raw_con or 'no dili' in raw_con:
            con = 'no'
        elif 'ambiguous' in raw_con:
            con = 'ambiguous'
        else:
            continue
        slug = _clean_dili_drug_slug(name)
        if not slug or len(slug) < 3:
            continue
        sev_s = row[i_sev].strip() if exists(i_sev) and i_sev < len(row) else '0'
        try:
            sev = int(round(float(sev_s)))
        except ValueError:
            sev = 0
        sec = row[i_sec].strip() if exists(i_sec) and i_sec < len(row) else ''
        ltkb = row[i_id].strip() if exists(i_id) and i_id < len(row) else ''
        rec = DILIrank2Record(slug = slug, name = name, concern = con, severity_class = sev, label_section = sec, ltkb_id = ltkb)
        prev = records.get(slug)
        if not exists(prev) or (rank[rec.concern], rec.severity_class) > (rank[prev.concern], prev.severity_class):
            records[slug] = rec
    return records

def parse_fda_dilist_xlsx(source: str | Path | bytes) -> dict[str, DILIstRecord]:
    """Parse FDA NCTR DILIst XLSX (1,279 drugs binary human DILI classification)."""
    rows = _iter_xlsx_rows(source)
    if len(rows) < 2:
        raise ValueError('FDA DILIst spreadsheet contains no data rows')
    header = [c.strip().lower() for c in rows[0]]
    def _idx(*cands: str) -> int | None:
        for nm in cands:
            for j, h in enumerate(header):
                if nm in h:
                    return j
        return None

    i_id = _idx('dilist_id')
    i_name = _idx('compoundname', 'compound name')
    i_cls = _idx('classification', 'dilist')
    i_rt = _idx('rout')
    if not exists(i_name) or not exists(i_cls):
        raise ValueError('FDA DILIst missing CompoundName or Classification column')

    records: dict[str, DILIstRecord] = {}
    for row in rows[1:]:
        if i_name >= len(row) or i_cls >= len(row):
            continue
        name = row[i_name].strip()
        cls_raw = row[i_cls].strip()
        if not name or cls_raw not in ('0', '1', '0.0', '1.0'):
            continue
        pos = cls_raw.startswith('1')
        slug = _clean_dili_drug_slug(name)
        if not slug or len(slug) < 3:
            continue
        rt = row[i_rt].strip() if exists(i_rt) and i_rt < len(row) else ''
        did = row[i_id].strip() if exists(i_id) and i_id < len(row) else ''
        rec = DILIstRecord(slug = slug, name = name, positive = pos, route = rt, dilist_id = did)
        prev = records.get(slug)
        if not exists(prev) or (rec.positive and not prev.positive):
            records[slug] = rec
    return records

def parse_doid_subtrees_obo(
    source: str | Path | bytes,
    roots: Iterable[str],
) -> DOIDSubtreeData:
    """Parse Human Disease Ontology (doid.obo) across a union of one or more DOID root subtrees."""
    text = source.decode('utf-8', errors = 'replace') if isinstance(source, bytes) else Path(source).read_text(encoding = 'utf-8', errors = 'replace')

    raw_terms: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None

    def _flush(st: dict[str, Any] | None) -> None:
        if st and st.get('id') and not st.get('obsolete'):
            raw_terms[st['id']] = st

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

    children: dict[str, list[str]] = {}
    for oid, st in raw_terms.items():
        for p in st['is_a']:
            children.setdefault(p, []).append(oid)

    root_list = [r for r in roots if r in raw_terms]
    if not root_list:
        raise ValueError(f'None of the requested DOID roots found in OBO: {list(roots)}')

    sub_ids: set[str] = set(root_list)
    stack = list(root_list)
    while stack:
        u = stack.pop()
        for c in children.get(u, ()):
            if c not in sub_ids:
                sub_ids.add(c)
                stack.append(c)

    terms: dict[str, DOIDTerm] = {}
    for oid in sorted(sub_ids):
        st = raw_terms[oid]
        nm = st.get('name', '').strip()
        sl = slugify_label(nm)
        if not sl:
            continue
        terms[oid] = DOIDTerm(
            doid = oid, slug = sl, name = nm,
            parents = [p for p in st['is_a'] if p in sub_ids],
            xrefs = list(st['xrefs']),
        )

    seen_pairs: set[tuple[str, str]] = set()
    isa_edges: list[tuple[str, str, str, str, str, str, str]] = []
    for oid in sorted(terms):
        ch = terms[oid]
        xstr = ', '.join(ch.xrefs[:3])
        for pid in ch.parents:
            par = terms.get(pid)
            if not exists(par) or ch.slug == par.slug:
                continue
            pair = (ch.slug, par.slug)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            isa_edges.append((ch.slug, par.slug, ch.doid, par.doid, ch.name, par.name, xstr))

    return DOIDSubtreeData(terms = terms, isa_edges = isa_edges)

def parse_onsides_specialty_ades(
    onsides_zip_path: str | Path,
    category_patterns: dict[str, re.Pattern[str]],
    *,
    sections: tuple[str, ...] = ('BW', 'WP'),
    min_pred1: float = 0.0,
) -> list[OnSIDESSpecialtyRecord]:
    """Stream OnSIDES v3.1.1 US FDA SPL Boxed Warnings & Warnings/Precautions for specialty MedDRA PTs."""
    sec_set = set(sections)
    with zipfile.ZipFile(onsides_zip_path) as zf:
        meddra_cat: dict[str, tuple[str, str]] = {}
        with zf.open('csv/vocab_meddra_adverse_effect.csv') as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding = 'utf-8')):
                mname = (r.get('meddra_name') or '').strip()
                mid = (r.get('meddra_id') or '').strip()
                if not mid or not mname:
                    continue
                for cat, pat in category_patterns.items():
                    if pat.search(mname):
                        meddra_cat[mid] = (cat, mname)
                        break

        if not meddra_cat:
            return []

        us_labels: set[str] = set()
        with zf.open('csv/product_label.csv') as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding = 'utf-8')):
                if (r.get('source') or '').strip() == 'US':
                    us_labels.add(r['label_id'])

        prod_to_rx: dict[str, set[str]] = {}
        with zf.open('csv/product_to_rxnorm.csv') as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding = 'utf-8')):
                lid = r['label_id']
                if lid in us_labels:
                    prod_to_rx.setdefault(lid, set()).add(r['rxnorm_product_id'])

        rx_prod_to_ing: dict[str, set[str]] = {}
        with zf.open('csv/vocab_rxnorm_ingredient_to_product.csv') as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding = 'utf-8')):
                rx_prod_to_ing.setdefault(r['product_id'], set()).add(r['ingredient_id'])

        ing_name: dict[str, str] = {}
        with zf.open('csv/vocab_rxnorm_ingredient.csv') as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding = 'utf-8')):
                ing_name[r['rxnorm_id']] = r['rxnorm_name']

        label_to_ing: dict[str, tuple[str, str]] = {}
        for lid, pids in prod_to_rx.items():
            ings = {ing_name[iid] for p in pids for iid in rx_prod_to_ing.get(p, ()) if iid in ing_name}
            if len(ings) == 1:
                nm = next(iter(ings))
                sl = slugify_label(nm)
                if sl and len(sl) >= 3:
                    label_to_ing[lid] = (sl, nm)

        # Aggregate (drug_slug, category) -> highest severity section ('BW' > 'WP') + set of MedDRA terms
        agg: dict[tuple[str, str], dict[str, Any]] = {}
        with zf.open('csv/product_adverse_effect.csv') as fh:
            fh.readline()
            for line in io.TextIOWrapper(fh, encoding = 'utf-8'):
                parts = line.rstrip('\n').split(',')
                if len(parts) < 7:
                    continue
                sec = parts[2]
                if sec not in sec_set:
                    continue
                mc = meddra_cat.get(parts[3])
                if not exists(mc):
                    continue
                di = label_to_ing.get(parts[0])
                if not exists(di):
                    continue
                if min_pred1 > 0.0:
                    try:
                        if float(parts[6]) < min_pred1:
                            continue
                    except ValueError:
                        continue
                dslug, dname = di
                cat, pt_name = mc
                key = (dslug, cat)
                cur = agg.get(key)
                if not exists(cur):
                    agg[key] = dict(drug_name = dname, section = sec, terms = {pt_name})
                else:
                    if sec == 'BW':
                        cur['section'] = 'BW'
                    cur['terms'].add(pt_name)

    return [
        OnSIDESSpecialtyRecord(
            drug_slug = dslug,
            drug_name = info['drug_name'],
            category = cat,
            section = info['section'],
            meddra_terms = sorted(info['terms'])[:5],
        )
        for (dslug, cat), info in sorted(agg.items())
    ]

# kb compiler

def _compile_gastro_clinical_binds_and_rules() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile engine-native MELD 3.0, Glasgow-Blatchford, BISAP, Maddrey DF, DILI R-Factor & SAAG."""
    binds: list[dict[str, Any]] = [
        # 1. Exact Declarative MELD 3.0 (Kim et al., Gastroenterology 2021; OPTN Policy 9.1.D)
        dict(name = 'meld3_bili_c', op = 'clamp', var = 'bilirubin', lo = 1.0),
        dict(name = 'meld3_inr_c', op = 'clamp', var = 'inr', lo = 1.0),
        dict(name = 'meld3_cr_c', op = 'clamp', var = 'serum_creatinine', lo = 1.0, hi = 3.0),
        dict(name = 'meld3_na_c', op = 'clamp', var = 'sodium', lo = 125.0, hi = 137.0),
        dict(name = 'meld3_alb_c', op = 'clamp', var = 'albumin', lo = 1.5, hi = 3.5),
        dict(name = 'meld3_ln_bili', op = 'ln', var = 'meld3_bili_c'),
        dict(name = 'meld3_ln_inr', op = 'ln', var = 'meld3_inr_c'),
        dict(name = 'meld3_ln_cr', op = 'ln', var = 'meld3_cr_c'),
        dict(name = 'meld3_na_def', op = 'linear', terms = [dict(var = 'meld3_na_c', coef = -1.0)], offset = 137.0),
        dict(name = 'meld3_alb_def', op = 'linear', terms = [dict(var = 'meld3_alb_c', coef = -1.0)], offset = 3.5),
        dict(name = 'meld3_na_x_ln_bili', op = 'mul', vars = ['meld3_na_def', 'meld3_ln_bili']),
        dict(name = 'meld3_alb_x_ln_cr', op = 'mul', vars = ['meld3_alb_def', 'meld3_ln_cr']),
        dict(
            name = 'meld3_raw',
            op = 'linear',
            terms = [
                dict(var = 'sex_female', coef = 1.33),
                dict(var = 'meld3_ln_bili', coef = 4.56),
                dict(var = 'meld3_na_def', coef = 0.82),
                dict(var = 'meld3_na_x_ln_bili', coef = -0.24),
                dict(var = 'meld3_ln_inr', coef = 9.09),
                dict(var = 'meld3_ln_cr', coef = 11.14),
                dict(var = 'meld3_alb_def', coef = 1.85),
                dict(var = 'meld3_alb_x_ln_cr', coef = -1.83),
            ],
            offset = 6.0,
        ),
        dict(name = 'meld3_score', op = 'clamp', var = 'meld3_raw', lo = 6.0, hi = 40.0),
        # 2. Declarative Glasgow-Blatchford Bleeding Score (fact_agg sum)
        dict(name = 'gbs_score', op = 'fact_agg', prefix = 'gbs_pt:', agg = 'sum', default = 0.0),
        # 3. Declarative BISAP Acute Pancreatitis Severity Score (fact_agg sum)
        dict(name = 'bisap_score', op = 'fact_agg', prefix = 'bisap_pt:', agg = 'sum', default = 0.0),
        # 4. Declarative Maddrey Discriminant Function: 4.6 * (PT - PT_control) + bilirubin
        dict(
            name = 'maddrey_df',
            op = 'linear',
            terms = [
                dict(var = 'pt_seconds', coef = 4.6),
                dict(var = 'pt_control_seconds', coef = -4.6),
                dict(var = 'bilirubin', coef = 1.0),
            ],
            offset = 0.0,
        ),
        # 5. Declarative ACG DILI R-Factor: (ALT / ALT_ULN) / (ALP / ALP_ULN)
        dict(name = 'dili_alt_ratio', op = 'div', numerator = 'alt', denominator = 'alt_uln'),
        dict(name = 'dili_alp_ratio', op = 'div', numerator = 'alp', denominator = 'alp_uln'),
        dict(name = 'dili_r_factor', op = 'div', numerator = 'dili_alt_ratio', denominator = 'dili_alp_ratio'),
        # 6. Declarative SAAG: serum_albumin - ascitic_albumin
        dict(name = 'saag_g_dl', op = 'sub', left = 'albumin', right = 'ascitic_albumin'),
    ]

    rules: list[dict[str, Any]] = [
        # MELD 3.0 severity stratification (non-overlapping half-open intervals)
        _rule(
            'MELD3_MODERATE_TRANSPLANT_EVAL', 70,
            [_cmp('meld3_score', 'gte', 15.0), _cmp('meld3_score', 'lt', 20.0)],
            assert_facts = ['gastro_meld3:moderate'],
            outputs = [dict(name = 'meld3_score', from_bind = 'meld3_score', unit = 'pts'), dict(name = 'meld3_tier', value = 'moderate_transplant_eval')],
            alerts = ['gastro_alert:meld3:moderate_15_19:liver_transplant_evaluation'],
            citation = MELD3_CITATION,
            quote = 'MELD 3.0 >= 15 triggers formal liver transplant center referral and decompensated cirrhosis medication review.',
        ),
        _rule(
            'MELD3_HIGH_PRIORITY', 74,
            [_cmp('meld3_score', 'gte', 20.0), _cmp('meld3_score', 'lt', 30.0)],
            assert_facts = ['gastro_meld3:high'],
            outputs = [dict(name = 'meld3_score', from_bind = 'meld3_score', unit = 'pts'), dict(name = 'meld3_tier', value = 'high_90d_mortality')],
            alerts = ['gastro_alert:meld3:high_20_29:urgent_transplant_and_complication_surveillance'],
            citation = MELD3_CITATION,
            quote = 'MELD 3.0 20-29 carries substantial 90-day waitlist mortality; expedite transplant workup and avoid hepatotoxins/NSAIDs.',
        ),
        _rule(
            'MELD3_CRITICAL_HIGH', 78,
            [_cmp('meld3_score', 'gte', 30.0)],
            assert_facts = ['gastro_meld3:critical'],
            outputs = [dict(name = 'meld3_score', from_bind = 'meld3_score', unit = 'pts'), dict(name = 'meld3_tier', value = 'critical_priority_allocation')],
            alerts = ['gastro_alert:meld3:critical_gte_30:emergent_transplant_priority_icu'],
            citation = MELD3_CITATION,
            quote = 'MELD 3.0 >= 30 predicts very high 90-day mortality requiring urgent transplant allocation and ICU-level monitoring.',
        ),
        # Glasgow-Blatchford Score criterion feeders (gated on suspected UGIB context)
        _rule(
            'GBS_ACTIVE_UGIB_GATE', 92, [],
            any_conditions = ['condition:upper_gi_bleed', 'condition:gi_bleed', 'condition:variceal_hemorrhage', 'gastro_state:active_gi_bleed', 'gbs_flag:melena', 'gbs_flag:hematemesis', 'finding:hematemesis_or_melena'],
            assert_facts = ['gastro_state:ugib_eval'],
            citation = ACG_UGIB_CITATION,
            quote = 'Activate Glasgow-Blatchford Bleeding Score evaluation in suspected upper gastrointestinal bleeding.',
        ),
        _rule('GBS_BUN_2', 86, ['gastro_state:ugib_eval', _cmp('bun', 'gte', 18.2), _cmp('bun', 'lt', 22.4)], assert_facts = [dict(key = 'gbs_pt:bun', value = 2)], citation = ACG_UGIB_CITATION, quote = 'GBS BUN 18.2-22.3 mg/dL (+2).'),
        _rule('GBS_BUN_3', 86, ['gastro_state:ugib_eval', _cmp('bun', 'gte', 22.4), _cmp('bun', 'lt', 28.0)], assert_facts = [dict(key = 'gbs_pt:bun', value = 3)], citation = ACG_UGIB_CITATION, quote = 'GBS BUN 22.4-27.9 mg/dL (+3).'),
        _rule('GBS_BUN_4', 86, ['gastro_state:ugib_eval', _cmp('bun', 'gte', 28.0), _cmp('bun', 'lt', 70.0)], assert_facts = [dict(key = 'gbs_pt:bun', value = 4)], citation = ACG_UGIB_CITATION, quote = 'GBS BUN 28.0-69.9 mg/dL (+4).'),
        _rule('GBS_BUN_6', 86, ['gastro_state:ugib_eval', _cmp('bun', 'gte', 70.0)], assert_facts = [dict(key = 'gbs_pt:bun', value = 6)], citation = ACG_UGIB_CITATION, quote = 'GBS BUN >= 70.0 mg/dL (+6).'),
        _rule('GBS_HB_LT10', 86, ['gastro_state:ugib_eval', _cmp('hemoglobin', 'lt', 10.0)], assert_facts = [dict(key = 'gbs_pt:hb', value = 6)], citation = ACG_UGIB_CITATION, quote = 'GBS Hemoglobin < 10.0 g/dL (+6).'),
        _rule('GBS_HB_MALE_10_12', 86, ['gastro_state:ugib_eval', _cmp('sex_female', 'lt', 0.5), _cmp('hemoglobin', 'gte', 10.0), _cmp('hemoglobin', 'lt', 12.0)], assert_facts = [dict(key = 'gbs_pt:hb', value = 3)], citation = ACG_UGIB_CITATION, quote = 'GBS Male Hemoglobin 10.0-11.9 g/dL (+3).'),
        _rule('GBS_HB_MALE_12_13', 86, ['gastro_state:ugib_eval', _cmp('sex_female', 'lt', 0.5), _cmp('hemoglobin', 'gte', 12.0), _cmp('hemoglobin', 'lt', 13.0)], assert_facts = [dict(key = 'gbs_pt:hb', value = 1)], citation = ACG_UGIB_CITATION, quote = 'GBS Male Hemoglobin 12.0-12.9 g/dL (+1).'),
        _rule('GBS_HB_FEMALE_10_12', 86, ['gastro_state:ugib_eval', _cmp('sex_female', 'gte', 0.5), _cmp('hemoglobin', 'gte', 10.0), _cmp('hemoglobin', 'lt', 12.0)], assert_facts = [dict(key = 'gbs_pt:hb', value = 1)], citation = ACG_UGIB_CITATION, quote = 'GBS Female Hemoglobin 10.0-11.9 g/dL (+1).'),
        _rule('GBS_SBP_100_109', 86, ['gastro_state:ugib_eval', _cmp('sbp', 'gte', 100.0), _cmp('sbp', 'lt', 110.0)], assert_facts = [dict(key = 'gbs_pt:sbp', value = 1)], citation = ACG_UGIB_CITATION, quote = 'GBS SBP 100-109 mmHg (+1).'),
        _rule('GBS_SBP_90_99', 86, ['gastro_state:ugib_eval', _cmp('sbp', 'gte', 90.0), _cmp('sbp', 'lt', 100.0)], assert_facts = [dict(key = 'gbs_pt:sbp', value = 2)], citation = ACG_UGIB_CITATION, quote = 'GBS SBP 90-99 mmHg (+2).'),
        _rule('GBS_SBP_LT90', 86, ['gastro_state:ugib_eval', _cmp('sbp', 'lt', 90.0)], assert_facts = [dict(key = 'gbs_pt:sbp', value = 3)], citation = ACG_UGIB_CITATION, quote = 'GBS SBP < 90 mmHg (+3).'),
        _rule('GBS_HR_GTE100', 86, ['gastro_state:ugib_eval', _cmp('heart_rate', 'gte', 100.0)], assert_facts = [dict(key = 'gbs_pt:hr', value = 1)], citation = ACG_UGIB_CITATION, quote = 'GBS Heart Rate >= 100 bpm (+1).'),
        _rule('GBS_MELENA', 86, ['gastro_state:ugib_eval'], any_conditions = ['gbs_flag:melena', 'finding:hematemesis_or_melena'], assert_facts = [dict(key = 'gbs_pt:melena', value = 1)], citation = ACG_UGIB_CITATION, quote = 'GBS Melena (+1).'),
        _rule('GBS_SYNCOPE', 86, ['gastro_state:ugib_eval', 'gbs_flag:syncope'], assert_facts = [dict(key = 'gbs_pt:syncope', value = 2)], citation = ACG_UGIB_CITATION, quote = 'GBS Syncope (+2).'),
        _rule('GBS_HEPATIC', 86, ['gastro_state:ugib_eval'], any_conditions = ['condition:cirrhosis', 'chronic:cirrhosis', 'gastro_cond:liver_disease'], assert_facts = [dict(key = 'gbs_pt:hepatic', value = 2)], citation = ACG_UGIB_CITATION, quote = 'GBS Hepatic disease (+2).'),
        _rule('GBS_CARDIAC', 86, ['gastro_state:ugib_eval'], any_conditions = ['condition:heart_failure', 'chronic:heart_failure'], assert_facts = [dict(key = 'gbs_pt:cardiac', value = 2)], citation = ACG_UGIB_CITATION, quote = 'GBS Cardiac failure (+2).'),
        _rule(
            'GBS_OUT_VERY_LOW', 68,
            ['gastro_state:ugib_eval', _cmp('gbs_score', 'lte', 1.0)],
            outputs = [dict(name = 'gbs_triage', value = 'very_low_risk_outpatient_eligible')],
            citation = ACG_UGIB_CITATION,
            quote = 'ACG 2021 UGIB Guideline: GBS 0-1 identifies very-low-risk patients eligible for outpatient management.',
        ),
        _rule(
            'GBS_OUT_INTERMEDIATE', 72,
            ['gastro_state:ugib_eval', _cmp('gbs_score', 'gte', 2.0), _cmp('gbs_score', 'lt', 7.0)],
            assert_facts = ['gastro_ugib:active_bleed'],
            outputs = [dict(name = 'gbs_triage', value = 'inpatient_egd_within_24h')],
            alerts = ['gastro_alert:ugib:gbs_2_6:admit_and_egd_within_24h'],
            citation = ACG_UGIB_CITATION,
            quote = 'GBS 2-6 requires inpatient admission, IV PPI, restrictive transfusion (Hb < 7), and EGD within 24 hours.',
        ),
        _rule(
            'GBS_OUT_HIGH_RISK', 76,
            ['gastro_state:ugib_eval', _cmp('gbs_score', 'gte', 7.0)],
            assert_facts = ['gastro_ugib:active_bleed'],
            outputs = [dict(name = 'gbs_triage', value = 'high_risk_urgent_endoscopy_resuscitation')],
            alerts = ['gastro_alert:ugib:gbs_gte_7:high_risk_emergent_resuscitation_and_egd'],
            citation = ACG_UGIB_CITATION,
            quote = 'GBS >= 7 strongly predicts need for endoscopic intervention, transfusion, or surgery; initiate aggressive resuscitation and urgent EGD.',
        ),
        # BISAP Acute Pancreatitis Severity criterion feeders
        _rule(
            'BISAP_GATE', 92, [],
            any_conditions = ['condition:acute_pancreatitis', 'condition:pancreatitis', 'gastro_cond:pancreatitis'],
            assert_facts = ['gastro_state:pancreatitis_eval'],
            citation = ACG_PANCREATITIS_CITATION,
            quote = 'Activate BISAP acute pancreatitis severity scoring.',
        ),
        _rule('BISAP_BUN_GT25', 85, ['gastro_state:pancreatitis_eval', _cmp('bun', 'gt', 25.0)], assert_facts = [dict(key = 'bisap_pt:bun', value = 1)], citation = ACG_PANCREATITIS_CITATION, quote = 'BISAP BUN > 25 mg/dL (+1).'),
        _rule('BISAP_AMS', 85, ['gastro_state:pancreatitis_eval'], any_conditions = ['bisap_flag:impaired_mental_status', 'finding:hypotension_or_altered_mental', _cmp('gcs', 'lt', 15.0)], assert_facts = [dict(key = 'bisap_pt:ams', value = 1)], citation = ACG_PANCREATITIS_CITATION, quote = 'BISAP Impaired mental status / GCS < 15 (+1).'),
        _rule('BISAP_SIRS', 85, ['gastro_state:pancreatitis_eval', 'bisap_flag:sirs_gte_2'], assert_facts = [dict(key = 'bisap_pt:sirs', value = 1)], citation = ACG_PANCREATITIS_CITATION, quote = 'BISAP SIRS >= 2 criteria (+1).'),
        _rule('BISAP_AGE_GT60', 85, ['gastro_state:pancreatitis_eval', _cmp('age_years', 'gt', 60.0)], assert_facts = [dict(key = 'bisap_pt:age', value = 1)], citation = ACG_PANCREATITIS_CITATION, quote = 'BISAP Age > 60 years (+1).'),
        _rule('BISAP_PLEURAL_EFFUSION', 85, ['gastro_state:pancreatitis_eval', 'bisap_flag:pleural_effusion'], assert_facts = [dict(key = 'bisap_pt:pleural', value = 1)], citation = ACG_PANCREATITIS_CITATION, quote = 'BISAP Pleural effusion on imaging (+1).'),
        _rule(
            'BISAP_HIGH_MORTALITY', 74,
            ['gastro_state:pancreatitis_eval', _cmp('bisap_score', 'gte', 3.0)],
            outputs = [dict(name = 'bisap_score', from_bind = 'bisap_score', unit = 'pts'), dict(name = 'pancreatitis_severity', value = 'severe_high_mortality_icu')],
            alerts = ['gastro_alert:bisap:score_gte_3:severe_pancreatitis_icu_evaluation'],
            citation = ACG_PANCREATITIS_CITATION,
            quote = 'BISAP >= 3 predicts >15% mortality and persistent organ failure; prioritize ICU monitoring and goal-directed lactated Ringers resuscitation.',
        ),
        # Maddrey DF severe alcoholic hepatitis (>= 32)
        _rule(
            'MADDREY_DF_SEVERE_AH', 74,
            [_cmp('maddrey_df', 'gte', 32.0)],
            assert_facts = ['gastro_state:severe_alcoholic_hepatitis'],
            outputs = [dict(name = 'maddrey_df', from_bind = 'maddrey_df'), dict(name = 'alcoholic_hepatitis_severity', value = 'severe_consider_prednisolone')],
            alerts = ['gastro_alert:maddrey_df:gte_32:severe_alcoholic_hepatitis_steroid_eval'],
            citation = AASLD_AH_CITATION,
            quote = 'Maddrey DF >= 32 defines severe alcoholic hepatitis; evaluate for prednisolone 40 mg/day after excluding infection/GI bleed and reassess Day-7 Lille score.',
        ),
        # ACG DILI R-Factor Pattern Classification + active DILI trigger
        _rule(
            'DILI_ACTIVE_LAB_GATE', 84,
            [_cmp('dili_alt_ratio', 'gte', 3.0)],
            any_conditions = ['condition:dili', 'condition:suspected_dili', _cmp('dili_alt_ratio', 'gte', 5.0), _cmp('bilirubin', 'gte', 2.0)],
            assert_facts = ['gastro_state:active_dili'],
            citation = ACG_DILI_CITATION,
            quote = 'ALT >= 5x ULN or ALT >= 3x ULN with bilirubin >= 2x ULN (Hy Law) meets biochemical criteria for clinically significant DILI.',
        ),
        _rule(
            'DILI_HYS_LAW_ALERT', 80,
            [_cmp('dili_alt_ratio', 'gte', 3.0), _cmp('bilirubin', 'gte', 2.0), _cmp('dili_alp_ratio', 'lt', 2.0)],
            assert_facts = ['gastro_state:active_dili', 'gastro_state:hys_law'],
            outputs = [dict(name = 'dili_hys_law', value = 'positive_high_alf_mortality')],
            alerts = ['gastro_alert:dili:hys_law_positive:stop_culprit_urgent_hepatology'],
            citation = ACG_DILI_CITATION,
            quote = "Hy's Law (ALT >= 3x ULN + bilirubin >= 2x ULN without cholestasis) predicts >= 10% risk of acute liver failure/death; immediately stop culprit hepatotoxin.",
        ),
        _rule(
            'DILI_PATTERN_HEPATOCELLULAR', 72,
            ['gastro_state:active_dili', _cmp('dili_r_factor', 'gte', 5.0)],
            outputs = [dict(name = 'dili_r_factor', from_bind = 'dili_r_factor'), dict(name = 'dili_pattern', value = 'hepatocellular')],
            citation = ACG_DILI_CITATION, quote = 'R-factor >= 5.0 indicates hepatocellular DILI pattern.',
        ),
        _rule(
            'DILI_PATTERN_MIXED', 70,
            ['gastro_state:active_dili', _cmp('dili_r_factor', 'gt', 2.0), _cmp('dili_r_factor', 'lt', 5.0)],
            outputs = [dict(name = 'dili_r_factor', from_bind = 'dili_r_factor'), dict(name = 'dili_pattern', value = 'mixed')],
            citation = ACG_DILI_CITATION, quote = 'R-factor 2.0-5.0 indicates mixed hepatocellular-cholestatic DILI pattern.',
        ),
        _rule(
            'DILI_PATTERN_CHOLESTATIC', 68,
            ['gastro_state:active_dili', _cmp('dili_r_factor', 'lte', 2.0)],
            outputs = [dict(name = 'dili_r_factor', from_bind = 'dili_r_factor'), dict(name = 'dili_pattern', value = 'cholestatic')],
            citation = ACG_DILI_CITATION, quote = 'R-factor <= 2.0 indicates cholestatic DILI pattern.',
        ),
        # SAAG portal hypertension classification
        _rule(
            'SAAG_PORTAL_HYPERTENSION', 68,
            [_cmp('saag_g_dl', 'gte', 1.1)],
            assert_facts = ['gastro_ascites:portal_hypertension'],
            outputs = [dict(name = 'saag_g_dl', from_bind = 'saag_g_dl', unit = 'g/dL'), dict(name = 'ascites_etiology', value = 'portal_hypertension')],
            citation = SAAG_CITATION, quote = 'SAAG >= 1.1 g/dL indicates portal hypertension with 97% diagnostic accuracy.',
        ),
        _rule(
            'SAAG_NON_PORTAL', 68,
            [_cmp('saag_g_dl', 'lt', 1.1)],
            assert_facts = ['gastro_ascites:non_portal'],
            outputs = [dict(name = 'saag_g_dl', from_bind = 'saag_g_dl', unit = 'g/dL'), dict(name = 'ascites_etiology', value = 'non_portal_peritoneal_disease')],
            citation = SAAG_CITATION, quote = 'SAAG < 1.1 g/dL excludes portal hypertension; evaluate peritoneal carcinomatosis, TB peritonitis, or pancreatitis.',
        ),
    ]
    return binds, rules

def compile_gastro_kb(
    data: GastroReferenceData,
    *,
    specs_path: str | Path = GASTRO_SPECS_PATH,
) -> dict[str, Any]:
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    regimen_components: dict[str, list[str]] = specs.get('regimen_components') or {}
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    binds, reactive_rules = _compile_gastro_clinical_binds_and_rules()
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

    # 1. FDA NCTR DILIrank 2.0 (1,336 drugs)
    for slug, rec in sorted(data.dilirank2.items()):
        cite = f'{FDA_DILIRANK_2_CITATION} (LTKB:{rec.ltkb_id or "NA"})'
        qt = f'{rec.name}: DILIrank 2.0 vDILI-Concern={rec.concern}, SeverityClass={rec.severity_class}, LabelSection={rec.label_section or "NA"}.'
        _add_fact(f'dilirank2:{slug}:{rec.concern}', str(rec.severity_class), cite, qt)

    # 2. FDA NCTR DILIst (1,279 drugs binary human DILI)
    for slug, rec in sorted(data.dilist.items()):
        cls_lbl = 'positive' if rec.positive else 'negative'
        cite = f'{FDA_DILIST_CITATION} (DILIst:{rec.dilist_id or "NA"})'
        qt = f'{rec.name}: FDA DILIst human hepatotoxicity={cls_lbl} (Route={rec.route or "NA"}).'
        _add_fact(f'dilist:{slug}:{cls_lbl}', '1' if rec.positive else '0', cite, qt)

    # 3. Stanford UniTox Liver Toxicity (FDA DailyMed SPL)
    for slug, rec in sorted(data.unitox_liver.items()):
        cite = f'{UNITOX_LIVER_CITATION} (FDA SPL:{rec.spl_id or "NA"})'
        qt = rec.reasoning or f'{rec.raw_name}: UniTox liver toxicity tier = {rec.tier}.'
        _add_fact(f'unitox_liver:{slug}:{rec.tier}', rec.tier, cite, qt)

    # 4. OnSIDES v3.1.1 US FDA SPL GI Boxed Warnings & Warnings/Precautions
    for rec in data.onsides_gi:
        sec_lbl = 'bw' if rec.section == 'BW' else 'wp'
        qt = f'{rec.drug_name}: US FDA SPL {rec.section} GI toxicity ({rec.category}): {", ".join(rec.meddra_terms)}.'
        _add_fact(f'onsides_gi:{rec.drug_slug}:{rec.category}:{sec_lbl}', rec.section, ONSIDES_GI_CITATION, qt)

    # 5. DOID GI / Hepatobiliary / Pancreatic ontology is_a hierarchy
    for ch_slug, par_slug, ch_id, par_id, ch_nm, par_nm, xrefs in data.doid.isa_edges:
        qt = f'{ch_nm} ({ch_id}) is_a {par_nm} ({par_id})' + (f' [{xrefs}]' if xrefs else '')
        _add_fact(f'gastro_doid_isa:{ch_slug}:{par_slug}', ch_id, DOID_GASTRO_CITATION, qt)

    # 6. Drug classes, aliases, OpenFDA NDC brand bridge, and multi-drug regimens
    known_gastro_drugs: set[str] = (
        set(data.dilirank2) | set(data.dilist) | set(data.unitox_liver)
        | {r.drug_slug for r in data.onsides_gi}
    )
    for cls_name, members in sorted(drug_classes.items()):
        cslug = slugify_label(cls_name)
        for m in members:
            dslug = slugify_label(m)
            if dslug:
                known_gastro_drugs.add(dslug)
                _add_fact(f'gastro_class:{dslug}:{cslug}', 'true', ACG_UGIB_CITATION)

    for canon, aliases in sorted(drug_aliases.items()):
        cslug = slugify_label(canon)
        known_gastro_drugs.add(cslug)
        for al in aliases:
            aslug = slugify_label(al)
            if aslug and aslug != cslug:
                _add_fact(f'gastro_brand:{aslug}:{cslug}', 'true', 'Gastroenterology Brand/Generic Alias Bridge')

    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bslug = slugify_label(brand)
        if not bslug:
            continue
        for g in generics:
            gslug = slugify_label(g)
            if gslug and gslug != bslug and gslug in known_gastro_drugs:
                _add_fact(f'gastro_brand:{bslug}:{gslug}', 'true', 'OpenFDA NDC Directory')

    for reg, comps in sorted(regimen_components.items()):
        rslug = slugify_label(reg)
        for c in comps:
            cslug = slugify_label(c)
            if cslug:
                _add_fact(f'gastro_regimen_drug:{rslug}:{cslug}', 'true', ACG_UGIB_CITATION)

    # 7. Polymorphic pattern rules: normalization, DOID closure, syndrome-gated DILI/GI culprit attribution
    reactive_rules.extend([
        _rule('GASTRO_NORM_DRUG', 96, ['drug:{d}'], assert_facts = ['gastro_drug:{d}'], citation = ACG_UGIB_CITATION, quote = 'Normalize ordered drug into gastroenterology/hepatology safety namespace.'),
        _rule('GASTRO_NORM_HOME_MED', 96, ['home_med:{d}'], assert_facts = ['gastro_drug:{d}'], citation = ACG_UGIB_CITATION, quote = 'Normalize home medication into gastroenterology/hepatology safety namespace.'),
        _rule('GASTRO_NORM_ACTIVE_IV', 96, ['active_intervention:{d}'], assert_facts = ['gastro_drug:{d}'], citation = ACG_UGIB_CITATION, quote = 'Normalize active intervention into gastroenterology/hepatology safety namespace.'),
        _rule('GASTRO_NORM_COND', 96, ['condition:{c}'], assert_facts = ['gastro_cond:{c}'], citation = DOID_GASTRO_CITATION, quote = 'Normalize patient condition into GI/hepatobiliary DOID ontology namespace.'),
        _rule('GASTRO_NORM_CHRONIC', 96, ['chronic:{c}'], assert_facts = ['gastro_cond:{c}'], citation = DOID_GASTRO_CITATION, quote = 'Normalize chronic condition into GI/hepatobiliary DOID ontology namespace.'),
        _rule('GASTRO_DOID_CLOSURE', 95, ['gastro_cond:{c}', 'gastro_doid_isa:{c}:{p}'], assert_facts = ['gastro_cond:{p}'], citation = DOID_GASTRO_CITATION, quote = 'Transitive Human Disease Ontology (DOID) GI/hepatobiliary superclass propagation.'),
        _rule('GASTRO_BRAND_EXPAND', 95, ['gastro_drug:{b}', 'gastro_brand:{b}:{g}'], assert_facts = ['gastro_drug:{g}'], citation = 'OpenFDA NDC / Brand Bridge', quote = 'Expand brand or synonym into canonical gastroenterology generic ingredient.'),
        _rule('GASTRO_CLASS_EXPAND', 94, ['gastro_drug:{d}', 'gastro_class:{d}:{cls}'], assert_facts = ['gastro_class_active:{cls}'], citation = ACG_UGIB_CITATION, quote = 'Derive active gastroenterology pharmacologic class membership.'),
        _rule('GASTRO_REGIMEN_DECOMPOSE', 95, ['therapy.regimen:{r}', 'gastro_regimen_drug:{r}:{d}'], assert_facts = ['gastro_drug:{d}'], citation = ACG_UGIB_CITATION, quote = 'Decompose backward therapy regimen into gastroenterology drugs.'),
        # Syndrome-gated DILI culprit attribution (FDA DILIrank 2.0 vMOST + UniTox Liver Most)
        _rule(
            'GASTRO_DILI_CULPRIT_DILIRANK2_MOST', 64,
            ['gastro_drug:{d}', 'dilirank2:{d}:most', 'gastro_state:active_dili'],
            assert_facts = ['gastro_dili_culprit:{d}'],
            outputs = [dict(name = 'dili_culprit_{d}', value = 'fda_dilirank2_vmost_stop_agent')],
            alerts = ['gastro_suspect_dili_culprit:{d}:dilirank2_vmost:hold_and_evaluate'],
            citation = f'{FDA_DILIRANK_2_CITATION} & {ACG_DILI_CITATION}',
            quote = 'During active DILI, flag concomitant FDA DILIrank 2.0 vMOST-DILI-concern drugs for immediate discontinuation.',
        ),
        _rule(
            'GASTRO_DILI_CULPRIT_UNITOX_MOST', 60,
            ['gastro_drug:{d}', 'unitox_liver:{d}:most', 'gastro_state:active_dili'],
            assert_facts = ['gastro_dili_culprit:{d}'],
            alerts = ['gastro_suspect_dili_culprit:{d}:unitox_liver_most:review_hepatotoxin'],
            citation = UNITOX_LIVER_CITATION,
            quote = 'During active DILI, flag concomitant Stanford UniTox Most-Liver-Toxicity medications for hepatotoxicity causality review.',
        ),
        # Syndrome-gated OnSIDES GI Boxed Warning culprit attribution (GIB & Pancreatitis)
        _rule(
            'GASTRO_ACTIVE_GIB_CULPRIT_GATE', 66,
            [],
            any_conditions = ['gastro_state:active_gi_bleed', 'gastro_ugib:active_bleed'],
            assert_facts = ['gastro_gib:confirmed'],
            citation = ONSIDES_GI_CITATION,
            quote = 'Gate active GI bleeding culprit attribution without introducing TMS cycles.',
        ),
        _rule(
            'GASTRO_GIB_CULPRIT_ONSIDES_BW', 62,
            ['gastro_drug:{d}', 'onsides_gi:{d}:gi_bleed_or_ulcer:bw', 'gastro_gib:confirmed'],
            alerts = ['gastro_suspect_gib_culprit:{d}:fda_boxed_warning_gi_bleed'],
            citation = ONSIDES_GI_CITATION,
            quote = 'Active GI hemorrhage with concomitant drug carrying a US FDA Boxed Warning for GI bleeding/ulceration.',
        ),
        _rule(
            'GASTRO_PANCREATITIS_CULPRIT_ONSIDES_BW', 62,
            ['gastro_drug:{d}', 'onsides_gi:{d}:pancreatitis:bw', 'gastro_state:pancreatitis_eval'],
            alerts = ['gastro_suspect_pancreatitis_culprit:{d}:fda_boxed_warning_pancreatitis'],
            citation = ONSIDES_GI_CITATION,
            quote = 'Active acute pancreatitis with concomitant drug carrying a US FDA Boxed Warning for pancreatitis.',
        ),
    ])

    for single_reg in ('omeprazole', 'esomeprazole', 'pantoprazole', 'ibuprofen', 'morphine', 'propranolol', 'carvedilol', 'loperamide', 'oral_vancomycin', 'fidaxomicin'):
        reactive_rules.append(_rule(
            f'GASTRO_BRIDGE_REG_{single_reg}', 95,
            [f'therapy.regimen:{single_reg}'],
            assert_facts = [f'gastro_drug:{single_reg}'],
            citation = ACG_UGIB_CITATION,
            quote = f'Bridge backward therapy candidate {single_reg} into gastroenterology safety screening.',
        ))

    # 8. Declarative safety rules from gastro_specs.yml
    for rspec in safety_specs:
        rid = str(rspec['id'])
        sev = str(rspec.get('severity', 'avoid')).lower()
        apfx = 'gastro_avoid' if sev == 'avoid' else 'gastro_caution'
        hazard = slugify_label(rspec['hazard'])
        gate = slugify_label(rspec['gate'])
        sal = 72 if sev == 'avoid' else 62
        cite = str(rspec.get('citation') or ACG_UGIB_CITATION)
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
                gate_fact = f'gastro_gate:{slugify_label(rid)}'
                reactive_rules.append(_rule(
                    f'{rid}_GATE', 84,
                    base_conds if base_conds else [],
                    any_conditions = any_c,
                    assert_facts = [gate_fact],
                    citation = cite, quote = qt,
                ))
                pat_conds: list[str | dict[str, Any]] = ['gastro_drug:{d}', f'gastro_class:{{d}}:{cslug}', gate_fact]
            else:
                pat_conds = ['gastro_drug:{d}', f'gastro_class:{{d}}:{cslug}', *base_conds]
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
                    d_rid, sal, [f'gastro_drug:{dslug}', *base_conds],
                    any_conditions = any_c or None,
                    assert_facts = [f'{apfx}_hit:{dslug}:{hazard}'],
                    alerts = [f'{apfx}:{dslug}:{hazard}:{gate}'],
                    citation = cite, quote = qt,
                ))

    # 9. INTERNIST-1 Gastroenterology & Hepatology Syndromic Differential (10 syndromes)
    hyp_findings = [
        dict(id = 'hematemesis_or_melena', name = 'Hematemesis, coffee-ground emesis, or melena', category = 'gi_bleed', import_level = 5, cost = 1),
        dict(id = 'portal_hypertension_stigmata', name = 'Known cirrhosis, portal hypertension, splenomegaly, or varices', category = 'hepatic', import_level = 4, cost = 1),
        dict(id = 'nsaid_or_hpylori_epigastric_pain', name = 'Epigastric burning pain with NSAID use or H. pylori history', category = 'gi_bleed', import_level = 4, cost = 1),
        dict(id = 'epigastric_pain_radiating_back', name = 'Severe epigastric pain radiating straight through to back', category = 'pancreas', import_level = 4, cost = 1),
        dict(id = 'lipase_gte_3x_uln', name = 'Serum lipase or amylase >= 3x upper limit of normal', category = 'labs', import_level = 5, cost = 2),
        dict(id = 'gallstones_or_heavy_alcohol', name = 'Cholelithiasis, heavy alcohol intake, or hypertriglyceridemia > 1000', category = 'history', import_level = 3, cost = 1),
        dict(id = 'ruq_pain_fever_jaundice', name = 'Charcot triad (RUQ pain, fever/rigors, jaundice)', category = 'biliary', import_level = 5, cost = 1),
        dict(id = 'biliary_ductal_dilation', name = 'Biliary ductal dilation / choledocholithiasis on US/MRCP', category = 'imaging', import_level = 5, cost = 2),
        dict(id = 'hypotension_or_altered_mental', name = 'Septic shock or altered mental status (Reynolds pentad)', category = 'systemic', import_level = 4, cost = 1),
        dict(id = 'cirrhosis_ascites_abdominal_pain', name = 'Cirrhosis with ascites and new fever or diffuse abdominal pain', category = 'hepatic', import_level = 4, cost = 1),
        dict(id = 'ascitic_pmn_gte_250', name = 'Ascitic fluid absolute neutrophil count (PMN) >= 250 cells/uL', category = 'paracentesis', import_level = 5, cost = 2),
        dict(id = 'saag_gte_1_1', name = 'Serum-ascites albumin gradient (SAAG) >= 1.1 g/dL', category = 'paracentesis', import_level = 4, cost = 2),
        dict(id = 'acute_coagulopathy_inr_gte_1_5', name = 'Acute coagulopathy (INR >= 1.5) without pre-existing cirrhosis', category = 'hepatic', import_level = 5, cost = 2),
        dict(id = 'hepatic_encephalopathy_asterixis', name = 'New hepatic encephalopathy / asterixis / confusion', category = 'neuro_hepatic', import_level = 5, cost = 1),
        dict(id = 'hepatotoxin_or_apap_exposure', name = 'Recent acetaminophen overdose or DILIrank vMOST hepatotoxin exposure', category = 'toxicology', import_level = 5, cost = 1),
        dict(id = 'ast_alt_ratio_gte_2_heavy_etoh', name = 'Heavy chronic alcohol use with AST:ALT >= 2 (both < 400 U/L)', category = 'hepatic', import_level = 5, cost = 2),
        dict(id = 'rapid_onset_jaundice_bili_gt_3', name = 'Rapid-onset jaundice (bilirubin > 3 mg/dL) with leukocytosis/neutrophilia', category = 'hepatic', import_level = 4, cost = 2),
        dict(id = 'bloody_diarrhea_gte_6_day', name = '>= 6 bloody stools/day with urgency/tenesmus (Truelove-Witts)', category = 'colitis', import_level = 5, cost = 1),
        dict(id = 'systemic_toxicity_tachy_fever_crp', name = 'Systemic toxicity (HR > 90, T > 37.8C, Hb < 10.5, or ESR > 30/CRP > 30)', category = 'colitis', import_level = 4, cost = 2),
        dict(id = 'known_ulcerative_colitis', name = 'Known ulcerative colitis or endoscopic continuous mucosal ulceration', category = 'colitis', import_level = 4, cost = 2),
        dict(id = 'watery_diarrhea_post_antibiotic', name = 'Profuse watery diarrhea following recent antibiotic or PPI exposure', category = 'colitis', import_level = 4, cost = 1),
        dict(id = 'cdiff_toxin_or_pcr_positive', name = 'Stool Clostridioides difficile toxin EIA / NAAT positive with leukocytosis', category = 'microbiology', import_level = 5, cost = 2),
        dict(id = 'pain_out_of_proportion_to_exam', name = 'Sudden severe abdominal pain out of proportion to benign abdominal exam', category = 'vascular', import_level = 5, cost = 1),
        dict(id = 'afib_or_vascular_embolic_risk', name = 'Atrial fibrillation, recent MI, or severe atherosclerotic disease', category = 'vascular', import_level = 4, cost = 1),
        dict(id = 'lactic_acidosis_cta_sma_occlusion', name = 'Elevated serum lactate / metabolic acidosis or SMA occlusion on CTA', category = 'vascular', import_level = 5, cost = 3),
    ]
    hyp_profiles = [
        dict(
            id = 'variceal_upper_gi_hemorrhage', name = 'Esophageal / Gastric Variceal Hemorrhage', category = 'gi_bleed', critical = True,
            profile = [
                dict(finding_id = 'hematemesis_or_melena', evoking = 4, frequency = 5),
                dict(finding_id = 'portal_hypertension_stigmata', evoking = 5, frequency = 5),
                dict(finding_id = 'hypotension_or_altered_mental', evoking = 3, frequency = 4),
            ],
        ),
        dict(
            id = 'peptic_ulcer_hemorrhage', name = 'Peptic Ulcer Upper GI Hemorrhage', category = 'gi_bleed', critical = True,
            profile = [
                dict(finding_id = 'hematemesis_or_melena', evoking = 4, frequency = 5),
                dict(finding_id = 'nsaid_or_hpylori_epigastric_pain', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'acute_pancreatitis', name = 'Acute Pancreatitis (Revised Atlanta Criteria)', category = 'pancreas', critical = True,
            profile = [
                dict(finding_id = 'epigastric_pain_radiating_back', evoking = 4, frequency = 5),
                dict(finding_id = 'lipase_gte_3x_uln', evoking = 5, frequency = 5),
                dict(finding_id = 'gallstones_or_heavy_alcohol', evoking = 3, frequency = 4),
            ],
        ),
        dict(
            id = 'acute_cholangitis', name = 'Acute Ascending Cholangitis (Tokyo 2018)', category = 'biliary', critical = True,
            profile = [
                dict(finding_id = 'ruq_pain_fever_jaundice', evoking = 5, frequency = 5),
                dict(finding_id = 'biliary_ductal_dilation', evoking = 5, frequency = 5),
                dict(finding_id = 'hypotension_or_altered_mental', evoking = 3, frequency = 3),
            ],
        ),
        dict(
            id = 'spontaneous_bacterial_peritonitis', name = 'Spontaneous Bacterial Peritonitis (SBP)', category = 'hepatic', critical = True,
            profile = [
                dict(finding_id = 'cirrhosis_ascites_abdominal_pain', evoking = 4, frequency = 5),
                dict(finding_id = 'ascitic_pmn_gte_250', evoking = 5, frequency = 5),
                dict(finding_id = 'saag_gte_1_1', evoking = 3, frequency = 5),
            ],
        ),
        dict(
            id = 'acute_liver_failure_dili', name = 'Acute Liver Failure / Fulminant DILI', category = 'hepatic', critical = True,
            profile = [
                dict(finding_id = 'acute_coagulopathy_inr_gte_1_5', evoking = 5, frequency = 5),
                dict(finding_id = 'hepatic_encephalopathy_asterixis', evoking = 5, frequency = 5),
                dict(finding_id = 'hepatotoxin_or_apap_exposure', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'alcoholic_hepatitis', name = 'Severe Alcoholic Hepatitis', category = 'hepatic',
            profile = [
                dict(finding_id = 'ast_alt_ratio_gte_2_heavy_etoh', evoking = 5, frequency = 5),
                dict(finding_id = 'rapid_onset_jaundice_bili_gt_3', evoking = 4, frequency = 5),
                dict(finding_id = 'portal_hypertension_stigmata', evoking = 2, frequency = 4),
            ],
        ),
        dict(
            id = 'acute_severe_ulcerative_colitis', name = 'Acute Severe Ulcerative Colitis (Truelove-Witts)', category = 'ibd', critical = True,
            profile = [
                dict(finding_id = 'bloody_diarrhea_gte_6_day', evoking = 5, frequency = 5),
                dict(finding_id = 'systemic_toxicity_tachy_fever_crp', evoking = 4, frequency = 5),
                dict(finding_id = 'known_ulcerative_colitis', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'clostridioides_difficile_colitis', name = 'Clostridioides difficile Infection / Colitis', category = 'colitis',
            profile = [
                dict(finding_id = 'watery_diarrhea_post_antibiotic', evoking = 4, frequency = 5),
                dict(finding_id = 'cdiff_toxin_or_pcr_positive', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'acute_mesenteric_ischemia', name = 'Acute Mesenteric Ischemia', category = 'vascular', critical = True,
            profile = [
                dict(finding_id = 'pain_out_of_proportion_to_exam', evoking = 5, frequency = 5),
                dict(finding_id = 'afib_or_vascular_embolic_risk', evoking = 4, frequency = 4),
                dict(finding_id = 'lactic_acidosis_cta_sma_occlusion', evoking = 5, frequency = 5),
            ],
        ),
    ]

    # 10. MYCIN Backward Gastroenterology Pharmacotherapy Ladders (4 closed-loop ladders)
    backward_kb = dict(
        name = 'Gastroenterology & Hepatology Pharmacotherapy Ladders',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'gerd_ppi_on_clopidogrel', kind = 'bool'),
            dict(context = 'patient', name = 'cirrhosis_analgesia', kind = 'bool'),
            dict(context = 'patient', name = 'variceal_prophylaxis', kind = 'bool'),
            dict(context = 'patient', name = 'acute_colitis_diarrhea_tx', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Ladder 1: Acid suppression on clopidogrel: omeprazole (vetoed) -> esomeprazole (vetoed) -> pantoprazole (cleared)
            dict(
                id = 'GASTRO_PPI_OMEPRAZOLE', cf = 0.92,
                premises = [dict(context = 'patient', param = 'gerd_ppi_on_clopidogrel', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'omeprazole')],
                citation = 'ACG GERD Guideline & FDA Clopidogrel/CYP2C19 Warning',
                quote = 'Omeprazole is first-line OTC PPI except when co-prescribed with clopidogrel (CYP2C19 inhibition).',
            ),
            dict(
                id = 'GASTRO_PPI_ESOMEPRAZOLE', cf = 0.86,
                premises = [dict(context = 'patient', param = 'gerd_ppi_on_clopidogrel', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'esomeprazole')],
                citation = 'FDA Clopidogrel/Esomeprazole CYP2C19 Interaction Warning',
                quote = 'Esomeprazole likewise inhibits CYP2C19 and reduces active clopidogrel metabolite.',
            ),
            dict(
                id = 'GASTRO_PPI_PANTOPRAZOLE', cf = 0.80,
                premises = [dict(context = 'patient', param = 'gerd_ppi_on_clopidogrel', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'pantoprazole')],
                citation = 'ACG Upper GI Bleeding & Cardiology DAPT Gastroprotection Consensus',
                quote = 'Pantoprazole has minimal CYP2C19 inhibition and is the preferred PPI for gastroprotection during clopidogrel therapy.',
            ),
            # Ladder 2: Cirrhosis analgesia: ibuprofen (vetoed) -> morphine (vetoed in HE/Child-C) -> acetaminophen_low_dose (<=2g/d)
            dict(
                id = 'GASTRO_CIRR_ANALG_IBUPROFEN', cf = 0.90,
                premises = [dict(context = 'patient', param = 'cirrhosis_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ibuprofen')],
                citation = 'AASLD Cirrhosis Analgesia Guidance (NSAID Contraindication)',
                quote = 'NSAIDs precipitate variceal/ulcer GI hemorrhage and HRS in cirrhosis.',
            ),
            dict(
                id = 'GASTRO_CIRR_ANALG_MORPHINE', cf = 0.84,
                premises = [dict(context = 'patient', param = 'cirrhosis_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'morphine')],
                citation = 'AASLD Hepatic Encephalopathy Guideline',
                quote = 'Avoid opioids in hepatic encephalopathy or Child-Pugh C cirrhosis due to hepatic coma.',
            ),
            dict(
                id = 'GASTRO_CIRR_ANALG_LOW_APAP', cf = 0.78,
                premises = [dict(context = 'patient', param = 'cirrhosis_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'acetaminophen_low_dose')],
                citation = 'AASLD Cirrhosis Pain Management Consensus',
                quote = 'Low-dose acetaminophen (<= 2 g/day) is the safest first-line analgesic in chronic cirrhosis without active ALF.',
            ),
            # Ladder 3: Variceal bleeding prophylaxis: carvedilol -> propranolol -> EVL (endoscopic band ligation) when NSBB window closed!
            dict(
                id = 'GASTRO_VARICEAL_CARVEDILOL', cf = 0.92,
                premises = [dict(context = 'patient', param = 'variceal_prophylaxis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'carvedilol')],
                citation = BAVENO_VII_CITATION,
                quote = 'Carvedilol is the preferred first-line NSBB for portal hypertension unless SBP < 90, Na < 130, SBP infection, or asthma.',
            ),
            dict(
                id = 'GASTRO_VARICEAL_PROPRANOLOL', cf = 0.86,
                premises = [dict(context = 'patient', param = 'variceal_prophylaxis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'propranolol')],
                citation = BAVENO_VII_CITATION,
                quote = 'Traditional NSBBs are contraindicated once the Baveno VII hemodynamic window closes or in asthma.',
            ),
            dict(
                id = 'GASTRO_VARICEAL_EVL', cf = 0.80,
                premises = [dict(context = 'patient', param = 'variceal_prophylaxis', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'evl_endoscopic_band_ligation')],
                citation = BAVENO_VII_CITATION,
                quote = 'Endoscopic variceal band ligation (EVL) is the safe prophylaxis alternative when NSBBs are contraindicated.',
            ),
            # Ladder 4: Acute colitis/diarrhea: loperamide (vetoed in C. diff / ASUC) -> fidaxomicin (cleared!)
            dict(
                id = 'GASTRO_COLITIS_LOPERAMIDE', cf = 0.90,
                premises = [dict(context = 'patient', param = 'acute_colitis_diarrhea_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'loperamide')],
                citation = 'ACG 2021 C. difficile & ASUC Guidelines',
                quote = 'Loperamide is contraindicated in C. difficile colitis or acute severe UC due to toxic megacolon.',
            ),
            dict(
                id = 'GASTRO_COLITIS_FIDAXOMICIN', cf = 0.82,
                premises = [dict(context = 'patient', param = 'acute_colitis_diarrhea_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'fidaxomicin')],
                citation = 'IDSA/SHEA 2021 Focused Update on Clostridioides difficile Infection',
                quote = 'Fidaxomicin is preferred first-line therapy for initial and recurrent C. difficile infection with lower recurrence rates.',
            ),
        ],
    )

    units = dict(
        bilirubin = dict(canonical = 'mg/dL', analyte = 'bilirubin'),
        serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine'),
        albumin = dict(canonical = 'g/dL', analyte = 'albumin'),
        ascitic_albumin = dict(canonical = 'g/dL', analyte = 'albumin'),
        sodium = dict(canonical = 'mEq/L', analyte = 'electrolyte'),
        bun = dict(canonical = 'mg/dL', analyte = 'bun'),
        hemoglobin = dict(canonical = 'g/dL', analyte = 'hemoglobin'),
        sbp = dict(canonical = 'mmHg', analyte = 'pressure'),
    )

    return dict(
        name = 'Gastroenterology & Hepatology Clinical Safety, MELD 3.0, UGIB, DILIrank 2.0/DILIst & DOID KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Gastroenterology & Hepatology Acute Syndromic Differential',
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
                fda_dilirank2 = FDA_DILIRANK_2_CITATION,
                fda_dilist = FDA_DILIST_CITATION,
                unitox_liver = UNITOX_LIVER_CITATION,
                onsides_gi = ONSIDES_GI_CITATION,
                doid_gastro = DOID_GASTRO_CITATION,
                meld3 = MELD3_CITATION,
                acg_ugib = ACG_UGIB_CITATION,
                acg_pancreatitis = ACG_PANCREATITIS_CITATION,
                acg_dili = ACG_DILI_CITATION,
                baveno_vii = BAVENO_VII_CITATION,
            ),
            urls = dict(
                fda_dilirank2 = FDA_DILIRANK_2_XLSX_URL,
                fda_dilist = FDA_DILIST_XLSX_URL,
                unitox_liver = UNITOX_LIVER_CSV_URL,
                onsides = ONSIDES_ZIP_URL,
                doid_obo = DOID_OBO_URL,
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

_GASTRO_KB_CACHE: dict[str, dict[str, Any]] = {}
_GASTRO_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_gastro_kb(
    output_path: str | Path = DEFAULT_GASTRO_KB_PATH,
    *,
    dilirank_path: str | Path | None = None,
    dilist_path: str | Path | None = None,
    unitox_liver_path: str | Path | None = None,
    onsides_path: str | Path | None = None,
    doid_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/gastro',
    specs_path: str | Path = GASTRO_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)
    parent_cache = cdir.parent

    # Reuse shared parent cache files if already present
    dr_path = Path(dilirank_path) if exists(dilirank_path) else (
        parent_cache / 'fda_dilirank.bin' if (parent_cache / 'fda_dilirank.bin').exists() else cdir / 'fda_dilirank2.xlsx'
    )
    if not dr_path.exists():
        download_fda_dilirank(dr_path)

    dl_path = Path(dilist_path) if exists(dilist_path) else cdir / 'fda_dilist.xlsx'
    if not dl_path.exists():
        download_fda_dilist_xlsx(dl_path)

    ul_path = Path(unitox_liver_path) if exists(unitox_liver_path) else cdir / 'unitox_liver.csv'
    if not ul_path.exists():
        download_unitox_csv(ul_path, url = UNITOX_LIVER_CSV_URL)

    ons_cand = Path(onsides_path) if exists(onsides_path) else (
        parent_cache / 'onsides-v3.1.1.zip' if (parent_cache / 'onsides-v3.1.1.zip').exists() else cdir / 'onsides-v3.1.1.zip'
    )
    if not ons_cand.exists():
        download_onsides_zip(ons_cand)

    doid_cand = Path(doid_path) if exists(doid_path) else (
        parent_cache / 'id' / 'doid.obo' if (parent_cache / 'id' / 'doid.obo').exists() else cdir / 'doid.obo'
    )
    if not doid_cand.exists():
        download_doid_obo(doid_cand)

    ndc_map: dict[str, list[str]] = {}
    cand_ndc = Path(ndc_path) if exists(ndc_path) else parent_cache / 'drug-ndc-0001-of-0001.json.zip'
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}

    ref = GastroReferenceData(
        dilirank2 = parse_fda_dilirank2_xlsx(dr_path),
        dilist = parse_fda_dilist_xlsx(dl_path),
        unitox_liver = parse_unitox_csv(ul_path),
        onsides_gi = parse_onsides_specialty_ades(ons_cand, _ONSIDES_GI_PATTERNS),
        doid = parse_doid_subtrees_obo(doid_cand, GASTRO_DOID_ROOTS),
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_gastro_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _GASTRO_KB_CACHE.clear()
    _GASTRO_ENGINE_CACHE.clear()
    return kb

def load_gastro_kb(path: str | Path = DEFAULT_GASTRO_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _GASTRO_KB_CACHE:
        _GASTRO_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_GASTRO_KB_CACHE[key])

def build_gastro_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_GASTRO_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_gastro_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _GASTRO_ENGINE_CACHE:
        _GASTRO_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_gastro_kb(path), backend = backend)
    return _GASTRO_ENGINE_CACHE[ckey]

def compose_with_gastro(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    gastro_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    gkb = gastro_kb if exists(gastro_kb) else load_gastro_kb()
    return compose_expert_kbs(
        base_kb, gkb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_gastro(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    gastro_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_gastro(
        base_kb, gastro_kb = gastro_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def check_gastro_safety(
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
    eng = engine if exists(engine) else build_gastro_engine(backend = backend)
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
    avoid = [a for a in alerts if a.startswith('gastro_avoid:')]
    caution = [a for a in alerts if a.startswith('gastro_caution:')]
    dili_suspects = [a for a in alerts if a.startswith('gastro_suspect_dili_culprit:')]
    gi_suspects = [a for a in alerts if a.startswith(('gastro_suspect_gib_culprit:', 'gastro_suspect_pancreatitis_culprit:'))]
    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        dili_suspect_alerts = dili_suspects,
        gi_suspect_alerts = gi_suspects,
        alerts = alerts,
        meld3_score = dm.get('meld3_score'),
        gbs_score = int(round(dm.get('gbs_score', 0.0))),
        bisap_score = int(round(dm.get('bisap_score', 0.0))),
        maddrey_df = dm.get('maddrey_df'),
        dili_r_factor = dm.get('dili_r_factor'),
        saag_g_dl = dm.get('saag_g_dl'),
        outputs = outputs,
        active_rule_provenance = prov,
        hypotheses = out.get('hypotheses'),
    )
