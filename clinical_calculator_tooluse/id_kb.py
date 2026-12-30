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
from clinical_calculator_tooluse.nephro_kb import (
    _cmp,
    _not_present,
    _present,
    _rule,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    OpenFDANDCData,
    _download_file,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_ID_KB_PATH = KB_DIR / 'id_clinical.json.gz'
ID_SPECS_PATH = KB_DIR / 'id_specs.yml'

EUCAST_BREAKPOINTS_CSV_URL = (
    'https://raw.githubusercontent.com/msberends/AMR/main/data-raw/breakpoints_eucast.csv'
)
WHO_AWARE_2023_XLSX_URL = (
    'https://iris.who.int/server/api/core/bitstreams/abba5c2a-8457-431c-9695-16cb2317dd0e/content'
)
DOID_OBO_URL = (
    'https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo'
)

EUCAST_2026_CITATION = (
    'EUCAST Clinical Breakpoint Tables v16.1 (2026) & Antifungal Breakpoint Tables v12.1 (via msberends/AMR)'
)
WHO_AWARE_CITATION = (
    'WHO AWaRe (Access, Watch, Reserve) Classification of Antibiotics for Evaluation and Monitoring of Use, 2023 (WHO/MHP/HPS/EML/2023.04)'
)
DOID_ID_CITATION = (
    'Human Disease Ontology (DOID:0050117, disease by infectious agent — OBO Foundry)'
)
SEPSIS3_CITATION = 'Singer M et al., JAMA 2016;315(8):801-810 (Sepsis-3 SOFA & qSOFA Consensus Definitions)'
LRINEC_CITATION = 'Wong CH et al., Crit Care Med 2004;32(7):1535-1541 (LRINEC Score for Necrotizing Fasciitis)'
DUKE_ISCVID_CITATION = 'Fowler VG et al., Clin Infect Dis 2023;77(4):518-526 (2023 Duke-ISCVID Infective Endocarditis Criteria)'
NIH_HIV_OI_CITATION = 'NIH/CDC/HIVMA Guidelines for the Prevention and Treatment of Opportunistic Infections in Adults and Adolescents with HIV'
IDSA_ID_CITATION = 'IDSA Clinical Practice Guidelines (MRSA, Meningitis, Candidiasis, AMR, UTI, Febrile Neutropenia)'

DEFAULT_HTTP_TIMEOUT = 60.
_XLSX_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'

# Canonical EUCAST/WHONET antimicrobial code -> canonical drug slug map (all 97 EUCAST 2026 codes)
EUCAST_AB_TO_SLUG: dict[str, str] = {
    'AMB': 'amphotericin_b',
    'AMC': 'amoxicillin_clavulanate',
    'AMK': 'amikacin',
    'AMP': 'ampicillin',
    'AMX': 'amoxicillin',
    'ANI': 'anidulafungin',
    'ATM': 'aztreonam',
    'AZA': 'aztreonam_avibactam',
    'AZM': 'azithromycin',
    'BDQ': 'bedaquiline',
    'BPR': 'ceftobiprole',
    'CAZ': 'ceftazidime',
    'CEC': 'cefaclor',
    'CFM': 'cefixime',
    'CFR': 'cefadroxil',
    'CHL': 'chloramphenicol',
    'CIP': 'ciprofloxacin',
    'CLI': 'clindamycin',
    'CLR': 'clarithromycin',
    'COL': 'colistin',
    'CPD': 'cefpodoxime',
    'CPT': 'ceftaroline',
    'CRO': 'ceftriaxone',
    'CTB': 'ceftibuten',
    'CTX': 'cefotaxime',
    'CXM': 'cefuroxime',
    'CZA': 'ceftazidime_avibactam',
    'CZO': 'cefazolin',
    'CZT': 'ceftolozane_tazobactam',
    'DAL': 'dalbavancin',
    'DAP': 'daptomycin',
    'DFX': 'delafloxacin',
    'DLM': 'delamanid',
    'DOR': 'doripenem',
    'DOX': 'doxycycline',
    'ERV': 'eravacycline',
    'ERY': 'erythromycin',
    'ETP': 'ertapenem',
    'FDC': 'cefiderocol',
    'FDX': 'fidaxomicin',
    'FEP': 'cefepime',
    'FLU': 'fluconazole',
    'FOS': 'fosfomycin',
    'FOX': 'cefoxitin',
    'FPE': 'cefepime_enmetazobactam',
    'FUS': 'fusidic_acid',
    'GEN': 'gentamicin',
    'GEP': 'gepotidacin',
    'IMR': 'imipenem_relebactam',
    'IPM': 'imipenem',
    'ISV': 'isavuconazole',
    'ITR': 'itraconazole',
    'LEX': 'cephalexin',
    'LMU': 'lefamulin',
    'LNZ': 'linezolid',
    'LVX': 'levofloxacin',
    'MEC': 'mecillinam',
    'MEM': 'meropenem',
    'MEV': 'meropenem_vaborbactam',
    'MFX': 'moxifloxacin',
    'MIF': 'micafungin',
    'MNO': 'minocycline',
    'MTR': 'metronidazole',
    'MUP': 'mupirocin',
    'NAL': 'nalidixic_acid',
    'NEO': 'neomycin',
    'NIT': 'nitrofurantoin',
    'NOR': 'norfloxacin',
    'NTR': 'nitroxoline',
    'OFX': 'ofloxacin',
    'ORI': 'oritavancin',
    'OXA': 'oxacillin',
    'PEF': 'pefloxacin',
    'PEN': 'penicillin_g',
    'PIP': 'piperacillin',
    'POS': 'posaconazole',
    'QDA': 'quinupristin_dalfopristin',
    'RIF': 'rifampin',
    'RTP': 'retapamulin',
    'RXT': 'roxithromycin',
    'RZF': 'rezafungin',
    'SAM': 'ampicillin_sulbactam',
    'SPT': 'spectinomycin',
    'STR1': 'streptomycin',
    'SXT': 'trimethoprim_sulfamethoxazole',
    'TCC': 'ticarcillin_clavulanate',
    'TCY': 'tetracycline',
    'TEC': 'teicoplanin',
    'TEM': 'temocillin',
    'TGC': 'tigecycline',
    'TLV': 'telavancin',
    'TMP': 'trimethoprim',
    'TOB': 'tobramycin',
    'TZD': 'tedizolid',
    'TZP': 'piperacillin_tazobactam',
    'VAN': 'vancomycin',
    'VOR': 'voriconazole',
}

# Canonical EUCAST/AMR microorganism code -> canonical organism slug (all 84 EUCAST 2026 codes)
EUCAST_MO_TO_SLUG: dict[str, str] = {
    'B_ACHRMB_XYLS': 'achromobacter_xylosoxidans',
    'B_ACNTB': 'acinetobacter_spp',
    'B_AERCC_SNGN': 'aerococcus_sanguinicola',
    'B_AERCC_URIN': 'aerococcus_urinae',
    'B_AERMN': 'aeromonas_spp',
    'B_BCLLS': 'bacillus_spp',
    'B_BCLLS_ANTH': 'bacillus_anthracis',
    'B_BCTRD': 'bacteroides_fragilis',
    'B_BRCLL_MLTN': 'brucella_melitensis',
    'B_BRKHL_PSDM': 'burkholderia_pseudomallei',
    'B_CMPYL_COLI': 'campylobacter_coli',
    'B_CMPYL_JEJN': 'campylobacter_jejuni',
    'B_CRDDS_DFFC': 'clostridioides_difficile',
    'B_CRYNB': 'corynebacterium_spp',
    'B_CRYNB_DPHT': 'corynebacterium_diphtheriae',
    'B_CRYNB_ULCR': 'corynebacterium_ulcerans',
    'B_CTBCTR_ACNS': 'cutibacterium_acnes',
    'B_CTBCTR_AVDM': 'cutibacterium_avidum',
    'B_CTRBC': 'citrobacter_spp',
    'B_CTRBC_KOSR': 'citrobacter_koseri',
    'B_CTRDM_INNC': 'clostridium_innocuum',
    'B_CTRDM_PRFR': 'clostridium_perfringens',
    'B_CTRDM_RMSM': 'clostridium_ramosum',
    'B_CTRDM_SPTC': 'clostridium_septicum',
    'B_CTRDM_TRTM': 'clostridium_tertium',
    'B_ENTRBC': 'enterobacter_spp',
    'B_ENTRC': 'enterococcus_spp',
    'B_ENTRC_FACM': 'enterococcus_faecium',
    'B_ENTRC_FCLS': 'enterococcus_faecalis',
    'B_ESCHR_COLI': 'escherichia_coli',
    'B_FNGLD': 'finegoldia_magna',
    'B_FSBCTR_NCLT': 'fusobacterium_nucleatum',
    'B_FSBCTR_NCRP': 'fusobacterium_necrophorum',
    'B_HLCBCT_PYLR': 'helicobacter_pylori',
    'B_HMPHL_INFL': 'haemophilus_influenzae',
    'B_KGLLA_KING': 'kingella_kingae',
    'B_KLBSL': 'klebsiella_spp',
    'B_LISTR_MNCY': 'listeria_monocytogenes',
    'B_MRXLL_CTRR': 'moraxella_catarrhalis',
    'B_MYCBC_TBRC': 'mycobacterium_tuberculosis',
    'B_NESSR_GNRR': 'neisseria_gonorrhoeae',
    'B_NESSR_MNNG': 'neisseria_meningitidis',
    'B_PPTNP': 'peptoniphilus_spp',
    'B_PPTST_ANRB': 'peptostreptococcus_anaerobius',
    'B_PROTS_MRBL': 'proteus_mirabilis',
    'B_PRVMN_MICR': 'parvimonas_micra',
    'B_PRVTL': 'prevotella_spp',
    'B_PSDMN': 'pseudomonas_spp',
    'B_PSDMN_AERG': 'pseudomonas_aeruginosa',
    'B_PSTRL': 'pasteurella_multocida',
    'B_SERRT': 'serratia_spp',
    'B_SLMNL': 'salmonella_spp',
    'B_STNTR_MLTP': 'stenotrophomonas_maltophilia',
    'B_STPHY': 'staphylococcus_spp',
    'B_STPHY_AURS': 'staphylococcus_aureus',
    'B_STPHY_CGLN': 'staphylococcus_coagulase_negative',
    'B_STPHY_CONS': 'staphylococcus_cons',
    'B_STPHY_EPDR': 'staphylococcus_epidermidis',
    'B_STPHY_INTR': 'staphylococcus_intermedius',
    'B_STPHY_LGDN': 'staphylococcus_lugdunensis',
    'B_STPHY_PSDN': 'staphylococcus_pseudintermedius',
    'B_STPHY_SCHL': 'staphylococcus_schleiferi',
    'B_STPHY_SPRP': 'staphylococcus_saprophyticus',
    'B_STRPT_ABCG': 'beta_hemolytic_streptococcus',
    'B_STRPT_ANGN_ANGN': 'streptococcus_anginosus',
    'B_STRPT_GRPB': 'streptococcus_agalactiae',
    'B_STRPT_PNMN': 'streptococcus_pneumoniae',
    'B_STRPT_VIRI': 'viridans_streptococci',
    'B_VIBRI': 'vibrio_spp',
    'B_[FAM]_MORGNLLC': 'morganellaceae',
    'B_[ORD]_ENTRBCTR': 'enterobacterales',
    'F_ASPRG_FLAVS': 'aspergillus_flavus',
    'F_ASPRG_MGTS': 'aspergillus_fumigatus',
    'F_ASPRG_NDLN': 'aspergillus_nidulans',
    'F_ASPRG_NIGR': 'aspergillus_niger',
    'F_ASPRG_TERRS': 'aspergillus_terreus',
    'F_CANDD_ALBC': 'candida_albicans',
    'F_CANDD_DBLN': 'candida_dubliniensis',
    'F_CANDD_PRPS': 'candida_parapsilosis',
    'F_CANDD_TRPC': 'candida_tropicalis',
    'F_CNDDZ_AURS': 'candida_auris',
    'F_CRYPT_NFRM': 'cryptococcus_neoformans',
    'F_NKSMY_BRTS': 'nakaseomyces_glabratus',
    'F_PICHI_KDRV': 'pichia_kudriavzevii',
}

# WHO AWaRe exact name canonicalization overrides
_WHO_AWARE_NAME_OVERRIDES: dict[str, str] = {
    'amoxicillin_clavulanic_acid': 'amoxicillin_clavulanate',
    'amoxicillin_clavulanate': 'amoxicillin_clavulanate',
    'ampicillin_sulbactam': 'ampicillin_sulbactam',
    'piperacillin_tazobactam': 'piperacillin_tazobactam',
    'sulfamethoxazole_trimethoprim': 'trimethoprim_sulfamethoxazole',
    'benzylpenicillin': 'penicillin_g',
    'phenoxymethylpenicillin': 'penicillin_v',
    'rifampicin': 'rifampin',
    'cefalexin': 'cephalexin',
    'cefazolin': 'cefazolin',
    'ceftazidime_avibactam': 'ceftazidime_avibactam',
    'ceftolozane_tazobactam': 'ceftolozane_tazobactam',
    'meropenem_vaborbactam': 'meropenem_vaborbactam',
    'imipenem_cilastatin_relebactam': 'imipenem_relebactam',
    'imipenem_cilastatin': 'imipenem',
    'aztreonam_avibactam': 'aztreonam_avibactam',
    'ticarcillin_clavulanic_acid': 'ticarcillin_clavulanate',
    'cefoperazone_sulbactam': 'cefoperazone_sulbactam',
    'cloxacillin': 'cloxacillin',
    'dicloxacillin': 'dicloxacillin',
    'flucloxacillin': 'flucloxacillin',
    'nafcillin': 'nafcillin',
    'oxacillin': 'oxacillin',
    'vancomycin_iv': 'vancomycin',
    'vancomycin_oral': 'oral_vancomycin',
    'colistin_iv': 'colistin',
    'polymyxin_b': 'polymyxin_b',
    'fosfomycin_iv': 'fosfomycin',
    'fosfomycin_oral': 'fosfomycin',
    'metronidazole_iv': 'metronidazole',
    'metronidazole_oral': 'metronidazole',
}

# data containers

@dataclass
class EUCASTBreakpoint:
    org_slug: str
    drug_slug: str
    method: str         # 'MIC' | 'DISK'
    scope: str          # 'systemic' | 'meningitis' | 'uti'
    bp_s: float
    bp_r: float
    guideline: str = 'EUCAST 2026'
    ref_tbl: str = ''
    site: str = ''
    disk_dose: str = ''

@dataclass
class WHOAWaReRecord:
    slug: str
    name: str
    category: str       # 'access' | 'watch' | 'reserve' | 'not_recommended'
    drug_class: str = ''
    atc_code: str = ''
    eml_2023: str = ''

@dataclass
class DOIDTerm:
    doid: str
    slug: str
    name: str
    parents: list[str] = field(default_factory = list)
    xrefs: list[str] = field(default_factory = list)

@dataclass
class DOIDInfectiousData:
    terms: dict[str, DOIDTerm] = field(default_factory = dict)
    isa_edges: list[tuple[str, str, str, str, str, str, str]] = field(default_factory = list)

@dataclass
class IDReferenceData:
    version: str = 'id-eucast-2026-who-aware-2023-doid-idsa'
    eucast_breakpoints: list[EUCASTBreakpoint] = field(default_factory = list)
    who_aware: dict[str, WHOAWaReRecord] = field(default_factory = dict)
    doid: DOIDInfectiousData = field(default_factory = DOIDInfectiousData)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            eucast_total = len(self.eucast_breakpoints),
            eucast_mic_systemic = sum(b.method == 'MIC' and b.scope == 'systemic' for b in self.eucast_breakpoints),
            eucast_mic_meningitis = sum(b.method == 'MIC' and b.scope == 'meningitis' for b in self.eucast_breakpoints),
            eucast_disk_systemic = sum(b.method == 'DISK' and b.scope == 'systemic' for b in self.eucast_breakpoints),
            who_aware_total = len(self.who_aware),
            who_aware_access = sum(r.category == 'access' for r in self.who_aware.values()),
            who_aware_watch = sum(r.category == 'watch' for r in self.who_aware.values()),
            who_aware_reserve = sum(r.category == 'reserve' for r in self.who_aware.values()),
            who_aware_not_recommended = sum(r.category == 'not_recommended' for r in self.who_aware.values()),
            doid_terms = len(self.doid.terms),
            doid_isa_edges = len(self.doid.isa_edges),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# upstream downloaders & parsers

def download_eucast_breakpoints_csv(
    dest_path: str | Path, *, url: str = EUCAST_BREAKPOINTS_CSV_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_who_aware_xlsx(
    dest_path: str | Path, *, url: str = WHO_AWARE_2023_XLSX_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_doid_obo(
    dest_path: str | Path, *, url: str = DOID_OBO_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _clean_float_str(v: float) -> str:
    s = f'{v:.6f}'.rstrip('0').rstrip('.')
    return s if s else '0'

def parse_eucast_breakpoints_csv(
    source: str | Path | bytes,
    *,
    guideline: str = 'EUCAST 2026',
) -> list[EUCASTBreakpoint]:
    """Parse EUCAST 2026 Clinical Breakpoint Tables (MIC & DISK; systemic + meningitis scopes)."""
    text = source.decode('utf-8-sig', errors = 'replace') if isinstance(source, bytes) else Path(source).read_text(encoding = 'utf-8-sig', errors = 'replace')

    # Priority for selecting canonical systemic breakpoint when multiple site rows exist for (org, drug, method)
    def _site_rank(site: str, uti_flag: bool) -> tuple[str | None, int]:
        s = (site or '').strip().lower()
        if s in ('topical', 'screen only', 'for prophylaxis only', 'prophylaxis only', 'surrogate agent'):
            return None, 99
        if 'meningitis' in s and 'other than' not in s:
            return 'meningitis', 1
        if uti_flag or 'uncomplicated uti' in s:
            return 'uti', 1
        if s in ('', 'na', 'all indications', 'all indications including prophylaxis', 'all indications, including meningitis and prophylaxis'):
            return 'systemic', 0
        if s in ('systemic infections', 'indications other than meningitis', 'indications other than endocarditis and meningitis', 'indications other than endocarditis', 'indications other than pneumonia'):
            return 'systemic', 1
        if s in ('pneumonia', 'community-acquired pneumonia', 'skin and skin structure infections', 'other indications'):
            return 'systemic', 3
        return None, 99

    chosen: dict[tuple[str, str, str, str], tuple[int, EUCASTBreakpoint]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        if (row.get('guideline') or '').strip() != guideline:
            continue
        if (row.get('type') or '').strip().lower() != 'human':
            continue
        method = (row.get('method') or '').strip().upper()
        if method not in ('MIC', 'DISK'):
            continue
        mo_code = (row.get('mo') or '').strip()
        ab_code = (row.get('ab') or '').strip()
        org_slug = EUCAST_MO_TO_SLUG.get(mo_code)
        drug_slug = EUCAST_AB_TO_SLUG.get(ab_code)
        if not org_slug or not drug_slug:
            continue
        raw_s = (row.get('breakpoint_S') or '').strip()
        raw_r = (row.get('breakpoint_R') or '').strip()
        if not raw_s or not raw_r or raw_s.upper() == 'NA' or raw_r.upper() == 'NA':
            continue
        try:
            bp_s, bp_r = float(raw_s), float(raw_r)
        except ValueError:
            continue

        uti_flag = (row.get('uti') or '').strip().upper() == 'TRUE'
        scope, rank = _site_rank(row.get('site') or '', uti_flag)
        if not exists(scope):
            continue
        # Only emit systemic MIC/DISK + meningitis MIC (keeps KB crisp and clinically decisive)
        if scope == 'uti' or (scope == 'meningitis' and method != 'MIC'):
            continue

        key = (org_slug, drug_slug, method, scope)
        rec = EUCASTBreakpoint(
            org_slug = org_slug,
            drug_slug = drug_slug,
            method = method,
            scope = scope,
            bp_s = bp_s,
            bp_r = bp_r,
            guideline = guideline,
            ref_tbl = (row.get('ref_tbl') or '').strip(),
            site = (row.get('site') or '').strip(),
            disk_dose = (row.get('disk_dose') or '').strip(),
        )
        prev = chosen.get(key)
        if not exists(prev) or rank < prev[0]:
            chosen[key] = (rank, rec)

    return [rec for _, (_, rec) in sorted(chosen.items())]

def _canonical_who_aware_slug(raw_name: str) -> str:
    s = re.sub(r'\([^)]*\)', ' ', str(raw_name or '')).strip()
    s = s.replace('/', '_').replace('-', '_')
    sl = slugify_label(s)
    if sl in _WHO_AWARE_NAME_OVERRIDES:
        return _WHO_AWARE_NAME_OVERRIDES[sl]
    # Handle route suffix like "_iv" or "_oral" for antibiotics whose route isn't special
    if sl.endswith('_iv') and sl[:-3] not in ('vancomycin', 'voriconazole'):
        sl = sl[:-3]
    elif sl.endswith('_oral') and sl[:-5] not in ('vancomycin',):
        sl = sl[:-5]
    return _WHO_AWARE_NAME_OVERRIDES.get(sl, sl)

def parse_who_aware_xlsx(source: str | Path | bytes) -> dict[str, WHOAWaReRecord]:
    """Parse official WHO AWaRe 2023 XLSX (Access / Watch / Reserve + Not Recommended FDCs)."""
    zf_src = io.BytesIO(source) if isinstance(source, bytes) else Path(source)
    records: dict[str, WHOAWaReRecord] = {}
    cat_rank = {'not_recommended': 4, 'reserve': 3, 'watch': 2, 'access': 1}

    with zipfile.ZipFile(zf_src) as zf:
        ss: list[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            for si in ET.fromstring(zf.read('xl/sharedStrings.xml')).findall(f'{_XLSX_NS}si'):
                ss.append(''.join(t.text or '' for t in si.iter(f'{_XLSX_NS}t')))

        def _read_sheet(sname: str) -> list[list[str]]:
            if sname not in zf.namelist():
                return []
            rows: list[list[str]] = []
            for row in ET.fromstring(zf.read(sname)).iter(f'{_XLSX_NS}row'):
                vals: list[str] = []
                for c in row:
                    v = c.find(f'{_XLSX_NS}v')
                    if exists(v) and exists(v.text):
                        vals.append(ss[int(v.text)] if c.attrib.get('t') == 's' else v.text)
                    else:
                        is_el = c.find(f'{_XLSX_NS}is')
                        vals.append(''.join(t.text or '' for t in is_el.iter(f'{_XLSX_NS}t')) if exists(is_el) else '')
                if any(x.strip() for x in vals):
                    rows.append(vals)
            return rows

        # Locate sheets by workbook sheet name order
        wb = ET.fromstring(zf.read('xl/workbook.xml'))
        sheet_names = [sh.attrib.get('name', '').strip() for sh in wb.iter(f'{_XLSX_NS}sheet')]
        aware_sheet = 'xl/worksheets/sheet4.xml'
        notrec_sheet = 'xl/worksheets/sheet8.xml'
        for idx, nm in enumerate(sheet_names, start = 1):
            low = nm.lower()
            if 'aware classification' in low:
                aware_sheet = f'xl/worksheets/sheet{idx}.xml'
            elif 'not recommended' in low:
                notrec_sheet = f'xl/worksheets/sheet{idx}.xml'

        # 1. Main AWaRe table (Access / Watch / Reserve)
        for row in _read_sheet(aware_sheet):
            if len(row) < 4:
                continue
            ab_name = row[0].strip()
            drug_cls = row[1].strip()
            atc = row[2].strip()
            cat_raw = row[3].strip().lower()
            eml = row[4].strip() if len(row) > 4 else ''
            if cat_raw not in ('access', 'watch', 'reserve') or ab_name.lower() == 'antibiotic':
                continue
            slug = _canonical_who_aware_slug(ab_name)
            if not slug or len(slug) < 3:
                continue
            prev = records.get(slug)
            # If an agent appears with multiple routes (e.g., oral Watch vs IV Reserve), keep stricter or canonical
            if not exists(prev) or cat_rank[cat_raw] > cat_rank[prev.category]:
                records[slug] = WHOAWaReRecord(
                    slug = slug, name = ab_name, category = cat_raw,
                    drug_class = drug_cls, atc_code = atc, eml_2023 = eml,
                )

        # 2. Not recommended fixed-dose combinations
        for row in _read_sheet(notrec_sheet):
            if not row:
                continue
            ab_name = row[0].strip()
            if not ab_name or ab_name.lower() in ('antibiotic', 'antibiotics not recommended') or len(ab_name) > 80:
                continue
            if '/' not in ab_name:
                continue
            slug = _canonical_who_aware_slug(ab_name)
            if slug and slug not in records:
                records[slug] = WHOAWaReRecord(
                    slug = slug, name = ab_name, category = 'not_recommended',
                    drug_class = 'Fixed-Dose Combination (Not Recommended)',
                )

    return records

def parse_doid_infectious_obo(
    source: str | Path | bytes,
    *,
    root_doid: str = 'DOID:0050117',
) -> DOIDInfectiousData:
    """Parse Human Disease Ontology (doid.obo) infectious disease subtree (DOID:0050117)."""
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

    if root_doid not in raw_terms:
        raise ValueError(f'DOID root {root_doid} not found in OBO file')

    sub_ids: set[str] = {root_doid}
    stack = [root_doid]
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
            doid = oid,
            slug = sl,
            name = nm,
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

    return DOIDInfectiousData(terms = terms, isa_edges = isa_edges)

# compiler

def compile_id_kb(
    data: IDReferenceData,
    *,
    specs_path: str | Path = ID_SPECS_PATH,
) -> dict[str, Any]:
    """Compile EUCAST 2026 MIC/Disk + WHO AWaRe 2023 + DOID ID Ontology + HIV OI + IDSA safety into a KB."""
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    regimen_components: dict[str, list[str]] = specs.get('regimen_components') or {}
    hiv_oi_cutoffs: dict[str, dict[str, Any]] = specs.get('hiv_oi_cd4_cutoffs') or {}
    org_taxonomy: dict[str, list[str]] = specs.get('organism_taxonomy') or {}
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    kb_facts: list[dict[str, Any]] = []
    seen_kb_facts: set[str] = set()

    def _add_kb_fact(key: str, *, value: str = 'true', citation: str, quote: str) -> None:
        if key in seen_kb_facts:
            return
        seen_kb_facts.add(key)
        kb_facts.append(dict(key = key, value = value, citation = citation, quote = quote))

    # 1. Static r_kb_facts: EUCAST 2026 Clinical Breakpoints (numeric values for dynamic val_var/value_var rules!)
    relevant_generics: set[str] = set()
    for bp in data.eucast_breakpoints:
        relevant_generics.add(bp.drug_slug)
        s_str, r_str = _clean_float_str(bp.bp_s), _clean_float_str(bp.bp_r)
        site_note = f' [{bp.site}]' if bp.site and bp.site != 'NA' else ''
        if bp.method == 'MIC' and bp.scope == 'systemic':
            _add_kb_fact(
                f'eucast_mic_s:{bp.org_slug}:{bp.drug_slug}',
                value = s_str,
                citation = EUCAST_2026_CITATION,
                quote = f'{bp.org_slug} + {bp.drug_slug} systemic MIC S <= {s_str} mg/L ({bp.ref_tbl}{site_note}).',
            )
            _add_kb_fact(
                f'eucast_mic_r:{bp.org_slug}:{bp.drug_slug}',
                value = r_str,
                citation = EUCAST_2026_CITATION,
                quote = f'{bp.org_slug} + {bp.drug_slug} systemic MIC R > {r_str} mg/L ({bp.ref_tbl}{site_note}).',
            )
        elif bp.method == 'MIC' and bp.scope == 'meningitis':
            _add_kb_fact(
                f'eucast_meningitis_mic_r:{bp.org_slug}:{bp.drug_slug}',
                value = r_str,
                citation = EUCAST_2026_CITATION,
                quote = f'{bp.org_slug} + {bp.drug_slug} meningitis MIC R > {r_str} mg/L ({bp.ref_tbl}{site_note}).',
            )
        elif bp.method == 'DISK' and bp.scope == 'systemic':
            _add_kb_fact(
                f'eucast_disk_s:{bp.org_slug}:{bp.drug_slug}',
                value = s_str,
                citation = EUCAST_2026_CITATION,
                quote = f'{bp.org_slug} + {bp.drug_slug} disk ({bp.disk_dose}) S >= {s_str} mm ({bp.ref_tbl}).',
            )
            _add_kb_fact(
                f'eucast_disk_r:{bp.org_slug}:{bp.drug_slug}',
                value = r_str,
                citation = EUCAST_2026_CITATION,
                quote = f'{bp.org_slug} + {bp.drug_slug} disk ({bp.disk_dose}) R < {r_str} mm ({bp.ref_tbl}).',
            )

    # 2. Static r_kb_facts: WHO AWaRe 2023 Stewardship Categories
    for slug, rec in sorted(data.who_aware.items()):
        relevant_generics.add(slug)
        atc_part = f', ATC={rec.atc_code}' if rec.atc_code else ''
        eml_part = f', EML2023={rec.eml_2023}' if rec.eml_2023 else ''
        _add_kb_fact(
            f'who_aware:{slug}:{rec.category}',
            citation = WHO_AWARE_CITATION,
            quote = f'WHO AWaRe 2023: {rec.name} ({rec.drug_class}{atc_part}{eml_part}) classified as {rec.category.upper()}.',
        )

    # 3. Static r_kb_facts: DOID Infectious Disease Ontology is_a edges
    for child_slug, parent_slug, child_id, parent_id, child_name, parent_name, xref_str in data.doid.isa_edges:
        xsuf = f' [{xref_str}]' if xref_str else ''
        _add_kb_fact(
            f'id_doid_isa:{child_slug}:{parent_slug}',
            citation = DOID_ID_CITATION,
            quote = f'{child_name} ({child_id}) is_a {parent_name} ({parent_id}){xsuf}.',
        )

    # 4. Static r_kb_facts: Organism taxonomy (species -> order/genus for EUCAST breakpoint inheritance)
    for child_org, parents in sorted(org_taxonomy.items()):
        cs = slugify_label(child_org)
        for p in parents:
            ps = slugify_label(p)
            if cs and ps and cs != ps:
                _add_kb_fact(
                    f'id_org_isa:{cs}:{ps}',
                    citation = EUCAST_2026_CITATION,
                    quote = f'EUCAST microorganism taxonomy: {cs} inherits breakpoints from {ps}.',
                )

    # 5. Static r_kb_facts: NIH/CDC HIV OI CD4 cutoffs & prophylaxis drug coverage
    for oi_slug, oi_cfg in sorted(hiv_oi_cutoffs.items()):
        oslug = slugify_label(oi_slug)
        cut_str = _clean_float_str(float(oi_cfg['cutoff']))
        cit = str(oi_cfg.get('citation', NIH_HIV_OI_CITATION))
        qt = str(oi_cfg.get('quote', ''))
        _add_kb_fact(f'oi_cd4_cutoff:{oslug}', value = cut_str, citation = cit, quote = qt)
        for d in oi_cfg.get('covered_by') or ():
            ds = slugify_label(str(d))
            if ds:
                relevant_generics.add(ds)
                _add_kb_fact(
                    f'id_oi_agent:{ds}:{oslug}',
                    citation = cit,
                    quote = f'{ds} provides active HIV opportunistic infection prophylaxis against {oslug}.',
                )

    # 6. Static r_kb_facts: Data-driven multi-drug combination regimens (regimen_drug:{regimen}:{drug})
    for reg, comps in sorted(regimen_components.items()):
        rslug = slugify_label(reg)
        for c in comps:
            cs = slugify_label(c)
            if rslug and cs:
                relevant_generics.add(cs)
                _add_kb_fact(
                    f'regimen_drug:{rslug}:{cs}',
                    citation = IDSA_ID_CITATION,
                    quote = f'Combination antimicrobial regimen {rslug} contains active agent {cs}.',
                )

    # 7. Static r_kb_facts: Drug classes, curated brand aliases, & OpenFDA NDC brand bridge
    for cls_name, members in sorted(drug_classes.items()):
        cls_slug = slugify_label(cls_name)
        for m in members:
            ds = slugify_label(m)
            if ds:
                relevant_generics.add(ds)
                _add_kb_fact(
                    f'id_class:{ds}:{cls_slug}',
                    citation = f'Declarative Infectious Diseases Drug Class ({cls_slug})',
                    quote = f'{ds} belongs to antimicrobial/interaction class {cls_slug}.',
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
                    f'id_brand:{als}:{gs}',
                    citation = 'Curated Infectious Diseases Brand-to-Generic Alias Map',
                    quote = f'Brand/synonym {als} resolves to canonical generic {gs}.',
                )

    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bs = slugify_label(brand)
        if not bs or len(bs) < 3:
            continue
        for g in generics:
            gs = slugify_label(g)
            if gs and gs != bs and gs in relevant_generics:
                _add_kb_fact(
                    f'id_brand:{bs}:{gs}',
                    citation = 'OpenFDA NDC Directory Brand-to-Generic Bridge',
                    quote = f'NDC brand {bs} contains active antimicrobial/interacting ingredient {gs}.',
                )

    # 8. Engine-native reactive binds (qSOFA, LRINEC, 2023 Duke-ISCVID Major/Minor counts)
    binds: list[dict[str, Any]] = [
        dict(
            name = 'qsofa_score',
            op = 'fact_agg',
            agg = 'sum',
            prefix = 'qsofa_pt:',
            omit_if_empty = True,
            citation = SEPSIS3_CITATION,
            quote = 'Quick SOFA (0-3): RR >= 22 (+1), SBP <= 100 (+1), altered mentation GCS < 15 (+1).',
        ),
        dict(
            name = 'lrinec_score',
            op = 'fact_agg',
            agg = 'sum',
            prefix = 'lrinec_pt:',
            omit_if_empty = True,
            citation = LRINEC_CITATION,
            quote = 'LRINEC necrotizing fasciitis lab score (0-13): CRP, WBC, Hgb, Na, SCr, glucose.',
        ),
        dict(
            name = 'duke_major_count',
            op = 'fact_agg',
            agg = 'count',
            prefix = 'duke_major:',
            omit_if_empty = True,
            citation = DUKE_ISCVID_CITATION,
            quote = 'Count of satisfied 2023 Duke-ISCVID major infective endocarditis criteria.',
        ),
        dict(
            name = 'duke_minor_count',
            op = 'fact_agg',
            agg = 'count',
            prefix = 'duke_minor:',
            omit_if_empty = True,
            citation = DUKE_ISCVID_CITATION,
            quote = 'Count of satisfied 2023 Duke-ISCVID minor infective endocarditis criteria.',
        ),
    ]

    reactive_rules: list[dict[str, Any]] = []

    # 9. Polymorphic bridges: DOID ontology closure, EUCAST organism taxonomy, drug/brand & regimen_drug decomposition
    reactive_rules.extend([
        _rule(
            'ID_BRIDGE_COND', 97, ['condition:{c}'],
            assert_facts = ['id_cond:{c}'],
            citation = DOID_ID_CITATION,
            quote = 'Bridge patient condition fact into DOID infectious disease namespace.',
        ),
        _rule(
            'ID_BRIDGE_CHRONIC', 97, ['chronic:{c}'],
            assert_facts = ['id_cond:{c}'],
            citation = DOID_ID_CITATION,
            quote = 'Bridge chronic condition fact into DOID infectious disease namespace.',
        ),
        _rule(
            'ID_BRIDGE_HYP', 97, ['hypothesis:{c}'],
            assert_facts = ['id_cond:{c}'],
            citation = DOID_ID_CITATION,
            quote = 'Bridge concluded infectious disease hypothesis into DOID namespace.',
        ),
        _rule(
            'ID_DOID_ONTOLOGY_ISA', 95, ['id_cond:{c}', 'id_doid_isa:{c}:{p}'],
            assert_facts = ['id_cond:{p}'],
            citation = DOID_ID_CITATION,
            quote = 'Recursive DOID infectious disease is_a closure (e.g., streptococcal_meningitis -> bacterial_meningitis; klebsiella_pneumonia -> bacterial_pneumonia).',
        ),
        _rule(
            'ID_BRIDGE_ORG', 97, ['organism:{o}'],
            assert_facts = ['id_org:{o}'],
            citation = EUCAST_2026_CITATION,
            quote = 'Normalize isolated pathogen token for EUCAST 2026 clinical breakpoint evaluation.',
        ),
        _rule(
            'ID_ORG_TAXONOMY_ISA', 95, ['id_org:{c}', 'id_org_isa:{c}:{p}'],
            assert_facts = ['id_org:{p}'],
            citation = EUCAST_2026_CITATION,
            quote = 'Inherit EUCAST 2026 order/genus clinical breakpoints (e.g., escherichia_coli -> enterobacterales; staphylococcus_aureus -> staphylococcus_spp).',
        ),
        # Drug exposure & data-driven multi-drug regimen_drug:{r}:{d} decomposition
        _rule(
            'ID_NORM_DRUG', 97, ['drug:{d}'],
            assert_facts = ['id_drug:{d}', 'id_any_med:{d}'],
            citation = IDSA_ID_CITATION,
            quote = 'Normalize ordered candidate antimicrobial for EUCAST AST, WHO AWaRe, and ID safety screening.',
        ),
        _rule(
            'ID_DECOMPOSE_COMBO_REGIMEN', 97, ['therapy.regimen:{r}', 'regimen_drug:{r}:{d}'],
            assert_facts = ['id_drug:{d}', 'id_any_med:{d}'],
            citation = IDSA_ID_CITATION,
            quote = 'Data-driven decomposition of multi-drug combination therapy.regimen into individual active antimicrobials.',
        ),
        _rule(
            'ID_BRIDGE_SINGLE_REGIMEN', 96, ['therapy.regimen:{d}', _not_present('regimen_drug:{d}:{_}')],
            assert_facts = ['id_drug:{d}', 'id_any_med:{d}'],
            citation = IDSA_ID_CITATION,
            quote = 'Bridge single-agent MYCIN therapy.regimen directly into ID safety & EUCAST susceptibility screening.',
        ),
        _rule(
            'ID_NORM_HOME_MED', 97, ['home_med:{d}'],
            assert_facts = ['id_exposed:{d}', 'id_any_med:{d}'],
            citation = IDSA_ID_CITATION,
            quote = 'Normalize home medication for interaction and HIV OI prophylaxis coverage tracking.',
        ),
        _rule(
            'ID_NORM_ACTIVE_INTERVENTION', 97, ['active_intervention:{d}'],
            assert_facts = ['id_exposed:{d}', 'id_any_med:{d}'],
            citation = IDSA_ID_CITATION,
            quote = 'Normalize active intervention for interaction and stewardship tracking.',
        ),
        _rule(
            'ID_NORM_COMED', 97, ['co_med:{d}'],
            assert_facts = ['id_exposed:{d}', 'id_any_med:{d}'],
            citation = IDSA_ID_CITATION,
            quote = 'Normalize co-medication for antimicrobial drug-interaction screening.',
        ),
        _rule(
            'ID_RESOLVE_BRAND_DRUG', 96, ['id_drug:{b}', 'id_brand:{b}:{g}'],
            assert_facts = ['id_drug:{g}', 'id_any_med:{g}'],
            citation = 'OpenFDA NDC & Curated ID Brand Resolution',
            quote = 'Resolve brand name ordered antimicrobial to canonical generic ingredient.',
        ),
        _rule(
            'ID_RESOLVE_BRAND_EXPOSED', 96, ['id_exposed:{b}', 'id_brand:{b}:{g}'],
            assert_facts = ['id_exposed:{g}', 'id_any_med:{g}'],
            citation = 'OpenFDA NDC & Curated ID Brand Resolution',
            quote = 'Resolve brand name exposed/home medication to canonical generic ingredient.',
        ),
        _rule(
            'ID_TRACK_ACTIVE_CLASS', 94, ['id_any_med:{d}', 'id_class:{d}:{cls}'],
            assert_facts = ['id_class_active:{cls}'],
            citation = IDSA_ID_CITATION,
            quote = 'Track active antimicrobial/interacting drug class (e.g., serotonergic SSRI + linezolid, DOAC/ART + rifampin).',
        ),
        _rule(
            'ID_TRACK_HIV_OI_COVERAGE', 94, ['id_any_med:{d}', 'id_oi_agent:{d}:{oi}'],
            assert_facts = ['id_oi_prophylaxis:{oi}'],
            citation = NIH_HIV_OI_CITATION,
            quote = 'Track active HIV opportunistic infection prophylaxis coverage from exposed/ordered medications.',
        ),
    ])

    # 10. Syndrome state gates (Meningitis, Pneumonia, HIV, MDR stewardship approval, qSOFA/LRINEC/Duke activation)
    reactive_rules.extend([
        _rule(
            'ID_ACTIVATE_MENINGITIS', 92, [],
            any_conditions = [
                'id_cond:bacterial_meningitis',
                'id_cond:fungal_meningitis',
                'condition:meningitis',
                'condition:cns_infection',
                'hypothesis:bacterial_meningitis',
            ],
            assert_facts = ['id_state:meningitis'],
            citation = EUCAST_2026_CITATION,
            quote = 'Activate strict EUCAST 2026 meningitis MIC breakpoints and CNS penetration guardrails.',
        ),
        _rule(
            'ID_ACTIVATE_PNEUMONIA', 92, [],
            any_conditions = [
                'id_cond:bacterial_pneumonia',
                'id_cond:pneumonia',
                'condition:pneumonia',
                'condition:community_acquired_pneumonia',
                'condition:hospital_acquired_pneumonia',
                'condition:ventilator_associated_pneumonia',
                'condition:mrsa_pneumonia',
            ],
            assert_facts = ['id_state:pneumonia'],
            citation = IDSA_ID_CITATION,
            quote = 'Activate pulmonary infection safety guardrails (e.g., daptomycin surfactant inactivation).',
        ),
        _rule(
            'ID_ACTIVATE_HIV', 92, [],
            any_conditions = [
                'condition:hiv',
                'chronic:hiv',
                'condition:hiv_aids',
                'chronic:hiv_aids',
                'id_cond:human_immunodeficiency_virus_infectious_disease',
            ],
            assert_facts = ['id_state:hiv_positive'],
            citation = NIH_HIV_OI_CITATION,
            quote = 'Activate HIV CD4-gated opportunistic infection prophylaxis gap surveillance.',
        ),
        _rule(
            'ID_ACTIVATE_MDR_APPROVAL', 92, [],
            any_conditions = [
                'id_state:stewardship_approved',
                'id_state:mdr_documented',
                'condition:mdr_infection',
                'condition:cre_infection',
                'condition:mrsa_bacteremia',
                'condition:vre_infection',
                'resistance.profile:mbl_carbapenemase',
                'resistance.profile:kpc_carbapenemase',
                'resistance.profile:mrsa',
            ],
            assert_facts = ['id_state:mdr_or_stewardship_approved'],
            citation = WHO_AWARE_CITATION,
            quote = 'Documented MDR organism or ID stewardship approval authorizes WHO AWaRe Reserve antimicrobials.',
        ),
        _rule(
            'ID_ACTIVATE_QSOFA_EVAL', 91, [],
            any_conditions = [
                'condition:suspected_infection',
                'condition:sepsis',
                'condition:bacteremia',
                'id_state:pneumonia',
                'id_state:meningitis',
            ],
            assert_facts = [
                'id_state:suspected_infection',
                dict(key = 'qsofa_pt:baseline', value = 0),
            ],
            citation = SEPSIS3_CITATION,
            quote = 'Activate Sepsis-3 qSOFA bedside screening when infection is suspected.',
        ),
        _rule(
            'ID_ACTIVATE_LRINEC_EVAL', 91, [],
            any_conditions = [
                'condition:suspected_nsti',
                'condition:necrotizing_fasciitis',
                'hypothesis:necrotizing_soft_tissue_infection',
            ],
            assert_facts = [
                'id_state:suspected_nsti',
                dict(key = 'lrinec_pt:baseline', value = 0),
            ],
            citation = LRINEC_CITATION,
            quote = 'Activate LRINEC laboratory risk stratification for suspected necrotizing soft-tissue infection.',
        ),
    ])

    # 11. Table-driven EUCAST 2026 Dynamic MIC & DISK Susceptibility Engine (powered by val_var + value_var!)
    reactive_rules.extend([
        _rule(
            'ID_EUCAST_MIC_SYSTEMIC_S', 80,
            [
                'id_org:{org}',
                'id_drug:{d}',
                dict(key = 'eucast_mic_s:{org}:{d}', op = 'present', val_var = 's_bp'),
                dict(key = 'mic_{d}', op = 'lte', value_var = 's_bp'),
            ],
            assert_facts = ['eucast_ast:{org}:{d}:susceptible'],
            outputs = [dict(name = 'eucast_ast_{d}', value = 'S_mic_lte_{s_bp}', unit = 'mg/L')],
            citation = EUCAST_2026_CITATION,
            quote = 'EUCAST 2026: isolate MIC <= S breakpoint (Susceptible, standard dosing regimen).',
        ),
        _rule(
            'ID_EUCAST_MIC_SYSTEMIC_I', 82,
            [
                'id_org:{org}',
                'id_drug:{d}',
                dict(key = 'eucast_mic_s:{org}:{d}', op = 'present', val_var = 's_bp'),
                dict(key = 'eucast_mic_r:{org}:{d}', op = 'present', val_var = 'r_bp'),
                dict(key = 'mic_{d}', op = 'gt', value_var = 's_bp'),
                dict(key = 'mic_{d}', op = 'lte', value_var = 'r_bp'),
            ],
            assert_facts = ['eucast_ast:{org}:{d}:increased_exposure_i'],
            alerts = ['id_caution:{d}:eucast_increased_exposure_i:{org}_high_dose_required'],
            outputs = [dict(name = 'eucast_ast_{d}', value = 'I_high_dose_gt_{s_bp}_lte_{r_bp}', unit = 'mg/L')],
            citation = EUCAST_2026_CITATION,
            quote = 'EUCAST 2026 Category I (Susceptible, Increased Exposure): requires high-dose / extended-infusion regimen.',
        ),
        _rule(
            'ID_EUCAST_MIC_SYSTEMIC_R', 85,
            [
                'id_org:{org}',
                'id_drug:{d}',
                dict(key = 'eucast_mic_r:{org}:{d}', op = 'present', val_var = 'r_bp'),
                dict(key = 'mic_{d}', op = 'gt', value_var = 'r_bp'),
            ],
            assert_facts = ['eucast_ast:{org}:{d}:resistant'],
            alerts = ['id_avoid:{d}:eucast_mic_resistant:{org}_gt_{r_bp}'],
            outputs = [dict(name = 'eucast_ast_{d}', value = 'R_mic_gt_{r_bp}', unit = 'mg/L')],
            citation = EUCAST_2026_CITATION,
            quote = 'EUCAST 2026: isolate MIC > R breakpoint (Resistant — avoid and switch to susceptible agent).',
        ),
        _rule(
            'ID_EUCAST_MENINGITIS_MIC_R', 88,
            [
                'id_state:meningitis',
                'id_org:{org}',
                'id_drug:{d}',
                dict(key = 'eucast_meningitis_mic_r:{org}:{d}', op = 'present', val_var = 'r_bp'),
                dict(key = 'mic_{d}', op = 'gt', value_var = 'r_bp'),
            ],
            assert_facts = ['eucast_ast:{org}:{d}:meningitis_resistant'],
            alerts = ['id_avoid:{d}:eucast_meningitis_mic_resistant:{org}_gt_{r_bp}'],
            outputs = [dict(name = 'eucast_ast_{d}', value = 'R_meningitis_mic_gt_{r_bp}', unit = 'mg/L')],
            citation = EUCAST_2026_CITATION,
            quote = 'EUCAST 2026 Strict Meningitis Breakpoint: MIC exceeds CSF-achievable meningitis R threshold — contraindicated for CNS infection.',
        ),
        _rule(
            'ID_EUCAST_DISK_SYSTEMIC_S', 80,
            [
                'id_org:{org}',
                'id_drug:{d}',
                dict(key = 'eucast_disk_s:{org}:{d}', op = 'present', val_var = 's_mm'),
                dict(key = 'disk_{d}', op = 'gte', value_var = 's_mm'),
            ],
            assert_facts = ['eucast_disk:{org}:{d}:susceptible'],
            outputs = [dict(name = 'eucast_disk_{d}', value = 'S_zone_gte_{s_mm}', unit = 'mm')],
            citation = EUCAST_2026_CITATION,
            quote = 'EUCAST 2026 Disk Diffusion: inhibition zone >= S diameter breakpoint (Susceptible).',
        ),
        _rule(
            'ID_EUCAST_DISK_SYSTEMIC_R', 85,
            [
                'id_org:{org}',
                'id_drug:{d}',
                dict(key = 'eucast_disk_r:{org}:{d}', op = 'present', val_var = 'r_mm'),
                dict(key = 'disk_{d}', op = 'lt', value_var = 'r_mm'),
            ],
            assert_facts = ['eucast_disk:{org}:{d}:resistant'],
            alerts = ['id_avoid:{d}:eucast_disk_resistant:{org}_lt_{r_mm}'],
            outputs = [dict(name = 'eucast_disk_{d}', value = 'R_zone_lt_{r_mm}', unit = 'mm')],
            citation = EUCAST_2026_CITATION,
            quote = 'EUCAST 2026 Disk Diffusion: inhibition zone < R diameter breakpoint (Resistant).',
        ),
    ])

    # 12. WHO AWaRe 2023 Antimicrobial Stewardship Engine (with stratified not_present guard on Reserve!)
    reactive_rules.extend([
        _rule(
            'ID_WHO_AWARE_ACCESS', 60,
            ['id_drug:{d}', 'who_aware:{d}:access'],
            outputs = [dict(name = 'who_aware_{d}', value = 'Access_first_line_preferred')],
            citation = WHO_AWARE_CITATION,
            quote = 'WHO AWaRe 2023 Access antibiotic: lower resistance selection potential, preferred empiric first-line option.',
        ),
        _rule(
            'ID_WHO_AWARE_WATCH', 60,
            ['id_drug:{d}', 'who_aware:{d}:watch'],
            outputs = [dict(name = 'who_aware_{d}', value = 'Watch_stewardship_monitor')],
            citation = WHO_AWARE_CITATION,
            quote = 'WHO AWaRe 2023 Watch antibiotic: higher resistance potential — prioritize stewardship monitoring and de-escalation.',
        ),
        _rule(
            'ID_WHO_AWARE_RESERVE_UNGUARDED', 65,
            ['id_drug:{d}', 'who_aware:{d}:reserve', _not_present('id_state:mdr_or_stewardship_approved')],
            alerts = ['id_stewardship:who_aware_reserve_review:{d}:requires_mdr_or_id_approval'],
            outputs = [dict(name = 'who_aware_{d}', value = 'Reserve_requires_id_stewardship_review')],
            citation = WHO_AWARE_CITATION,
            quote = 'WHO AWaRe 2023 Reserve last-resort antibiotic ordered without documented MDR indication or ID stewardship approval.',
        ),
        _rule(
            'ID_WHO_AWARE_RESERVE_APPROVED', 65,
            ['id_drug:{d}', 'who_aware:{d}:reserve', 'id_state:mdr_or_stewardship_approved'],
            outputs = [dict(name = 'who_aware_{d}', value = 'Reserve_mdr_stewardship_approved')],
            citation = WHO_AWARE_CITATION,
            quote = 'WHO AWaRe 2023 Reserve antibiotic authorized for documented MDR pathogen or approved ID consult.',
        ),
        _rule(
            'ID_WHO_AWARE_NOT_RECOMMENDED', 75,
            ['id_drug:{d}', 'who_aware:{d}:not_recommended'],
            alerts = ['id_avoid:{d}:who_aware_not_recommended_fdc:non_evidence_based'],
            outputs = [dict(name = 'who_aware_{d}', value = 'Not_Recommended_avoid')],
            citation = WHO_AWARE_CITATION,
            quote = 'WHO AWaRe 2023 Not Recommended fixed-dose antibiotic combination — lacks evidence base and drives broad-spectrum AMR.',
        ),
    ])

    # 13. HIV Opportunistic Infection CD4 Prophylaxis Gap Detection (dynamic val_var + stratified not_present!)
    reactive_rules.append(_rule(
        'ID_HIV_OI_PROPHYLAXIS_GAP', 76,
        [
            'id_state:hiv_positive',
            dict(key = 'oi_cd4_cutoff:{oi}', op = 'present', val_var = 'cutoff'),
            dict(key = 'cd4_count', op = 'lt', value_var = 'cutoff'),
            _not_present('id_oi_prophylaxis:{oi}'),
        ],
        alerts = ['id_oi_prophylaxis_gap:{oi}:cd4_lt_{cutoff}'],
        outputs = [dict(name = 'hiv_oi_gap_{oi}', value = 'start_prophylaxis_cd4_lt_{cutoff}')],
        citation = NIH_HIV_OI_CITATION,
        quote = 'CD4 count falls below NIH/CDC primary prophylaxis threshold without active preventive agent on board.',
    ))

    # 14. Engine-native qSOFA, LRINEC, and 2023 Duke-ISCVID scoring rules
    reactive_rules.extend([
        # qSOFA criteria & tiers
        _rule(
            'QSOFA_CRIT_RR', 88, ['id_state:suspected_infection', _cmp('respiratory_rate', 'gte', 22.0)],
            assert_facts = [dict(key = 'qsofa_pt:rr_ge_22', value = 1)],
            citation = SEPSIS3_CITATION,
            quote = 'qSOFA +1: Respiratory rate >= 22 breaths/min.',
        ),
        _rule(
            'QSOFA_CRIT_SBP', 88, ['id_state:suspected_infection', _cmp('systolic_bp', 'lte', 100.0)],
            assert_facts = [dict(key = 'qsofa_pt:sbp_le_100', value = 1)],
            citation = SEPSIS3_CITATION,
            quote = 'qSOFA +1: Systolic blood pressure <= 100 mmHg.',
        ),
        _rule(
            'QSOFA_CRIT_GCS', 88, ['id_state:suspected_infection', _cmp('gcs', 'lt', 15.0)],
            assert_facts = [dict(key = 'qsofa_pt:gcs_lt_15', value = 1)],
            citation = SEPSIS3_CITATION,
            quote = 'qSOFA +1: Altered mentation (GCS < 15).',
        ),
        _rule(
            'QSOFA_TIER_LOW', 70, [_cmp('qsofa_score', 'lt', 2.0)],
            outputs = [dict(name = 'qsofa_triage', value = 'low_risk_monitor')],
            citation = SEPSIS3_CITATION,
            quote = 'qSOFA 0-1: lower immediate mortality risk; continue clinical surveillance and calculate full SOFA if organ dysfunction suspected.',
        ),
        _rule(
            'QSOFA_TIER_HIGH', 76, [_cmp('qsofa_score', 'gte', 2.0)],
            alerts = ['id_alert:qsofa_high_risk:sepsis3_screen_positive_assess_full_sofa'],
            outputs = [dict(name = 'qsofa_triage', value = 'high_risk_urgent_sepsis_bundle_and_full_sofa')],
            citation = SEPSIS3_CITATION,
            quote = 'qSOFA >= 2: high risk of sepsis mortality/ICU stay — trigger Surviving Sepsis 1-hour bundle (cultures, lactate, IV antibiotics, fluids) and full SOFA.',
        ),
        # LRINEC criteria & tiers
        _rule(
            'LRINEC_CRIT_CRP', 88, ['id_state:suspected_nsti', _cmp('crp_mg_l', 'gte', 150.0)],
            assert_facts = [dict(key = 'lrinec_pt:crp', value = 4)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +4: C-reactive protein >= 150 mg/L.',
        ),
        _rule(
            'LRINEC_CRIT_WBC_MID', 88, ['id_state:suspected_nsti', _cmp('wbc_k', 'gte', 15.0), _cmp('wbc_k', 'lte', 25.0)],
            assert_facts = [dict(key = 'lrinec_pt:wbc', value = 1)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +1: WBC 15-25 x 10^9/L.',
        ),
        _rule(
            'LRINEC_CRIT_WBC_HI', 88, ['id_state:suspected_nsti', _cmp('wbc_k', 'gt', 25.0)],
            assert_facts = [dict(key = 'lrinec_pt:wbc', value = 2)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +2: WBC > 25 x 10^9/L.',
        ),
        _rule(
            'LRINEC_CRIT_HGB_MID', 88, ['id_state:suspected_nsti', _cmp('hemoglobin_g_dl', 'gte', 11.0), _cmp('hemoglobin_g_dl', 'lte', 13.5)],
            assert_facts = [dict(key = 'lrinec_pt:hgb', value = 1)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +1: Hemoglobin 11.0-13.5 g/dL.',
        ),
        _rule(
            'LRINEC_CRIT_HGB_LOW', 88, ['id_state:suspected_nsti', _cmp('hemoglobin_g_dl', 'lt', 11.0)],
            assert_facts = [dict(key = 'lrinec_pt:hgb', value = 2)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +2: Hemoglobin < 11.0 g/dL.',
        ),
        _rule(
            'LRINEC_CRIT_NA', 88, ['id_state:suspected_nsti', _cmp('sodium', 'lt', 135.0)],
            assert_facts = [dict(key = 'lrinec_pt:na', value = 2)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +2: Hyponatremia Na < 135 mEq/L.',
        ),
        _rule(
            'LRINEC_CRIT_SCR', 88, ['id_state:suspected_nsti', _cmp('serum_creatinine', 'gt', 1.6)],
            assert_facts = [dict(key = 'lrinec_pt:scr', value = 2)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +2: Serum creatinine > 1.6 mg/dL (>141 umol/L).',
        ),
        _rule(
            'LRINEC_CRIT_GLU', 88, ['id_state:suspected_nsti', _cmp('glucose_mg_dl', 'gt', 180.0)],
            assert_facts = [dict(key = 'lrinec_pt:glu', value = 1)],
            citation = LRINEC_CITATION,
            quote = 'LRINEC +1: Serum glucose > 180 mg/dL.',
        ),
        _rule(
            'LRINEC_TIER_LOW', 70, ['id_state:suspected_nsti', _cmp('lrinec_score', 'lt', 6.0)],
            outputs = [dict(name = 'lrinec_triage', value = 'low_score_does_not_exclude_nsti_if_clinically_suspicious')],
            citation = LRINEC_CITATION,
            quote = 'LRINEC <= 5: low lab score, but sensitivity is imperfect — do NOT delay surgical exploration if clinical NSTI suspicion is high.',
        ),
        _rule(
            'LRINEC_TIER_INTERMEDIATE', 74, ['id_state:suspected_nsti', _cmp('lrinec_score', 'gte', 6.0), _cmp('lrinec_score', 'lt', 8.0)],
            alerts = ['id_alert:lrinec_intermediate:urgent_surgical_consult_nsti'],
            outputs = [dict(name = 'lrinec_triage', value = 'intermediate_risk_urgent_surgical_consult')],
            citation = LRINEC_CITATION,
            quote = 'LRINEC 6-7 (50-75% PPV): urgent surgical consultation and broad-spectrum + anti-toxin coverage (vancomycin + meropenem + clindamycin/linezolid).',
        ),
        _rule(
            'LRINEC_TIER_HIGH', 78, ['id_state:suspected_nsti', _cmp('lrinec_score', 'gte', 8.0)],
            alerts = ['id_alert:lrinec_high_risk:emergent_or_debridement_and_antitoxin_therapy'],
            outputs = [dict(name = 'lrinec_triage', value = 'high_risk_emergent_surgical_debridement')],
            citation = LRINEC_CITATION,
            quote = 'LRINEC >= 8 (>=75% PPV): surgical emergency — emergent OR debridement plus empiric vancomycin + meropenem + clindamycin.',
        ),
        # 2023 Duke-ISCVID Endocarditis classification rules
        _rule(
            'DUKE_DEFINITE_2_MAJOR', 78, [_cmp('duke_major_count', 'gte', 2.0)],
            assert_facts = ['id_cond:infective_endocarditis'],
            alerts = ['id_alert:duke_iscvid_2023:definite_infective_endocarditis'],
            outputs = [dict(name = 'duke_iscvid_class', value = 'definite_infective_endocarditis')],
            citation = DUKE_ISCVID_CITATION,
            quote = '2023 Duke-ISCVID Definite Infective Endocarditis (>= 2 Major criteria).',
        ),
        _rule(
            'DUKE_DEFINITE_1M_3m', 78, [_cmp('duke_major_count', 'gte', 1.0), _cmp('duke_major_count', 'lt', 2.0), _cmp('duke_minor_count', 'gte', 3.0)],
            assert_facts = ['id_cond:infective_endocarditis'],
            alerts = ['id_alert:duke_iscvid_2023:definite_infective_endocarditis'],
            outputs = [dict(name = 'duke_iscvid_class', value = 'definite_infective_endocarditis')],
            citation = DUKE_ISCVID_CITATION,
            quote = '2023 Duke-ISCVID Definite Infective Endocarditis (1 Major + >= 3 Minor criteria).',
        ),
        _rule(
            'DUKE_POSSIBLE_1M_1_2m', 72, [_cmp('duke_major_count', 'gte', 1.0), _cmp('duke_major_count', 'lt', 2.0), _cmp('duke_minor_count', 'gte', 1.0), _cmp('duke_minor_count', 'lt', 3.0)],
            outputs = [dict(name = 'duke_iscvid_class', value = 'possible_infective_endocarditis_obtain_tee')],
            citation = DUKE_ISCVID_CITATION,
            quote = '2023 Duke-ISCVID Possible Infective Endocarditis (1 Major + 1-2 Minor criteria); obtain TEE or FDG-PET/cardiac CT.',
        ),
    ])

    # 15. Declarative safety rules from id_specs.yml (polymorphic class pattern + propositional gate)
    for spec in safety_specs:
        rid = str(spec['id'])
        sev = str(spec.get('severity', 'avoid'))
        hazard = slugify_label(str(spec['hazard']))
        gate = slugify_label(str(spec['gate']))
        cit = str(spec.get('citation', IDSA_ID_CITATION))
        quote = str(spec.get('quote', ''))
        req_facts = list(spec.get('require_facts') or ())
        any_conds = list(spec.get('any_conditions') or ())
        prefix = 'id_avoid' if sev == 'avoid' else 'id_caution'

        if 'class' in spec:
            cls_slug = slugify_label(str(spec['class']))
            gate_fact = f'id_gate:{slugify_label(rid)}'
            reactive_rules.append(_rule(
                f'{rid}_GATE', 84, req_facts,
                any_conditions = any_conds or None,
                assert_facts = [gate_fact],
                citation = cit,
                quote = quote,
            ))
            reactive_rules.append(_rule(
                rid, 68,
                ['id_drug:{d}', f'id_class:{{d}}:{cls_slug}', gate_fact],
                alerts = [f'{prefix}:{{d}}:{hazard}:{gate}'],
                outputs = [dict(name = f'id_safety_{{d}}', value = f'{sev}_{hazard}')],
                citation = cit,
                quote = quote,
            ))
        else:
            for d in spec.get('drugs') or ():
                ds = slugify_label(str(d))
                r_name = rid if len(spec.get('drugs') or ()) == 1 else f'{rid}_{ds.upper()}'
                reactive_rules.append(_rule(
                    r_name, 68,
                    [f'id_drug:{ds}', *req_facts],
                    any_conditions = any_conds or None,
                    alerts = [f'{prefix}:{ds}:{hazard}:{gate}'],
                    outputs = [dict(name = f'id_safety_{ds}', value = f'{sev}_{hazard}')],
                    citation = cit,
                    quote = quote,
                ))

    # 16. INTERNIST-1 Infectious Diseases Syndromic Differential (10 core ID diagnoses)
    hyp_findings_specs = [
        ('nuchal_rigidity_meningismus', 'Nuchal rigidity / Kernig or Brudzinski meningismus', 5),
        ('csf_neutrophilic_pleocytosis_low_glucose', 'CSF neutrophilic pleocytosis with hypoglycorrhachia (<40 mg/dL) and elevated protein', 5),
        ('acute_fever_headache_photophobia', 'Acute high fever, severe headache, photophobia, or altered mentation', 4),
        ('valvular_vegetation_echo_or_pet', 'Oscillating valvular vegetation / perivalvular abscess on TEE or cardiac PET-CT', 5),
        ('persistent_typical_bacteremia', 'Persistent bacteremia with typical endocarditis pathogen (S. aureus, S. lugdunensis, E. faecalis, viridans strep)', 5),
        ('new_regurgitant_murmur_or_embolic_stigmata', 'New valvular regurgitation or septic emboli (Janeway, Osler, Roth, mycotic aneurysm)', 4),
        ('pain_out_of_proportion_bullae_crepitus', 'Severe pain out of proportion to skin exam, hemorrhagic bullae, ecchymosis, or subcutaneous crepitus', 5),
        ('rapidly_progressive_soft_tissue_shock', 'Rapidly expanding soft-tissue erythema with hemodynamic shock / lactic acidosis', 5),
        ('lrinec_elevated_hyponatremia_crp', 'Markedly elevated CRP (>=150 mg/L), leukocytosis, and hyponatremia', 4),
        ('anc_lt_500_post_chemotherapy', 'Absolute neutrophil count < 500 cells/uL following cytotoxic chemotherapy', 5),
        ('febrile_neutropenic_temperature', 'Single oral temperature >= 38.3 C or >= 38.0 C sustained > 1 hour', 4),
        ('watery_diarrhea_post_antibiotics', 'Profuse watery diarrhea (>=3 loose stools/24h) within 8 weeks of antibiotic exposure', 4),
        ('cdiff_toxin_or_naat_positive', 'Positive stool C. difficile toxin A/B EIA or NAAT with leukocytosis/pseudomembranes', 5),
        ('subacute_cough_hemoptysis_night_sweats', 'Chronic productive cough (>2-3 wk), hemoptysis, drenching night sweats, and weight loss', 4),
        ('upper_lobe_cavitary_infiltrate_afb', 'Upper-lobe cavitary pulmonary infiltrate with positive sputum AFB smear / MTB PCR', 5),
        ('hiv_cd4_lt_200', 'HIV infection with CD4 count < 200 cells/uL and no PJP prophylaxis', 5),
        ('subacute_hypoxemia_bilateral_ggo_ldh', 'Subacute exertional hypoxemia, bilateral perihilar ground-glass infiltrates, elevated LDH / beta-D-glucan', 5),
        ('blood_culture_yeast_candidemia', 'Positive blood culture growing Candida / yeast species with indwelling CVC or TPN/broad-spectrum abx', 5),
        ('septic_shock_nonresponsive_antibacterials', 'Persistent fever/sepsis despite broad-spectrum antibacterial therapy with elevated (1,3)-beta-D-glucan', 4),
        ('travel_endemic_malaria_zone', 'Recent travel or residence in Plasmodium falciparum endemic region without chemoprophylaxis', 4),
        ('peripheral_smear_p_falciparum_rings', 'Peripheral blood smear / RDT showing P. falciparum parasitemia with hemolytic anemia or thrombocytopenia', 5),
        ('flank_pain_cva_tenderness_pyuria', 'Acute unilateral flank pain, costovertebral angle tenderness, fever, and bacteriuria/pyuria', 5),
        ('gram_negative_bacteremia_urinary_source', 'Gram-negative urosepsis / positive urine culture (>10^5 CFU/mL)', 4),
    ]
    hyp_findings = [dict(id = fid, name = nm, import_score = imp) for fid, nm, imp in hyp_findings_specs]

    hyp_specs = [
        (
            'bacterial_meningitis', 'Acute Bacterial Meningitis', 'cns_emergency', True,
            IDSA_ID_CITATION, 'Medical emergency requiring immediate dexamethasone + empiric ceftriaxone + vancomycin (+ ampicillin if age>=50 or immunocompromised).',
            [('csf_neutrophilic_pleocytosis_low_glucose', 5, 5), ('nuchal_rigidity_meningismus', 5, 4), ('acute_fever_headache_photophobia', 4, 5)],
        ),
        (
            'infective_endocarditis', 'Infective Endocarditis (2023 Duke-ISCVID)', 'cardiovascular_id', True,
            DUKE_ISCVID_CITATION, 'Endovascular infection of native/prosthetic valves or cardiac devices requiring bactericidal IV therapy and surgical evaluation.',
            [('valvular_vegetation_echo_or_pet', 5, 5), ('persistent_typical_bacteremia', 5, 5), ('new_regurgitant_murmur_or_embolic_stigmata', 4, 4)],
        ),
        (
            'necrotizing_soft_tissue_infection', 'Necrotizing Soft-Tissue Infection / Necrotizing Fasciitis', 'surgical_id_emergency', True,
            LRINEC_CITATION, 'Fulminant fascial necrosis requiring emergent surgical debridement plus vancomycin + meropenem + clindamycin/linezolid anti-toxin therapy.',
            [('pain_out_of_proportion_bullae_crepitus', 5, 5), ('rapidly_progressive_soft_tissue_shock', 5, 5), ('lrinec_elevated_hyponatremia_crp', 4, 4)],
        ),
        (
            'febrile_neutropenia', 'Chemotherapy-Induced Febrile Neutropenia', 'oncology_id_emergency', True,
            IDSA_ID_CITATION, 'Oncologic ID emergency requiring IV antipseudomonal beta-lactam (cefepime/meropenem/pip-tazo) within 60 minutes if MASCC < 21.',
            [('anc_lt_500_post_chemotherapy', 5, 5), ('febrile_neutropenic_temperature', 5, 5)],
        ),
        (
            'clostridioides_difficile_colitis', 'Clostridioides difficile Infection (CDI)', 'gi_id', False,
            IDSA_ID_CITATION, 'Toxin-mediated colitis treated with oral fidaxomicin (preferred) or oral vancomycin; discontinue inciting systemic antibiotics.',
            [('cdiff_toxin_or_naat_positive', 5, 5), ('watery_diarrhea_post_antibiotics', 4, 5)],
        ),
        (
            'pulmonary_tuberculosis', 'Active Pulmonary Tuberculosis (Mycobacterium tuberculosis)', 'mycobacterial_id', False,
            IDSA_ID_CITATION, 'Airborne isolation plus 4-drug RIPE initiation (rifampin, isoniazid, pyrazinamide, ethambutol) pending molecular rifampin/INH resistance.',
            [('upper_lobe_cavitary_infiltrate_afb', 5, 5), ('subacute_cough_hemoptysis_night_sweats', 4, 5)],
        ),
        (
            'pneumocystis_jirovecii_pneumonia', 'Pneumocystis jirovecii Pneumonia (PJP / PCP)', 'hiv_opportunistic_id', True,
            NIH_HIV_OI_CITATION, 'Opportunistic fungal pneumonia in CD4 < 200 treated with high-dose TMP-SMX (+ adjunctive prednisone if PaO2 < 70 or A-a >= 35).',
            [('hiv_cd4_lt_200', 5, 5), ('subacute_hypoxemia_bilateral_ggo_ldh', 5, 5)],
        ),
        (
            'invasive_candidemia', 'Invasive Candidemia / Disseminated Candidiasis', 'fungal_id_emergency', True,
            IDSA_ID_CITATION, 'Bloodstream Candida infection requiring first-line echinocandin (unless CNS/eye/urine), CVC removal, and dilated ophthalmologic exam.',
            [('blood_culture_yeast_candidemia', 5, 5), ('septic_shock_nonresponsive_antibacterials', 4, 4)],
        ),
        (
            'severe_falciparum_malaria', 'Severe Plasmodium falciparum Malaria', 'tropical_id_emergency', True,
            DOID_ID_CITATION, 'Parasitic emergency requiring immediate IV artesunate (NOT oral therapy) and close monitoring for hypoglycemia/cerebral malaria.',
            [('peripheral_smear_p_falciparum_rings', 5, 5), ('travel_endemic_malaria_zone', 4, 5)],
        ),
        (
            'acute_pyelonephritis_urosepsis', 'Acute Pyelonephritis / Urosepsis', 'urinary_id', False,
            IDSA_ID_CITATION, 'Upper urinary parenchymal infection requiring systemic tissue-penetrating agents (ceftriaxone/cefepime/carbapenem); NEVER nitrofurantoin.',
            [('flank_pain_cva_tenderness_pyuria', 5, 5), ('gram_negative_bacteremia_urinary_source', 4, 4)],
        ),
    ]
    hyp_profiles = [
        dict(
            id = hid, name = hname, category = hcat, critical = hcrit,
            citation = hcit, quote = hqt,
            profile = [dict(finding_id = f, evoking = e, frequency = fr) for f, e, fr in edges],
        )
        for hid, hname, hcat, hcrit, hcit, hqt, edges in hyp_specs
    ]

    # 17. MYCIN Backward Infectious Diseases Therapy Ladders (with EUCAST MIC & ID safety backtracking!)
    backward_kb = dict(
        name = 'Infectious Diseases Targeted & Empiric Antimicrobial Ladders (IDSA + EUCAST 2026 + WHO AWaRe)',
        version = data.version,
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'mrsa_pneumonia_tx', kind = 'bool'),
            dict(context = 'patient', name = 'bacterial_meningitis_tx', kind = 'bool'),
            dict(context = 'patient', name = 'enterobacterales_bsi_tx', kind = 'bool'),
            dict(context = 'patient', name = 'uncomplicated_cystitis_tx', kind = 'bool'),
            dict(context = 'patient', name = 'invasive_candidiasis_tx', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # 1. MRSA Pneumonia ladder: daptomycin (vetoed: surfactant!) -> linezolid (vetoed if SSRI!) -> vancomycin (vetoed if MIC>2!) -> ceftaroline
            dict(
                id = 'ID_MRSA_PNA_DAPTO', cf = 0.94,
                premises = [dict(context = 'patient', param = 'mrsa_pneumonia_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'daptomycin')],
                citation = IDSA_ID_CITATION,
                quote = 'Daptomycin is strictly contraindicated in MRSA pneumonia due to pulmonary surfactant inactivation.',
            ),
            dict(
                id = 'ID_MRSA_PNA_LINEZOLID', cf = 0.90,
                premises = [dict(context = 'patient', param = 'mrsa_pneumonia_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'linezolid')],
                citation = IDSA_ID_CITATION,
                quote = 'Linezolid achieves high lung ELF penetration for MRSA pneumonia unless concurrent serotonergic agents contraindicate MAO inhibition.',
            ),
            dict(
                id = 'ID_MRSA_PNA_VANCOMYCIN', cf = 0.86,
                premises = [dict(context = 'patient', param = 'mrsa_pneumonia_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'vancomycin')],
                citation = IDSA_ID_CITATION,
                quote = 'AUC-guided IV vancomycin is standard MRSA pneumonia therapy when isolate MIC <= 2 mg/L.',
            ),
            dict(
                id = 'ID_MRSA_PNA_CEFTAROLINE', cf = 0.80,
                premises = [dict(context = 'patient', param = 'mrsa_pneumonia_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ceftaroline')],
                citation = IDSA_ID_CITATION,
                quote = 'Ceftaroline is an active anti-MRSA cephalosporin option when vancomycin (high MIC/AKI) and linezolid (SSRI) are unsuitable.',
            ),
            # 2. Bacterial Meningitis ladder (tests EUCAST 2026 strict meningitis MIC overrides & multi-drug regimen_drug:!)
            dict(
                id = 'ID_MENINGITIS_PENICILLIN', cf = 0.93,
                premises = [dict(context = 'patient', param = 'bacterial_meningitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'penicillin_g')],
                citation = EUCAST_2026_CITATION,
                quote = 'Penicillin G is narrow-spectrum WHO Access therapy for pneumococcal meningitis ONLY if EUCAST meningitis MIC <= 0.06 mg/L.',
            ),
            dict(
                id = 'ID_MENINGITIS_CRO_VANC', cf = 0.88,
                premises = [dict(context = 'patient', param = 'bacterial_meningitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ceftriaxone_plus_vancomycin')],
                citation = IDSA_ID_CITATION,
                quote = 'Ceftriaxone + vancomycin is standard empiric/targeted therapy for bacterial meningitis when ceftriaxone meningitis MIC <= 1 mg/L.',
            ),
            dict(
                id = 'ID_MENINGITIS_MEM_VANC', cf = 0.82,
                premises = [dict(context = 'patient', param = 'bacterial_meningitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'meropenem_plus_vancomycin')],
                citation = IDSA_ID_CITATION,
                quote = 'Meropenem + vancomycin covers ESBL/ceftriaxone-resistant bacterial meningitis with strong CSF penetration.',
            ),
            # 3. Enterobacterales BSI ladder (EUCAST 2026 MIC panel-driven escalation!)
            dict(
                id = 'ID_BSI_CEFTRIAXONE', cf = 0.92,
                premises = [dict(context = 'patient', param = 'enterobacterales_bsi_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ceftriaxone')],
                citation = EUCAST_2026_CITATION,
                quote = 'Ceftriaxone for susceptible Enterobacterales bloodstream infection (EUCAST MIC <= 2 mg/L).',
            ),
            dict(
                id = 'ID_BSI_CEFEPIME', cf = 0.88,
                premises = [dict(context = 'patient', param = 'enterobacterales_bsi_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'cefepime')],
                citation = EUCAST_2026_CITATION,
                quote = 'Cefepime for AmpC/ceftriaxone-resistant Enterobacterales BSI when EUCAST MIC <= 4 mg/L.',
            ),
            dict(
                id = 'ID_BSI_MEROPENEM', cf = 0.84,
                premises = [dict(context = 'patient', param = 'enterobacterales_bsi_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'meropenem')],
                citation = IDSA_ID_CITATION,
                quote = 'Meropenem is first-line for ESBL Enterobacterales BSI when meropenem MIC <= 8 mg/L.',
            ),
            dict(
                id = 'ID_BSI_CZA_ATM', cf = 0.78,
                premises = [dict(context = 'patient', param = 'enterobacterales_bsi_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ceftazidime_avibactam_plus_aztreonam')],
                citation = IDSA_ID_CITATION,
                quote = 'Ceftazidime-avibactam + aztreonam (WHO Reserve) is active against carbapenem-resistant MBL Enterobacterales BSI.',
            ),
            # 4. Cystitis / UTI ladder: nitrofurantoin (vetoed if pyelo or eGFR < 30) -> TMP-SMX -> fosfomycin
            dict(
                id = 'ID_UTI_NITROFURANTOIN', cf = 0.92,
                premises = [dict(context = 'patient', param = 'uncomplicated_cystitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'nitrofurantoin')],
                citation = IDSA_ID_CITATION,
                quote = 'Nitrofurantoin (WHO Access) is first-line for uncomplicated cystitis only when eGFR >= 30 and no pyelonephritis.',
            ),
            dict(
                id = 'ID_UTI_TMPSMX', cf = 0.86,
                premises = [dict(context = 'patient', param = 'uncomplicated_cystitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'trimethoprim_sulfamethoxazole')],
                citation = IDSA_ID_CITATION,
                quote = 'TMP-SMX (WHO Access) is effective for cystitis/pyelonephritis when susceptible (EUCAST MIC <= 4 mg/L).',
            ),
            dict(
                id = 'ID_UTI_FOSFOMYCIN', cf = 0.80,
                premises = [dict(context = 'patient', param = 'uncomplicated_cystitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'fosfomycin')],
                citation = IDSA_ID_CITATION,
                quote = 'Oral fosfomycin single-dose is a renal-safe alternative for uncomplicated lower UTI when nitrofurantoin and TMP-SMX are unsuitable.',
            ),
            # 5. Invasive Candidiasis ladder: micafungin (vetoed if CNS/eye/UTI or MIC>0.03) -> fluconazole (vetoed if C. krusei or MIC>4) -> liposomal_amphotericin_b
            dict(
                id = 'ID_CANDIDA_MICAFUNGIN', cf = 0.92,
                premises = [dict(context = 'patient', param = 'invasive_candidiasis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'micafungin')],
                citation = IDSA_ID_CITATION,
                quote = 'Echinocandin (micafungin) is first-line for candidemia except in CNS, ocular, or urinary tract involvement.',
            ),
            dict(
                id = 'ID_CANDIDA_FLUCONAZOLE', cf = 0.86,
                premises = [dict(context = 'patient', param = 'invasive_candidiasis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'fluconazole')],
                citation = IDSA_ID_CITATION,
                quote = 'Fluconazole achieves strong CNS/ocular/urinary penetration for fluconazole-susceptible Candida (NOT P. kudriavzevii / C. krusei).',
            ),
            dict(
                id = 'ID_CANDIDA_LAMB', cf = 0.80,
                premises = [dict(context = 'patient', param = 'invasive_candidiasis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'liposomal_amphotericin_b')],
                citation = IDSA_ID_CITATION,
                quote = 'Liposomal amphotericin B is preferred for CNS/ocular/azole-resistant invasive candidiasis when echinocandins and fluconazole are precluded.',
            ),
        ],
    )

    units = dict(
        crp_mg_l = dict(canonical = 'mg/L', analyte = 'crp'),
        cd4_count = dict(canonical = 'cells/uL', analyte = 'cd4'),
        wbc_k = dict(canonical = '10^9/L', analyte = 'wbc'),
        hemoglobin_g_dl = dict(canonical = 'g/dL', analyte = 'hemoglobin'),
        sodium = dict(canonical = 'mEq/L', analyte = 'electrolyte'),
        serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine'),
        glucose_mg_dl = dict(canonical = 'mg/dL', analyte = 'glucose'),
    )

    return dict(
        name = 'Infectious Diseases Clinical Safety, EUCAST 2026 MIC/Disk Breakpoints, WHO AWaRe 2023, DOID & HIV OI KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Infectious Diseases Acute & Opportunistic Syndromic Differential',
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
                eucast_2026 = EUCAST_2026_CITATION,
                who_aware_2023 = WHO_AWARE_CITATION,
                doid_infectious = DOID_ID_CITATION,
                sepsis3 = SEPSIS3_CITATION,
                lrinec = LRINEC_CITATION,
                duke_iscvid_2023 = DUKE_ISCVID_CITATION,
                nih_hiv_oi = NIH_HIV_OI_CITATION,
                idsa = IDSA_ID_CITATION,
            ),
            urls = dict(
                eucast_breakpoints = EUCAST_BREAKPOINTS_CSV_URL,
                who_aware_2023 = WHO_AWARE_2023_XLSX_URL,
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

# build / load / cache / high-level consultation helpers

_ID_KB_CACHE: dict[str, dict[str, Any]] = {}
_ID_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_id_kb(
    output_path: str | Path = DEFAULT_ID_KB_PATH,
    *,
    eucast_csv_path: str | Path | None = None,
    who_aware_xlsx_path: str | Path | None = None,
    doid_obo_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/id',
    specs_path: str | Path = ID_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)

    e_p = Path(eucast_csv_path) if exists(eucast_csv_path) else cdir / 'breakpoints_eucast.csv'
    if not e_p.exists():
        download_eucast_breakpoints_csv(e_p)

    w_p = Path(who_aware_xlsx_path) if exists(who_aware_xlsx_path) else cdir / 'who_aware_2023.xlsx'
    if not w_p.exists():
        download_who_aware_xlsx(w_p)

    d_p = Path(doid_obo_path) if exists(doid_obo_path) else cdir / 'doid.obo'
    if not d_p.exists():
        download_doid_obo(d_p)

    ndc_map: dict[str, list[str]] = {}
    cand_ndc = Path(ndc_path) if exists(ndc_path) else Path('/tmp/clinical-kb-cache/drug-ndc-0001-of-0001.json.zip')
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}

    ref = IDReferenceData(
        eucast_breakpoints = parse_eucast_breakpoints_csv(e_p),
        who_aware = parse_who_aware_xlsx(w_p),
        doid = parse_doid_infectious_obo(d_p),
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_id_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _ID_KB_CACHE.clear()
    _ID_ENGINE_CACHE.clear()
    return kb

def load_id_kb(path: str | Path = DEFAULT_ID_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _ID_KB_CACHE:
        _ID_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_ID_KB_CACHE[key])

def build_id_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_ID_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_id_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _ID_ENGINE_CACHE:
        _ID_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_id_kb(path), backend = backend)
    return _ID_ENGINE_CACHE[ckey]

def compose_with_id(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    id_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    ikb = id_kb if exists(id_kb) else load_id_kb()
    return compose_expert_kbs(
        base_kb, ikb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_id(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    id_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_id(
        base_kb, id_kb = id_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def check_id_safety(
    drugs: str | Iterable[str] = (),
    *,
    organisms: Iterable[str] = (),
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
    eng = engine if exists(engine) else build_id_engine(backend = backend)
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    rf: list[str] = list(reactive_facts)
    for d in drug_list:
        sl = slugify_label(d)
        if sl:
            rf.append(f'drug:{sl}')
    for o in organisms:
        sl = slugify_label(o)
        if sl:
            rf.append(f'organism:{sl}')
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

    avoid = [a for a in alerts if a.startswith('id_avoid:')]
    caution = [a for a in alerts if a.startswith('id_caution:')]
    stewardship = [a for a in alerts if a.startswith('id_stewardship:')]
    oi_gaps = [a for a in alerts if a.startswith('id_oi_prophylaxis_gap:')]
    doid_ancestors = sorted(f.split(':', 1)[1] for f in facts_live if f.startswith('id_cond:'))

    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        stewardship_alerts = stewardship,
        hiv_oi_gaps = oi_gaps,
        alerts = alerts,
        qsofa_score = dm.get('qsofa_score'),
        lrinec_score = dm.get('lrinec_score'),
        duke_major_count = dm.get('duke_major_count'),
        duke_minor_count = dm.get('duke_minor_count'),
        doid_ontology_closure = doid_ancestors,
        outputs = outputs,
        active_rule_provenance = prov,
        hypotheses = out.get('hypotheses'),
    )
