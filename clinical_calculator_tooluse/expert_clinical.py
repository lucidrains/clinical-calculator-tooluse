import copy
import csv
from dataclasses import asdict, dataclass, field
import io
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

from clinical_calculator_tooluse.calculators import (
    aa_gradient, acr_tirads, ajcc8_oropharynx_stage, alt70_cellulitis, alvarado_score,
    anion_gap, ardsnet_tidal_volume, areds_amd_score, bedside_schwartz_egfr, bisap_score,
    bode_index, calcium_correction, cdai, centor_mcisaac, chads2_vasc, child_pugh,
    ckd_epi_cr_cysc_egfr, ckd_epi_egfr, cockcroft_gault, curb65, das28_crp, das28_esr,
    duke_iscvid_2023, easi, epworth_sleepiness, fena, fib4, glasgow_blatchford,
    harvey_bradshaw_index, house_brackmann, hydroxychloroquine_toxicity_risk, ihs4,
    kdigo_aki_stage, kfre, lights_criteria, lille_model, lrinec_score, maddrey_df,
    mascc_febrile_neutropenia, meld_3_0, ocular_trauma_score, ohts_poag_risk, osdi_score,
    pasi, phoenix_sepsis_score, pitt_bacteremia_score, pure_tone_average, qsofa,
    r_factor_dili, regiscar_dress, rockall_score, roper_hall_chemical_burn, saag,
    salt_alopecia, scorad, scorten, snot_22, sodium_correction, sofa_score, stop_bang,
    vancomycin_auc_pk, visual_acuity_convert, wells_criteria_dvt, wells_criteria_pe,
    westley_croup_score,
)
from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, _iter_keyed, default, engine_backend_cache_key, exists,
    load_kb, run_calculators, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import (
    CPIC_SQL_GZ_URL,
    DEFAULT_ADES_KB_PATH,
    DEFAULT_ORGAN_DOSING_KB_PATH,
    DEFAULT_PGX_KB_PATH,
    FDA_DILIRANK_XLSX_URL,
    ONSIDES_ZIP_URL,
    OPENFDA_LABEL_API_URL,
    OPENFDA_NDC_ZIP_URL,
    ORGAN_DOSING_SPECS_PATH,
    SUPPLEMENTAL_BRAND_TO_INGREDIENTS,
    CPICData,
    CPICRecommendationRecord,
    DILIrankData,
    DILIrankRecord,
    OnSIDESData,
    OnSIDESEdge,
    OpenFDANDCData,
    attach_ades,
    attach_organ_dosing,
    attach_pharmacogenomics,
    build_ades_engine,
    build_and_save_cpic_kb,
    build_and_save_onsides_kb,
    build_and_save_organ_dosing_kb,
    build_organ_dosing_engine,
    build_pharmacogenomics_engine,
    check_drug_induced_ades,
    check_organ_dosing,
    check_pharmacogenomics,
    compile_brand_bridge_rules,
    compile_cpic_pgx_kb,
    compile_onsides_ades_kb,
    compile_organ_dosing_kb,
    compose_with_ades,
    compose_with_organ_dosing,
    compose_with_pharmacogenomics,
    download_cpic_sql_dump,
    download_fda_dilirank,
    download_onsides_zip,
    download_openfda_ndc,
    expand_drug_inputs,
    fetch_openfda_organ_labels,
    load_ades_kb,
    load_organ_dosing_kb,
    load_pharmacogenomics_kb,
    parse_cpic_sql_dump,
    parse_fda_dilirank_xlsx,
    parse_onsides_zip,
    parse_openfda_ndc_json,
)
from clinical_calculator_tooluse.pk_ddi_kb import (
    DEFAULT_PK_DDI_KB_PATH,
    FDA_CYP_CLINICAL_URL,
    PK_PD_BURDEN_SPECS_PATH,
    FDACYPTransporterData,
    attach_pk_ddi,
    build_and_save_pk_ddi_kb,
    build_pk_ddi_engine,
    check_pk_ddi,
    compile_pk_ddi_kb,
    compose_with_pk_ddi,
    download_fda_cyp_html,
    load_pk_ddi_kb,
    parse_fda_cyp_html,
)
from clinical_calculator_tooluse.amr_kb import (
    AMR_EUCAST_SPECS_PATH,
    DEFAULT_AMR_KB_PATH,
    NCBI_AMR_CATALOG_URL,
    NCBI_AMR_HIERARCHY_URL,
    NCBIAMRData,
    NCBIGeneFamilyRecord,
    attach_amr,
    build_amr_engine,
    build_and_save_amr_kb,
    check_antimicrobial_resistance,
    compile_amr_kb,
    compose_with_amr,
    download_ncbi_amr_catalog,
    download_ncbi_amr_hierarchy,
    load_amr_kb,
    parse_ncbi_amr_tsv,
)
from clinical_calculator_tooluse.rare_dx_kb import (
    DEFAULT_RARE_DX_KB_PATH,
    HPO_JSON_URL,
    LOINC2HPO_TSV_URL,
    LOINC_LAB_HPO_SPECS_PATH,
    ORPHADATA_PRODUCT4_URL,
    HPOOntologyData,
    OrphadataAssociation,
    OrphadataDisorder,
    OrphadataHPOData,
    build_and_save_rare_dx_kb,
    build_rare_dx_engine,
    compile_rare_dx_kb,
    diagnose_rare_disease,
    download_hpo_json,
    download_loinc2hpo_tsv,
    download_orphadata_product4,
    load_rare_dx_kb,
    parse_hpo_json,
    parse_loinc2hpo_tsv,
    parse_orphadata_product4_xml,
)
from clinical_calculator_tooluse.neuro_kb import (
    DEFAULT_NEURO_KB_PATH,
    SEMIO2BRAIN_CITATION,
    SEMIO2BRAIN_DICT_URL,
    SEMIO2BRAIN_XLSX_URL,
    Semio2BrainData,
    attach_neuro,
    build_and_save_neuro_kb,
    build_neuro_engine,
    compile_semio2brain_kb,
    compose_with_neuro,
    load_neuro_kb,
    localize_seizure,
    parse_semio2brain,
    resolve_semiology_id,
)
from clinical_calculator_tooluse.peds_kb import (
    CDC_GROWTH_CITATION,
    CDC_LMS_URLS,
    DEFAULT_PEDS_KB_PATH,
    FENTON_GROWTH_CITATION,
    FENTON_LMS_URL,
    FLYNN_BP_CITATION,
    FLYNN_BP_URLS,
    GEMELLI_BP_CITATION,
    GEMELLI_BP_URLS,
    KIDS_LIST_CITATION,
    OBESITY_DOSING_CITATION,
    PEDS_SAFETY_SPECS_PATH,
    PHOENIX_PY_URL,
    PHOENIX_SEPSIS_CITATION,
    PRETERM_AKI_CITATION,
    WHO_GROWTH_CITATION,
    WHO_LMS_URLS,
    PedsReferenceData,
    assess_pediatric_bp,
    assess_pediatric_growth,
    attach_peds,
    build_and_save_peds_kb,
    build_peds_engine,
    check_pediatric_safety,
    compile_peds_kb,
    compose_with_peds,
    compute_pediatric_weight_dose,
    fetch_openfda_peds_labels,
    load_peds_kb,
    parse_cdc_lms_csv,
    parse_fenton_lms_csv,
    parse_flynn_bp_dat,
    parse_gemelli_bp_csv,
    parse_who_lms_xlsx,
)
from clinical_calculator_tooluse.nephro_kb import (
    DEFAULT_NEPHRO_KB_PATH,
    FDA_DIRIL_CITATION,
    FDA_DIRIL_XLSX_URL,
    KDIGO_AKI_CITATION,
    KDIGO_CKD_CITATION,
    KFRE_CITATION,
    NEPHRO_REGIMEN_COMPONENTS,
    NEPHRO_SPECS_PATH,
    NINJA_CITATION,
    UNITOX_RENAL_CITATION,
    UNITOX_RENAL_CSV_URL,
    DIRILRecord,
    NephroReferenceData,
    UniToxRecord,
    attach_nephro,
    build_and_save_nephro_kb,
    build_nephro_engine,
    check_nephro_safety,
    clean_unitox_drug_slug,
    compile_nephro_kb,
    compose_with_nephro,
    download_fda_diril_xlsx,
    download_unitox_csv,
    load_nephro_kb,
    parse_fda_diril_xlsx,
    parse_unitox_csv,
)
from clinical_calculator_tooluse.pulm_kb import (
    BERLIN_ARDS_CITATION,
    BODE_CITATION,
    CURB65_CITATION,
    DEFAULT_PULM_KB_PATH,
    ERS_ATS_2022_CITATION,
    GINA_CITATION,
    GLI_2017_CITATION,
    GLI_2017_COEF_URL,
    GLI_2017_SPLINE_URL,
    GLI_2021_CITATION,
    GLI_2021_COEF_URL,
    GLI_2021_SPLINE_URL,
    GLI_2022_CITATION,
    GLI_2022_COEF_URL,
    GLI_2022_SPLINE_URL,
    GOLD_CITATION,
    PULM_REGIMEN_COMPONENTS,
    PULM_SPECS_PATH,
    UNITOX_PULM_CITATION,
    UNITOX_PULM_CSV_URL,
    GLITableSet,
    PulmReferenceData,
    assess_pulmonary_function,
    attach_pulm,
    build_and_save_pulm_kb,
    build_pulm_engine,
    check_pulm_safety,
    compile_pulm_kb,
    compose_with_pulm,
    compute_gli_lms,
    evaluate_gli_metric,
    gli_spirometry,
    load_pulm_kb,
    parse_gli_tables,
)
from clinical_calculator_tooluse.derm_kb import (
    AAD_ACNE_CITATION,
    AAD_AD_CITATION,
    AAD_PSORIASIS_CITATION,
    ALDEN_CITATION,
    ALT70_CITATION,
    DEFAULT_DERM_KB_PATH,
    DERM_REGIMEN_COMPONENTS,
    DERM_SPECS_PATH,
    DERMO_CITATION,
    DERMO_OBO_URL,
    REGISCAR_CITATION,
    SCORTEN_CITATION,
    UCI_CLASS_MAP,
    UCI_DERM_CITATION,
    UCI_DERMATOLOGY_DATA_URL,
    UCI_FEATURE_NAMES,
    UNITOX_DERM_CITATION,
    UNITOX_DERM_CSV_URL,
    DERMOData,
    DERMOTerm,
    DermReferenceData,
    UCIDermatologyData,
    attach_derm,
    build_and_save_derm_kb,
    build_derm_engine,
    check_derm_safety,
    compile_derm_kb,
    compose_with_derm,
    download_dermo_obo,
    download_uci_dermatology,
    load_derm_kb,
    parse_dermo_obo,
    parse_uci_dermatology,
)
from clinical_calculator_tooluse.id_kb import (
    DEFAULT_ID_KB_PATH,
    DOID_ID_CITATION,
    DOID_OBO_URL,
    DUKE_ISCVID_CITATION,
    EUCAST_2026_CITATION,
    EUCAST_AB_TO_SLUG,
    EUCAST_BREAKPOINTS_CSV_URL,
    EUCAST_MO_TO_SLUG,
    ID_SPECS_PATH,
    IDSA_ID_CITATION,
    LRINEC_CITATION,
    NIH_HIV_OI_CITATION,
    SEPSIS3_CITATION,
    WHO_AWARE_2023_XLSX_URL,
    WHO_AWARE_CITATION,
    DOIDInfectiousData,
    DOIDTerm,
    EUCASTBreakpoint,
    IDReferenceData,
    WHOAWaReRecord,
    attach_id,
    build_and_save_id_kb,
    build_id_engine,
    check_id_safety,
    compile_id_kb,
    compose_with_id,
    download_doid_obo,
    download_eucast_breakpoints_csv,
    download_who_aware_xlsx,
    load_id_kb,
    parse_doid_infectious_obo,
    parse_eucast_breakpoints_csv,
    parse_who_aware_xlsx,
)
from clinical_calculator_tooluse.gastro_kb import (
    AASLD_AH_CITATION,
    ACG_DILI_CITATION,
    ACG_PANCREATITIS_CITATION,
    ACG_UGIB_CITATION,
    BAVENO_VII_CITATION,
    DEFAULT_GASTRO_KB_PATH,
    DOID_GASTRO_CITATION,
    FDA_DILIRANK_2_CITATION,
    FDA_DILIRANK_2_XLSX_URL,
    FDA_DILIST_CITATION,
    FDA_DILIST_XLSX_URL,
    GASTRO_DOID_ROOTS,
    GASTRO_SPECS_PATH,
    MELD3_CITATION,
    ONSIDES_GI_CITATION,
    SAAG_CITATION,
    UNITOX_LIVER_CITATION,
    UNITOX_LIVER_CSV_URL,
    DILIrank2Record,
    DILIstRecord,
    DOIDSubtreeData,
    GastroReferenceData,
    OnSIDESSpecialtyRecord,
    attach_gastro,
    build_and_save_gastro_kb,
    build_gastro_engine,
    check_gastro_safety,
    compile_gastro_kb,
    compose_with_gastro,
    download_fda_dilist_xlsx,
    load_gastro_kb,
    parse_doid_subtrees_obo,
    parse_fda_dilirank2_xlsx,
    parse_fda_dilist_xlsx,
    parse_onsides_specialty_ades,
)
from clinical_calculator_tooluse.ophthy_kb import (
    AAO_GLAUCOMA_CITATION,
    AAO_HCQ_CITATION,
    AAO_KERATITIS_CITATION,
    AREDS_CITATION,
    DEFAULT_OPHTHY_KB_PATH,
    DOID_OPHTHY_CITATION,
    EYEG2P_CITATION,
    EYEG2P_CSV_URL,
    OCDO_CITATION,
    OCDO_OWL_URL,
    ONSIDES_OCULAR_CITATION,
    OPENFDA_OPHTHY_CITATION,
    OPHTHY_DOID_ROOTS,
    OPHTHY_SPECS_PATH,
    OTS_CITATION,
    G2PRecord,
    OCDOData,
    OphthyReferenceData,
    attach_ophthy,
    build_and_save_ophthy_kb,
    build_ophthy_engine,
    check_ophthy_safety,
    compile_ophthy_kb,
    compose_with_ophthy,
    download_eyeg2p_csv,
    download_ocdo_owl,
    load_ophthy_kb,
    parse_g2p_csv,
    parse_ndc_route_ingredients,
    parse_ocdo_owl,
)
from clinical_calculator_tooluse.head_and_neck_kb import (
    AAOHNS_CITATION,
    ACR_TIRADS_CITATION,
    CPIC_MTRNR1_CITATION,
    DEFAULT_HEAD_AND_NECK_KB_PATH,
    DOID_HNC_CITATION,
    EARG2P_CITATION,
    EARG2P_CSV_URL,
    HEAD_AND_NECK_SPECS_PATH,
    HINTS_CITATION,
    HNC_DOID_ROOTS,
    NCCN_HNC_CITATION,
    ONSIDES_HNC_CITATION,
    OPENFDA_HNC_CITATION,
    STOP_BANG_CITATION,
    UCI_AUDIOLOGY_CITATION,
    UCI_AUDIOLOGY_CLASSES,
    UCI_AUDIOLOGY_DATA_URL,
    UCI_AUDIOLOGY_TEST_URL,
    UCI_THYROID_CITATION,
    UCI_THYROID_RECURRENCE_ZIP_URL,
    UNITOX_OTO_CITATION,
    UNITOX_OTO_CSV_URL,
    WESTLEY_CROUP_CITATION,
    WHO_HEARING_CITATION,
    HeadAndNeckReferenceData,
    UCIAudiologyData,
    UCIThyroidRecurrenceData,
    attach_head_and_neck,
    build_and_save_head_and_neck_kb,
    build_head_and_neck_engine,
    check_head_and_neck_safety,
    compile_head_and_neck_kb,
    compose_with_head_and_neck,
    download_earg2p_csv,
    download_uci_audiology,
    download_uci_thyroid_recurrence,
    load_head_and_neck_kb,
    parse_uci_audiology,
    parse_uci_thyroid_recurrence_zip,
)

# constants & declarative contraindication mappings (loaded from kbs/contraindications_mappings.yml)

KB_DIR = Path(__file__).parent / 'kbs'
DEFAULT_CONTRAINDICATIONS_KB_PATH = KB_DIR / 'contraindications_medrt.json.gz'
MEDRT_XML_ZIP_URL = 'https://evs.nci.nih.gov/ftp1/MED-RT/Core_MEDRT_XML.zip'
MESH_TREES_URL = 'https://nlmpubs.nlm.nih.gov/projects/mesh/2025/meshtrees/mtrees2025.bin'
DDINTER_ATC_CODES = ('A', 'B', 'C', 'D', 'G', 'H', 'J', 'L', 'M', 'N', 'P', 'R', 'S', 'V')
DDINTER_CSV_URL_TEMPLATE = (
    'https://ddinter2.scbdd.com/static/media/download/ddinter_downloads_code_{code}.csv'
)

HYPERSENSITIVITY_MESH_CODES = frozenset({'M0006829', 'M0010851'})

SALIENCE_NORM_BRIDGE = 95
SALIENCE_MESH_ISA = 94
SALIENCE_COMED_CLASS = 90
SALIENCE_LAB_CONTRAINDICATION = 55
SALIENCE_CONTRAINDICATION = 50
SALIENCE_MAJOR_DDI = 45

CLINICAL_CALCULATOR_FNS = dict(
    wells_criteria_pe = wells_criteria_pe,
    wells_criteria_dvt = wells_criteria_dvt,
    chads2_vasc = chads2_vasc,
    das28_esr = das28_esr,
    das28_crp = das28_crp,
    cdai = cdai,
    fena = fena,
    anion_gap = anion_gap,
    calcium_correction = calcium_correction,
    sodium_correction = sodium_correction,
    fib4 = fib4,
    ckd_epi_egfr = ckd_epi_egfr,
    ckd_epi_cr_cysc_egfr = ckd_epi_cr_cysc_egfr,
    kfre = kfre,
    kdigo_aki_stage = kdigo_aki_stage,
    cockcroft_gault = cockcroft_gault,
    child_pugh = child_pugh,
    bedside_schwartz_egfr = bedside_schwartz_egfr,
    phoenix_sepsis_score = phoenix_sepsis_score,
    gli_spirometry = gli_spirometry,
    curb65 = curb65,
    bode_index = bode_index,
    lights_criteria = lights_criteria,
    aa_gradient = aa_gradient,
    ardsnet_tidal_volume = ardsnet_tidal_volume,
    scorten = scorten,
    regiscar_dress = regiscar_dress,
    alt70_cellulitis = alt70_cellulitis,
    pasi = pasi,
    easi = easi,
    scorad = scorad,
    ihs4 = ihs4,
    salt_alopecia = salt_alopecia,
    sofa_score = sofa_score,
    qsofa = qsofa,
    centor_mcisaac = centor_mcisaac,
    lrinec_score = lrinec_score,
    duke_iscvid_2023 = duke_iscvid_2023,
    mascc_febrile_neutropenia = mascc_febrile_neutropenia,
    pitt_bacteremia_score = pitt_bacteremia_score,
    vancomycin_auc_pk = vancomycin_auc_pk,
    meld_3_0 = meld_3_0,
    glasgow_blatchford = glasgow_blatchford,
    rockall_score = rockall_score,
    bisap_score = bisap_score,
    maddrey_df = maddrey_df,
    lille_model = lille_model,
    r_factor_dili = r_factor_dili,
    saag = saag,
    alvarado_score = alvarado_score,
    harvey_bradshaw_index = harvey_bradshaw_index,
    visual_acuity_convert = visual_acuity_convert,
    ocular_trauma_score = ocular_trauma_score,
    hydroxychloroquine_toxicity_risk = hydroxychloroquine_toxicity_risk,
    ohts_poag_risk = ohts_poag_risk,
    areds_amd_score = areds_amd_score,
    osdi_score = osdi_score,
    roper_hall_chemical_burn = roper_hall_chemical_burn,
    pure_tone_average = pure_tone_average,
    stop_bang = stop_bang,
    epworth_sleepiness = epworth_sleepiness,
    acr_tirads = acr_tirads,
    ajcc8_oropharynx_stage = ajcc8_oropharynx_stage,
    house_brackmann = house_brackmann,
    snot_22 = snot_22,
    westley_croup_score = westley_croup_score,
)

CLINICAL_LABEL_ATTRS = (
    'two_tier_risk', 'three_tier_risk', 'recommendation',
    'disease_activity', 'risk', 'interpretation', 'classification',
)

BUNDLE_FILES = dict(
    antimicrobial = 'antimicrobial_sepsis.yml',
    abr = 'acid_base_renal.yml',
    cv = 'cardiopulm_vte.yml',
    hor = 'hepato_onco_rheum.yml',
    icu = 'icu_multiorgan.yml',
    contraindications = 'contraindications_medrt.json.gz',
    ades = 'ades_onsides.json.gz',
    pharmacogenomics = 'pharmacogenomics_cpic.json.gz',
    organ_dosing = 'organ_dosing_fda.json.gz',
    pk_ddi = 'pk_ddi_fda.json.gz',
    amr = 'amr_eucast_ncbi.json.gz',
    rare_dx = 'rare_dx_orphanet_hpo.json.gz',
    peds = 'peds_clinical.json.gz',
    nephro = 'nephro_clinical.json.gz',
    pulm = 'pulm_clinical.json.gz',
    derm = 'derm_clinical.json.gz',
    id = 'id_clinical.json.gz',
)

_CI_CFG = load_kb(KB_DIR / 'contraindications_mappings.yml')
DRUG_SYNONYM_TO_CANONICAL: dict[str, str] = _CI_CFG['drug_synonym_to_canonical']
EPC_NAME_TO_CHEMCLASS_SLUGS: dict[str, list[str]] = _CI_CFG['epc_name_to_chemclass_slugs']
MOA_SLUG_TO_CHEMCLASS_SLUGS: dict[str, list[str]] = _CI_CFG['moa_slug_to_chemclass_slugs']
ALLERGY_CLASS_SPECS: dict[str, dict[str, Any]] = _CI_CFG['allergy_class_specs']
CLASS_ALLERGY_ALIASES: dict[str, list[str]] = _CI_CFG['class_allergy_aliases']
PE_CO_MED_EXPANSION_ALLOWLIST: frozenset[str] = frozenset(_CI_CFG['pe_co_med_expansion_allowlist'])
PE_STATE_BRIDGES: dict[str, list[str]] = _CI_CFG['pe_state_bridges']
MESH_ISA_PARENT_BLOCKLIST: frozenset[str] = frozenset(_CI_CFG['mesh_isa_parent_blocklist'])
SUPPLEMENTAL_COND_ISA: dict[str, list[str]] = _CI_CFG['supplemental_cond_isa']
CONDITION_FACT_ALIASES: dict[str, list[str]] = _CI_CFG['condition_fact_aliases']
FDA_BOXED_CONDITION_SPECS: list[list[Any]] = _CI_CFG['fda_boxed_condition_specs']
FDA_BOXED_DDI_SPECS: list[list[str]] = _CI_CFG['fda_boxed_ddi_specs']
LAB_CONTRAINDICATION_SPECS: list[list[Any]] = _CI_CFG['lab_contraindication_specs']
_LAB_GATE_DEFS: list[list[Any]] = _CI_CFG['lab_gate_defs']
HYPOTHESIS_TO_MEDRT_CONDS: dict[str, list[str]] = _CI_CFG['hypothesis_to_medrt_conds']
FINDING_TO_MEDRT_CONDS: dict[str, list[str]] = _CI_CFG['finding_to_medrt_conds']

# shared helpers

def _strip_tag(text: str) -> str:
    return re.sub(r'\s*\[[^\]]+\]\s*$', '', text.strip()).strip()

def _norm_drug_key(name: str) -> str:
    slug = slugify_label(_strip_tag(name))
    return DRUG_SYNONYM_TO_CANONICAL.get(slug, slug)

def _norm_drug_keys(drugs: Iterable[str]) -> list[str]:
    slugs: list[str] = []
    for raw_drug in drugs:
        slug = _norm_drug_key(raw_drug)
        if slug:
            slugs.append(slug)
    return slugs

def _norm_concept_key(name: str) -> str:
    return slugify_label(_strip_tag(name))

def _extract_version(name: str) -> str:
    match = re.search(r'(\d{4}\.\d{2}\.\d{2})', name)
    return match.group(1) if exists(match) else ''

def _present(key: str) -> dict[str, str]:
    return dict(key = key, op = 'present')

def _cmp(key: str, op: str, value: Any) -> dict[str, Any]:
    return dict(key = key, op = op, value = value)

def extract_prefix(facts: dict[str, Any], prefix: str) -> list[str]:
    return sorted(key.split(':', 1)[1] for key in facts if key.startswith(prefix))

def _fetch_bytes(url: str, timeout: float = 60.) -> bytes:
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
    citation: str = '',
    quote: str = '',
) -> dict[str, Any]:
    out: dict[str, Any] = dict(id = rule_id, salience = salience)
    fields = (
        ('conditions', conditions), ('any_conditions', any_conditions),
        ('assert_facts', assert_facts), ('alerts', alerts),
        ('citation', citation), ('quote', quote),
    )
    for key, val in fields:
        if val:
            out[key] = val
    return out

def _alias_map(salt_aliases: dict[str, list[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, salts in salt_aliases.items():
        mapping[canonical] = canonical
        for salt in salts:
            mapping[salt] = canonical
    return mapping

# contraindications data containers & parsers

@dataclass
class MedRTContraindicationData:
    version: str
    source_versions: dict[str, str] = field(default_factory = dict)
    drugs: dict[str, dict[str, str]] = field(default_factory = dict)
    conditions: dict[str, dict[str, str]] = field(default_factory = dict)
    chem_classes: dict[str, dict[str, str]] = field(default_factory = dict)
    moas: dict[str, dict[str, str]] = field(default_factory = dict)
    pes: dict[str, dict[str, str]] = field(default_factory = dict)
    ci_with: dict[str, set[str]] = field(default_factory = dict)
    ci_allergy: dict[str, dict[str, str]] = field(default_factory = dict)
    ci_chem_class: dict[str, set[str]] = field(default_factory = dict)
    ci_moa: dict[str, set[str]] = field(default_factory = dict)
    ci_pe: dict[str, set[str]] = field(default_factory = dict)
    drug_has_chem_class: dict[str, set[str]] = field(default_factory = dict)
    drug_has_moa: dict[str, set[str]] = field(default_factory = dict)
    drug_has_pe: dict[str, set[str]] = field(default_factory = dict)
    drug_allergy_classes: dict[str, set[str]] = field(default_factory = dict)
    salt_to_base: dict[str, str] = field(default_factory = dict)
    base_aliases: dict[str, list[str]] = field(default_factory = dict)

    def all_ci_drugs(self) -> list[str]:
        drugs = (
            set(self.ci_with) | set(self.ci_allergy) | set(self.ci_chem_class)
            | set(self.ci_moa) | set(self.ci_pe) | set(self.drug_allergy_classes)
        )
        return sorted(drugs)

    def stats(self) -> dict[str, int]:
        all_drugs = self.all_ci_drugs()
        canonical = [drug for drug in all_drugs if drug not in self.salt_to_base]
        return dict(
            total_ci_drugs = len(all_drugs),
            canonical_ci_drugs = len(canonical),
            collapsed_salt_variants = len(self.salt_to_base),
            conditions = len(self.conditions),
            chem_classes = len(self.chem_classes),
            moas = len(self.moas),
            pes = len(self.pes),
            ci_with_edges = sum(len(self.ci_with.get(drug, ())) for drug in canonical),
            ci_allergy_edges = sum(drug in self.ci_allergy for drug in canonical),
            ci_chem_class_edges = sum(len(self.ci_chem_class.get(drug, ())) for drug in canonical),
            ci_moa_edges = sum(len(self.ci_moa.get(drug, ())) for drug in canonical),
            ci_pe_edges = sum(len(self.ci_pe.get(drug, ())) for drug in canonical),
            epc_class_allergy_edges = sum(len(self.drug_allergy_classes.get(drug, ())) for drug in canonical),
        )

@dataclass
class DDInterMajorData:
    version: str = 'DDInter 2.0'
    pairs: dict[tuple[str, str], dict[str, str]] = field(default_factory = dict)

    def drugs(self) -> set[str]:
        return {drug for pair in self.pairs for drug in pair}

def download_medrt_xml(dest_path: str | Path, *, url: str = MEDRT_XML_ZIP_URL, timeout: float = 60.) -> Path:
    return _download_file(dest_path, url, timeout)

def download_mesh_trees(dest_path: str | Path, *, url: str = MESH_TREES_URL, timeout: float = 60.) -> Path:
    return _download_file(dest_path, url, timeout)

def download_ddinter_csvs(
    dest_dir: str | Path,
    *,
    atc_codes: Iterable[str] = DDINTER_ATC_CODES,
    url_template: str = DDINTER_CSV_URL_TEMPLATE,
    timeout: float = 60.,
) -> list[Path]:
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    paths: list[Path] = []

    for code in atc_codes:
        csv_path = out_dir / f'code_{code}.csv'
        csv_path.write_bytes(_fetch_bytes(url_template.format(code = code), timeout))
        paths.append(csv_path)

    return paths

def parse_mesh_trees(
    source: str | Path | bytes,
    target_conditions: Iterable[str],
    *,
    min_parent_depth: int = 2,
) -> dict[str, set[str]]:
    if isinstance(source, bytes):
        raw_text = source.decode('utf-8', errors = 'replace')
    else:
        raw_text = Path(source).read_text(encoding = 'utf-8', errors = 'replace')

    targets = {_norm_concept_key(cond) for cond in target_conditions}
    targets.discard('')

    tree_to_slug: dict[str, str] = {}
    slug_to_trees: dict[str, list[str]] = {}

    for line in raw_text.splitlines():
        if ';' not in line:
            continue

        name, tree_num = line.strip().rsplit(';', 1)
        slug = _norm_concept_key(name)
        if not slug or not tree_num:
            continue

        tree_to_slug[tree_num] = slug
        if slug in targets:
            slug_to_trees.setdefault(slug, []).append(tree_num)

    child_to_parents: dict[str, set[str]] = {}
    for slug, tree_nums in slug_to_trees.items():
        for tree_num in tree_nums:
            parts = tree_num.split('.')
            for depth in range(len(parts) - 1, min_parent_depth - 1, -1):
                ancestor = tree_to_slug.get('.'.join(parts[:depth]))
                if (
                    exists(ancestor)
                    and ancestor != slug
                    and ancestor in targets
                    and ancestor not in MESH_ISA_PARENT_BLOCKLIST
                ):
                    child_to_parents.setdefault(slug, set()).add(ancestor)

    return child_to_parents

def parse_ddinter_csvs(
    sources: str | Path | Iterable[str | Path],
    *,
    levels: Iterable[str] = ('Major',),
    salt_to_base: dict[str, str] | None = None,
) -> DDInterMajorData:
    if isinstance(sources, (str, Path)):
        src_path = Path(sources)
        csv_paths = sorted(src_path.glob('*.csv')) if src_path.is_dir() else [src_path]
    else:
        csv_paths = [Path(src) for src in sources]

    wanted_levels = {level.strip().lower() for level in levels}
    level_rank = dict(major = 3, moderate = 2, minor = 1, unknown = 0)
    salt_map = default(salt_to_base, {})
    out = DDInterMajorData()

    for csv_path in csv_paths:
        with csv_path.open('r', encoding = 'utf-8', errors = 'replace', newline = '') as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or 'Drug_A' not in reader.fieldnames:
                continue

            for row in reader:
                level = (row.get('Level') or '').strip()
                if level.lower() not in wanted_levels:
                    continue

                drug_a = _norm_drug_key(row.get('Drug_A') or '')
                drug_b = _norm_drug_key(row.get('Drug_B') or '')
                drug_a = salt_map.get(drug_a, drug_a)
                drug_b = salt_map.get(drug_b, drug_b)
                if not drug_a or not drug_b or drug_a == drug_b:
                    continue

                id_a = (row.get('DDInterID_A') or '').strip()
                name_a = (row.get('Drug_A') or '').strip()
                id_b = (row.get('DDInterID_B') or '').strip()
                name_b = (row.get('Drug_B') or '').strip()

                if drug_a > drug_b:
                    drug_a, drug_b = drug_b, drug_a
                    id_a, id_b = id_b, id_a
                    name_a, name_b = name_b, name_a

                prev = out.pairs.get((drug_a, drug_b))
                prev_rank = level_rank.get(prev['level'].lower(), -1) if exists(prev) else -1
                if not exists(prev) or level_rank.get(level.lower(), -1) > prev_rank:
                    out.pairs[(drug_a, drug_b)] = dict(
                        level = level, id_a = id_a, name_a = name_a, id_b = id_b, name_b = name_b,
                    )

    return out

def _open_medrt_xml_root(source: str | Path | bytes) -> tuple[ET.Element, str]:
    def _read_zip_xml(archive: zipfile.ZipFile) -> tuple[ET.Element, str]:
        xml_names = [name for name in archive.namelist() if name.lower().endswith('.xml')]
        if not xml_names:
            raise ValueError('MED-RT ZIP archive contains no .xml file')
        return ET.fromstring(archive.read(xml_names[0])), _extract_version(xml_names[0])

    if isinstance(source, bytes):
        if source[:2] == b'PK':
            with zipfile.ZipFile(io.BytesIO(source)) as archive:
                return _read_zip_xml(archive)
        return ET.fromstring(source), ''

    path = Path(source)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            return _read_zip_xml(archive)

    return ET.parse(path).getroot(), _extract_version(path.name)

def _drug_ci_signature(data: MedRTContraindicationData, drug_slug: str) -> tuple[Any, ...]:
    ci_chem = data.ci_chem_class.get(drug_slug, set())
    own_chem = data.drug_has_chem_class.get(drug_slug, set())
    return (
        frozenset(data.ci_with.get(drug_slug, ())),
        drug_slug in data.ci_allergy,
        frozenset(ci_chem),
        frozenset(ci_chem & own_chem),
        frozenset(data.ci_moa.get(drug_slug, ())),
        frozenset(data.ci_pe.get(drug_slug, ())),
        frozenset(data.drug_allergy_classes.get(drug_slug, ())),
    )

def parse_medrt_xml(
    source: str | Path | bytes,
    *,
    collapse_exact_salts: bool = True,
    enrich_epc_classes: bool = True,
) -> MedRTContraindicationData:
    root, version_hint = _open_medrt_xml_root(source)

    source_versions: dict[str, str] = {}
    for ref_ns in root.findall('referencedNamespace'):
        ns_name = (ref_ns.findtext('name') or '').strip()
        ns_version = (ref_ns.findtext('version') or '').strip()
        if ns_name and ns_version:
            source_versions[ns_name] = ns_version

    wanted_assocs = {
        'CI_with', 'CI_ChemClass', 'CI_MoA', 'CI_PE',
        'has_MoA', 'has_PE', 'has_SC', 'Parent Of', 'Synonym Of',
    }
    assoc_tags = ('from_namespace', 'from_code', 'from_name', 'to_namespace', 'to_code', 'to_name')
    assocs_by_type: dict[str, list[tuple[str, ...]]] = {}

    for assoc_elem in root.findall('association'):
        assoc_name = assoc_elem.findtext('name') or ''
        if assoc_name in wanted_assocs:
            row = tuple(assoc_elem.findtext(tag) or '' for tag in assoc_tags)
            assocs_by_type.setdefault(assoc_name, []).append(row)

    data = MedRTContraindicationData(
        version = version_hint or source_versions.get('RxNorm', 'unknown'),
        source_versions = source_versions,
    )

    for _, from_code, from_name, to_ns, to_code, to_name in assocs_by_type.get('CI_with', ()):
        drug_slug = _norm_drug_key(from_name)
        if not drug_slug:
            continue
        data.drugs.setdefault(drug_slug, dict(code = from_code, name = from_name))
        if to_code in HYPERSENSITIVITY_MESH_CODES:
            data.ci_allergy.setdefault(drug_slug, dict(ns = to_ns, code = to_code, name = to_name))
        else:
            cond_slug = _norm_concept_key(to_name)
            if cond_slug:
                data.conditions.setdefault(cond_slug, dict(ns = to_ns, code = to_code, name = to_name))
                data.ci_with.setdefault(drug_slug, set()).add(cond_slug)

    ci_axis_tables = (
        ('CI_ChemClass', data.chem_classes, data.ci_chem_class),
        ('CI_MoA', data.moas, data.ci_moa),
        ('CI_PE', data.pes, data.ci_pe),
    )
    for assoc_name, meta_table, edge_table in ci_axis_tables:
        for _, from_code, from_name, to_ns, to_code, to_name in assocs_by_type.get(assoc_name, ()):
            drug_slug = _norm_drug_key(from_name)
            target_slug = _norm_concept_key(to_name)
            if drug_slug and target_slug:
                data.drugs.setdefault(drug_slug, dict(code = from_code, name = from_name))
                meta_table.setdefault(target_slug, dict(ns = to_ns, code = to_code, name = to_name))
                edge_table.setdefault(drug_slug, set()).add(target_slug)

    medrt_parents: dict[str, set[str]] = {}
    medrt_to_rxnorm: dict[str, list[tuple[str, str, str]]] = {}
    drug_epcs: dict[str, set[str]] = {}

    for from_ns, from_code, from_name, to_ns, to_code, to_name in assocs_by_type.get('Parent Of', ()):
        if from_ns != 'MED-RT' or not from_code or not to_code:
            continue
        if to_ns == 'MED-RT':
            medrt_parents.setdefault(to_code, set()).add(from_code)
        elif to_ns == 'RxNorm':
            drug_slug = _norm_drug_key(to_name)
            if drug_slug:
                medrt_to_rxnorm.setdefault(from_code, []).append((to_code, to_name, drug_slug))
                drug_epcs.setdefault(drug_slug, set()).add(from_name.strip().lower())

    ancestors_cache: dict[str, set[str]] = {}

    def _medrt_ancestors(code: str) -> set[str]:
        if code in ancestors_cache:
            return ancestors_cache[code]
        seen = {code}
        stack = [code]
        while stack:
            for parent in medrt_parents.get(stack.pop(), ()):
                if parent not in seen:
                    seen.add(parent)
                    stack.append(parent)
        ancestors_cache[code] = seen
        return seen

    def _resolve_rxnorm_targets(from_ns: str, from_code: str, from_name: str) -> list[tuple[str, str, str]]:
        if from_ns == 'RxNorm':
            drug_slug = _norm_drug_key(from_name)
            return [(from_code, from_name, drug_slug)] if drug_slug else []
        if from_ns == 'MED-RT':
            return medrt_to_rxnorm.get(from_code, [])
        return []

    chem_by_code = {meta['code']: slug for slug, meta in data.chem_classes.items()}
    moa_by_code = {meta['code']: slug for slug, meta in data.moas.items()}
    pe_by_code = {meta['code']: slug for slug, meta in data.pes.items()}
    drug_scs: dict[str, set[str]] = {}
    drug_moas: dict[str, set[str]] = {}

    for from_ns, from_code, from_name, _, to_code, to_name in assocs_by_type.get('has_SC', ()):
        sc_slug = _norm_concept_key(to_name)
        for rx_code, rx_name, drug_slug in _resolve_rxnorm_targets(from_ns, from_code, from_name):
            data.drugs.setdefault(drug_slug, dict(code = rx_code, name = rx_name))
            if sc_slug:
                drug_scs.setdefault(drug_slug, set()).add(sc_slug)
            if to_code in chem_by_code:
                data.drug_has_chem_class.setdefault(drug_slug, set()).add(chem_by_code[to_code])

    for from_ns, from_code, from_name, to_ns, to_code, _ in assocs_by_type.get('Synonym Of', ()):
        if from_ns != 'RxNorm' or to_ns != 'MeSH' or to_code not in chem_by_code:
            continue
        drug_slug = _norm_drug_key(from_name)
        if drug_slug:
            data.drugs.setdefault(drug_slug, dict(code = from_code, name = from_name))
            data.drug_has_chem_class.setdefault(drug_slug, set()).add(chem_by_code[to_code])

    if enrich_epc_classes:
        for from_ns, _, from_name, to_ns, to_code, to_name in assocs_by_type.get('Parent Of', ()):
            if from_ns != 'MED-RT' or to_ns != 'RxNorm':
                continue
            mapped_classes = EPC_NAME_TO_CHEMCLASS_SLUGS.get(from_name.strip().lower())
            drug_slug = _norm_drug_key(to_name)
            if mapped_classes and drug_slug:
                data.drugs.setdefault(drug_slug, dict(code = to_code, name = to_name))
                valid_classes = [cc for cc in mapped_classes if cc in data.chem_classes]
                data.drug_has_chem_class.setdefault(drug_slug, set()).update(valid_classes)

    for from_ns, from_code, from_name, _, to_code, to_name in assocs_by_type.get('has_MoA', ()):
        moa_raw = _norm_concept_key(to_name)
        matched_moas = [moa_by_code[anc] for anc in _medrt_ancestors(to_code) if anc in moa_by_code]
        bridged_chem = [cc for cc in MOA_SLUG_TO_CHEMCLASS_SLUGS.get(moa_raw, ()) if cc in data.chem_classes]
        for rx_code, rx_name, drug_slug in _resolve_rxnorm_targets(from_ns, from_code, from_name):
            if moa_raw:
                drug_moas.setdefault(drug_slug, set()).add(moa_raw)
            if matched_moas or bridged_chem:
                data.drugs.setdefault(drug_slug, dict(code = rx_code, name = rx_name))
            if matched_moas:
                data.drug_has_moa.setdefault(drug_slug, set()).update(matched_moas)
            if bridged_chem:
                data.drug_has_chem_class.setdefault(drug_slug, set()).update(bridged_chem)

    for from_ns, from_code, from_name, _, to_code, _ in assocs_by_type.get('has_PE', ()):
        matched_pes = [pe_by_code[anc] for anc in _medrt_ancestors(to_code) if anc in pe_by_code]
        if not matched_pes:
            continue
        for rx_code, rx_name, drug_slug in _resolve_rxnorm_targets(from_ns, from_code, from_name):
            data.drugs.setdefault(drug_slug, dict(code = rx_code, name = rx_name))
            data.drug_has_pe.setdefault(drug_slug, set()).update(matched_pes)

    if enrich_epc_classes:
        allergy_matchers = [
            (class_slug, set(spec['sc']), set(spec['epc']), set(spec['moa']))
            for class_slug, spec in ALLERGY_CLASS_SPECS.items()
        ]
        for drug_slug in data.drugs:
            epcs = drug_epcs.get(drug_slug, set())
            scs = drug_scs.get(drug_slug, set())
            moas = drug_moas.get(drug_slug, set())
            for class_slug, spec_sc, spec_epc, spec_moa in allergy_matchers:
                if (scs & spec_sc) or (epcs & spec_epc) or (moas & spec_moa):
                    data.drug_allergy_classes.setdefault(drug_slug, set()).add(class_slug)

    if collapse_exact_salts:
        ci_drugs = data.all_ci_drugs()
        name_to_slug = {data.drugs[slug]['name'].strip().lower(): slug for slug in ci_drugs}
        signatures = {slug: _drug_ci_signature(data, slug) for slug in ci_drugs}

        for drug_slug in ci_drugs:
            words = data.drugs[drug_slug]['name'].strip().lower().split(' ')
            for cut in range(len(words) - 1, 0, -1):
                base_slug = name_to_slug.get(' '.join(words[:cut]))
                if exists(base_slug) and base_slug != drug_slug and signatures[drug_slug] == signatures[base_slug]:
                    data.salt_to_base[drug_slug] = base_slug
                    data.base_aliases.setdefault(base_slug, []).append(drug_slug)
                    break

        for alias_list in data.base_aliases.values():
            alias_list.sort()

    return data

# kb compiler

def compile_medrt_contraindications_kb(
    data: MedRTContraindicationData,
    *,
    mesh_isa: dict[str, set[str]] | None = None,
    ddinter: DDInterMajorData | None = None,
    ndc: OpenFDANDCData | None = None,
    drug_filter: Iterable[str] | None = None,
    include_ci_with: bool = True,
    include_allergy: bool = True,
    include_epc_class_allergies: bool = True,
    include_ci_chem_class: bool = True,
    include_ci_moa: bool = True,
    include_ci_pe: bool = True,
    include_numeric_profile_bridges: bool = True,
    include_fda_boxed_layer: bool = True,
    include_lab_contraindications: bool = True,
    include_ddinter_major: bool = True,
    include_openfda_brands: bool = True,
) -> dict[str, Any]:
    canonical_set = {drug for drug in data.all_ci_drugs() if drug not in data.salt_to_base}
    extra_names: dict[str, str] = {}

    if include_ddinter_major and exists(ddinter):
        for (drug_a, drug_b), rec in ddinter.pairs.items():
            extra_names.setdefault(drug_a, rec['name_a'])
            extra_names.setdefault(drug_b, rec['name_b'])

    if include_fda_boxed_layer:
        for drugs, *_ in FDA_BOXED_CONDITION_SPECS:
            for drug in drugs:
                extra_names.setdefault(drug, drug.replace('_', ' '))
        for drug_a, drug_b, *_ in FDA_BOXED_DDI_SPECS:
            extra_names.setdefault(drug_a, drug_a.replace('_', ' '))
            extra_names.setdefault(drug_b, drug_b.replace('_', ' '))

    if include_lab_contraindications:
        for _, drugs, *_ in LAB_CONTRAINDICATION_SPECS:
            for drug in drugs:
                extra_names.setdefault(drug, drug.replace('_', ' '))

    wanted_drugs = (
        {data.salt_to_base.get(slug, slug) for slug in _norm_drug_keys(drug_filter)}
        if exists(drug_filter) else None
    )
    canonical_ci = [drug for drug in sorted(canonical_set) if not exists(wanted_drugs) or drug in wanted_drugs]

    canonical_synonyms: dict[str, list[str]] = {}
    for synonym, canonical in DRUG_SYNONYM_TO_CANONICAL.items():
        canonical_synonyms.setdefault(canonical, []).append(synonym)

    def _drug_aliases(drug_slug: str) -> list[str]:
        return list(dict.fromkeys([
            drug_slug, *data.base_aliases.get(drug_slug, ()), *canonical_synonyms.get(drug_slug, ()),
        ]))

    def _drug_meta(drug_slug: str) -> dict[str, str]:
        fallback = dict(code = 'ext', name = extra_names.get(drug_slug, drug_slug.replace('_', ' ')))
        return data.drugs.get(drug_slug, fallback)

    version = data.version
    rules: list[dict[str, Any]] = []
    used_conditions: set[str] = set()
    used_chem_classes: set[str] = set()
    used_moas: set[str] = set()
    used_pes: set[str] = set()
    used_eval_drugs: set[str] = set()
    used_present_drugs: set[str] = set()

    for drug in canonical_ci:
        drug_code = data.drugs[drug]['code']
        drug_name = data.drugs[drug]['name']
        used_eval_drugs.add(drug)

        if include_ci_with:
            for cond in sorted(data.ci_with.get(drug, ())):
                used_conditions.add(cond)
                meta = data.conditions[cond]
                rules.append(_rule(
                    f'MEDRT_CI_WITH_{drug}__{cond}', SALIENCE_CONTRAINDICATION,
                    conditions = [_present(f'medrt_drug:{drug}'), _present(f'medrt_cond:{cond}')],
                    assert_facts = [f'contraindicated:{drug}', f'ci_with:{drug}:{cond}'],
                    alerts = [f'contraindication:{drug}:ci_with:{cond}'],
                    citation = f'MED-RT {version} CI_with (RxNorm:{drug_code} -> {meta["ns"]}:{meta["code"]})',
                    quote = f'{drug_name} is contraindicated with {meta["name"]} ({meta["ns"]}:{meta["code"]}).',
                ))

        if include_allergy and drug in data.ci_allergy:
            meta = data.ci_allergy[drug]
            rules.append(_rule(
                f'MEDRT_CI_ALLERGY_{drug}', SALIENCE_CONTRAINDICATION,
                conditions = [_present(f'medrt_drug:{drug}')],
                any_conditions = [_present(f'allergy:{alias}') for alias in _drug_aliases(drug)],
                assert_facts = [f'contraindicated:{drug}', f'ci_allergy:{drug}'],
                alerts = [f'contraindication:{drug}:allergy:{drug}'],
                citation = f'MED-RT {version} CI_with (RxNorm:{drug_code} -> {meta["ns"]}:{meta["code"]})',
                quote = (
                    f'{drug_name} is contraindicated in patients with {meta["name"]} '
                    f'to {drug_name} ({meta["ns"]}:{meta["code"]}).'
                ),
            ))

        emitted_classes: set[str] = set()
        if include_ci_chem_class:
            own_chem = data.drug_has_chem_class.get(drug, set())
            for chem_slug in sorted(data.ci_chem_class.get(drug, ())):
                meta = data.chem_classes[chem_slug]
                allergy_keys = dict.fromkeys((chem_slug, *CLASS_ALLERGY_ALIASES.get(chem_slug, ())))
                allergy_conds = [_present(f'allergy:{alias}') for alias in allergy_keys]
                citation = f'MED-RT {version} CI_ChemClass (RxNorm:{drug_code} -> {meta["ns"]}:{meta["code"]})'

                if chem_slug in own_chem:
                    emitted_classes.add(chem_slug)
                    rules.append(_rule(
                        f'MEDRT_CI_CLASS_ALLERGY_{drug}__{chem_slug}', SALIENCE_CONTRAINDICATION,
                        conditions = [_present(f'medrt_drug:{drug}')],
                        any_conditions = allergy_conds,
                        assert_facts = [f'contraindicated:{drug}', f'ci_class_allergy:{drug}:{chem_slug}'],
                        alerts = [f'contraindication:{drug}:class_allergy:{chem_slug}'],
                        citation = citation,
                        quote = (
                            f'{drug_name} is contraindicated in patients with hypersensitivity '
                            f'to {meta["name"]} ({meta["ns"]}:{meta["code"]}).'
                        ),
                    ))
                else:
                    used_chem_classes.add(chem_slug)
                    rules.append(_rule(
                        f'MEDRT_CI_CC_{drug}__{chem_slug}', SALIENCE_CONTRAINDICATION,
                        conditions = [_present(f'medrt_drug:{drug}')],
                        any_conditions = [_present(f'medrt_co_cc:{chem_slug}'), *allergy_conds],
                        assert_facts = [f'contraindicated:{drug}', f'ci_chemclass:{drug}:{chem_slug}'],
                        alerts = [f'contraindication:{drug}:ci_chemclass:{chem_slug}'],
                        citation = citation,
                        quote = (
                            f'{drug_name} is contraindicated with chemical class/agent '
                            f'{meta["name"]} ({meta["ns"]}:{meta["code"]}).'
                        ),
                    ))

        if include_epc_class_allergies:
            for class_slug in sorted(data.drug_allergy_classes.get(drug, ())):
                spec = ALLERGY_CLASS_SPECS[class_slug]
                if class_slug in emitted_classes or (set(spec['sc']) & emitted_classes):
                    continue
                allergy_keys = dict.fromkeys((class_slug, *spec['aliases']))
                rules.append(_rule(
                    f'MEDRT_EPC_ALLERGY_{drug}__{class_slug}', SALIENCE_CONTRAINDICATION,
                    conditions = [_present(f'medrt_drug:{drug}')],
                    any_conditions = [_present(f'allergy:{alias}') for alias in allergy_keys],
                    assert_facts = [f'contraindicated:{drug}', f'ci_class_allergy:{drug}:{class_slug}'],
                    alerts = [f'contraindication:{drug}:class_allergy:{class_slug}'],
                    citation = f'MED-RT {version} FDA EPC/SC Class Allergy (RxNorm:{drug_code})',
                    quote = (
                        f'{drug_name} belongs to {spec["label"]} and is contraindicated '
                        f'in patients with {spec["label"]} allergy.'
                    ),
                ))

        ci_axis_specs = (
            (
                include_ci_moa, data.ci_moa.get(drug, ()), data.moas, used_moas,
                'MEDRT_CI_MOA', 'medrt_co_moa', 'ci_moa', 'CI_MoA', 'concomitant',
            ),
            (
                include_ci_pe, data.ci_pe.get(drug, ()), data.pes, used_pes,
                'MEDRT_CI_PE', 'medrt_co_pe', 'ci_pe', 'CI_PE', 'physiologic effect',
            ),
        )
        for (
            enabled, edges, meta_table, used_set,
            id_prefix, cond_prefix, key_tag, assoc_name, desc,
        ) in ci_axis_specs:
            if not enabled:
                continue
            for target in sorted(edges):
                used_set.add(target)
                meta = meta_table[target]
                rules.append(_rule(
                    f'{id_prefix}_{drug}__{target}', SALIENCE_CONTRAINDICATION,
                    conditions = [_present(f'medrt_drug:{drug}'), _present(f'{cond_prefix}:{target}')],
                    assert_facts = [f'contraindicated:{drug}', f'{key_tag}:{drug}:{target}'],
                    alerts = [f'contraindication:{drug}:{key_tag}:{target}'],
                    citation = (
                        f'MED-RT {version} {assoc_name} '
                        f'(RxNorm:{drug_code} -> {meta["ns"]}:{meta["code"]})'
                    ),
                    quote = (
                        f'{drug_name} is contraindicated with {desc} '
                        f'{meta["name"]} ({meta["ns"]}:{meta["code"]}).'
                    ),
                ))

    boxed_count = 0
    lab_count = 0
    ddi_count = 0

    if include_fda_boxed_layer:
        for drugs, cond, citation, quote in FDA_BOXED_CONDITION_SPECS:
            for drug in drugs:
                drug_canon = data.salt_to_base.get(drug, drug)
                if exists(wanted_drugs) and drug_canon not in wanted_drugs:
                    continue
                if cond in data.ci_with.get(drug_canon, ()):
                    continue
                used_eval_drugs.add(drug_canon)
                used_conditions.add(cond)
                boxed_count += 1
                rules.append(_rule(
                    f'FDA_BOXED_{drug_canon}__{cond}', SALIENCE_CONTRAINDICATION,
                    conditions = [_present(f'medrt_drug:{drug_canon}'), _present(f'medrt_cond:{cond}')],
                    assert_facts = [f'contraindicated:{drug_canon}', f'boxed_warning:{drug_canon}:{cond}'],
                    alerts = [f'boxed_warning:{drug_canon}:condition:{cond}'],
                    citation = citation, quote = quote,
                ))

        for raw_a, raw_b, citation, quote in FDA_BOXED_DDI_SPECS:
            drug_a, drug_b = sorted((data.salt_to_base.get(raw_a, raw_a), data.salt_to_base.get(raw_b, raw_b)))
            if exists(wanted_drugs) and drug_a not in wanted_drugs and drug_b not in wanted_drugs:
                continue
            used_eval_drugs.update((drug_a, drug_b))
            used_present_drugs.update((drug_a, drug_b))
            boxed_count += 1
            rules.append(_rule(
                f'FDA_BOXED_DDI_{drug_a}__{drug_b}', SALIENCE_CONTRAINDICATION,
                conditions = [_present(f'med_present:{drug_a}'), _present(f'med_present:{drug_b}')],
                any_conditions = [_present(f'medrt_drug:{drug_a}'), _present(f'medrt_drug:{drug_b}')],
                assert_facts = [
                    f'contraindicated:{drug_a}', f'contraindicated:{drug_b}', f'boxed_ddi:{drug_a}:{drug_b}',
                ],
                alerts = [f'boxed_warning:{drug_a}:ddi:{drug_b}'],
                citation = citation, quote = quote,
            ))

    if include_lab_contraindications:
        for rule_id, cond_specs, any_cond_specs, asserts, citation, quote in _LAB_GATE_DEFS:
            rules.append(_rule(
                rule_id, SALIENCE_NORM_BRIDGE,
                conditions = [_cmp(key, op, val) for key, op, val in cond_specs],
                any_conditions = [_cmp(key, op, val) for key, op, val in any_cond_specs],
                assert_facts = list(asserts), citation = citation, quote = quote,
            ))
            for fact in asserts:
                if fact.startswith('medrt_cond:'):
                    used_conditions.add(fact.split(':', 1)[1])

        for gate, drugs, citation, quote in LAB_CONTRAINDICATION_SPECS:
            for drug in drugs:
                drug_canon = data.salt_to_base.get(drug, drug)
                if exists(wanted_drugs) and drug_canon not in wanted_drugs:
                    continue
                used_eval_drugs.add(drug_canon)
                lab_count += 1
                rules.append(_rule(
                    f'LAB_CI_{drug_canon}__{gate}', SALIENCE_LAB_CONTRAINDICATION,
                    conditions = [_present(f'medrt_drug:{drug_canon}'), _present(f'lab_gate:{gate}')],
                    assert_facts = [f'contraindicated:{drug_canon}', f'lab_ci:{drug_canon}:{gate}'],
                    alerts = [f'lab_contraindication:{drug_canon}:lab:{gate}'],
                    citation = citation, quote = quote,
                ))

    if include_ddinter_major and exists(ddinter):
        for (drug_a, drug_b), rec in sorted(ddinter.pairs.items()):
            drug_a_canon, drug_b_canon = sorted((
                data.salt_to_base.get(drug_a, drug_a),
                data.salt_to_base.get(drug_b, drug_b),
            ))
            if drug_a_canon == drug_b_canon:
                continue
            if exists(wanted_drugs) and drug_a_canon not in wanted_drugs and drug_b_canon not in wanted_drugs:
                continue
            used_eval_drugs.update((drug_a_canon, drug_b_canon))
            used_present_drugs.update((drug_a_canon, drug_b_canon))
            ddi_count += 1
            rules.append(_rule(
                f'DDINTER_MAJOR_{drug_a_canon}__{drug_b_canon}', SALIENCE_MAJOR_DDI,
                conditions = [_present(f'med_present:{drug_a_canon}'), _present(f'med_present:{drug_b_canon}')],
                any_conditions = [_present(f'medrt_drug:{drug_a_canon}'), _present(f'medrt_drug:{drug_b_canon}')],
                assert_facts = [f'major_ddi:{drug_a_canon}:{drug_b_canon}'],
                alerts = [f'major_ddi:{drug_a_canon}:ddi:{drug_b_canon}'],
                citation = f'{ddinter.version} Major DDI ({rec["id_a"]} + {rec["id_b"]})',
                quote = (
                    f'Major drug-drug interaction between {rec["name_a"]} '
                    f'and {rec["name_b"]} ({ddinter.version}).'
                ),
            ))

    eval_prefixes = ('drug', 'proposed_drug', 'active_intervention', 'therapy.regimen')
    for drug in sorted(used_eval_drugs):
        meta = _drug_meta(drug)
        assert_facts = [f'medrt_drug:{drug}']
        if drug in used_present_drugs:
            assert_facts.append(f'med_present:{drug}')
        any_conds = [_present(f'{prefix}:{alias}') for alias in _drug_aliases(drug) for prefix in eval_prefixes]
        rules.append(_rule(
            f'MEDRT_DRUG_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = any_conds,
            assert_facts = assert_facts,
            citation = f'MED-RT {version} (RxNorm:{meta["code"]})',
            quote = f'Normalize {meta["name"]} (RxNorm:{meta["code"]}) and salt/synonym aliases for screening.',
        ))

    for drug in sorted(used_present_drugs):
        meta = _drug_meta(drug)
        any_conds = [
            _present(f'{prefix}:{alias}') for alias in _drug_aliases(drug) for prefix in ('home_med', 'co_med')
        ]
        rules.append(_rule(
            f'MEDRT_PRESENT_{drug}', SALIENCE_NORM_BRIDGE,
            any_conditions = any_conds,
            assert_facts = [f'med_present:{drug}'],
            citation = f'MED-RT {version} / DDInter 2.0 (RxNorm:{meta["code"]})',
            quote = f'Normalize concomitant/home medication {meta["name"]} for major DDI screening.',
        ))

    merged_isa: dict[str, set[str]] = {}
    if exists(mesh_isa):
        for child, parents in mesh_isa.items():
            for parent in parents:
                if parent in used_conditions and parent != child:
                    merged_isa.setdefault(child, set()).add(parent)
                    used_conditions.add(child)

    for child, parents in SUPPLEMENTAL_COND_ISA.items():
        for parent in parents:
            if parent in used_conditions and child in used_conditions and parent != child:
                merged_isa.setdefault(child, set()).add(parent)

    for cond in sorted(used_conditions):
        fallback_cond = dict(ns = 'MeSH', code = 'clinical', name = cond.replace('_', ' ').title())
        meta = data.conditions.get(cond, fallback_cond)
        cond_keys = dict.fromkeys((
            f'condition:{cond}', f'chronic:{cond}', f'patient_state:{cond}',
            *CONDITION_FACT_ALIASES.get(cond, ()),
        ))
        rules.append(_rule(
            f'MEDRT_COND_{cond}', SALIENCE_NORM_BRIDGE,
            any_conditions = [_present(key) for key in cond_keys],
            assert_facts = [f'medrt_cond:{cond}'],
            citation = f'MED-RT {version} ({meta["ns"]}:{meta["code"]})',
            quote = f'Normalize patient condition/state to {meta["name"]} ({meta["ns"]}:{meta["code"]}).',
        ))

    isa_count = 0
    for child in sorted(merged_isa):
        parents = sorted(parent for parent in merged_isa[child] if parent in used_conditions and parent != child)
        if not parents:
            continue
        isa_count += 1
        rules.append(_rule(
            f'MESH_ISA_{child}', SALIENCE_MESH_ISA,
            conditions = [_present(f'medrt_cond:{child}')],
            assert_facts = [f'medrt_cond:{parent}' for parent in parents],
            citation = 'NLM MeSH Descriptor Tree Hierarchy (2025)',
            quote = (
                f'MeSH condition {child} implies parent/equivalent clinical '
                f'condition(s): {", ".join(parents)}.'
            ),
        ))

    if include_numeric_profile_bridges:
        preg = _present('patient_state:pregnant')
        ga_key = 'gestational_age_weeks'
        numeric_bridge_groups = (
            (
                {'pregnancy_trimester_first', 'pregnancy_trimester_second', 'pregnancy_trimester_third'},
                'Pregnant gestational age {desc} trimester (MeSH:{code}).',
                (
                    (
                        'MEDRT_NUM_TRIMESTER_1', [preg, _cmp(ga_key, 'lt', 14.)],
                        'pregnancy_trimester_first', 'M0017488', '< 14 weeks -> First',
                    ),
                    (
                        'MEDRT_NUM_TRIMESTER_2', [preg, _cmp(ga_key, 'gte', 14.), _cmp(ga_key, 'lt', 28.)],
                        'pregnancy_trimester_second', 'M0017489', '14-27.9 weeks -> Second',
                    ),
                    (
                        'MEDRT_NUM_TRIMESTER_3', [preg, _cmp(ga_key, 'gte', 28.)],
                        'pregnancy_trimester_third', 'M0017490', '>= 28 weeks -> Third',
                    ),
                ),
            ),
            (
                {'infant_newborn', 'infant', 'child_preschool', 'child'},
                'Patient age {desc} (MeSH:{code}).',
                (
                    (
                        'MEDRT_NUM_AGE_NEWBORN', [_cmp('age_years', 'lt', 0.08)],
                        'infant_newborn', 'M0011285', '< 0.08y -> Infant, Newborn',
                    ),
                    (
                        'MEDRT_NUM_AGE_INFANT', [_cmp('age_years', 'lt', 1.)],
                        'infant', 'M0011265', '< 1y -> Infant',
                    ),
                    (
                        'MEDRT_NUM_AGE_PRESCHOOL', [_cmp('age_years', 'gte', 1.), _cmp('age_years', 'lt', 6.)],
                        'child_preschool', 'M0004082', '1-5y -> Child, Preschool',
                    ),
                    (
                        'MEDRT_NUM_AGE_CHILD', [_cmp('age_years', 'gte', 6.), _cmp('age_years', 'lt', 12.)],
                        'child', 'M0004045', '6-11y -> Child',
                    ),
                ),
            ),
        )
        for req_conds, quote_tmpl, specs in numeric_bridge_groups:
            if not (req_conds <= used_conditions):
                continue
            for rule_id, conds, target, code, desc in specs:
                rules.append(_rule(
                    rule_id, SALIENCE_NORM_BRIDGE,
                    conditions = conds,
                    assert_facts = [f'medrt_cond:{target}'],
                    citation = f'MED-RT {version} (MeSH:{code})',
                    quote = quote_tmpl.format(desc = desc, code = code),
                ))

    comed_axis_specs = (
        (
            used_chem_classes, data.drug_has_chem_class, data.chem_classes, 'MEDRT_COMED_CC',
            'medrt_co_cc', ('co_chem_class', 'chem_class', 'exposure', 'home_med', 'co_med'),
            None, {}, 'chemical class',
        ),
        (
            used_moas, data.drug_has_moa, data.moas, 'MEDRT_COMED_MOA',
            'medrt_co_moa', ('co_moa', 'moa'), None, {}, 'mechanism of action',
        ),
        (
            used_pes, data.drug_has_pe, data.pes, 'MEDRT_COMED_PE', 'medrt_co_pe',
            ('co_pe', 'pe'), PE_CO_MED_EXPANSION_ALLOWLIST, PE_STATE_BRIDGES, 'physiologic effect',
        ),
    )
    for (
        used_set, drug_map, meta_table, rule_prefix, out_prefix,
        base_prefixes, allowlist, state_bridges, desc,
    ) in comed_axis_specs:
        members: dict[str, set[str]] = {}
        for drug_slug, targets in drug_map.items():
            for target in targets:
                if target in used_set:
                    members.setdefault(target, set()).add(drug_slug)

        for target in sorted(used_set):
            meta = meta_table[target]
            keys = [f'{prefix}:{target}' for prefix in base_prefixes]
            for bridge_key in state_bridges.get(target, ()):
                if bridge_key.split(':', 1)[1] in used_conditions:
                    keys.append(bridge_key)
            if not exists(allowlist) or target in allowlist:
                for drug_slug in sorted(members.get(target, ())):
                    keys.extend((f'home_med:{drug_slug}', f'co_med:{drug_slug}'))

            rules.append(_rule(
                f'{rule_prefix}_{target}', SALIENCE_COMED_CLASS,
                any_conditions = [_present(key) for key in dict.fromkeys(keys)],
                assert_facts = [f'{out_prefix}:{target}'],
                citation = f'MED-RT {version} ({meta["ns"]}:{meta["code"]})',
                quote = f'Concomitant exposure/state maps to {desc} {meta["name"]} ({meta["ns"]}:{meta["code"]}).',
            ))

    brand_map: dict[str, list[str]] = {}
    if include_openfda_brands:
        all_kb_drugs = used_eval_drugs | used_present_drugs
        raw_brands = dict(ndc.brand_to_ingredients) if exists(ndc) else dict(SUPPLEMENTAL_BRAND_TO_INGREDIENTS)
        brand_rules, brand_map = compile_brand_bridge_rules(
            raw_brands, all_kb_drugs,
            version = ndc.version if exists(ndc) else 'supplemental',
            brand_display = ndc.brand_display if exists(ndc) else None,
            include_comed_bridges = True,
        )
        rules.extend(brand_rules)

    databases = ['MED-RT (VA/NIH/NCI EVS)']
    if exists(mesh_isa):
        databases.append('NLM MeSH Descriptor Trees (2025)')
    if include_ddinter_major and exists(ddinter):
        databases.append(f'{ddinter.version} (Major DDIs)')
    if include_fda_boxed_layer or include_lab_contraindications:
        databases.append('FDA Boxed Warnings & KDIGO/ISTH/AHA Lab Gates')
    if include_openfda_brands and brand_map:
        databases.append(
            f'openFDA NDC Directory ({ndc.version})' if exists(ndc) else 'Supplemental Brand/Combo Normalization'
        )

    return dict(
        name = f'Public Clinical Contraindications & Major DDI KB ({version})',
        version = version,
        source = dict(
            database = (
                'MED-RT (Medication Reference Terminology) + NLM MeSH '
                '+ DDInter 2.0 Major + openFDA NDC + FDA Boxed/Lab Gates'
            ),
            databases = databases,
            authority = 'US VA / NIH / NCI EVS / NLM / FDA (Public Domain) + DDInter 2.0 (Open Access)',
            urls = dict(
                medrt = MEDRT_XML_ZIP_URL,
                mesh_trees = MESH_TREES_URL,
                ddinter_template = DDINTER_CSV_URL_TEMPLATE,
                openfda_ndc = OPENFDA_NDC_ZIP_URL,
            ),
            release = version,
            referenced_namespaces = dict(data.source_versions),
        ),
        provenance = dict(
            stats = dict(
                total_rules = len(rules),
                canonical_drugs = len(used_eval_drugs),
                conditions = len(used_conditions),
                mesh_isa_rules = isa_count,
                chem_classes = len(used_chem_classes),
                moas = len(used_moas),
                pes = len(used_pes),
                ddinter_major_rules = ddi_count,
                fda_boxed_rules = boxed_count,
                lab_contraindication_rules = lab_count,
                openfda_brand_mappings = len(brand_map),
                collapsed_salt_variants = sum(len(data.base_aliases.get(drug, ())) for drug in canonical_ci),
            ),
            salt_aliases = {
                drug: list(data.base_aliases[drug])
                for drug in canonical_ci if drug in data.base_aliases
            },
            brand_to_ingredients = brand_map,
        ),
        reactive = dict(binds = [], rules = rules),
    )

def build_and_save_medrt_kb(
    output_path: str | Path = DEFAULT_CONTRAINDICATIONS_KB_PATH,
    *,
    source_path: str | Path | None = None,
    mesh_trees_path: str | Path | None = None,
    ddinter_dir: str | Path | None = None,
    ndc_path: str | Path | None = None,
    include_mesh_hierarchy: bool = True,
    include_ddinter_major: bool = True,
    include_openfda_brands: bool = True,
    url: str = MEDRT_XML_ZIP_URL,
    mesh_url: str = MESH_TREES_URL,
    ndc_url: str = OPENFDA_NDC_ZIP_URL,
    drug_filter: Iterable[str] | None = None,
    timeout: float = 120.,
) -> dict[str, Any]:
    medrt_source = Path(source_path) if exists(source_path) else _fetch_bytes(url, timeout)
    data = parse_medrt_xml(medrt_source)

    mesh_isa = None
    if include_mesh_hierarchy:
        mesh_source = Path(mesh_trees_path) if exists(mesh_trees_path) else _fetch_bytes(mesh_url, timeout)
        mesh_isa = parse_mesh_trees(mesh_source, data.conditions.keys())

    ddi_data = None
    if include_ddinter_major:
        if exists(ddinter_dir):
            ddi_data = parse_ddinter_csvs(ddinter_dir, levels = ('Major',), salt_to_base = data.salt_to_base)
        else:
            import tempfile
            with tempfile.TemporaryDirectory() as tmp_dir:
                csv_paths = download_ddinter_csvs(tmp_dir, timeout = timeout)
                ddi_data = parse_ddinter_csvs(csv_paths, levels = ('Major',), salt_to_base = data.salt_to_base)

    ndc_data = None
    if include_openfda_brands:
        known_drugs = set(data.all_ci_drugs())
        if exists(ddi_data):
            known_drugs.update(ddi_data.drugs())
        for drugs, *_ in FDA_BOXED_CONDITION_SPECS:
            known_drugs.update(drugs)
        for drug_a, drug_b, *_ in FDA_BOXED_DDI_SPECS:
            known_drugs.update((drug_a, drug_b))
        for _, drugs, *_ in LAB_CONTRAINDICATION_SPECS:
            known_drugs.update(drugs)
        known_drugs = {data.salt_to_base.get(d, d) for d in known_drugs}
        ndc_source = Path(ndc_path) if exists(ndc_path) else _fetch_bytes(ndc_url, timeout)
        ndc_data = parse_openfda_ndc_json(
            ndc_source, known_drugs = known_drugs, salt_to_base = data.salt_to_base,
        )

    kb = compile_medrt_contraindications_kb(
        data, mesh_isa = mesh_isa, ddinter = ddi_data, ndc = ndc_data,
        drug_filter = drug_filter, include_ddinter_major = include_ddinter_major,
        include_openfda_brands = include_openfda_brands,
    )
    save_kb(kb, output_path, json_indent = None)
    return kb

# loading, composition & screening

_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}
_CACHED_CI_KB: dict[str, Any] | None = None
_CACHED_CI_ENGINES: dict[tuple[Any, ...], ExpertEngine] = {}

def load_contraindications_kb(path: str | Path = DEFAULT_CONTRAINDICATIONS_KB_PATH) -> dict[str, Any]:
    global _CACHED_CI_KB
    kb_path = Path(path)
    if kb_path == DEFAULT_CONTRAINDICATIONS_KB_PATH:
        if not exists(_CACHED_CI_KB):
            _CACHED_CI_KB = load_kb(kb_path)
        return copy.deepcopy(_CACHED_CI_KB)
    return load_kb(kb_path)

def build_contraindications_engine(
    path: str | Path = DEFAULT_CONTRAINDICATIONS_KB_PATH,
    *,
    backend: Any = None,
) -> ExpertEngine:
    kb_path = Path(path)
    if kb_path == DEFAULT_CONTRAINDICATIONS_KB_PATH:
        ckey = engine_backend_cache_key(backend)
        if ckey not in _CACHED_CI_ENGINES:
            _CACHED_CI_ENGINES[ckey] = ExpertEngine.from_dict(load_contraindications_kb(kb_path), backend = backend)
        return _CACHED_CI_ENGINES[ckey]
    return ExpertEngine.from_file(kb_path, backend = backend)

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

def _filter_compiled_medrt_rules(
    ci_rules: list[dict[str, Any]],
    drug_filter: Iterable[str],
    salt_aliases: dict[str, list[str]],
    *,
    brand_to_ingredients: dict[str, list[str]] | None = None,
    include_ddinter_major: bool = True,
    include_lab_contraindications: bool = True,
) -> list[dict[str, Any]]:
    alias_to_canon = _alias_map(salt_aliases)
    wanted_drugs = set(expand_drug_inputs(drug_filter, brand_to_ingredients, alias_to_canon))
    needed: dict[str, set[str]] = dict(
        medrt_cond = set(), medrt_co_cc = set(), medrt_co_moa = set(), medrt_co_pe = set(),
        medrt_drug = set(wanted_drugs), med_present = set(), lab_gate = set(),
    )

    ci_prefixes = ('MEDRT_CI_', 'MEDRT_EPC_ALLERGY_', 'FDA_BOXED_', 'LAB_CI_', 'DDINTER_MAJOR_')
    kept_ci: list[dict[str, Any]] = []

    for rule in ci_rules:
        rule_id = rule['id']
        if rule_id.startswith('DDINTER_MAJOR_') and not include_ddinter_major:
            continue
        if rule_id.startswith(('LAB_CI_', 'LAB_GATE_')) and not include_lab_contraindications:
            continue
        if not rule_id.startswith(ci_prefixes):
            continue

        all_conds = (*rule.get('conditions', ()), *rule.get('any_conditions', ()))
        matches_wanted = False
        for cond in all_conds:
            key = cond.get('key', '')
            if ':' in key:
                prefix, rest = key.split(':', 1)
                if prefix in ('medrt_drug', 'med_present') and rest in wanted_drugs:
                    matches_wanted = True
                    break
        if not matches_wanted:
            continue

        kept_ci.append(rule)
        for cond in all_conds:
            prefix, _, rest = cond.get('key', '').partition(':')
            if prefix in needed:
                needed[prefix].add(rest)

    kept_isa: list[dict[str, Any]] = []
    for rule in ci_rules:
        rule_id = rule['id']
        if not rule_id.startswith('MESH_ISA_'):
            continue
        asserted_conds = {
            fact.removeprefix('medrt_cond:') for fact in rule.get('assert_facts', ())
            if isinstance(fact, str) and fact.startswith('medrt_cond:')
        }
        if asserted_conds & needed['medrt_cond']:
            kept_isa.append(rule)
            needed['medrt_cond'].add(rule_id.removeprefix('MESH_ISA_'))

    prefix_buckets = (
        ('MEDRT_DRUG_', needed['medrt_drug']),
        ('MEDRT_PRESENT_', needed['med_present']),
        ('MEDRT_COND_', needed['medrt_cond']),
        ('MEDRT_COMED_CC_', needed['medrt_co_cc']),
        ('MEDRT_COMED_MOA_', needed['medrt_co_moa']),
        ('MEDRT_COMED_PE_', needed['medrt_co_pe']),
    )

    out = kept_ci + kept_isa
    for rule in ci_rules:
        rule_id = rule['id']
        if any(
            rule_id.startswith(prefix) and rule_id[len(prefix):] in bucket
            for prefix, bucket in prefix_buckets
        ):
            out.append(rule)
        elif rule_id.startswith(('MEDRT_NUM_TRIMESTER_', 'MEDRT_NUM_AGE_')):
            asserts = {
                f.removeprefix('medrt_cond:') for f in rule.get('assert_facts', ())
                if isinstance(f, str) and f.startswith('medrt_cond:')
            }
            if asserts & needed['medrt_cond']:
                out.append(rule)
        elif rule_id.startswith('LAB_GATE_') and include_lab_contraindications:
            asserts = set(rule.get('assert_facts', ()))
            if (
                rule_id == 'LAB_GATE_POTASSIUM_IN_RANGE'
                or any(f'lab_gate:{gate}' in asserts for gate in needed['lab_gate'])
                or any(f'medrt_cond:{cond}' in asserts for cond in needed['medrt_cond'])
            ):
                out.append(rule)
        elif rule_id.startswith(('NDC_BRAND_', 'NDC_COMED_')):
            asserts = rule.get('assert_facts', ())
            needed_drugs = needed['medrt_drug'] | needed['med_present']
            if any(a.split(':', 1)[1] in needed_drugs for a in asserts if isinstance(a, str) and ':' in a):
                out.append(rule)

    return out

def compose_with_contraindications(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    contraindications_kb: dict[str, Any] | str | Path | None = None,
    drug_filter: Iterable[str] | None = None,
    include_ddinter_major: bool = True,
    include_lab_contraindications: bool = True,
    auto_bridge_hypotheses: bool = True,
    auto_bridge_regimens: bool = True,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(contraindications_kb):
        ci_kb = load_contraindications_kb()
    elif isinstance(contraindications_kb, (str, Path)):
        ci_kb = load_kb(contraindications_kb)
    else:
        ci_kb = copy.deepcopy(contraindications_kb)

    version = str(ci_kb.get('version', 'medrt'))
    ci_rules = list((ci_kb.get('reactive') or {}).get('rules', ()))

    if exists(drug_filter):
        prov = ci_kb.get('provenance') or {}
        salt_aliases = prov.get('salt_aliases') or {}
        brand_map = prov.get('brand_to_ingredients') or {}
        ci_rules = _filter_compiled_medrt_rules(
            ci_rules, drug_filter, salt_aliases,
            brand_to_ingredients = brand_map,
            include_ddinter_major = include_ddinter_major,
            include_lab_contraindications = include_lab_contraindications,
        )
    else:
        if not include_ddinter_major:
            ci_rules = [rule for rule in ci_rules if not rule['id'].startswith('DDINTER_MAJOR_')]
        if not include_lab_contraindications:
            ci_rules = [rule for rule in ci_rules if not rule['id'].startswith(('LAB_CI_', 'LAB_GATE_'))]

    avail_drugs = {rule['id'].removeprefix('MEDRT_DRUG_') for rule in ci_rules if rule['id'].startswith('MEDRT_DRUG_')}
    avail_present = {rule['id'].removeprefix('MEDRT_PRESENT_') for rule in ci_rules if rule['id'].startswith('MEDRT_PRESENT_')}
    avail_conds = {rule['id'].removeprefix('MEDRT_COND_') for rule in ci_rules if rule['id'].startswith('MEDRT_COND_')}
    bridges: list[dict[str, Any]] = []

    hyp_kb = bundle.get('hypotheses')
    if auto_bridge_hypotheses and isinstance(hyp_kb, dict):
        bridge_specs = (
            ('hypotheses', HYPOTHESIS_TO_MEDRT_CONDS, 'MEDRT_BRIDGE_HYP', 'hypothesis', 'hypothesis'),
            ('findings', FINDING_TO_MEDRT_CONDS, 'MEDRT_BRIDGE_FIND', 'finding', 'finding'),
        )
        for section, mapping, rule_prefix, key_prefix, label in bridge_specs:
            for item_id in sorted(key for key, _ in _iter_keyed(hyp_kb.get(section, {}))):
                targets = [cond for cond in mapping.get(item_id, (item_id,)) if cond in avail_conds]
                if not targets:
                    continue
                bridges.append(_rule(
                    f'{rule_prefix}_{item_id}', SALIENCE_NORM_BRIDGE,
                    conditions = [_present(f'{key_prefix}:{item_id}')],
                    assert_facts = [f'medrt_cond:{cond}' for cond in targets],
                    citation = f'MED-RT {version} Clinical Bridge',
                    quote = f'Bridge {label} {item_id} to MED-RT condition(s) {", ".join(targets)}.',
                ))

    backward_kb = bundle.get('backward')
    if auto_bridge_regimens and isinstance(backward_kb, dict):
        stop_tokens = {
            'iv', 'po', 'im', 'sc', 'plus', 'or', 'and', 'high', 'dose',
            'std', 'standard', 'renal', 'adj', 'crrt', 'desensitized',
        }
        regimens: set[str] = set()
        for rule in backward_kb.get('rules', ()):
            for concl in rule.get('conclusions', ()):
                if concl.get('context') == 'therapy' and concl.get('param') == 'regimen':
                    regimens.add(str(concl['value']))

        for regimen in sorted(regimens):
            regimen_slug = slugify_label(regimen)
            if not regimen_slug or regimen_slug in avail_drugs:
                continue
            matched = [
                tok for tok in dict.fromkeys(regimen_slug.split('_'))
                if tok and tok not in stop_tokens and tok in avail_drugs
            ]
            if not matched:
                continue

            assert_facts: list[str] = []
            for drug in matched:
                assert_facts.append(f'medrt_drug:{drug}')
                if drug in avail_present:
                    assert_facts.append(f'med_present:{drug}')

            bridges.append(_rule(
                f'MEDRT_BRIDGE_REGIMEN_{regimen_slug}', SALIENCE_NORM_BRIDGE,
                conditions = [_present(f'therapy.regimen:{regimen}')],
                assert_facts = assert_facts,
                citation = f'MED-RT {version} Clinical Bridge',
                quote = f'Bridge regimen {regimen} to drug(s) {", ".join(matched)}.',
            ))

    base_reactive = copy.deepcopy(bundle.get('reactive') or dict(binds = [], rules = []))
    base_rules = list(base_reactive.get('rules', ()))
    seen_ids = {rule['id'] for rule in base_rules}

    for rule in (*ci_rules, *bridges):
        if rule['id'] in seen_ids:
            raise ValueError(f'reactive rule id collision when composing contraindications KB: {rule["id"]!r}')
        seen_ids.add(rule['id'])
        base_rules.append(rule)

    merged_reactive: dict[str, Any] = dict(binds = list(base_reactive.get('binds', ())), rules = base_rules)
    if base_reactive.get('facts'):
        merged_reactive['facts'] = list(base_reactive['facts'])
    bundle['reactive'] = merged_reactive
    return bundle

def attach_contraindications(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    contraindications_kb = None,
    drug_filter = None,
    include_ddinter_major: bool = True,
    include_lab_contraindications: bool = True,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_contraindications(
        base_kb, contraindications_kb = contraindications_kb, drug_filter = drug_filter,
        include_ddinter_major = include_ddinter_major,
        include_lab_contraindications = include_lab_contraindications,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

_ALERT_RULE_TEMPLATES = {
    ('contraindication', 'ci_with'): ('contraindicated', ('MEDRT_CI_WITH_{drug}__{target}',)),
    ('contraindication', 'allergy'): ('contraindicated', ('MEDRT_CI_ALLERGY_{drug}',)),
    ('contraindication', 'class_allergy'): (
        'class_allergy',
        ('MEDRT_CI_CLASS_ALLERGY_{drug}__{target}', 'MEDRT_EPC_ALLERGY_{drug}__{target}'),
    ),
    ('contraindication', 'ci_chemclass'): ('contraindicated', ('MEDRT_CI_CC_{drug}__{target}',)),
    ('contraindication', 'ci_moa'): ('contraindicated', ('MEDRT_CI_MOA_{drug}__{target}',)),
    ('contraindication', 'ci_pe'): ('contraindicated', ('MEDRT_CI_PE_{drug}__{target}',)),
    ('boxed_warning', 'condition'): ('boxed_warning', ('FDA_BOXED_{drug}__{target}',)),
    ('boxed_warning', 'ddi'): ('boxed_warning', ('FDA_BOXED_DDI_{drug}__{target}',)),
    ('lab_contraindication', 'lab'): ('lab_contraindication', ('LAB_CI_{drug}__{target}',)),
    ('major_ddi', 'ddi'): ('major_ddi', ('DDINTER_MAJOR_{drug}__{target}',)),
}

def check_contraindications(
    drugs: str | Iterable[str],
    *,
    conditions: Iterable[str] = (),
    allergies: Iterable[str] = (),
    home_medications: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    check_pairwise_drugs: bool = True,
    include_major_ddi: bool = True,
    engine: ExpertEngine | None = None,
) -> dict[str, Any]:
    ci_engine = engine if exists(engine) else build_contraindications_engine()
    drug_slugs = _norm_drug_keys([drugs] if isinstance(drugs, str) else drugs)

    profile = copy.deepcopy(dict(patient_profile or {}))
    if allergies:
        profile['allergies'] = [*profile.get('allergies', ()), *allergies]
    if home_medications:
        profile['home_medications'] = [*profile.get('home_medications', ()), *home_medications]

    base_conds: list[str] = []
    for raw_cond in conditions:
        cond_slug = _norm_concept_key(raw_cond)
        if cond_slug:
            base_conds.append(f'condition:{cond_slug}')

    prov_meta = ci_engine.metadata.get('provenance') or {}
    salt_aliases = prov_meta.get('salt_aliases') or {}
    brand_map = prov_meta.get('brand_to_ingredients') or {}
    alias_to_canon = _alias_map(salt_aliases)

    def _canon_set(slug: str) -> set[str]:
        if slug in brand_map:
            return {alias_to_canon.get(ing, ing) for ing in brand_map[slug]}
        return {alias_to_canon.get(slug, slug)}

    if check_pairwise_drugs and len(drug_slugs) > 1:
        batches = [
            (
                drug,
                [
                    other for other in drug_slugs
                    if not (_canon_set(other) <= _canon_set(drug))
                ],
            )
            for drug in drug_slugs
        ]
    else:
        batches = [(None, [])]

    seen_alerts: set[str] = set()
    alerts: list[str] = []
    records: list[dict[str, Any]] = []
    ci_drugs: set[str] = set()
    fired_rules: set[str] = set()
    last_out: dict[str, Any] = {}

    for focus_drug, peers in batches:
        if exists(focus_drug):
            drug_facts = [f'drug:{focus_drug}', *(f'co_med:{peer}' for peer in peers)]
        else:
            drug_facts = [f'drug:{drug}' for drug in drug_slugs]

        last_out = ci_engine.run(
            patient_profile = profile or None,
            measurements = measurements,
            reactive_facts = [*base_conds, *drug_facts],
        )
        reactive_out = last_out['reactive']
        provenance = reactive_out.get('active_rule_provenance') or {}
        active_rules = set(reactive_out.get('active_rules') or ())

        for alert in reactive_out.get('alerts') or ():
            if (not include_major_ddi and alert.startswith('major_ddi:')) or alert in seen_alerts:
                continue
            seen_alerts.add(alert)
            alerts.append(alert)
            parts = alert.split(':', 3)

            if len(parts) != 4:
                rec: dict[str, Any] = dict(alert = alert, severity = 'contraindicated')
            else:
                prefix, drug, kind, target = parts
                fallback_sev = (
                    prefix if prefix in ('boxed_warning', 'lab_contraindication', 'major_ddi')
                    else 'contraindicated'
                )
                severity, templates = _ALERT_RULE_TEMPLATES.get((prefix, kind), (fallback_sev, ()))
                rule_id = ''
                for tmpl in templates:
                    candidate = tmpl.format(drug = drug, target = target)
                    if candidate in active_rules:
                        rule_id = candidate
                        break

                rule_prov = provenance.get(rule_id, {})
                rec = dict(
                    drug = drug, kind = kind, target = target, severity = severity, alert = alert,
                    rule_id = rule_id,
                    citation = rule_prov.get('citation', ''),
                    quote = rule_prov.get('quote', ''),
                )

            records.append(rec)
            if rec.get('rule_id'):
                fired_rules.add(rec['rule_id'])
            if rec.get('drug'):
                ci_drugs.add(rec['drug'])
            if rec.get('kind') == 'ddi' and rec.get('target'):
                ci_drugs.add(rec['target'])

    return dict(
        queried_drugs = drug_slugs,
        contraindicated = bool(records),
        contraindicated_drugs = sorted(ci_drugs),
        contraindications = records,
        alerts = sorted(alerts),
        fired_ci_rules = sorted(fired_rules),
        kb_version = ci_engine.metadata.get('version', ''),
        last_reactive_stats = (last_out.get('reactive') or {}).get('alpha_stats', {}),
    )

# bundled clinical kbs & prepopulated expert calculators

def run_clinical_calculators(calculator_inputs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return run_calculators(calculator_inputs, CLINICAL_CALCULATOR_FNS, label_attrs = CLINICAL_LABEL_ATTRS)

def get_engine(name: str, *, backend: Any = None) -> ExpertEngine:
    ckey = (name, engine_backend_cache_key(backend))
    if ckey not in _ENGINES:
        _ENGINES[ckey] = ExpertEngine.from_file(
            KB_DIR / BUNDLE_FILES[name],
            calculators = CLINICAL_CALCULATOR_FNS,
            label_attrs = CLINICAL_LABEL_ATTRS,
            backend = backend,
        )
    return _ENGINES[ckey]

def build_antimicrobial_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / 'antimicrobial.yml')

def build_acid_base_aki_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / 'acid_base_aki.yml')

def build_acid_base_renal_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / 'acid_base_renal.yml')['hypotheses']

def build_icu_multiorgan_engine(*, backend: Any = None) -> ExpertEngine:
    return ExpertEngine.from_file(
        KB_DIR / BUNDLE_FILES['icu'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
        backend = backend,
    )

def build_contraindications_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / BUNDLE_FILES['contraindications'])

_HOME_MED_RECONCILE_RULES: tuple[dict[str, Any], ...] = (
    dict(
        id = 'RECONCILE_HOME_MED_TO_ACTIVE',
        salience = 98,
        conditions = [dict(key = 'home_med:{d}', op = 'present')],
        assert_facts = ['active_intervention:{d}'],
        citation = 'Unified Admission Medication Reconciliation Policy',
        quote = 'Promote home medication to active exposure so MED-RT, PK-DDI, CPIC, OnSIDES, Organ Dosing, AMR, and Neuro safety evaluate it uniformly.',
    ),
    dict(
        id = 'RECONCILE_COMED_TO_ACTIVE',
        salience = 98,
        conditions = [dict(key = 'co_med:{d}', op = 'present')],
        assert_facts = ['active_intervention:{d}'],
        citation = 'Unified Admission Medication Reconciliation Policy',
        quote = 'Promote brand-resolved co-medication to active exposure for cross-specialty contraindication and home-x-home DDI screening.',
    ),
    dict(
        id = 'RECONCILE_DRUG_TO_ACTIVE',
        salience = 98,
        conditions = [dict(key = 'drug:{d}', op = 'present')],
        assert_facts = ['active_intervention:{d}'],
        citation = 'Unified Admission Medication Reconciliation Policy',
        quote = 'Promote ordered drug fact to active exposure so OnSIDES ADE and cross-specialty safety rules evaluate it uniformly.',
    ),
)

def compose_with_clinical_safety(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    contraindications_kb = None,
    ades_kb = None,
    pgx_kb = None,
    organ_kb = None,
    pk_kb = None,
    amr_kb = None,
    neuro_kb = None,
    peds_kb = None,
    nephro_kb = None,
    pulm_kb = None,
    derm_kb = None,
    id_kb = None,
    gastro_kb = None,
    ophthy_kb = None,
    head_and_neck_kb = None,
    drug_filter: Iterable[str] | None = None,
    include_contraindications: bool = True,
    include_ades: bool = True,
    include_pharmacogenomics: bool = True,
    include_organ_dosing: bool = True,
    include_pk_ddi: bool = True,
    include_amr: bool = True,
    include_neuro: bool = False,
    include_peds: bool = False,
    include_nephro: bool = False,
    include_pulm: bool = False,
    include_derm: bool = False,
    include_id: bool = False,
    include_gastro: bool = False,
    include_ophthy: bool = False,
    include_head_and_neck: bool = False,
    include_ddinter_major: bool = True,
    include_lab_contraindications: bool = True,
    include_wp: bool = True,
    include_dose_adjust: bool = True,
    include_dilirank: bool = True,
    include_phenoconversion: bool = True,
    include_pd_burden: bool = True,
    reconcile_home_meds: bool = False,
) -> dict[str, Any]:
    merged = _resolve_base_bundle(base_kb)
    if include_neuro:
        merged = compose_with_neuro(merged, neuro_kb = neuro_kb)
    if include_peds:
        merged = compose_with_peds(merged, peds_kb = peds_kb)
    if include_nephro:
        merged = compose_with_nephro(merged, nephro_kb = nephro_kb)
    if include_pulm:
        merged = compose_with_pulm(merged, pulm_kb = pulm_kb)
    if include_derm:
        merged = compose_with_derm(merged, derm_kb = derm_kb)
    if include_id:
        merged = compose_with_id(merged, id_kb = id_kb)
    if include_gastro:
        merged = compose_with_gastro(merged, gastro_kb = gastro_kb)
    if include_ophthy:
        merged = compose_with_ophthy(merged, ophthy_kb = ophthy_kb)
    if include_head_and_neck:
        merged = compose_with_head_and_neck(merged, head_and_neck_kb = head_and_neck_kb)
    if include_contraindications:
        merged = compose_with_contraindications(
            merged, contraindications_kb = contraindications_kb, drug_filter = drug_filter,
            include_ddinter_major = include_ddinter_major,
            include_lab_contraindications = include_lab_contraindications,
        )
    if include_ades:
        merged = compose_with_ades(
            merged, ades_kb = ades_kb, drug_filter = drug_filter,
            include_wp = include_wp, include_lab_gates = include_lab_contraindications,
        )
    if include_pharmacogenomics:
        merged = compose_with_pharmacogenomics(
            merged, pgx_kb = pgx_kb, drug_filter = drug_filter,
            include_dose_adjust = include_dose_adjust,
        )
    if include_organ_dosing:
        merged = compose_with_organ_dosing(
            merged, organ_kb = organ_kb, drug_filter = drug_filter,
            include_dilirank = include_dilirank,
        )
    if include_pk_ddi:
        merged = compose_with_pk_ddi(
            merged, pk_kb = pk_kb, drug_filter = drug_filter,
            include_phenoconversion = include_phenoconversion,
            include_pd_burden = include_pd_burden,
        )
    if include_amr:
        merged = compose_with_amr(
            merged, amr_kb = amr_kb, drug_filter = drug_filter,
        )
    if reconcile_home_meds:
        base_reac = copy.deepcopy(merged.get('reactive') or dict(binds = [], rules = []))
        base_rules = list(base_reac.get('rules', ()))
        seen_ids = {r['id'] for r in base_rules}
        for rule in _HOME_MED_RECONCILE_RULES:
            if rule['id'] not in seen_ids:
                base_rules.append(copy.deepcopy(rule))
        base_reac['rules'] = base_rules
        merged['reactive'] = base_reac

    # Cross-KB pediatric exception reconciliation: Kawasaki disease supersedes MED-RT blanket pediatric aspirin CI
    base_reac = merged.get('reactive') or {}
    rule_ids = {r['id'] for r in base_reac.get('rules', ())}
    has_peds_rules = include_peds or any(rid.startswith('PEDS_AVOID_') for rid in rule_ids)
    kaw_targets = [
        rid for rid in ('MEDRT_CI_WITH_aspirin__child_preschool', 'MEDRT_CI_WITH_aspirin__infant')
        if rid in rule_ids
    ]
    if has_peds_rules and kaw_targets and 'PEDS_KAWASAKI_ASPIRIN_OVERRIDE' not in rule_ids:
        base_reac = copy.deepcopy(base_reac)
        base_reac.setdefault('rules', []).append(dict(
            id = 'PEDS_KAWASAKI_ASPIRIN_OVERRIDE',
            salience = 92,
            conditions = [dict(key = 'peds_med:aspirin', op = 'present')],
            any_conditions = [
                dict(key = 'condition:kawasaki_disease', op = 'present'),
                dict(key = 'condition:kawasaki', op = 'present'),
            ],
            supersedes = kaw_targets,
            assert_facts = ['peds_override:aspirin:kawasaki_disease'],
            outputs = [dict(name = 'kawasaki_aspirin_status', value = 'INDICATED_OVERRIDE_PEDIATRIC_REYE_CI')],
            citation = 'AHA Kawasaki Disease Scientific Statement (McCrindle et al., Circulation 2017) & PPA KIDs List',
            quote = 'Kawasaki disease is the recognized pediatric indication where aspirin therapy supersedes blanket infant/preschool Reye-syndrome contraindications.',
        ))
        merged['reactive'] = base_reac
    return merged

def attach_clinical_safety(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    kbs: str | Iterable[str] | None = None,
    disable_kbs: Iterable[str] | str = (),
    contraindications_kb = None,
    ades_kb = None,
    pgx_kb = None,
    organ_kb = None,
    pk_kb = None,
    amr_kb = None,
    neuro_kb = None,
    peds_kb = None,
    nephro_kb = None,
    pulm_kb = None,
    derm_kb = None,
    id_kb = None,
    gastro_kb = None,
    ophthy_kb = None,
    head_and_neck_kb = None,
    drug_filter: Iterable[str] | None = None,
    include_contraindications: bool = True,
    include_ades: bool = True,
    include_pharmacogenomics: bool = True,
    include_organ_dosing: bool = True,
    include_pk_ddi: bool = True,
    include_amr: bool = True,
    include_neuro: bool = False,
    include_peds: bool = False,
    include_nephro: bool = False,
    include_pulm: bool = False,
    include_derm: bool = False,
    include_id: bool = False,
    include_gastro: bool = False,
    include_ophthy: bool = False,
    include_head_and_neck: bool = False,
    include_ddinter_major: bool = True,
    include_lab_contraindications: bool = True,
    include_wp: bool = True,
    include_dose_adjust: bool = True,
    include_dilirank: bool = True,
    include_phenoconversion: bool = True,
    include_pd_burden: bool = True,
    reconcile_home_meds: bool = False,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    extra_custom_slugs: list[str] = []
    if exists(kbs) or disable_kbs:
        from clinical_calculator_tooluse.kb_registry import resolve_kb_slugs
        flag_map = dict(
            contraindications = include_contraindications,
            ades = include_ades,
            pharmacogenomics = include_pharmacogenomics,
            organ_dosing = include_organ_dosing,
            pk_ddi = include_pk_ddi,
            amr = include_amr,
            neuro = include_neuro,
            peds = include_peds,
            nephro = include_nephro,
            pulm = include_pulm,
            derm = include_derm,
            id = include_id,
            gastro = include_gastro,
            ophthy = include_ophthy,
            head_and_neck = include_head_and_neck,
        )
        excl = [x.strip() for x in disable_kbs.split(',') if x.strip()] if isinstance(disable_kbs, str) else list(disable_kbs)
        if exists(kbs):
            selected = set(resolve_kb_slugs(kbs, exclude = excl))
            for sk in flag_map:
                flag_map[sk] = sk in selected
            extra_custom_slugs = [s for s in resolve_kb_slugs(kbs, exclude = excl) if s not in flag_map]
        else:
            disabled_set = set(resolve_kb_slugs(excl)) if excl else set()
            for sk in disabled_set:
                if sk in flag_map:
                    flag_map[sk] = False
        include_contraindications = flag_map['contraindications']
        include_ades = flag_map['ades']
        include_pharmacogenomics = flag_map['pharmacogenomics']
        include_organ_dosing = flag_map['organ_dosing']
        include_pk_ddi = flag_map['pk_ddi']
        include_amr = flag_map['amr']
        include_neuro = flag_map['neuro']
        include_peds = flag_map['peds']
        include_nephro = flag_map['nephro']
        include_pulm = flag_map['pulm']
        include_derm = flag_map['derm']
        include_id = flag_map['id']
        include_gastro = flag_map['gastro']
        include_ophthy = flag_map['ophthy']
        include_head_and_neck = flag_map['head_and_neck']

    merged = compose_with_clinical_safety(
        base_kb,
        contraindications_kb = contraindications_kb,
        ades_kb = ades_kb,
        pgx_kb = pgx_kb,
        organ_kb = organ_kb,
        pk_kb = pk_kb,
        amr_kb = amr_kb,
        neuro_kb = neuro_kb,
        peds_kb = peds_kb,
        nephro_kb = nephro_kb,
        pulm_kb = pulm_kb,
        derm_kb = derm_kb,
        id_kb = id_kb,
        gastro_kb = gastro_kb,
        ophthy_kb = ophthy_kb,
        head_and_neck_kb = head_and_neck_kb,
        drug_filter = drug_filter,
        include_contraindications = include_contraindications,
        include_ades = include_ades,
        include_pharmacogenomics = include_pharmacogenomics,
        include_organ_dosing = include_organ_dosing,
        include_pk_ddi = include_pk_ddi,
        include_amr = include_amr,
        include_neuro = include_neuro,
        include_peds = include_peds,
        include_nephro = include_nephro,
        include_pulm = include_pulm,
        include_derm = include_derm,
        include_id = include_id,
        include_gastro = include_gastro,
        include_ophthy = include_ophthy,
        include_head_and_neck = include_head_and_neck,
        include_ddinter_major = include_ddinter_major,
        include_lab_contraindications = include_lab_contraindications,
        include_wp = include_wp,
        include_dose_adjust = include_dose_adjust,
        include_dilirank = include_dilirank,
        include_phenoconversion = include_phenoconversion,
        include_pd_burden = include_pd_burden,
        reconcile_home_meds = reconcile_home_meds,
    )
    if extra_custom_slugs:
        from clinical_calculator_tooluse.kb_registry import load_kb_by_slug
        merged = compose_expert_kbs(merged, *((s, load_kb_by_slug(s)) for s in extra_custom_slugs))
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

_AMR_SITE_CONDITIONS = frozenset({
    'pneumonia', 'community_acquired_pneumonia', 'hospital_acquired_pneumonia',
    'ventilator_associated_pneumonia', 'bacteremia', 'sepsis', 'septic_shock', 'pyelonephritis',
})

def _merge_phenoconversion_pgx(
    base_pgx_res: dict[str, Any],
    pheno_recs: list[dict[str, str]],
    *,
    conditions: Iterable[str],
    patient_profile: dict[str, Any] | None,
    include_dose_adjust: bool,
    pgx_engine: ExpertEngine | None,
) -> dict[str, Any]:
    victim_overrides: dict[str, dict[str, str]] = {}
    for pr in pheno_recs:
        vic, perp, ph = pr.get('victim', ''), pr.get('perpetrator', ''), pr.get('phenotype', '')
        if not vic or vic == perp or '_' not in ph:
            continue
        gene, _, state = ph.partition('_')
        if gene and state:
            victim_overrides.setdefault(vic, {})[gene] = state

    if not victim_overrides:
        return base_pgx_res

    # Phenoconversion replaces (overrides) genetic phenotype for (victim, gene) pairs
    overridden_pairs = {(vic, gene) for vic, gmap in victim_overrides.items() for gene in gmap}

    def _is_overridden(rec: dict[str, Any]) -> bool:
        drug = rec.get('drug', '')
        raw_genes = rec.get('genes') or rec.get('gene') or ()
        genes = (
            [str(g).lower() for g in raw_genes if g]
            if isinstance(raw_genes, (list, tuple, set))
            else [g.lower() for g in str(raw_genes).split('+') if g]
        )
        return any((drug, g) in overridden_pairs for g in genes)

    kept_recs = [r for r in (base_pgx_res.get('recommendations') or ()) if not _is_overridden(r)]
    seen_alerts = {r['alert'] for r in kept_recs}

    by_state_set: dict[tuple[str, ...], list[str]] = {}
    for vic, gmap in victim_overrides.items():
        key = tuple(sorted(f'{gene}:{state}' for gene, state in gmap.items()))
        by_state_set.setdefault(key, []).append(vic)

    clean_profile = {
        k: v for k, v in (patient_profile or {}).items()
        if k not in ('pgx', 'pharmacogenomics')
    } or None

    for state_tuple, victims in by_state_set.items():
        extra = check_pharmacogenomics(
            sorted(victims),
            pgx = list(state_tuple),
            conditions = conditions,
            patient_profile = clean_profile,
            include_dose_adjust = include_dose_adjust,
            engine = pgx_engine,
        )
        for rec in extra.get('recommendations') or ():
            if rec['alert'] not in seen_alerts:
                seen_alerts.add(rec['alert'])
                kept_recs.append(rec)

    avoid_drugs = sorted({r['drug'] for r in kept_recs if r.get('kind') == 'pgx_avoid'})
    dose_adjust_drugs = sorted({r['drug'] for r in kept_recs if r.get('kind') == 'pgx_dose_adjust'})
    fired_rules = sorted({r['rule_id'] for r in kept_recs if r.get('rule_id')})

    return dict(
        base_pgx_res,
        actionable = bool(kept_recs),
        avoid_drugs = avoid_drugs,
        dose_adjust_drugs = dose_adjust_drugs,
        recommendations = kept_recs,
        alerts = sorted(seen_alerts),
        fired_pgx_rules = fired_rules,
    )

def screen_clinical_medications(
    drugs: str | Iterable[str] = (),
    *,
    kbs: str | Iterable[str] | None = None,
    disable_kbs: Iterable[str] | str = (),
    home_medications: Iterable[str] = (),
    active_medications: Iterable[str] = (),
    conditions: Iterable[str] = (),
    findings: Iterable[str] = (),
    allergies: Iterable[str] = (),
    pgx: dict[str, Any] | Iterable[str] | None = None,
    organism: str | None = None,
    organisms: Iterable[str] = (),
    resistance_genes: Iterable[str] = (),
    egfr: float | None = None,
    crcl: float | None = None,
    child_pugh: str | int | float | None = None,
    dialysis: str | bool | None = None,
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    include_major_ddi: bool = True,
    include_wp: bool = True,
    include_dose_adjust: bool = True,
    include_dilirank: bool = True,
    include_pk_ddi: bool = True,
    include_amr: bool = True,
    include_peds: bool = True,
    include_nephro: bool = False,
    include_pulm: bool = False,
    include_derm: bool = False,
    include_id: bool = False,
    include_gastro: bool = False,
    include_ophthy: bool = False,
    include_head_and_neck: bool = False,
    reconcile_home_meds: bool = False,
    ci_engine: ExpertEngine | None = None,
    ade_engine: ExpertEngine | None = None,
    pgx_engine: ExpertEngine | None = None,
    organ_engine: ExpertEngine | None = None,
    pk_engine: ExpertEngine | None = None,
    amr_engine: ExpertEngine | None = None,
    peds_engine: ExpertEngine | None = None,
    nephro_engine: ExpertEngine | None = None,
    pulm_engine: ExpertEngine | None = None,
    derm_engine: ExpertEngine | None = None,
    id_engine: ExpertEngine | None = None,
    gastro_engine: ExpertEngine | None = None,
    ophthy_engine: ExpertEngine | None = None,
    head_and_neck_engine: ExpertEngine | None = None,
    genes: Iterable[str] = (),
) -> dict[str, Any]:
    include_ci = True
    include_ades = True
    include_pgx = True
    include_organ = True
    if exists(kbs) or disable_kbs:
        from clinical_calculator_tooluse.kb_registry import resolve_kb_slugs
        scr_map = dict(
            contraindications = include_ci,
            ades = include_ades,
            pharmacogenomics = include_pgx,
            organ_dosing = include_organ,
            pk_ddi = include_pk_ddi,
            amr = include_amr,
            peds = include_peds,
            nephro = include_nephro,
            pulm = include_pulm,
            derm = include_derm,
            id = include_id,
            gastro = include_gastro,
            ophthy = include_ophthy,
            head_and_neck = include_head_and_neck,
        )
        excl = [x.strip() for x in disable_kbs.split(',') if x.strip()] if isinstance(disable_kbs, str) else list(disable_kbs)
        if exists(kbs):
            sel = set(resolve_kb_slugs(kbs, exclude = excl))
            for sk in scr_map:
                scr_map[sk] = sk in sel
        else:
            dis = set(resolve_kb_slugs(excl)) if excl else set()
            for sk in dis:
                if sk in scr_map:
                    scr_map[sk] = False
        include_ci = scr_map['contraindications']
        include_ades = scr_map['ades']
        include_pgx = scr_map['pharmacogenomics']
        include_organ = scr_map['organ_dosing']
        include_pk_ddi = scr_map['pk_ddi']
        include_amr = scr_map['amr']
        include_peds = scr_map['peds']
        include_nephro = scr_map['nephro']
        include_pulm = scr_map['pulm']
        include_derm = scr_map['derm']
        include_id = scr_map['id']
        include_gastro = scr_map['gastro']
        include_ophthy = scr_map['ophthy']
        include_head_and_neck = scr_map['head_and_neck']

    cand_list = [drugs] if isinstance(drugs, str) else list(drugs)
    home_list = list(home_medications)
    active_list = list(active_medications)
    profile_meds = list((patient_profile or {}).get('home_medications') or ()) + list(
        (patient_profile or {}).get('medications') or ()
    )
    # Causal exposure split:
    # - forward contraindications, PGx, PK/PD, AMR, and organ dosing screen candidate + active/home medications
    # - reverse iatrogenic ADE attribution ONLY blames exposed (home/active) medications, never unstarted candidates
    # - when reconcile_home_meds=True, MED-RT CI_with and PK-DDI also screen all existing home_medications & home x home pairs
    exposed_meds = list(dict.fromkeys([*home_list, *active_list, *profile_meds]))
    all_meds = list(dict.fromkeys([*cand_list, *exposed_meds]))

    meas_all = dict(measurements or {})
    if exists(egfr):
        meas_all['egfr'] = float(egfr)
    if exists(crcl):
        meas_all['cockcroft_gault_crcl'] = float(crcl)

    ci_drugs = all_meds if reconcile_home_meds else cand_list
    ci_home = () if reconcile_home_meds else list(dict.fromkeys([*home_list, *active_list]))
    ci_res = check_contraindications(
        ci_drugs,
        conditions = conditions,
        allergies = allergies,
        home_medications = ci_home,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        include_major_ddi = include_major_ddi,
        engine = ci_engine,
    ) if (include_ci and ci_drugs) else dict(contraindicated = False, contraindicated_drugs = [], contraindications = [], alerts = [])

    pk_drugs = all_meds if (reconcile_home_meds or not cand_list) else cand_list
    pk_home = () if (reconcile_home_meds or not cand_list) else list(dict.fromkeys([*home_list, *active_list]))
    pk_res = check_pk_ddi(
        pk_drugs,
        home_medications = pk_home,
        conditions = conditions,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        engine = pk_engine,
    ) if (include_pk_ddi and all_meds) else dict(
        actionable = False, avoid_drugs = [], interactions = [], phenoconversions = [],
        derived_pgx_phenotypes = [], pd_burdens = [], outputs = {}, alerts = [],
    )

    pgx_res = check_pharmacogenomics(
        all_meds,
        pgx = pgx,
        conditions = conditions,
        patient_profile = patient_profile,
        include_dose_adjust = include_dose_adjust,
        engine = pgx_engine,
    ) if (include_pgx and all_meds) else dict(actionable = False, avoid_drugs = [], dose_adjust_drugs = [], recommendations = [], alerts = [], fired_pgx_rules = [])

    if include_pgx and all_meds and pk_res.get('phenoconversions'):
        pgx_res = _merge_phenoconversion_pgx(
            pgx_res,
            pk_res['phenoconversions'],
            conditions = conditions,
            patient_profile = patient_profile,
            include_dose_adjust = include_dose_adjust,
            pgx_engine = pgx_engine,
        )

    ade_res = check_drug_induced_ades(
        exposed_meds,
        findings = findings,
        conditions = conditions,
        measurements = meas_all or None,
        patient_profile = patient_profile,
        include_wp = include_wp,
        engine = ade_engine,
    ) if (include_ades and exposed_meds) else dict(suspected_ade = False, suspected_drugs = [], suspected_syndromes = [], suspected_ades = [], alerts = [])

    organ_res = check_organ_dosing(
        all_meds,
        egfr = egfr,
        crcl = crcl,
        child_pugh = child_pugh,
        dialysis = dialysis,
        conditions = conditions,
        measurements = meas_all or None,
        patient_profile = patient_profile,
        include_dilirank = include_dilirank,
        engine = organ_engine,
    ) if (include_organ and all_meds) else dict(
        actionable = False, avoid_drugs = [], dose_adjust_drugs = [],
        dili_risk_drugs = [], recommendations = [], outputs = {}, alerts = [],
    )

    has_site_cond = any(slugify_label(c) in _AMR_SITE_CONDITIONS for c in conditions)
    has_micro = bool(organism or organisms or resistance_genes or has_site_cond or exists(amr_engine))
    amr_res = check_antimicrobial_resistance(
        all_meds,
        organism = organism,
        organisms = organisms,
        resistance_genes = resistance_genes,
        conditions = conditions,
        engine = amr_engine,
    ) if (include_amr and all_meds and has_micro) else dict(
        any_resistant = False, resistant_drugs = [], potentially_active_drugs = [],
        detected_gene_families = [], active_resistance_profiles = [], findings = [], outputs = {}, alerts = [],
    )

    has_peds_age = False
    if isinstance(patient_profile, dict):
        _ay = patient_profile.get('age_years', patient_profile.get('age'))
        _am = patient_profile.get('age_months')
        _ad = patient_profile.get('age_days')
        _aw = patient_profile.get('age_weeks')
        if exists(_ad) or exists(_aw) or (exists(_am) and float(_am) < 216.0) or (exists(_ay) and float(_ay) < 18.0):
            has_peds_age = True
    peds_res = check_pediatric_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        findings = findings,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        engine = peds_engine,
    ) if (include_peds and (all_meds or has_peds_age) and (has_peds_age or exists(peds_engine))) else dict(
        queried_drugs = [], actionable = False, avoid_drugs = [], caution_drugs = [],
        recommendations = [], phoenix_sepsis = False, phoenix_septic_shock = False,
        alerts = [], fired_rules = [],
    )

    # Cross-KB pediatric exception reconciliation in standalone screening:
    # Kawasaki disease supersedes MED-RT blanket pediatric aspirin CIs (infant / child_preschool)
    cond_slugs = {slugify_label(c) for c in (*conditions, *findings)}
    if include_peds and (cond_slugs & {'kawasaki_disease', 'kawasaki'}):
        superseded_kaw = {'contraindication:aspirin:ci_with:infant', 'contraindication:aspirin:ci_with:child_preschool'}
        dropped = [a for a in ci_res['alerts'] if a in superseded_kaw]
        if dropped:
            ci_res = copy.deepcopy(ci_res)
            ci_res['alerts'] = [a for a in ci_res['alerts'] if a not in superseded_kaw]
            ci_res['contraindications'] = [
                rec for rec in ci_res['contraindications'] if rec.get('alert') not in superseded_kaw
            ]
            ci_res['contraindicated_drugs'] = sorted({
                rec['drug'] for rec in ci_res['contraindications'] if rec.get('drug')
            })
            ci_res['contraindicated'] = bool(ci_res['alerts'])
            peds_res = dict(peds_res, superseded_medrt_alerts = sorted(dropped))

    nephro_res = check_nephro_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = nephro_engine,
    ) if (include_nephro or exists(nephro_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        aki_suspect_alerts = [], alerts = [], outputs = {},
    )

    pulm_res = check_pulm_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = pulm_engine,
    ) if (include_pulm or exists(pulm_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        ild_suspect_alerts = [], alerts = [], outputs = {},
    )

    derm_res = check_derm_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = derm_engine,
    ) if (include_derm or exists(derm_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        scar_culprit_alerts = [], alerts = [], outputs = {},
    )

    id_orgs = [organism] if exists(organism) else []
    id_orgs.extend(list(organisms))
    id_res = check_id_safety(
        all_meds if reconcile_home_meds else cand_list,
        organisms = id_orgs,
        conditions = conditions,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = id_engine,
    ) if (include_id or exists(id_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        stewardship_alerts = [], hiv_oi_gaps = [], alerts = [], outputs = {},
    )

    gastro_res = check_gastro_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = gastro_engine,
    ) if (include_gastro or exists(gastro_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        dili_suspect_alerts = [], gi_suspect_alerts = [], alerts = [], outputs = {},
    )

    ophthy_res = check_ophthy_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        genes = genes,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = ophthy_engine,
    ) if (include_ophthy or exists(ophthy_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        ocular_suspect_alerts = [], g2p_diseases = [], alerts = [], outputs = {},
    )

    hnc_res = check_head_and_neck_safety(
        all_meds if reconcile_home_meds else cand_list,
        conditions = conditions,
        genes = genes,
        allergies = allergies,
        home_medications = exposed_meds,
        patient_profile = patient_profile,
        measurements = meas_all or None,
        present = findings,
        engine = head_and_neck_engine,
    ) if (include_head_and_neck or exists(head_and_neck_engine)) else dict(
        queried_drugs = [], contraindicated = False, avoid_alerts = [], caution_alerts = [],
        ototoxin_suspect_alerts = [], g2p_diseases = [], alerts = [], outputs = {},
    )

    all_alerts = sorted(
        set(ci_res['alerts']) | set(pgx_res['alerts']) | set(ade_res['alerts'])
        | set(organ_res['alerts']) | set(pk_res['alerts']) | set(amr_res['alerts'])
        | set(peds_res['alerts']) | set(nephro_res['alerts']) | set(pulm_res['alerts'])
        | set(derm_res['alerts']) | set(id_res['alerts']) | set(gastro_res['alerts'])
        | set(ophthy_res['alerts']) | set(hnc_res['alerts'])
    )
    payload = dict(
        queried_drugs = cand_list,
        home_medications = home_list,
        active_medications = active_list,
        any_alert = bool(all_alerts),
        contraindicated = bool(
            ci_res['contraindicated'] or pgx_res['avoid_drugs']
            or organ_res['avoid_drugs'] or pk_res['avoid_drugs'] or amr_res['any_resistant']
            or peds_res['avoid_drugs'] or nephro_res['contraindicated']
            or pulm_res['contraindicated'] or derm_res['contraindicated']
            or id_res['contraindicated'] or gastro_res['contraindicated']
            or ophthy_res['contraindicated'] or hnc_res['contraindicated']
        ),
        contraindications = ci_res,
        pharmacogenomics = pgx_res,
        drug_induced_ades = ade_res,
        organ_dosing = organ_res,
        pk_ddi = pk_res,
        antimicrobial_resistance = amr_res,
        pediatric_safety = peds_res,
        nephrology_safety = nephro_res,
        pulmonology_safety = pulm_res,
        dermatology_safety = derm_res,
        infectious_diseases_safety = id_res,
        gastroenterology_safety = gastro_res,
        ophthalmology_safety = ophthy_res,
        head_and_neck_safety = hnc_res,
        alerts = all_alerts,
    )
    from clinical_calculator_tooluse.clinical_ux import build_clinical_triage
    payload['triage'] = build_clinical_triage(
        payload,
        home_medications = exposed_meds,
        candidate_drugs = cand_list,
    )
    return payload

def antimicrobial_expert(
    age: int = 55, temperature_c: float = 37., heart_rate: float = 80., resp_rate: float = 16.,
    systolic_bp: float = 120., wbc_k: float = 8., lactate: float = 1.2, creatinine_mg_dl: float = 1.,
    sodium: float = 0., chloride: float = 0., bicarbonate: float = 0.,
    culture_site: str = 'blood', culture_source: str = 'unknown', gram: str = 'neg',
    morphology: str = 'rod', aerobicity: str = 'aerobic', growth_conformation: str = 'none',
    immunosuppressed: bool = False, icu_stay: bool = False, indwelling_catheter: bool = False,
    penicillin_allergy: bool = False, vancomycin_allergy: bool = False,
    metronidazole_contraindicated: bool = False, blood_cultures_drawn: bool = True,
    empiric_antibiotics_ordered: bool = False,
) -> dict[str, Any]:
    calcs = None
    if sodium > 0 and chloride > 0 and bicarbonate > 0:
        calcs = dict(anion_gap = dict(sodium = sodium, chloride = chloride, bicarbonate = bicarbonate))

    backward_facts = {
        'patient.age': age, 'patient.immunosuppressed': immunosuppressed,
        'patient.icu_stay': icu_stay, 'patient.indwelling_catheter': indwelling_catheter,
        'patient.penicillin_allergy': penicillin_allergy, 'patient.vancomycin_allergy': vancomycin_allergy,
        'patient.metronidazole_contraindicated': metronidazole_contraindicated,
        'culture.site': culture_site, 'culture.source': culture_source,
        'organism.gram': gram, 'organism.morphology': morphology,
        'organism.aerobicity': aerobicity, 'organism.growth_conformation': growth_conformation,
    }
    measurements = dict(
        temperature_c = float(temperature_c), heart_rate = float(heart_rate),
        resp_rate = float(resp_rate), systolic_bp = float(systolic_bp),
        wbc_k = float(wbc_k), lactate = float(lactate), creatinine_mg_dl = float(creatinine_mg_dl),
    )
    reactive_flags = (
        ('blood_cultures_drawn', blood_cultures_drawn),
        ('empiric_antibiotics_ordered', empiric_antibiotics_ordered),
    )

    out = get_engine('antimicrobial').run(
        calculators = calcs,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        backward_facts = backward_facts,
        measurements = measurements,
        reactive_facts = [key for key, enabled in reactive_flags if enabled],
    )

    backward_out = out['backward']
    reactive_out = out['reactive']
    organisms = backward_out['goal_findings'].get('organism.identity', [])
    therapies = backward_out['goal_findings'].get('therapy.regimen', [])
    derived = reactive_out['derived_facts']

    if 'syndrome:septic_shock' in derived:
        severity = 'septic_shock'
    elif 'syndrome:sepsis' in derived:
        severity = 'sepsis'
    else:
        severity = 'uncomplicated_bacteremia'

    return dict(
        primary_organism = organisms[0]['value'] if organisms else 'undetermined',
        primary_cf = round(float(organisms[0]['cf']), 4) if organisms else 0.,
        severity = severity,
        recommended_therapy = therapies[0]['value'] if therapies else 'await_cultures',
        alerts = reactive_out['alerts'],
        fired_rules = int(backward_out['rules_fired']) + len(reactive_out['active_rules']),
    )

def acid_base_renal_expert(
    sodium: float = 140., chloride: float = 104., bicarbonate: float = 24., glucose: float = 100.,
    serum_creatinine: float = 1., urine_sodium: float = 0., urine_creatinine: float = 0.,
    lactate: float = 1., serum_ketones_positive: bool = False, polyuria_polydipsia: bool = False,
    kussmaul_respirations: bool = False, diarrhea: bool = False, oliguria: bool = False,
    orthostatic_hypotension: bool = False, muddy_brown_casts: bool = False,
    nephrotoxin_exposure: bool = False, hydronephrosis_or_retention: bool = False,
    hypotension: bool = False,
) -> dict[str, Any]:
    calcs: dict[str, dict[str, Any]] = dict(
        anion_gap = dict(sodium = sodium, chloride = chloride, bicarbonate = bicarbonate),
        sodium_correction = dict(sodium = sodium, glucose = glucose),
    )
    if urine_sodium > 0 and urine_creatinine > 0:
        calcs['fena'] = dict(
            serum_sodium = sodium, serum_creatinine = serum_creatinine,
            urine_sodium = urine_sodium, urine_creatinine = urine_creatinine,
        )

    flags = dict(
        serum_ketones_positive = serum_ketones_positive, polyuria_polydipsia = polyuria_polydipsia,
        kussmaul_respirations = kussmaul_respirations, diarrhea = diarrhea, oliguria = oliguria,
        orthostatic_hypotension = orthostatic_hypotension, muddy_brown_casts = muddy_brown_casts,
        nephrotoxin_exposure = nephrotoxin_exposure,
        hydronephrosis_or_retention = hydronephrosis_or_retention, hypotension = hypotension,
    )
    absent_keys = ('serum_ketones_positive', 'muddy_brown_casts', 'hydronephrosis_or_retention')

    out = get_engine('abr').run(
        calculators = calcs,
        present = [key for key, val in flags.items() if val],
        absent = [key for key in absent_keys if not flags[key]],
        measurements = dict(
            bicarbonate = float(bicarbonate), glucose = float(glucose),
            serum_creatinine = float(serum_creatinine), lactate = float(lactate),
        ),
    )

    calc_out = out['calculators']
    hyp_out = out['hypotheses']
    reactive_out = out['reactive']
    concluded = [hyp['hypothesis_id'] for hyp in hyp_out['concluded_hypotheses']]
    derived = {finding['finding_id'] for finding in hyp_out['derived_findings']}

    if 'high_anion_gap_acidosis' in derived:
        acid_base_status = 'High Anion Gap Metabolic Acidosis'
    elif 'normal_anion_gap_acidosis' in derived:
        acid_base_status = 'Normal Anion Gap Metabolic Acidosis'
    else:
        acid_base_status = 'Normal Acid-Base'

    if 'postrenal_obstructive_aki' in concluded:
        aki_etiology = 'Postrenal Obstructive AKI'
    elif 'intrinsic_renal_aki' in concluded:
        aki_etiology = 'Intrinsic Renal AKI (ATN)'
    elif 'prerenal_aki' in concluded:
        aki_etiology = 'Prerenal AKI'
    else:
        aki_etiology = 'No AKI'

    result: dict[str, Any] = dict(
        concluded_diagnoses = concluded,
        acid_base_status = acid_base_status,
        aki_etiology = aki_etiology,
        anion_gap = round(float(calc_out['anion_gap']['score']), 2),
        corrected_sodium = round(float(calc_out['sodium_correction']['score']), 2),
        management = extract_prefix(reactive_out['derived_facts'], 'mgmt:'),
        fired_rules = len(hyp_out['fired_rules']) + len(reactive_out['active_rules']),
    )
    if 'fena' in calc_out:
        result['fena'] = round(float(calc_out['fena']['score']), 3)
    return result

def cardiopulm_vte_expert(
    age: int = 55, female_sex: bool = False, heart_rate: float = 80., acute_dyspnea: bool = False,
    pleuritic_chest_pain: bool = False, hypoxia: bool = False, hemoptysis: bool = False,
    clinical_signs_dvt: bool = False, alt_diagnosis_less_likely: bool = False,
    immobilization_or_surgery: bool = False, previous_dvt_or_pe: bool = False,
    active_malignancy: bool = False, unilateral_leg_swelling: bool = False,
    calf_tenderness: bool = False, irregularly_irregular_pulse: bool = False,
    congestive_heart_failure: bool = False, hypertension: bool = False, diabetes: bool = False,
    stroke_or_tia: bool = False, vascular_disease: bool = False,
    st_elevation_or_troponin: bool = False, crushing_chest_pain: bool = False,
    bilateral_crackles_and_elevated_bnp: bool = False, active_bleeding: bool = False,
    platelets_k: float = 220.,
) -> dict[str, Any]:
    calcs = dict(
        wells_criteria_pe = dict(
            clinical_signs_dvt = clinical_signs_dvt or (unilateral_leg_swelling and calf_tenderness),
            alt_diagnosis_less_likely = alt_diagnosis_less_likely, heart_rate_over_100 = heart_rate > 100.,
            immobilization_or_surgery = immobilization_or_surgery, previous_dvt_or_pe = previous_dvt_or_pe,
            hemoptysis = hemoptysis, active_malignancy = active_malignancy,
        ),
        wells_criteria_dvt = dict(
            active_cancer = active_malignancy, bedridden_or_surgery = immobilization_or_surgery,
            calf_swelling_gt_3cm = unilateral_leg_swelling, entire_leg_swollen = unilateral_leg_swelling,
            localized_tenderness = calf_tenderness, previous_dvt = previous_dvt_or_pe,
        ),
        chads2_vasc = dict(
            congestive_heart_failure = congestive_heart_failure, hypertension = hypertension,
            age_75_or_older = age >= 75, diabetes = diabetes, stroke_or_tia = stroke_or_tia,
            vascular_disease = vascular_disease, age_65_to_74 = 65 <= age < 75, female_sex = female_sex,
        ),
    )
    finding_flags = dict(
        acute_dyspnea = acute_dyspnea, pleuritic_chest_pain = pleuritic_chest_pain, hypoxia = hypoxia,
        hemoptysis = hemoptysis, unilateral_leg_swelling = unilateral_leg_swelling,
        calf_tenderness = calf_tenderness, active_malignancy = active_malignancy,
        irregularly_irregular_pulse = irregularly_irregular_pulse,
        st_elevation_or_troponin = st_elevation_or_troponin, crushing_chest_pain = crushing_chest_pain,
        bilateral_crackles_and_elevated_bnp = bilateral_crackles_and_elevated_bnp,
    )

    out = get_engine('cv').run(
        calculators = calcs,
        present = [key for key, val in finding_flags.items() if val],
        measurements = dict(
            heart_rate = float(heart_rate), platelets_k = float(platelets_k),
            female_sex_offset = 1. if female_sex else 0.,
        ),
        reactive_facts = ['active_bleeding'] if active_bleeding else None,
    )

    calc_out = out['calculators']
    hyp_out = out['hypotheses']
    reactive_out = out['reactive']
    anticoag = extract_prefix(reactive_out['derived_facts'], 'anticoag:')

    return dict(
        concluded_diagnoses = [hyp['hypothesis_id'] for hyp in hyp_out['concluded_hypotheses']],
        anticoagulation_decision = anticoag[0] if anticoag else 'no_anticoagulation_indicated',
        wells_pe_score = round(float(calc_out['wells_criteria_pe']['score']), 2),
        wells_dvt_score = round(float(calc_out['wells_criteria_dvt']['score']), 2),
        chads2_vasc_score = int(round(float(calc_out['chads2_vasc']['score']))),
        alerts = reactive_out['alerts'],
        fired_rules = len(hyp_out['fired_rules']) + len(reactive_out['active_rules']),
    )

def hepato_onco_rheum_expert(
    age: int = 55, ast: float = 0., alt: float = 0., platelets_k: float = 0., calcium: float = 0.,
    albumin: float = 4., pth_elevated: bool = False, active_malignancy: bool = False,
    altered_mental_status: bool = False, constipation: bool = False, ascites: bool = False,
    jaundice: bool = False, spider_angiomata: bool = False, symmetric_polyarthritis: bool = False,
    morning_stiffness: bool = False, tender_joints: int = 0, swollen_joints: int = 0,
    esr: float = 0., global_health: float = 0., active_infection: bool = False,
) -> dict[str, Any]:
    calcs: dict[str, dict[str, Any]] = {}
    if ast > 0 and alt > 0 and platelets_k > 0:
        calcs['fib4'] = dict(age = age, ast = ast, alt = alt, platelets = platelets_k, platelets_unit = '10^9/L')
    if calcium > 0:
        calcs['calcium_correction'] = dict(calcium = calcium, albumin = albumin)
    if esr > 0:
        calcs['das28_esr'] = dict(
            tender_count = tender_joints, swollen_count = swollen_joints,
            esr = esr, global_health = global_health,
        )

    flags = dict(
        active_malignancy = active_malignancy, pth_elevated = pth_elevated,
        altered_mental_status = altered_mental_status, constipation = constipation,
        ascites = ascites, jaundice = jaundice, spider_angiomata = spider_angiomata,
        symmetric_polyarthritis = symmetric_polyarthritis, morning_stiffness = morning_stiffness,
    )

    out = get_engine('hor').run(
        calculators = calcs or None,
        present = [key for key, val in flags.items() if val],
        absent = [key for key in ('pth_elevated', 'active_malignancy') if not flags[key]],
        reactive_facts = ['active_infection'] if active_infection else None,
    )

    calc_out = out['calculators']
    hyp_out = out['hypotheses']
    reactive_out = out['reactive']
    result: dict[str, Any] = dict(
        concluded_diagnoses = [hyp['hypothesis_id'] for hyp in hyp_out['concluded_hypotheses']],
        management = extract_prefix(reactive_out['derived_facts'], 'mgmt:'),
        alerts = reactive_out['alerts'],
        fired_rules = len(hyp_out['fired_rules']) + len(reactive_out['active_rules']),
    )

    score_fields = (
        ('fib4', 'fib4_score'),
        ('calcium_correction', 'corrected_calcium'),
        ('das28_esr', 'das28_score'),
    )
    for calc_key, out_key in score_fields:
        if calc_key in calc_out:
            result[out_key] = round(float(calc_out[calc_key]['score']), 2)
    return result

PREPOPULATED_EXPERT_CALCULATORS = dict(
    antimicrobial_expert = antimicrobial_expert,
    acid_base_renal_expert = acid_base_renal_expert,
    cardiopulm_vte_expert = cardiopulm_vte_expert,
    hepato_onco_rheum_expert = hepato_onco_rheum_expert,
)

# synthetic expert-tool training dataset

@dataclass
class ExpertExample:
    example_id: str
    split: str
    archetype: str
    tool_name: str
    patient_note: str
    question: str
    arguments: dict[str, Any]
    expected_result: dict[str, Any]
    required_labels: tuple[str, ...] = field(default_factory = tuple)
    primary_numeric_key: str | None = None
    primary_numeric_val: float | None = None

    def prompt(self) -> str:
        return f'Patient Note:\n{self.patient_note}\n\nQuestion:\n{self.question}'

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out['required_labels'] = list(self.required_labels)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'ExpertExample':
        kwargs = dict(d)
        kwargs['required_labels'] = tuple(d.get('required_labels', ()))
        return cls(**kwargs)

SPLIT_STYLES = dict(
    train = dict(
        headers = ('ED Admission Note:', 'Inpatient Medicine HPI:', 'ICU Morning Progress Note:'),
        distractors = (
            'Past surgical history notable for remote appendectomy; home medications include atorvastatin 20 mg daily.',
            'Baseline CBC shows hemoglobin 12.6 g/dL and potassium 4.1 mEq/L; family history is noncontributory.',
            'Patient lives independently, is a former smoker (quit 12 years ago), and reports good medication adherence.',
            'Review of systems is negative for rash, vision changes, or recent international travel.',
        ),
        abx_questions = (
            'Determine the suspected organism, exact certainty factor, sepsis severity, and allergy-safe empiric antimicrobial therapy.',
            'Consult the infectious disease expert system to report the primary pathogen, certainty factor, severity, and recommended antibiotic.',
        ),
        abr_questions = (
            'Determine all concluded acid-base and renal diagnoses, acid-base status, AKI etiology, and management flags.',
            'Evaluate the electrolyte, acid-base, and renal findings and report all concluded diagnoses and management steps.',
        ),
        cv_questions = (
            'Determine all concluded cardiopulmonary/VTE diagnoses and the exact anticoagulation decision.',
            'Evaluate thromboembolic, cardiac, and bleeding risks and report the concluded diagnoses and anticoagulation decision.',
        ),
        hor_questions = (
            'Determine all concluded hepatic, calcium/oncology, or rheumatologic diagnoses and the management decision.',
            'Evaluate the liver, calcium, and joint findings and report all concluded diagnoses and management plan.',
        ),
    ),
    val = dict(
        headers = ('Hospitalist Transfer Summary:', 'Night-Float Cross-Cover Assessment:'),
        distractors = (
            'Additional labs: magnesium 2.0 mg/dL, phosphorus 3.4 mg/dL; remote cholecystectomy 9 years ago.',
            'Social history: retired teacher, drinks occasional tea, no illicit substance use.',
        ),
        abx_questions = ('Provide the expert-system organism identification, certainty factor, severity class, and empiric antibiotic choice.',),
        abr_questions = ('Report the concluded acid-base and AKI diagnoses, acid-base status, AKI etiology, and recommended management.',),
        cv_questions = ('Report all concluded VTE/cardiac diagnoses and whether anticoagulation should be initiated, held, or is not indicated.',),
        hor_questions = ('Report the concluded hepatology/oncology/rheumatology diagnoses and exact management recommendation.',),
    ),
    test = dict(
        headers = ('Subspecialty Consult Note:', 'Rapid-Response Bedside Handoff:'),
        distractors = (
            'Background: mild osteoarthritis and well-controlled GERD on famotidine; serum magnesium 1.9 mg/dL.',
            'Routine telemetry shows no high-grade AV block; patient had cataract extraction 4 years ago.',
            'Supplemental history: lives with spouse, fully vaccinated, no recent sick contacts.',
        ),
        abx_questions = ('Use the appropriate clinical expert system to identify the primary pathogen, its exact certainty factor, clinical severity, and safe empiric antimicrobial.',),
        abr_questions = ('Use the appropriate clinical expert system to list all concluded acid-base and renal diagnoses, the acid-base status, AKI etiology, and management.',),
        cv_questions = ('Use the appropriate clinical expert system to list all concluded cardiopulmonary/VTE diagnoses and the exact anticoagulation decision.',),
        hor_questions = ('Use the appropriate clinical expert system to list all concluded hepatology, hypercalcemia, or rheumatology diagnoses and management.',),
    ),
)

def _randf(rng: random.Random, lo: float, hi: float, digits: int = 1) -> float:
    return round(rng.uniform(lo, hi), digits)

def _pick_sex(rng: random.Random) -> tuple[bool, str]:
    is_female = rng.choice((True, False))
    return is_female, rng.choice(('woman', 'female') if is_female else ('man', 'male'))

def _pick_style(rng: random.Random, split: str, question_key: str) -> tuple[str, str, str]:
    style = SPLIT_STYLES[split]
    return rng.choice(style['headers']), rng.choice(style['distractors']), rng.choice(style[question_key])

def _extract_example_labels(
    tool_name: str,
    result: dict[str, Any],
) -> tuple[tuple[str, ...], str | None, float | None]:
    if tool_name == 'antimicrobial_expert':
        labels = (result['primary_organism'], result['severity'], result['recommended_therapy'])
        return labels, 'primary_cf', float(result['primary_cf'])
    if tool_name == 'acid_base_renal_expert':
        labels = tuple(result['concluded_diagnoses']) + (result['acid_base_status'], result['aki_etiology'])
        return labels, 'anion_gap', float(result['anion_gap'])
    if tool_name == 'cardiopulm_vte_expert':
        labels = tuple(result['concluded_diagnoses']) + (result['anticoagulation_decision'],)
        return labels, 'wells_pe_score', float(result['wells_pe_score'])

    labels = tuple(result['concluded_diagnoses']) + tuple(result['management'])
    for key in ('corrected_calcium', 'fib4_score', 'das28_score'):
        if key in result:
            return labels, key, float(result[key])
    return labels, None, None

def _make_example(
    idx: int, split: str, archetype: str, tool_name: str,
    note: str, question: str, args: dict[str, Any],
) -> ExpertExample:
    result = PREPOPULATED_EXPERT_CALCULATORS[tool_name](**args)
    labels, num_key, num_val = _extract_example_labels(tool_name, result)
    return ExpertExample(
        f'{split}_{tool_name}_{archetype}_{idx:04d}', split, archetype, tool_name,
        note, question, args, result, labels, num_key, num_val,
    )

def _abx_args(
    age: int, temp: float, hr: int, rr: int, sbp: int, wbc: float, lactate: float, **extra: Any,
) -> dict[str, Any]:
    return dict(
        age = age, temperature_c = temp, heart_rate = float(hr), resp_rate = float(rr),
        systolic_bp = float(sbp), wbc_k = wbc, lactate = lactate,
        culture_site = 'blood', blood_cultures_drawn = True, **extra,
    )

def _abr_args(
    na: int, cl: int, hco3: int, glucose: float, creatinine: float,
    urine_na: int | None = None, urine_cr: int | None = None, **extra: Any,
) -> dict[str, Any]:
    args: dict[str, Any] = dict(
        sodium = float(na), chloride = float(cl), bicarbonate = float(hco3),
        glucose = float(glucose), serum_creatinine = creatinine, **extra,
    )
    if exists(urine_na) and exists(urine_cr):
        args['urine_sodium'] = float(urine_na)
        args['urine_creatinine'] = float(urine_cr)
    return args

def _gen_antimicrobial_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = _pick_style(rng, split, 'abx_questions')
    _, sex = _pick_sex(rng)
    archetype = rng.choice((
        'pseudo_shock', 'pseudo_pen_allergy', 'bacteroides_abdom', 'bacteroides_metro_contra',
        'staph_catheter', 'staph_vanc_allergy', 'strep_pneumonia', 'entero_urosepsis',
    ))

    if archetype in ('pseudo_shock', 'pseudo_pen_allergy'):
        age = rng.randint(66, 82)
        temp = _randf(rng, 38.5, 39.8)
        hr = rng.randint(106, 128)
        rr = rng.randint(22, 30)
        shock = archetype == 'pseudo_shock' or rng.random() < 0.5
        sbp = rng.randint(76, 88) if shock else rng.randint(98, 118)
        wbc = _randf(rng, 13.5, 21.)
        lactate = _randf(rng, 2.4, 5.2) if shock else _randf(rng, 1.1, 1.8)
        creatinine = _randf(rng, 2.1, 3.4) if rng.random() < 0.5 else _randf(rng, 0.8, 1.3)
        pen_allergy = archetype == 'pseudo_pen_allergy'
        abx_ordered = rng.choice((True, False))
        na = rng.randint(136, 142)
        cl = rng.randint(98, 102)
        hco3 = rng.randint(14, 18)

        args = _abx_args(
            age, temp, hr, rr, sbp, wbc, lactate,
            creatinine_mg_dl = creatinine, sodium = float(na), chloride = float(cl), bicarbonate = float(hco3),
            culture_source = 'ventilator_pneumonia', gram = 'neg', morphology = 'rod', aerobicity = 'aerobic',
            immunosuppressed = True, icu_stay = True, penicillin_allergy = pen_allergy,
            empiric_antibiotics_ordered = abx_ordered,
        )
        allergy_text = (
            'Documented severe anaphylactic penicillin allergy.'
            if pen_allergy else 'No known drug allergies.'
        )
        abx_text = (
            'Paired blood cultures drawn and empiric IV antibiotics ordered.'
            if abx_ordered else 'Paired blood cultures drawn; empiric antibiotics NOT ordered yet.'
        )
        note = (
            f'{header} {age}-year-old immunosuppressed {sex} in ICU on ventilation with suspected '
            f'ventilator-associated pneumonia. Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. '
            f'Labs: WBC {wbc} x10^9/L, lactate {lactate} mmol/L, creatinine {creatinine} mg/dL, '
            f'Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L. Blood culture preliminary stain shows '
            f'aerobic Gram-negative rods. {allergy_text} {abx_text} {distractor}'
        )
    elif archetype in ('bacteroides_abdom', 'bacteroides_metro_contra'):
        age = rng.randint(45, 74)
        temp = _randf(rng, 38.4, 39.4)
        hr = rng.randint(98, 122)
        rr = rng.randint(21, 28)
        shock = rng.random() < 0.5
        sbp = rng.randint(78, 88) if shock else rng.randint(102, 124)
        wbc = _randf(rng, 13.2, 19.5)
        lactate = _randf(rng, 2.3, 4.4) if shock else _randf(rng, 1., 1.7)
        metro_contra = archetype == 'bacteroides_metro_contra'

        args = _abx_args(
            age, temp, hr, rr, sbp, wbc, lactate,
            culture_source = 'intra_abdominal', gram = 'neg', morphology = 'rod', aerobicity = 'anaerobic',
            metronidazole_contraindicated = metro_contra, empiric_antibiotics_ordered = False,
        )
        contra_text = (
            'Metronidazole is strictly contraindicated due to severe prior neurotoxicity.'
            if metro_contra else 'No antibiotic allergies or contraindications.'
        )
        note = (
            f'{header} {age}-year-old {sex} with perforated diverticulitis and intra-abdominal abscess. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. Labs: WBC {wbc} x10^9/L, '
            f'lactate {lactate} mmol/L, creatinine 1.0 mg/dL. Blood cultures grew anaerobic Gram-negative '
            f'rods. {contra_text} Blood cultures drawn; empiric antibiotics not yet ordered. {distractor}'
        )
    elif archetype in ('staph_catheter', 'staph_vanc_allergy'):
        age = rng.randint(42, 76)
        temp = _randf(rng, 38.5, 39.6)
        hr = rng.randint(96, 118)
        rr = rng.randint(18, 25)
        sbp = rng.randint(96, 122)
        wbc = _randf(rng, 13., 18.8)
        lactate = _randf(rng, 1.1, 1.9)
        vanc_allergy = archetype == 'staph_vanc_allergy'
        source = rng.choice(('line_associated', 'skin_soft_tissue'))
        has_catheter = source == 'line_associated'

        args = _abx_args(
            age, temp, hr, rr, sbp, wbc, lactate,
            culture_source = source, gram = 'pos', morphology = 'coccus', aerobicity = 'aerobic',
            growth_conformation = 'clumps', indwelling_catheter = has_catheter,
            vancomycin_allergy = vanc_allergy, empiric_antibiotics_ordered = True,
        )
        source_text = (
            'has a tunneled central venous catheter with exit-site erythema (line-associated source)'
            if has_catheter else 'has purulent lower-leg cellulitis (skin/soft-tissue source)'
        )
        allergy_text = (
            'History of severe vancomycin allergy (DRESS syndrome).'
            if vanc_allergy else 'No medication allergies.'
        )
        note = (
            f'{header} {age}-year-old {sex} who {source_text}. Vitals: T {temp} C, HR {hr} bpm, '
            f'RR {rr}/min, SBP {sbp} mmHg. Labs: WBC {wbc} x10^9/L, lactate {lactate} mmol/L, '
            f'creatinine 1.0 mg/dL. Blood cultures show aerobic Gram-positive cocci in clumps/clusters. '
            f'{allergy_text} Blood cultures drawn and empiric antimicrobial initiated. {distractor}'
        )
    elif archetype == 'strep_pneumonia':
        age = rng.randint(38, 63)
        temp = _randf(rng, 38.5, 39.5)
        hr = rng.randint(98, 116)
        rr = rng.randint(22, 28)
        sbp = rng.randint(102, 126)
        wbc = _randf(rng, 13.5, 19.2)
        lactate = _randf(rng, 1.1, 1.8)
        pen_allergy = rng.choice((True, False))
        conformation = rng.choice(('pairs', 'chains'))

        args = _abx_args(
            age, temp, hr, rr, sbp, wbc, lactate,
            culture_source = 'community_pneumonia', gram = 'pos', morphology = 'coccus',
            aerobicity = 'aerobic', growth_conformation = conformation,
            penicillin_allergy = pen_allergy, empiric_antibiotics_ordered = True,
        )
        allergy_text = (
            'Patient has a documented anaphylactic penicillin allergy.'
            if pen_allergy else 'No drug allergies.'
        )
        note = (
            f'{header} {age}-year-old {sex} admitted with lobar community-acquired pneumonia. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. Labs: WBC {wbc} x10^9/L, '
            f'lactate {lactate} mmol/L, creatinine 1.0 mg/dL. Blood culture smear reveals aerobic '
            f'Gram-positive cocci in {conformation}. {allergy_text} '
            f'Blood cultures obtained and empiric antibiotics ordered. {distractor}'
        )
    else:
        age = rng.randint(36, 62)
        temp = _randf(rng, 38.5, 39.4)
        hr = rng.randint(96, 118)
        rr = rng.randint(20, 26)
        sbp = rng.randint(98, 122)
        wbc = _randf(rng, 13.8, 19.)
        lactate = _randf(rng, 1.2, 1.9)
        source = rng.choice(('urinary', 'biliary'))
        pen_allergy = rng.choice((True, False))

        args = _abx_args(
            age, temp, hr, rr, sbp, wbc, lactate,
            culture_source = source, gram = 'neg', morphology = 'rod', aerobicity = 'aerobic',
            immunosuppressed = False, icu_stay = False, penicillin_allergy = pen_allergy,
            empiric_antibiotics_ordered = True,
        )
        source_text = (
            'acute pyelonephritis (urinary source)'
            if source == 'urinary' else 'acute ascending cholangitis (biliary source)'
        )
        allergy_text = (
            'Allergies: severe hives and wheezing with penicillin.'
            if pen_allergy else 'No known drug allergies.'
        )
        note = (
            f'{header} {age}-year-old immunocompetent {sex} on general floor (not ICU) with {source_text}. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. Labs: WBC {wbc} x10^9/L, '
            f'lactate {lactate} mmol/L, creatinine 1.0 mg/dL. Blood cultures show aerobic Gram-negative '
            f'rods. {allergy_text} Blood cultures drawn and empiric antibiotics ordered. {distractor}'
        )

    return _make_example(idx, split, archetype, 'antimicrobial_expert', note, question, args)

def _gen_acid_base_renal_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = _pick_style(rng, split, 'abr_questions')
    age = rng.randint(24, 78)
    _, sex = _pick_sex(rng)
    archetype = rng.choice((
        'dka_prerenal', 'dka_atn', 'lactic_prerenal', 'nagma_prerenal', 'nagma_postrenal', 'isolated_atn',
    ))

    if archetype == 'dka_prerenal':
        na = rng.randint(127, 134)
        cl = rng.randint(90, 96)
        hco3 = rng.randint(8, 13)
        glucose = rng.randint(390, 560)
        creatinine = _randf(rng, 2., 3.2)
        urine_na = rng.randint(6, 14)
        urine_cr = rng.randint(140, 220)
        args = _abr_args(
            na, cl, hco3, glucose, creatinine, urine_na, urine_cr,
            serum_ketones_positive = True, polyuria_polydipsia = True, kussmaul_respirations = True,
            oliguria = True, orthostatic_hypotension = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with T1DM presenting with polyuria, polydipsia, Kussmaul '
            f'respirations, orthostasis, and oliguria. Labs: Na {na}, Cl {cl}, HCO3 {hco3} mEq/L, '
            f'glucose {glucose} mg/dL, serum ketones strongly positive, Cr {creatinine} mg/dL, '
            f'urine Na {urine_na} mEq/L, urine Cr {urine_cr} mg/dL. '
            f'No muddy brown casts or urinary retention. {distractor}'
        )
    elif archetype == 'dka_atn':
        na = rng.randint(128, 136)
        cl = rng.randint(92, 98)
        hco3 = rng.randint(8, 13)
        glucose = rng.randint(380, 540)
        creatinine = _randf(rng, 2.8, 4.4)
        urine_na = rng.randint(52, 78)
        urine_cr = rng.randint(45, 75)
        args = _abr_args(
            na, cl, hco3, glucose, creatinine, urine_na, urine_cr,
            serum_ketones_positive = True, polyuria_polydipsia = True, kussmaul_respirations = True,
            oliguria = True, muddy_brown_casts = True, nephrotoxin_exposure = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with diabetes after IV contrast/NSAID (nephrotoxin) exposure '
            f'with polyuria, polydipsia, Kussmaul respirations, and oliguria. Labs: Na {na}, Cl {cl}, '
            f'HCO3 {hco3} mEq/L, glucose {glucose} mg/dL, serum ketones positive, Cr {creatinine} mg/dL, '
            f'urine Na {urine_na} mEq/L, urine Cr {urine_cr} mg/dL. '
            f'Abundant muddy brown granular casts; no hydronephrosis. {distractor}'
        )
    elif archetype == 'lactic_prerenal':
        na = rng.randint(136, 142)
        cl = rng.randint(98, 102)
        hco3 = rng.randint(11, 16)
        glucose = rng.randint(95, 140)
        lactate = _randf(rng, 4.2, 7.8)
        creatinine = _randf(rng, 2.1, 3.3)
        urine_na = rng.randint(7, 14)
        urine_cr = rng.randint(150, 230)
        args = _abr_args(
            na, cl, hco3, glucose, creatinine, urine_na, urine_cr,
            lactate = lactate, hypotension = True, oliguria = True, orthostatic_hypotension = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with hypotension, orthostasis, and oliguria from severe '
            f'volume depletion. Labs: Na {na}, Cl {cl}, HCO3 {hco3} mEq/L, glucose {glucose} mg/dL, '
            f'lactate {lactate} mmol/L, ketones negative, Cr {creatinine} mg/dL, urine Na {urine_na}, '
            f'urine Cr {urine_cr}. Bland sediment, no obstruction. {distractor}'
        )
    elif archetype == 'nagma_prerenal':
        na = rng.randint(136, 141)
        hco3 = rng.randint(12, 16)
        cl = na - hco3 - rng.randint(8, 11)
        creatinine = _randf(rng, 1.9, 3.)
        urine_na = rng.randint(6, 12)
        urine_cr = rng.randint(145, 210)
        args = _abr_args(
            na, cl, hco3, 104., creatinine, urine_na, urine_cr,
            diarrhea = True, oliguria = True, orthostatic_hypotension = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with 5d profuse watery diarrhea, orthostatic hypotension, '
            f'and oliguria. Labs: Na {na}, Cl {cl}, HCO3 {hco3} mEq/L, glucose 104 mg/dL, '
            f'lactate 1.1 mmol/L, ketones negative, Cr {creatinine} mg/dL, urine Na {urine_na}, '
            f'urine Cr {urine_cr}. No casts or hydronephrosis. {distractor}'
        )
    elif archetype == 'nagma_postrenal':
        na = rng.randint(136, 141)
        hco3 = rng.randint(13, 17)
        cl = na - hco3 - rng.randint(8, 11)
        creatinine = _randf(rng, 2.6, 4.5)
        args = _abr_args(
            na, cl, hco3, 108., creatinine,
            diarrhea = True, oliguria = True, hydronephrosis_or_retention = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with profuse diarrhea, oliguria, and suprapubic fullness. '
            f'Ultrasound confirms bilateral hydronephrosis and severe urinary retention (900 mL). '
            f'Labs: Na {na}, Cl {cl}, HCO3 {hco3} mEq/L, glucose 108 mg/dL, Cr {creatinine} mg/dL, '
            f'lactate 1.2 mmol/L. {distractor}'
        )
    else:
        na = rng.randint(137, 142)
        hco3 = rng.randint(22, 25)
        cl = na - hco3 - rng.randint(9, 11)
        creatinine = _randf(rng, 2.9, 4.8)
        urine_na = rng.randint(55, 85)
        urine_cr = rng.randint(42, 72)
        args = _abr_args(
            na, cl, hco3, 102., creatinine, urine_na, urine_cr,
            oliguria = True, muddy_brown_casts = True, nephrotoxin_exposure = True,
        )
        note = (
            f'{header} {age}-year-old {sex} after aminoglycoside (nephrotoxin exposure) with oliguria. '
            f'Labs: Na {na}, Cl {cl}, HCO3 {hco3} mEq/L, glucose 102 mg/dL, Cr {creatinine} mg/dL, '
            f'urine Na {urine_na}, urine Cr {urine_cr}. Classic muddy brown granular casts; '
            f'no hydronephrosis. {distractor}'
        )

    return _make_example(idx, split, archetype, 'acid_base_renal_expert', note, question, args)

def _gen_cardiopulm_vte_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = _pick_style(rng, split, 'cv_questions')
    is_female, sex = _pick_sex(rng)
    archetype = rng.choice((
        'dvt_pe_safe', 'dvt_pe_bleeding', 'afib_anticoag_safe',
        'afib_thrombocytopenia_hold', 'acs_stemi', 'adhf_and_afib',
    ))

    if archetype in ('dvt_pe_safe', 'dvt_pe_bleeding'):
        age = rng.randint(52, 76)
        hr = rng.randint(108, 132)
        active_bleed = archetype == 'dvt_pe_bleeding'
        args = dict(
            age = age, female_sex = is_female, heart_rate = float(hr), acute_dyspnea = True,
            pleuritic_chest_pain = True, hypoxia = True, hemoptysis = True, clinical_signs_dvt = True,
            alt_diagnosis_less_likely = True, active_malignancy = True, unilateral_leg_swelling = True,
            calf_tenderness = True, active_bleeding = active_bleed, platelets_k = 210.,
        )
        bleed_text = (
            'Active major GI bleeding (melena/hematemesis).'
            if active_bleed else 'No active bleeding; platelets 210 x10^9/L.'
        )
        note = (
            f'{header} {age}-year-old {sex} with active malignancy presenting with sudden acute dyspnea, '
            f'pleuritic chest pain, hemoptysis, hypoxia (SpO2 87%), HR {hr} bpm. Unilateral right leg '
            f'swelling (>3 cm) with deep calf tenderness (clinical signs of DVT); alternative diagnosis '
            f'less likely than PE. {bleed_text} {distractor}'
        )
    elif archetype in ('afib_anticoag_safe', 'afib_thrombocytopenia_hold'):
        age = rng.randint(75, 86)
        hr = rng.randint(104, 126)
        platelets = float(
            rng.randint(22, 42) if archetype == 'afib_thrombocytopenia_hold' else rng.randint(180, 290)
        )
        args = dict(
            age = age, female_sex = is_female, heart_rate = float(hr), irregularly_irregular_pulse = True,
            hypertension = True, diabetes = True, stroke_or_tia = True,
            platelets_k = platelets, active_bleeding = False,
        )
        note = (
            f'{header} {age}-year-old {sex} with hypertension, diabetes, prior ischemic stroke presenting '
            f'with palpitations. Irregularly irregular pulse at HR {hr} bpm (AFib), clear lungs, '
            f'no leg swelling. Platelets {int(platelets)} x10^9/L; no active bleeding. {distractor}'
        )
    elif archetype == 'acs_stemi':
        age = rng.randint(54, 72)
        hr = rng.randint(76, 96)
        args = dict(
            age = age, female_sex = is_female, heart_rate = float(hr), acute_dyspnea = True,
            crushing_chest_pain = True, st_elevation_or_troponin = True,
            hypertension = True, platelets_k = 240.,
        )
        note = (
            f'{header} {age}-year-old {sex} with hypertension presenting with crushing substernal chest '
            f'pain radiating to left arm and acute dyspnea. Regular HR {hr} bpm, clear lungs, no DVT '
            f'signs. ECG shows anterior ST-elevation and elevated troponin. Platelets 240 x10^9/L; '
            f'no active bleeding. {distractor}'
        )
    else:
        age = rng.randint(75, 84)
        hr = rng.randint(106, 124)
        active_bleed = rng.choice((True, False))
        args = dict(
            age = age, female_sex = is_female, heart_rate = float(hr), acute_dyspnea = True, hypoxia = True,
            irregularly_irregular_pulse = True, congestive_heart_failure = True, hypertension = True,
            diabetes = True, bilateral_crackles_and_elevated_bnp = True,
            active_bleeding = active_bleed, platelets_k = 205.,
        )
        bleed_text = (
            'Active major upper GI hemorrhage.'
            if active_bleed else 'No active bleeding; platelets 205 x10^9/L.'
        )
        note = (
            f'{header} {age}-year-old {sex} with CHF, hypertension, diabetes presenting with acute '
            f'dyspnea and hypoxia (SpO2 88%). Irregularly irregular HR {hr} bpm (AFib), bilateral '
            f'crackles, BNP 1850 pg/mL, no DVT signs. {bleed_text} {distractor}'
        )

    return _make_example(idx, split, archetype, 'cardiopulm_vte_expert', note, question, args)

def _gen_hepato_onco_rheum_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = _pick_style(rng, split, 'hor_questions')
    _, sex = _pick_sex(rng)
    archetype = rng.choice((
        'masked_hyperca_malignancy', 'primary_hyperpth', 'cirrhosis_fib4',
        'ra_flare_safe', 'ra_flare_infected', 'cirrhosis_plus_malignancy_hyperca',
    ))

    if archetype == 'masked_hyperca_malignancy':
        age = rng.randint(58, 78)
        albumin = _randf(rng, 1.8, 2.5)
        calcium = _randf(rng, 9.8, 10.4)
        args = dict(
            age = age, calcium = calcium, albumin = albumin, active_malignancy = True,
            pth_elevated = False, altered_mental_status = True, constipation = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with active metastatic SCC presenting with confusion '
            f'(altered mental status) and severe constipation. Total Ca {calcium} mg/dL, '
            f'albumin {albumin} g/dL, PTH suppressed. No ascites, jaundice, or joint swelling. {distractor}'
        )
    elif archetype == 'primary_hyperpth':
        age = rng.randint(48, 72)
        albumin = _randf(rng, 3.9, 4.3)
        calcium = _randf(rng, 11.4, 12.6)
        args = dict(
            age = age, calcium = calcium, albumin = albumin, active_malignancy = False,
            pth_elevated = True, constipation = True,
        )
        note = (
            f'{header} {age}-year-old {sex} without malignancy presenting with constipation and '
            f'nephrolithiasis. Ca {calcium} mg/dL, albumin {albumin} g/dL, intact PTH markedly elevated. '
            f'No liver stigmata or arthritis. {distractor}'
        )
    elif archetype == 'cirrhosis_fib4':
        age = rng.randint(54, 74)
        ast = float(rng.randint(92, 160))
        alt = float(rng.randint(45, 78))
        platelets = float(rng.randint(62, 105))
        args = dict(
            age = age, ast = ast, alt = alt, platelets_k = platelets,
            ascites = True, jaundice = True, spider_angiomata = True,
        )
        note = (
            f'{header} {age}-year-old {sex} presenting with ascites, jaundice, and spider angiomata. '
            f'AST {int(ast)} U/L, ALT {int(alt)} U/L, platelets {int(platelets)} x10^9/L. '
            f'No malignancy or arthritis. {distractor}'
        )
    elif archetype in ('ra_flare_safe', 'ra_flare_infected'):
        age = rng.randint(36, 66)
        tender_joints = rng.randint(9, 16)
        swollen_joints = rng.randint(5, 11)
        esr = float(rng.randint(38, 74))
        global_health = float(rng.randint(55, 85))
        active_infection = archetype == 'ra_flare_infected'
        args = dict(
            age = age, symmetric_polyarthritis = True, morning_stiffness = True,
            tender_joints = tender_joints, swollen_joints = swollen_joints, esr = esr,
            global_health = global_health, active_infection = active_infection,
        )
        infection_text = 'Active bacterial cellulitis with fever.' if active_infection else 'No active infection.'
        note = (
            f'{header} {age}-year-old {sex} with RA presenting with symmetric polyarthritis and 2h '
            f'morning stiffness. {tender_joints} tender joints, {swollen_joints} swollen joints, '
            f'ESR {int(esr)} mm/hr, global health {int(global_health)}/100. {infection_text} {distractor}'
        )
    else:
        age = rng.randint(60, 76)
        ast = float(rng.randint(100, 150))
        alt = float(rng.randint(48, 72))
        platelets = float(rng.randint(68, 98))
        albumin = _randf(rng, 2., 2.4)
        calcium = _randf(rng, 9.9, 10.4)
        args = dict(
            age = age, ast = ast, alt = alt, platelets_k = platelets, calcium = calcium, albumin = albumin,
            active_malignancy = True, pth_elevated = False, altered_mental_status = True, constipation = True,
            ascites = True, jaundice = True, spider_angiomata = True,
        )
        note = (
            f'{header} {age}-year-old {sex} with HCC (active malignancy) presenting with ascites, '
            f'jaundice, spider angiomata, confusion, and constipation. AST {int(ast)}, ALT {int(alt)}, '
            f'platelets {int(platelets)} x10^9/L, Ca {calcium} mg/dL, albumin {albumin} g/dL, '
            f'PTH suppressed. {distractor}'
        )

    return _make_example(idx, split, archetype, 'hepato_onco_rheum_expert', note, question, args)

_TOOL_GENERATORS = dict(
    antimicrobial_expert = _gen_antimicrobial_case,
    acid_base_renal_expert = _gen_acid_base_renal_case,
    cardiopulm_vte_expert = _gen_cardiopulm_vte_case,
    hepato_onco_rheum_expert = _gen_hepato_onco_rheum_case,
)

def build_expert_dataset(
    *,
    train_per_tool: int = 40, val_per_tool: int = 8, test_per_tool: int = 12,
    seed: int = 42, val_seed_offset: int = 10_000, test_seed_offset: int = 20_000,
) -> tuple[list[ExpertExample], list[ExpertExample], list[ExpertExample]]:
    splits: dict[str, list[ExpertExample]] = dict(train = [], val = [], test = [])
    split_configs = (
        ('train', train_per_tool, seed),
        ('val', val_per_tool, seed + val_seed_offset),
        ('test', test_per_tool, seed + test_seed_offset),
    )

    for split, count, split_seed in split_configs:
        rng = random.Random(split_seed)
        idx = 0
        for tool in sorted(PREPOPULATED_EXPERT_CALCULATORS):
            for _ in range(count):
                splits[split].append(_TOOL_GENERATORS[tool](rng, split, idx))
                idx += 1
        rng.shuffle(splits[split])

    return splits['train'], splits['val'], splits['test']

def save_expert_dataset(examples: list[ExpertExample], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    payload = '\n'.join(json.dumps(ex.to_dict()) for ex in examples) + ('\n' if examples else '')
    out_path.write_text(payload, encoding = 'utf-8')

def load_expert_dataset(path: str | Path) -> list[ExpertExample]:
    raw_lines = Path(path).read_text(encoding = 'utf-8').splitlines()
    return [ExpertExample.from_dict(json.loads(line)) for line in raw_lines if line.strip()]

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description = 'Build or update the MED-RT + MeSH + DDInter 2.0 public contraindications KB.'
    )
    parser.add_argument('--source', type = str, default = None)
    parser.add_argument('--mesh-trees', type = str, default = None)
    parser.add_argument('--ddinter-dir', type = str, default = None)
    parser.add_argument('--no-mesh', action = 'store_true')
    parser.add_argument('--no-ddinter', action = 'store_true')
    parser.add_argument('--output', type = str, default = str(DEFAULT_CONTRAINDICATIONS_KB_PATH))
    parser.add_argument('--url', type = str, default = MEDRT_XML_ZIP_URL)
    cli_args = parser.parse_args()

    kb = build_and_save_medrt_kb(
        output_path = cli_args.output,
        source_path = cli_args.source,
        mesh_trees_path = cli_args.mesh_trees,
        ddinter_dir = cli_args.ddinter_dir,
        include_mesh_hierarchy = not cli_args.no_mesh,
        include_ddinter_major = not cli_args.no_ddinter,
        url = cli_args.url,
    )
    stats = (kb.get('provenance') or {}).get('stats')
    print(f"Saved contraindications KB ({kb.get('version')}) to {cli_args.output}\nStats: {stats}")
