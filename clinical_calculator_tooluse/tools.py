import inspect
import json
import math
import re
import time
from dataclasses import dataclass, field
from types import UnionType
from typing import Any, Callable, Iterable, Sequence, Union, get_args, get_origin, get_type_hints

import torch

from clinical_calculator_tooluse.calculators import (
    DVT_WEIGHTS,
    PE_WEIGHTS,
    aa_gradient,
    acr_tirads,
    ajcc8_oropharynx_stage,
    alt70_cellulitis,
    alvarado_score,
    anion_gap,
    ardsnet_tidal_volume,
    areds_amd_score,
    bedside_schwartz_egfr,
    bisap_score,
    bode_index,
    calcium_correction,
    cdai,
    centor_mcisaac,
    chads2_vasc,
    child_pugh,
    ckd_epi_cr_cysc_egfr,
    ckd_epi_egfr,
    cockcroft_gault,
    curb65,
    das28_crp,
    das28_esr,
    duke_iscvid_2023,
    easi,
    epworth_sleepiness,
    fena,
    fib4,
    glasgow_blatchford,
    harvey_bradshaw_index,
    house_brackmann,
    hydroxychloroquine_toxicity_risk,
    ihs4,
    kdigo_aki_stage,
    kfre,
    lights_criteria,
    lille_model,
    lrinec_score,
    maddrey_df,
    mascc_febrile_neutropenia,
    meld_3_0,
    ocular_trauma_score,
    ohts_poag_risk,
    osdi_score,
    pasi,
    phoenix_sepsis_score,
    pitt_bacteremia_score,
    pure_tone_average,
    qsofa,
    r_factor_dili,
    regiscar_dress,
    rockall_score,
    roper_hall_chemical_burn,
    saag,
    salt_alopecia,
    scorad,
    scorten,
    snot_22,
    sodium_correction,
    sofa_score,
    stop_bang,
    to_10e9_platelets,
    to_g_dl_albumin,
    to_meq_l,
    to_mg_dl_calcium,
    to_mg_dl_creatinine,
    to_mg_dl_glucose,
    vancomycin_auc_pk,
    visual_acuity_convert,
    wells_criteria_dvt,
    wells_criteria_pe,
    westley_croup_score,
)
from clinical_calculator_tooluse.pulm_kb import gli_spirometry
from clinical_calculator_tooluse.expert_clinical import (
    acid_base_renal_expert,
    antimicrobial_expert,
    cardiopulm_vte_expert,
    hepato_onco_rheum_expert,
)

# constants

THINK_CLOSE = '</think>'
TOOL_CALL_OPEN = '<tool_call>'
TOOL_CALL_CLOSE = '</tool_call>'
TOOL_RESP_OPEN = '<tool_response>'
TOOL_RESP_CLOSE = '</tool_response>'

EARLY_EXIT_TOOL_BRIDGE = '\nTime is limited, stop thinking and call the calculator tool now.\n</think>\n'

JSON_TYPES = dict(
    bool = 'boolean',
    int = 'integer',
    float = 'number',
    str = 'string',
    list = 'array',
    dict = 'object',
)

RESULT_LABEL_KEYS = (
    'two_tier_risk',
    'three_tier_risk',
    'recommendation',
    'disease_activity',
    'risk',
    'interpretation',
    'classification',
)

SYSTEM_PROMPT = (
    'You are a clinical calculator assistant. '
    'Extract initial admission values prior to treatment from the patient note, '
    'think concisely if needed, and always call the matching calculator tool rather than computing scores manually. '
    'After receiving the tool response, report the exact score and all returned risk or interpretation labels '
    '(for Wells criteria, include both two-tier and three-tier risk labels verbatim).'
)

EXPERT_CALCULATOR_SYSTEM_PROMPT = (
    'You are a clinical reasoning assistant equipped with prepopulated Nim symbolic expert systems '
    'that serve as deterministic clinical calculators. '
    'Read the patient note carefully, extract all relevant clinical findings, vitals, labs, culture results, '
    'allergies, and contraindications, and ALWAYS call the single best matching expert system tool '
    'instead of guessing diagnoses, certainty factors, or therapies manually. '
    'After receiving the tool response, concisely report EVERY returned symbolic conclusion verbatim '
    '(including exact organism, certainty factor, severity, recommended therapy, concluded diagnoses, '
    'anticoagulation/management decisions, and acid-base/AKI labels). '
    'When calling multi-KB expert tools, pass therapy_query with include_trace=true to obtain succinct backward-chaining proof traces.'
)

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def default_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'

    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'

    return 'cpu'

def clean_score(val: float | int) -> float | int:
    fval = float(val)
    return int(round(fval)) if abs(fval - round(fval)) < 1e-9 else round(fval, 5)

def coerce_value(val: Any, typ: str, key: str) -> Any:
    if typ == 'bool':
        if isinstance(val, str):
            text = val.strip().lower()
            if text in {'true', '1', 'yes', 'y', 'present', 'positive'}:
                return True
            if text in {'false', '0', 'no', 'n', 'absent', 'negative', 'none', ''}:
                return False
        return bool(val)

    if typ == 'str':
        return str(val).strip()

    if typ == 'list':
        if isinstance(val, str):
            parsed = json.loads(val)
            if not isinstance(parsed, list):
                raise ValueError(f'expected list for {key}')
            return parsed
        if isinstance(val, (list, tuple)):
            return list(val)
        raise ValueError(f'expected list for {key}')

    if typ == 'dict':
        if isinstance(val, str):
            parsed = json.loads(val)
            if not isinstance(parsed, dict):
                raise ValueError(f'expected dict for {key}')
            return parsed
        if isinstance(val, dict):
            return val
        raise ValueError(f'expected dict for {key}')

    if isinstance(val, bool):
        raise ValueError(f'expected numeric for {key}, got bool')

    if isinstance(val, (int, float)):
        num = float(val)
    elif isinstance(val, str):
        match = re.search(r'-?\d+(?:,\d{3})*(?:\.\d+)?', val.strip())
        if not exists(match):
            raise ValueError(f'cannot parse {key}: {val!r}')
        num = float(match.group(0).replace(',', ''))
    else:
        raise ValueError(f'unsupported type for {key}')

    if not math.isfinite(num):
        raise ValueError(f'non-finite value for {key}')

    return int(round(num)) if typ == 'int' else num

# tool registry

@dataclass(frozen = True)
class ToolSpec:
    name: str
    label: str
    fn: Callable[..., Any]
    params: dict[str, tuple[str, Any]]
    unit: str = ''
    enums: dict[str, tuple[str, ...]] = field(default_factory = dict)
    required: tuple[str, ...] = field(default_factory = tuple)
    hidden: tuple[str, ...] = field(default_factory = tuple)
    description: str = ''
    param_descriptions: dict[str, str] = field(default_factory = dict)
    item_types: dict[str, str] = field(default_factory = dict)

    @classmethod
    def from_fn(
        cls,
        fn,
        label,
        *,
        name = None,
        unit = '',
        bool_keys = None,
        enums = None,
        extra_required = (),
        hidden = (),
        description = '',
        param_descriptions = None,
        item_types = None
    ):
        if exists(bool_keys):
            params = {k: ('bool', False) for k in bool_keys}
            required = []
        else:
            hints = get_type_hints(fn)
            params = {}
            required = []

            for param_name, param in inspect.signature(fn).parameters.items():
                has_default = param.default is not inspect.Parameter.empty
                typ = hints.get(param_name, type(param.default) if has_default else float)
                origin = get_origin(typ)
                if origin in (Union, UnionType):
                    non_none = [t for t in get_args(typ) if t is not type(None)]
                    typ = non_none[0] if non_none else float
                    origin = get_origin(typ)

                if origin in (list, tuple):
                    type_name = 'list'
                elif origin is dict:
                    type_name = 'dict'
                elif isinstance(typ, type) and typ.__name__ in JSON_TYPES:
                    type_name = typ.__name__
                else:
                    type_name = 'float'
                default_val = param.default if has_default else None

                params[param_name] = (type_name, default_val)
                if not has_default:
                    required.append(param_name)

        for key in extra_required:
            if key not in required:
                required.append(key)

        return cls(
            name = default(name, fn.__name__),
            label = label,
            fn = fn,
            params = params,
            unit = unit,
            enums = default(enums, {}),
            required = tuple(required),
            hidden = hidden,
            description = description,
            param_descriptions = default(param_descriptions, {}),
            item_types = default(item_types, {})
        )

    def to_openai_schema(self) -> dict[str, Any]:
        properties = {}

        for name, (typ, _) in self.params.items():
            if name in self.hidden:
                continue

            prop: dict[str, Any] = dict(type = JSON_TYPES[typ])
            if name in self.item_types:
                prop['items'] = dict(type = self.item_types[name])
            if name in self.enums:
                prop['enum'] = list(self.enums[name])
            if name in self.param_descriptions:
                prop['description'] = self.param_descriptions[name]

            properties[name] = prop

        schema: dict[str, Any] = dict(type = 'object', properties = properties)
        if self.required:
            schema['required'] = list(self.required)

        return dict(
            type = 'function',
            function = dict(
                name = self.name,
                description = self.description or f'Compute {self.label}.',
                parameters = schema
            )
        )

TOOL_SPECS = (
    ToolSpec.from_fn(
        wells_criteria_pe,
        "Wells' Criteria for PE",
        bool_keys = PE_WEIGHTS
    ),
    ToolSpec.from_fn(
        wells_criteria_dvt,
        "Wells' Criteria for DVT",
        bool_keys = DVT_WEIGHTS
    ),
    ToolSpec.from_fn(
        chads2_vasc,
        'CHA2DS2-VASc'
    ),
    ToolSpec.from_fn(
        fena,
        'FENa',
        unit = '%',
        enums = dict(
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
            urine_creatinine_unit = ('mg/dL', 'umol/L')
        ),
        hidden = ('serum_sodium_unit', 'urine_sodium_unit')
    ),
    ToolSpec.from_fn(
        anion_gap,
        'Anion Gap',
        unit = 'mEq/L',
        hidden = ('sodium_unit', 'chloride_unit', 'bicarbonate_unit')
    ),
    ToolSpec.from_fn(
        calcium_correction,
        'Corrected Calcium',
        unit = 'mg/dL',
        enums = dict(
            calcium_unit = ('mg/dL', 'mmol/L'),
            albumin_unit = ('g/dL', 'g/L')
        ),
        hidden = ('normal_albumin',)
    ),
    ToolSpec.from_fn(
        sodium_correction,
        'Corrected Sodium',
        unit = 'mEq/L',
        enums = dict(glucose_unit = ('mg/dL', 'mmol/L')),
        hidden = ('sodium_unit',)
    ),
    ToolSpec.from_fn(
        fib4,
        'FIB-4 Index',
        enums = dict(platelets_unit = ('10^9/L', '/uL', '10^4/uL', '/L')),
        extra_required = ('platelets_unit',)
    ),
    ToolSpec.from_fn(das28_esr, 'DAS28-ESR'),
    ToolSpec.from_fn(das28_crp, 'DAS28-CRP'),
    ToolSpec.from_fn(cdai, 'CDAI'),
    ToolSpec.from_fn(
        ckd_epi_egfr,
        'CKD-EPI 2021 eGFR',
        unit = 'mL/min/1.73m^2',
        enums = dict(serum_creatinine_unit = ('mg/dL', 'umol/L')),
    ),
    ToolSpec.from_fn(
        cockcroft_gault,
        'Cockcroft-Gault Creatinine Clearance',
        unit = 'mL/min',
        enums = dict(serum_creatinine_unit = ('mg/dL', 'umol/L')),
    ),
    ToolSpec.from_fn(
        child_pugh,
        'Child-Pugh Cirrhosis Score',
        enums = dict(
            ascites = ('none', 'mild', 'moderate', 'severe'),
            encephalopathy = ('none', 'grade_1_2', 'grade_3_4'),
            bilirubin_unit = ('mg/dL', 'umol/L'),
            albumin_unit = ('g/dL', 'g/L'),
        ),
        hidden = ('bilirubin_unit', 'albumin_unit'),
    ),
    ToolSpec.from_fn(
        bedside_schwartz_egfr,
        'Pediatric Bedside Schwartz eGFR (ages 1-17y)',
        unit = 'mL/min/1.73m^2',
        enums = dict(
            height_unit = ('cm', 'in', 'm'),
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
        ),
    ),
    ToolSpec.from_fn(
        phoenix_sepsis_score,
        'Phoenix Pediatric Sepsis & Septic Shock Score (JAMA 2024)',
        hidden = ('glucose', 'anc', 'alc', 'serum_creatinine', 'bilirubin', 'alt'),
    ),
    # Nephrology calculators
    ToolSpec.from_fn(
        ckd_epi_cr_cysc_egfr,
        'CKD-EPI 2021 Creatinine-Cystatin C eGFR',
        unit = 'mL/min/1.73m^2',
        enums = dict(
            sex = ('male', 'female'),
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
            cystatin_c_unit = ('mg/L', 'mg/dL'),
        ),
        hidden = ('cystatin_c_unit',),
    ),
    ToolSpec.from_fn(
        kfre,
        'Kidney Failure Risk Equation (KFRE 4-var / 8-var, JAMA 2016)',
        unit = '% (5-year kidney failure risk)',
        enums = dict(
            sex = ('male', 'female'),
            uacr_unit = ('mg/g', 'mg/mmol'),
            region = ('north_america', 'non_north_america'),
        ),
        hidden = ('albumin_unit', 'phosphorus_unit', 'calcium_unit'),
    ),
    ToolSpec.from_fn(
        kdigo_aki_stage,
        'KDIGO 2012 Acute Kidney Injury (AKI) Staging',
        enums = dict(serum_creatinine_unit = ('mg/dL', 'umol/L')),
    ),
    # Pulmonology calculators
    ToolSpec.from_fn(
        gli_spirometry,
        'GLI-Global 2022 Race-Neutral Spirometry Z-Score & ERS/ATS Interpretation',
        unit = 'z-score (FEV1)',
        enums = dict(sex = ('male', 'female')),
    ),
    ToolSpec.from_fn(
        curb65,
        'CURB-65 Community-Acquired Pneumonia Severity Score',
        enums = dict(bun_unit = ('mg/dL', 'mmol/L')),
    ),
    ToolSpec.from_fn(
        bode_index,
        'BODE Index for COPD Survival Prediction (NEJM 2004)',
    ),
    ToolSpec.from_fn(
        lights_criteria,
        "Light's Criteria for Pleural Effusion (with Serum-Effusion Albumin Gradient)",
    ),
    ToolSpec.from_fn(
        aa_gradient,
        'Alveolar-Arterial (A-a) Oxygen Gradient',
        unit = 'mmHg',
        enums = dict(fio2_unit = ('fraction', '%')),
        hidden = ('atmospheric_pressure', 'ph2o', 'rq'),
    ),
    ToolSpec.from_fn(
        ardsnet_tidal_volume,
        'ARDSNet Predicted Body Weight & Lung-Protective Tidal Volume (6 mL/kg PBW)',
        unit = 'mL (6 mL/kg PBW)',
        enums = dict(
            sex = ('male', 'female'),
            height_unit = ('cm', 'in', 'm'),
            fio2_unit = ('fraction', '%'),
        ),
    ),
    # Dermatology calculators
    ToolSpec.from_fn(
        scorten,
        'SCORTEN SJS/TEN Mortality Risk Score',
        enums = dict(
            bun_unit = ('mg/dL', 'mmol/L'),
            glucose_unit = ('mg/dL', 'mmol/L'),
        ),
    ),
    ToolSpec.from_fn(
        regiscar_dress,
        'RegiSCAR DRESS Syndrome Diagnostic Validation Score',
        enums = dict(eosinophilia_grade = ('none', 'moderate', 'severe')),
    ),
    ToolSpec.from_fn(
        alt70_cellulitis,
        'ALT-70 Cellulitis vs Pseudocellulitis Prediction Score',
    ),
    ToolSpec.from_fn(
        pasi,
        'PASI (Psoriasis Area and Severity Index)',
    ),
    ToolSpec.from_fn(
        easi,
        'EASI (Eczema Area and Severity Index)',
    ),
    ToolSpec.from_fn(
        scorad,
        'SCORAD (SCORing Atopic Dermatitis)',
    ),
    ToolSpec.from_fn(
        ihs4,
        'IHS4 (International Hidradenitis Suppurativa Severity Score System)',
    ),
    ToolSpec.from_fn(
        salt_alopecia,
        'SALT (Severity of Alopecia Tool)',
        unit = '% scalp hair loss',
    ),
    # Infectious Diseases calculators
    ToolSpec.from_fn(
        sofa_score,
        'Sepsis-3 SOFA (Sequential Organ Failure Assessment) Score',
        enums = dict(
            fio2_unit = ('fraction', '%'),
            platelets_unit = ('10^9/L', '/uL', '10^4/uL', '/L'),
            bilirubin_unit = ('mg/dL', 'umol/L'),
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
        ),
        hidden = ('platelets_unit', 'bilirubin_unit', 'serum_creatinine_unit'),
    ),
    ToolSpec.from_fn(
        qsofa,
        'qSOFA (Quick Sequential Organ Failure Assessment) Bedside Sepsis Screen',
    ),
    ToolSpec.from_fn(
        centor_mcisaac,
        'Modified Centor / McIsaac Score for Group A Strep Pharyngitis',
    ),
    ToolSpec.from_fn(
        lrinec_score,
        'LRINEC (Laboratory Risk Indicator for Necrotizing Fasciitis) Score',
        enums = dict(
            crp_unit = ('mg/L', 'mg/dL'),
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
            glucose_unit = ('mg/dL', 'mmol/L'),
        ),
    ),
    ToolSpec.from_fn(
        duke_iscvid_2023,
        '2023 Duke-ISCVID Clinical Criteria for Infective Endocarditis',
    ),
    ToolSpec.from_fn(
        mascc_febrile_neutropenia,
        'MASCC Febrile Neutropenia Risk Index',
        enums = dict(burden_of_illness = ('none_or_mild', 'moderate', 'severe_or_moribund')),
    ),
    ToolSpec.from_fn(
        pitt_bacteremia_score,
        'Pitt Bacteremia Severity Score',
        enums = dict(mental_status = ('alert', 'disoriented', 'stuporous', 'comatose')),
    ),
    ToolSpec.from_fn(
        vancomycin_auc_pk,
        '2020 IDSA/ASHP Vancomycin 2-Level Sawchuk-Zaske AUC24/MIC PK Calculator',
        unit = 'AUC24/MIC',
    ),
    # Gastroenterology & Hepatology calculators
    ToolSpec.from_fn(
        meld_3_0,
        'MELD 3.0 & MELD-Na Liver Disease Severity Score (Kim et al., Gastroenterology 2021; OPTN 2023)',
        enums = dict(
            sex = ('male', 'female'),
            bilirubin_unit = ('mg/dL', 'umol/L'),
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
            albumin_unit = ('g/dL', 'g/L'),
        ),
        hidden = ('bilirubin_unit', 'serum_creatinine_unit', 'albumin_unit', 'sodium_unit'),
    ),
    ToolSpec.from_fn(
        glasgow_blatchford,
        'Glasgow-Blatchford Bleeding Score (GBS) for Upper GI Hemorrhage',
        enums = dict(sex = ('male', 'female'), bun_unit = ('mg/dL', 'mmol/L')),
        hidden = ('bun_unit',),
    ),
    ToolSpec.from_fn(
        rockall_score,
        'Rockall Score for Upper GI Bleeding (Pre- and Post-Endoscopy)',
        enums = dict(
            comorbidity = ('none', 'cardiac_or_major', 'renal_liver_metastatic'),
            endoscopic_diagnosis = ('mallory_weiss_or_none', 'all_other', 'gi_malignancy'),
            stigmata_recent_hemorrhage = ('none_or_dark_spot', 'blood_clot_vessel_spurting'),
        ),
    ),
    ToolSpec.from_fn(
        bisap_score,
        'BISAP Score for Acute Pancreatitis Severity & Mortality',
        enums = dict(bun_unit = ('mg/dL', 'mmol/L')),
        hidden = ('bun_unit',),
    ),
    ToolSpec.from_fn(
        maddrey_df,
        "Maddrey's Discriminant Function for Alcoholic Hepatitis",
        enums = dict(bilirubin_unit = ('mg/dL', 'umol/L')),
        hidden = ('bilirubin_unit',),
    ),
    ToolSpec.from_fn(
        lille_model,
        'Lille Model for Day-7 Corticosteroid Response in Alcoholic Hepatitis',
        enums = dict(
            albumin_unit = ('g/dL', 'g/L'),
            bilirubin_unit = ('mg/dL', 'umol/L'),
            serum_creatinine_unit = ('mg/dL', 'umol/L'),
        ),
        hidden = ('albumin_unit', 'bilirubin_unit', 'serum_creatinine_unit'),
    ),
    ToolSpec.from_fn(
        r_factor_dili,
        'ACG Drug-Induced Liver Injury (DILI) R-Factor Pattern Classification',
    ),
    ToolSpec.from_fn(
        saag,
        'Serum-Ascites Albumin Gradient (SAAG) for Ascites Etiology',
        unit = 'g/dL',
        enums = dict(albumin_unit = ('g/dL', 'g/L')),
        hidden = ('albumin_unit',),
    ),
    ToolSpec.from_fn(
        alvarado_score,
        'Alvarado (MANTRELS) Score for Acute Appendicitis',
    ),
    ToolSpec.from_fn(
        harvey_bradshaw_index,
        "Harvey-Bradshaw Index (HBI) for Crohn's Disease Activity",
    ),
    # Ophthalmology calculators
    ToolSpec.from_fn(
        visual_acuity_convert,
        'Visual Acuity Converter (Snellen 20/x, 6/x, LogMAR, Decimal, ETDRS) & WHO ICD-11 Grading',
        unit = 'LogMAR',
    ),
    ToolSpec.from_fn(
        ocular_trauma_score,
        'Ocular Trauma Score (OTS; Kuhn et al., 2002)',
        enums = dict(initial_va = ('nlp', 'lp_hm', '1_200_to_19_200', '20_200_to_20_50', 'gte_20_40')),
    ),
    ToolSpec.from_fn(
        hydroxychloroquine_toxicity_risk,
        'AAO 2016 Hydroxychloroquine Retinal Toxicity Dosing & Screening Calculator',
        unit = 'mg/kg/day',
    ),
    ToolSpec.from_fn(
        ohts_poag_risk,
        'OHTS-EGPS 5-Year Primary Open-Angle Glaucoma (POAG) Risk Score',
    ),
    ToolSpec.from_fn(
        areds_amd_score,
        'AREDS Simplified Severity Scale for Age-Related Macular Degeneration (AMD)',
    ),
    ToolSpec.from_fn(
        osdi_score,
        'Ocular Surface Disease Index (OSDI) for Dry Eye Severity',
    ),
    ToolSpec.from_fn(
        roper_hall_chemical_burn,
        'Roper-Hall Ocular Chemical Burn Severity Classification',
        enums = dict(corneal_clarity = ('clear', 'haze_iris_visible', 'haze_iris_obscured', 'opaque')),
    ),
    # Head and Neck (Otolaryngology & HNC) calculators
    ToolSpec.from_fn(
        pure_tone_average,
        'WHO 2021 4-Frequency Pure-Tone Average (PTA), Air-Bone Gap & Noise Notch',
        unit = 'dB HL',
    ),
    ToolSpec.from_fn(
        stop_bang,
        'STOP-BANG Obstructive Sleep Apnea (OSA) Risk Score',
    ),
    ToolSpec.from_fn(
        epworth_sleepiness,
        'Epworth Sleepiness Scale (ESS)',
    ),
    ToolSpec.from_fn(
        acr_tirads,
        'ACR TI-RADS 2017 Thyroid Nodule Ultrasound Risk & FNA Cutoff',
        enums = dict(
            composition = ('cystic', 'spongiform', 'mixed_cystic_solid', 'solid'),
            echogenicity = ('anechoic', 'hyperechoic_or_isoechoic', 'hypoechoic', 'very_hypoechoic'),
            shape = ('wider_than_tall', 'taller_than_wide'),
            margin = ('smooth', 'ill_defined', 'lobulated_or_irregular', 'extrathyroidal_extension'),
            echogenic_foci = ('none', 'comet_tail', 'macrocalcifications', 'peripheral_rim_calcifications', 'punctate_echogenic_foci'),
        ),
    ),
    ToolSpec.from_fn(
        ajcc8_oropharynx_stage,
        'AJCC 8th Edition Oropharyngeal SCC Staging (p16/HPV-Positive vs p16-Negative)',
        enums = dict(m_category = ('M0', 'M1')),
    ),
    ToolSpec.from_fn(
        house_brackmann,
        'House-Brackmann Facial Nerve Paralysis Grading Scale (Grades I-VI)',
    ),
    ToolSpec.from_fn(
        snot_22,
        'SNOT-22 (Sino-Nasal Outcome Test) for Chronic Rhinosinusitis',
    ),
    ToolSpec.from_fn(
        westley_croup_score,
        'Westley Clinical Croup Severity Score',
        enums = dict(
            inspiratory_stridor = ('none', 'with_agitation', 'at_rest'),
            retractions = ('none', 'mild', 'moderate', 'severe'),
            air_entry = ('normal', 'decreased', 'markedly_decreased'),
            cyanosis = ('none', 'with_agitation', 'at_rest'),
            level_of_consciousness = ('normal', 'disoriented'),
        ),
    ),
)

CLINICAL_TOOL_REGISTRY: dict[str, ToolSpec] = {
    spec.name: spec for spec in TOOL_SPECS
}

EXPERT_CALCULATOR_SPECS = (
    ToolSpec.from_fn(
        antimicrobial_expert,
        'Antimicrobial & Sepsis Expert System (organism ID, certainty factor, severity, allergy-safe therapy)',
        enums = dict(
            culture_site = ('blood', 'respiratory', 'urine', 'csf'),
            culture_source = (
                'intra_abdominal',
                'ventilator_pneumonia',
                'community_pneumonia',
                'urinary',
                'biliary',
                'line_associated',
                'skin_soft_tissue',
                'meningeal',
                'unknown',
            ),
            gram = ('neg', 'pos'),
            morphology = ('rod', 'coccus'),
            aerobicity = ('aerobic', 'anaerobic'),
            growth_conformation = ('none', 'clumps', 'chains', 'pairs'),
        ),
    ),
    ToolSpec.from_fn(
        acid_base_renal_expert,
        'Acid-Base & AKI Expert System (DKA, lactic acidosis, NAGMA, prerenal/ATN/postrenal AKI)',
    ),
    ToolSpec.from_fn(
        cardiopulm_vte_expert,
        'Cardiopulmonary, VTE & Anticoagulation Expert System (PE, DVT, AFib, ACS, ADHF, bleeding safety)',
    ),
    ToolSpec.from_fn(
        hepato_onco_rheum_expert,
        'Hepatology, Oncology-Calcium & Rheumatology Expert System (cirrhosis, hypercalcemia, RA flare)',
    ),
)

EXPERT_CALCULATOR_REGISTRY: dict[str, ToolSpec] = {
    spec.name: spec for spec in EXPERT_CALCULATOR_SPECS
}

EXPERT_SYSTEM_TOOL_REGISTRY: dict[str, ToolSpec] = {
    **CLINICAL_TOOL_REGISTRY,
    **EXPERT_CALCULATOR_REGISTRY,
}

EXPERT_TOOL_PARAM_DESCS = dict(
    drugs = 'Candidate or newly ordered medication names to screen.',
    home_medications = 'Active/home medications already taken by the patient.',
    conditions = 'Active diagnoses or clinical conditions in snake_case.',
    measurements = 'Mapping of numeric lab/vital names to float values.',
    genes = 'Genetic or pharmacogenomic markers present in the patient.',
    organisms = 'Identified pathogen names.',
    age_years = 'Patient age in years.',
    sex = 'Patient biological sex ("male" or "female").',
    weight_kg = 'Patient weight in kg.',
    height_cm = 'Patient height in cm.',
    baseline_creatinine = 'Baseline serum creatinine in mg/dL.',
    therapy_query = 'Therapy selection goal for backward chaining and safety backtracking.',
    include_trace = 'Set true to return succinct backward-chaining proof steps (backward_trace).',
    extra_facts = 'Optional prefixed reactive facts when needed.',
)

EXPERT_MEAS_ALIASES = dict(
    creatinine = 'serum_creatinine', cr = 'serum_creatinine', k = 'potassium', na = 'sodium',
    bili = 'bilirubin', hr = 'heart_rate', rr = 'respiratory_rate', systolic_bp = 'sbp',
    cd4 = 'cd4_count', hgb = 'hemoglobin', hb = 'hemoglobin',
)
SEX_MAP = dict(m = 'male', male = 'male', f = 'female', female = 'female')

def _clean_fact_slug(raw: str) -> str:
    from clinical_calculator_tooluse.expert_engine import slugify_label
    return slugify_label(re.sub(r"['’](?=s\b)", '', str(raw).strip()))

def _prefixed_facts(items: Sequence[str] | None, prefix: str) -> list[str]:
    out = []
    for raw in items or ():
        text = str(raw).strip()
        if not text:
            continue
        pfx, val = text.split(':', 1) if ':' in text else (prefix, text)
        ps, vs = _clean_fact_slug(pfx), _clean_fact_slug(val)
        if ps and vs:
            out.append(f'{ps}:{vs}')
    return out

def _parse_measurements(measurements: dict[str, Any] | None) -> dict[str, float]:
    out = {}
    for key, val in (measurements or {}).items():
        if not exists(val) or isinstance(val, bool):
            continue
        slug = EXPERT_MEAS_ALIASES.get(s := _clean_fact_slug(key), s)
        if not slug:
            continue
        match = None if isinstance(val, (int, float)) else re.search(r'-?\d+(?:\.\d+)?', str(val))
        fval = float(val) if isinstance(val, (int, float)) else (float(match.group(0)) if exists(match) else math.nan)
        if math.isfinite(fval):
            out[slug] = fval
    return out

def make_expert_system_tool(
    engine, name: str, *, label: str | None = None, description: str = '',
    enable_kbs: Iterable[str] | str | None = None, disable_kbs: Iterable[str] | str = (),
    compact: bool = True, param_descriptions: dict[str, str] | None = None,
    therapy_queries: Sequence[str] = (), prewarm: bool = True,
) -> ToolSpec:
    has_override = bool(engine.kb_slugs) and (exists(enable_kbs) or bool(disable_kbs))
    active_slugs = engine._normalize_active_slugs(base = engine.active_kbs, enable_kbs = enable_kbs, disable_kbs = disable_kbs) if has_override else engine.active_kbs
    run_enable_kbs = active_slugs if has_override else None
    disabled_slugs = tuple(s for s in engine.kb_slugs if s not in set(active_slugs))

    if prewarm and active_slugs and active_slugs != engine._compiled_kbs:
        engine._get_subset_engine(active_slugs)

    tool_label = label or str(engine.metadata.get('name') or name)
    query_suffix = f' Supported therapy_query values: {", ".join(therapy_queries)}.' if therapy_queries else ''
    tool_desc = description or f"Consult {tool_label} (enabled KBs: {', '.join(active_slugs) or 'default'}).{query_suffix}"

    def _consult_expert_system(
        drugs: list[str] | None = None, home_medications: list[str] | None = None,
        conditions: list[str] | None = None, measurements: dict[str, Any] | None = None,
        genes: list[str] | None = None, organisms: list[str] | None = None,
        age_years: float | None = None, sex: str | None = None,
        weight_kg: float | None = None, height_cm: float | None = None,
        baseline_creatinine: float | None = None, therapy_query: str | None = None,
        include_trace: bool = False, extra_facts: list[str] | None = None,
    ) -> dict[str, Any]:
        reactive_facts = [
            *_prefixed_facts(drugs, 'drug'), *_prefixed_facts(home_medications, 'home_med'),
            *_prefixed_facts(conditions, 'condition'), *_prefixed_facts(genes, 'gene'),
            *_prefixed_facts(organisms, 'organism'), *(str(f).strip() for f in (extra_facts or ()) if str(f).strip()),
        ]
        profile = {k: float(v) for k, v in (('age_years', age_years), ('weight_kg', weight_kg), ('height_cm', height_cm)) if exists(v) and float(v) > 0}
        if exists(sex) and (s := SEX_MAP.get(str(sex).strip().lower())):
            profile['sex'] = s
        if exists(baseline_creatinine) and float(baseline_creatinine) > 0:
            profile['baselines'] = dict(serum_creatinine = float(baseline_creatinine))

        q_slug = _clean_fact_slug(str(therapy_query).removeprefix('patient.')) if exists(therapy_query) else ''
        run_kwargs = dict(
            patient_profile = profile or None, measurements = _parse_measurements(measurements) or None,
            reactive_facts = reactive_facts or None,
            backward_goals = ('therapy.regimen',) if q_slug else None,
            backward_facts = {f'patient.{q_slug}': True} if q_slug else None,
        )
        if exists(run_enable_kbs):
            run_kwargs['enable_kbs'] = run_enable_kbs

        res = engine.run(**run_kwargs)
        if not compact:
            return res

        triage = engine.summarize(res, home_medications = home_medications or (), candidate_drugs = drugs or ())
        payload = dict(
            expert_system = name, active_kbs = list(res.get('active_kbs') or active_slugs),
            overall_status = triage['overall_status'], scores = {s['key']: s['value'] for s in triage['scores']},
            vetoed_drugs = [c['drug'] for c in triage['hard_vetoes']], cautions = [c['drug'] for c in triage['drug_cautions']],
            emergent_alerts = [e['alert'] for e in triage['emergent_alerts']], care_gaps = [g['alert'] for g in triage['care_gaps']],
            primary_culprits = [c['drug'] for c in triage['primary_culprits']],
        )
        if eff_disabled := list(res.get('disabled_kbs') or disabled_slugs):
            payload['disabled_kbs'] = eff_disabled
        if triage['hard_vetoes']:
            payload['veto_reasons'] = {c['drug']: [r['hazard'] for r in c['reasons']] for c in triage['hard_vetoes']}
        if triage['concluded_diagnoses']:
            payload['concluded_diagnoses'] = [d['id'] for d in triage['concluded_diagnoses']]
        if isinstance(sb := res.get('safety_backtrack'), dict):
            payload.update(selected_regimen = sb.get('selected_regimen'), vetoed_regimens = [v['regimen'] for v in (sb.get('vetoed_candidates') or ())])
        if include_trace:
            payload['backward_trace'] = engine.backward_trace(res)
        return payload

    enums = dict(sex = ('male', 'female'), **({'therapy_query': tuple(therapy_queries)} if therapy_queries else {}))
    return ToolSpec.from_fn(
        _consult_expert_system, tool_label, name = name, description = tool_desc, enums = enums,
        param_descriptions = {**EXPERT_TOOL_PARAM_DESCS, **(param_descriptions or {})},
        item_types = {k: 'string' for k in ('drugs', 'home_medications', 'conditions', 'genes', 'organisms', 'extra_facts')},
    )

# canonicalization and unit normalization

def canonicalize_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    registry = CLINICAL_TOOL_REGISTRY
) -> dict[str, Any]:
    spec = registry[tool_name]
    out = {}

    for key, (typ, default_val) in spec.params.items():
        if key in arguments and exists(arguments[key]):
            out[key] = coerce_value(arguments[key], typ, key)
        elif exists(default_val):
            out[key] = default_val
        elif key in spec.required:
            raise ValueError(f"missing required argument '{key}' for {tool_name}")

    return out

UNIT_NORMALIZERS = dict(
    fena = lambda args: dict(
        serum_sodium = to_meq_l(args['serum_sodium'], args['serum_sodium_unit'], 22.99),
        serum_creatinine = to_mg_dl_creatinine(args['serum_creatinine'], args['serum_creatinine_unit']),
        urine_sodium = to_meq_l(args['urine_sodium'], args['urine_sodium_unit'], 22.99),
        urine_creatinine = to_mg_dl_creatinine(args['urine_creatinine'], args['urine_creatinine_unit'])
    ),
    anion_gap = lambda args: dict(
        sodium = to_meq_l(args['sodium'], args['sodium_unit'], 22.99),
        chloride = to_meq_l(args['chloride'], args['chloride_unit'], 35.45),
        bicarbonate = to_meq_l(args['bicarbonate'], args['bicarbonate_unit'], 61.0168)
    ),
    calcium_correction = lambda args: dict(
        calcium = to_mg_dl_calcium(args['calcium'], args['calcium_unit']),
        albumin = to_g_dl_albumin(args['albumin'], args['albumin_unit'])
    ),
    sodium_correction = lambda args: dict(
        sodium = to_meq_l(args['sodium'], args['sodium_unit'], 22.99),
        glucose = to_mg_dl_glucose(args['glucose'], args['glucose_unit'])
    ),
    fib4 = lambda args: dict(
        age = float(args['age']),
        ast = float(args['ast']),
        alt = float(args['alt']),
        platelets = to_10e9_platelets(args['platelets'], args['platelets_unit'])
    )
)

def compare_arguments(
    tool_name: str,
    pred_args: dict[str, Any],
    gt_args: dict[str, Any],
    registry = CLINICAL_TOOL_REGISTRY,
    rel_tol = 0.02,
    abs_tol = 0.05
):
    try:
        normalize = UNIT_NORMALIZERS.get(tool_name, lambda x: x)
        pred = normalize(canonicalize_arguments(tool_name, pred_args, registry))
        target = normalize(canonicalize_arguments(tool_name, gt_args, registry))
    except Exception:
        return False, 0., 0, max(1, len(gt_args))

    matched = 0
    for key, target_val in target.items():
        pred_val = pred.get(key)

        if isinstance(target_val, bool):
            is_match = bool(pred_val) == target_val
        elif isinstance(target_val, (int, float)) and isinstance(pred_val, (int, float)):
            tol = max(abs_tol, rel_tol * abs(float(target_val)))
            is_match = abs(float(pred_val) - float(target_val)) <= tol
        else:
            is_match = pred_val == target_val

        matched += int(is_match)

    total = len(target)
    frac = matched / total if total > 0 else 0.
    return matched == total, frac, matched, total

# formatting, parsing, and execution

@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw_json: str = ''

def format_score(score: float | int) -> str:
    val = float(score)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f'{val:.5g}'

def format_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    registry = CLINICAL_TOOL_REGISTRY
) -> str:
    spec = registry[tool_name]
    canon = canonicalize_arguments(tool_name, arguments, registry)

    compact = {}
    for key, val in canon.items():
        typ, default_val = spec.params[key]
        is_optional_default = (key not in spec.required) and (typ != 'bool') and (val == default_val)
        if not is_optional_default:
            compact[key] = val

    payload = json.dumps(dict(name = tool_name, arguments = compact), separators = (', ', ': '))
    return f'{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}'

def format_tool_response(result: dict[str, Any]) -> str:
    payload = json.dumps(result, separators = (', ', ': '))
    return f'{TOOL_RESP_OPEN}\n{payload}\n{TOOL_RESP_CLOSE}'

def format_final_answer(
    tool_name: str,
    result: dict[str, Any],
    registry = CLINICAL_TOOL_REGISTRY
) -> str:
    spec = registry[tool_name]
    unit = result.get('unit', '')
    suffix = f' {unit}' if unit and unit != '%' else unit

    labels = [result[k] for k in RESULT_LABEL_KEYS if k in result]
    label_str = f" ({'; '.join(labels)})" if labels else ''

    return f'{spec.label}: {format_score(result["score"])}{suffix}{label_str}.'

def extract_balanced_json(text: str) -> str | None:
    start = text.find('{')
    if start == -1:
        return None

    depth = 0
    in_str = False
    escape = False

    for idx in range(start, len(text)):
        ch = text[idx]

        if in_str:
            escape = (not escape) and (ch == '\\')
            if not escape and ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]

    return None

def parse_tool_call(text: str) -> ToolCall | None:
    match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, flags = re.DOTALL)

    if exists(match):
        candidate = match.group(1)
    else:
        tail = text.split(TOOL_CALL_OPEN, 1)[1] if TOOL_CALL_OPEN in text else text
        candidate = extract_balanced_json(tail)

    if not candidate:
        return None

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    name = obj.get('name')
    args = obj.get('arguments', {})

    if not isinstance(name, str) or not isinstance(args, dict):
        return None

    return ToolCall(name = name.strip(), arguments = args, raw_json = candidate)

def execute_tool_call(
    call: ToolCall,
    registry = CLINICAL_TOOL_REGISTRY
) -> dict[str, Any]:
    if call.name not in registry:
        return dict(error = f'unknown tool: {call.name}')

    spec = registry[call.name]

    try:
        args = canonicalize_arguments(call.name, call.arguments, registry)

        if call.name in ('das28_esr', 'das28_crp', 'cdai'):
            if args['tender_count'] < 0 or args['swollen_count'] < 0:
                raise ValueError('joint counts must be non-negative')
            if call.name == 'das28_esr' and args['esr'] <= 0:
                raise ValueError('esr must be positive')
            if call.name == 'das28_crp' and args['crp'] < 0:
                raise ValueError('crp must be non-negative')

        result = spec.fn(**args)
    except Exception as err:
        return dict(error = str(err))

    if isinstance(result, dict):
        return result

    out: dict[str, Any] = dict(score = clean_score(result.score))
    if spec.unit:
        out['unit'] = spec.unit

    for attr in RESULT_LABEL_KEYS:
        if hasattr(result, attr):
            val = getattr(result, attr)
            out[attr] = val.value if hasattr(val, 'value') else val

    return out

def extract_score_from_answer(text: str) -> float | None:
    if not text:
        return None

    cleaned = re.sub(r'<tool_response>.*?</tool_response>', '', text, flags = re.DOTALL)
    cleaned = cleaned.replace('**', '').replace('__', '').replace('`', '').strip()

    if not cleaned:
        return None

    num = r'((?<!\d)-?\d+(?:\.\d+)?)'
    patterns = (
        rf'\\boxed\{{\s*{num}',
        rf'(?:score|answer|result|concentration|level|value|fena|anion\s+gap|corrected\s+calcium|corrected\s+sodium|fib-?4(?:\s+index)?|das28(?:-esr|-crp)?|cdai|cha2ds2-vasc)\)?\s*(?:is|of|=|:)\s*{num}',
        rf':\s*{num}\s*(?:%|mg/dL|mEq/L|mmol/L|points?|pts|\(|\.)',
        rf'{num}\s*(?:%|mg/dL|mEq/L|mmol/L|points?|pts)',
        rf'{num}\s*\('
    )

    for pattern in patterns:
        match = re.search(pattern, cleaned, flags = re.IGNORECASE)
        if exists(match):
            return float(match.group(1))

    nums = re.findall(r'(?<![A-Za-z0-9_])((?<!\d)-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])', cleaned)
    return float(nums[0]) if len(nums) == 1 else None

# chat template formatting

def apply_template(tokenizer, messages, **extra) -> str | None:
    if 'enable_thinking' in extra:
        attempts = (dict(enable_thinking = extra.pop('enable_thinking')), {})
    else:
        attempts = ({},)

    for kwargs in attempts:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize = False,
                add_generation_prompt = True,
                **extra,
                **kwargs
            )
        except TypeError:
            continue
        except Exception:
            return None

    return None

def build_prompt_prefix(
    tokenizer,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    *,
    registry = CLINICAL_TOOL_REGISTRY,
    enable_thinking = False
) -> str:
    tool_list = '\n'.join(f"- {s.name}({', '.join(s.params)})" for s in registry.values())
    fallback_sys = (
        f'{system_prompt}\n'
        f'Call with {TOOL_CALL_OPEN}{{"name": "...", "arguments": {{...}}}}{TOOL_CALL_CLOSE}.\n'
        f'Tools:\n{tool_list}'
    )

    chat_template = getattr(tokenizer, 'chat_template', None)
    if exists(chat_template):
        if 'tools' in chat_template:
            schemas = [spec.to_openai_schema() for spec in registry.values()]
            messages = [
                dict(role = 'system', content = system_prompt),
                dict(role = 'user', content = user_prompt)
            ]
            rendered = apply_template(
                tokenizer,
                messages,
                tools = schemas,
                enable_thinking = enable_thinking
            )
            if exists(rendered) and TOOL_CALL_OPEN in rendered:
                return rendered

        messages = [
            dict(role = 'system', content = fallback_sys),
            dict(role = 'user', content = user_prompt)
        ]
        rendered = apply_template(tokenizer, messages, enable_thinking = enable_thinking)

        if not exists(rendered):
            folded = [dict(role = 'user', content = f'{fallback_sys}\n\n{user_prompt}')]
            rendered = apply_template(tokenizer, folded)

        if exists(rendered):
            return rendered

    return f'System:\n{fallback_sys}\n\nUser:\n{user_prompt}\n\nAssistant:\n'

def build_tool_response_bridge(
    tokenizer,
    result: dict[str, Any],
    *,
    turn2_enable_thinking = False
) -> str:
    if exists(getattr(tokenizer, 'chat_template', None)):
        sentinel = '__TURN1_SENTINEL__'
        payload = json.dumps(result, separators = (', ', ': '))

        candidates = (
            dict(role = 'tool', content = payload),
            dict(role = 'user', content = format_tool_response(result))
        )

        for msg in candidates:
            messages = [
                dict(role = 'user', content = 'q'),
                dict(role = 'assistant', content = sentinel),
                msg
            ]
            rendered = apply_template(tokenizer, messages, enable_thinking = turn2_enable_thinking)
            if exists(rendered) and sentinel in rendered:
                bridge = rendered.split(sentinel, 1)[1]
                if TOOL_RESP_OPEN in bridge:
                    return bridge

    return f'\n{format_tool_response(result)}\n'

def encode_prompt_prefix(
    tokenizer,
    user_prompt: str,
    *,
    max_prompt_tokens = 3840,
    system_prompt = SYSTEM_PROMPT,
    registry = CLINICAL_TOOL_REGISTRY,
    enable_thinking = False
) -> list[int]:
    prefix = build_prompt_prefix(
        tokenizer,
        user_prompt,
        system_prompt = system_prompt,
        registry = registry,
        enable_thinking = enable_thinking
    )

    ids = tokenizer.encode(prefix, add_special_tokens = False)
    bos_id = getattr(tokenizer, 'bos_token_id', None)

    if exists(bos_id) and (not ids or ids[0] != bos_id):
        ids = [bos_id] + ids

    if len(ids) > max_prompt_tokens:
        tail = min(384, max_prompt_tokens // 4)
        ids = ids[:max_prompt_tokens - tail] + ids[-tail:]

    return ids

# two-turn rollout engine

@dataclass
class ToolRunTrace:
    prompt_user: str
    turn1_raw: str = ''
    parsed_call: ToolCall | None = None
    tool_result: dict[str, Any] | None = None
    turn2_raw: str = ''
    extracted_score: float | None = None
    latency_s: float = 0.
    used_override: bool = False
    used_early_exit: bool = False
    error: str | None = None
    prompt_ids: list[int] = field(default_factory = list)
    turn1_ids: list[int] = field(default_factory = list)
    early_exit_ids: list[int] = field(default_factory = list)
    turn1b_ids: list[int] = field(default_factory = list)
    resp_ids: list[int] = field(default_factory = list)
    turn2_ids: list[int] = field(default_factory = list)

    @property
    def valid_exec(self) -> bool:
        return exists(self.parsed_call) and exists(self.tool_result) and ('error' not in self.tool_result)

    @property
    def full_ids(self) -> list[int]:
        return (
            self.prompt_ids
            + self.turn1_ids
            + self.early_exit_ids
            + self.turn1b_ids
            + self.resp_ids
            + self.turn2_ids
        )

    @property
    def action_mask(self) -> list[int]:
        return (
            [0] * len(self.prompt_ids)
            + [1] * len(self.turn1_ids)
            + [0] * len(self.early_exit_ids)
            + [1] * len(self.turn1b_ids)
            + [0] * len(self.resp_ids)
            + [1] * len(self.turn2_ids)
        )

def trim_tokens(gen_ids: list[int], tokenizer, stop_str: str | None = None):
    eos_id = getattr(tokenizer, 'eos_token_id', None)
    pad_id = getattr(tokenizer, 'pad_token_id', None)

    trimmed = []
    for token_id in gen_ids:
        if exists(pad_id) and token_id == pad_id and token_id != eos_id:
            break
        trimmed.append(token_id)
        if exists(eos_id) and token_id == eos_id:
            break

    decoded = tokenizer.decode(trimmed, skip_special_tokens = True)
    if not exists(stop_str) or stop_str not in decoded:
        return trimmed, decoded

    lo, hi = 1, len(trimmed)
    while lo < hi:
        mid = (lo + hi) // 2
        if stop_str in tokenizer.decode(trimmed[:mid], skip_special_tokens = True):
            hi = mid
        else:
            lo = mid + 1

    cut_ids = trimmed[:lo]
    cut_text = tokenizer.decode(cut_ids, skip_special_tokens = True)
    if stop_str in cut_text:
        cut_text = cut_text.split(stop_str, 1)[0] + stop_str

    return cut_ids, cut_text

def make_stop_criteria(tokenizer, stop_str: str, prompt_len: int, batch_size: int):
    from transformers import StoppingCriteria, StoppingCriteriaList

    eos_id = getattr(tokenizer, 'eos_token_id', None)

    class StopOnSubsequence(StoppingCriteria):
        def __init__(self):
            self.done = [False] * batch_size

        def __call__(self, input_ids, scores, **kwargs):
            seq_len = input_ids.shape[1]
            if seq_len <= prompt_len:
                return False

            start = max(prompt_len, seq_len - 12)
            for i in range(batch_size):
                if self.done[i]:
                    continue

                hit_eos = exists(eos_id) and int(input_ids[i, -1].item()) == eos_id
                tail = tokenizer.decode(input_ids[i, start:], skip_special_tokens = False)
                if hit_eos or stop_str in tail:
                    self.done[i] = True

            return all(self.done)

    return StoppingCriteriaList([StopOnSubsequence()])

def generate_chunk(
    model,
    tokenizer,
    seqs: list[list[int]],
    max_new_tokens: int,
    device,
    gen_kwargs: dict[str, Any],
    stop_str: str | None = None
) -> list[list[int]]:
    eos_id = getattr(tokenizer, 'eos_token_id', None)
    pad_id = default(tokenizer.pad_token_id, eos_id)
    max_len = max(len(seq) for seq in seqs)

    padded_ids = [[pad_id] * (max_len - len(seq)) + seq for seq in seqs]
    padded_mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in seqs]

    input_ids = torch.tensor(padded_ids, dtype = torch.long, device = device)
    attention_mask = torch.tensor(padded_mask, dtype = torch.long, device = device)

    extra = {}
    stop_eos = eos_id
    if exists(stop_str):
        stop_ids = tokenizer.encode(stop_str, add_special_tokens = False)
        if len(stop_ids) == 1 and tokenizer.decode(stop_ids, skip_special_tokens = False) == stop_str:
            stop_eos = [eos_id, stop_ids[0]] if exists(eos_id) else stop_ids[0]
        else:
            extra['stopping_criteria'] = make_stop_criteria(tokenizer, stop_str, max_len, len(seqs))

    out = model.generate(
        input_ids = input_ids,
        attention_mask = attention_mask,
        max_new_tokens = max_new_tokens,
        pad_token_id = pad_id,
        eos_token_id = stop_eos,
        **extra,
        **gen_kwargs
    )

    return [out[i, max_len:].tolist() for i in range(len(seqs))]

@torch.no_grad()
def run_tool_loop(
    model,
    tokenizer,
    user_prompt: str,
    *,
    tool_response_override = None,
    **kwargs
) -> ToolRunTrace:
    overrides = [tool_response_override] if exists(tool_response_override) else None
    traces = run_tool_loop_batch(
        model,
        tokenizer,
        [user_prompt],
        batch_size = 1,
        tool_response_overrides = overrides,
        **kwargs
    )
    return traces[0]

@torch.no_grad()
def run_tool_loop_batch(
    model,
    tokenizer,
    user_prompts: list[str],
    *,
    device = None,
    batch_size = 8,
    max_prompt_tokens = 3840,
    max_new_tokens_call = 564,
    max_new_tokens_answer = 128,
    system_prompt = SYSTEM_PROMPT,
    tool_response_overrides = None,
    registry = CLINICAL_TOOL_REGISTRY,
    do_sample = False,
    temperature = 0.85,
    turn2_temperature = None,
    top_p = 0.95,
    enable_thinking = False,
    early_exit_think_budget = 0
) -> list[ToolRunTrace]:
    model.eval()
    dev = default(device, default_device())
    eos_id = getattr(tokenizer, 'eos_token_id', None)
    early_exit_ids = tokenizer.encode(EARLY_EXIT_TOOL_BRIDGE, add_special_tokens = False)

    traces = [
        ToolRunTrace(
            prompt_user = prompt,
            prompt_ids = encode_prompt_prefix(
                tokenizer,
                prompt,
                max_prompt_tokens = max_prompt_tokens,
                system_prompt = system_prompt,
                registry = registry,
                enable_thinking = enable_thinking
            )
        )
        for prompt in user_prompts
    ]

    if do_sample:
        t1_gen = dict(do_sample = True, temperature = temperature, top_p = top_p)
        t2_gen = dict(do_sample = True, temperature = default(turn2_temperature, temperature), top_p = top_p)
    else:
        t1_gen = dict(do_sample = False, temperature = None, top_p = None, top_k = None)
        t2_gen = t1_gen

    use_early_exit = enable_thinking and early_exit_think_budget > 0
    stage1_max = min(early_exit_think_budget, max_new_tokens_call) if use_early_exit else max_new_tokens_call

    order = sorted(range(len(traces)), key = lambda i: len(traces[i].prompt_ids))

    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        t0 = time.perf_counter()

        # turn 1 (+ optional s-grpo early exit)

        prompts = [traces[i].prompt_ids for i in chunk]
        gen1 = generate_chunk(model, tokenizer, prompts, stage1_max, dev, t1_gen, stop_str = TOOL_CALL_CLOSE)
        stage1b = []

        for idx, raw_ids in zip(chunk, gen1):
            trace = traces[idx]
            trace.turn1_ids, trace.turn1_raw = trim_tokens(raw_ids, tokenizer, stop_str = TOOL_CALL_CLOSE)

            if use_early_exit and TOOL_CALL_CLOSE not in trace.turn1_raw:
                if trace.turn1_ids and trace.turn1_ids[-1] == eos_id:
                    trace.turn1_ids = trace.turn1_ids[:-1]

                trace.early_exit_ids = early_exit_ids if THINK_CLOSE not in trace.turn1_raw else []
                trace.used_early_exit = True
                stage1b.append(trace)

        if stage1b:
            seqs = [trace.full_ids for trace in stage1b]
            gen1b = generate_chunk(model, tokenizer, seqs, 180, dev, t1_gen, stop_str = TOOL_CALL_CLOSE)

            for trace, raw_1b in zip(stage1b, gen1b):
                trace.turn1b_ids, _ = trim_tokens(raw_1b, tokenizer, stop_str = TOOL_CALL_CLOSE)
                t1_tokens = trace.turn1_ids + trace.early_exit_ids + trace.turn1b_ids
                decoded = tokenizer.decode(t1_tokens, skip_special_tokens = True)
                trace.turn1_raw = decoded.split(TOOL_CALL_CLOSE, 1)[0] + TOOL_CALL_CLOSE if TOOL_CALL_CLOSE in decoded else decoded

        # execute python calculators

        t_mid = (time.perf_counter() - t0) / len(chunk)
        turn2 = []

        for idx in chunk:
            trace = traces[idx]
            trace.latency_s = t_mid
            trace.parsed_call = parse_tool_call(trace.turn1_raw)

            if not exists(trace.parsed_call):
                trace.extracted_score = extract_score_from_answer(trace.turn1_raw)
                trace.error = 'failed to parse <tool_call>'
                continue

            override = tool_response_overrides[idx] if exists(tool_response_overrides) else None
            trace.used_override = exists(override)
            trace.tool_result = override if exists(override) else execute_tool_call(trace.parsed_call, registry)

            if 'error' in trace.tool_result:
                trace.error = trace.tool_result['error']
                continue

            bridge = build_tool_response_bridge(tokenizer, trace.tool_result, turn2_enable_thinking = False)
            trace.resp_ids = tokenizer.encode(bridge, add_special_tokens = False)
            turn2.append(trace)

        # turn 2 final answers

        if turn2:
            seqs = [trace.full_ids for trace in turn2]
            gen2 = generate_chunk(model, tokenizer, seqs, max_new_tokens_answer, dev, t2_gen)
            dt = (time.perf_counter() - t0) / len(chunk)

            for trace, raw_2 in zip(turn2, gen2):
                trace.turn2_ids, t2_raw = trim_tokens(raw_2, tokenizer)
                trace.turn2_raw = t2_raw.strip()
                trace.extracted_score = extract_score_from_answer(trace.turn2_raw)
                trace.latency_s = dt

    return traces
