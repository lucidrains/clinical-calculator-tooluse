from pathlib import Path
from typing import Any

from clinical_calculator_tooluse.calculators import (
    anion_gap,
    calcium_correction,
    cdai,
    chads2_vasc,
    das28_crp,
    das28_esr,
    fena,
    fib4,
    sodium_correction,
    wells_criteria_dvt,
    wells_criteria_pe,
)
from clinical_calculator_tooluse.expert_engine import ExpertEngine, load_kb, run_calculators

# constants

KB_DIR = Path(__file__).parent / 'kbs'

CF_DIGITS = 4
SCORE_DIGITS = 2
FENA_DIGITS = 3
WELLS_PE_HR_CUTOFF = 100.
CHADS_SENIOR_AGE = 75
CHADS_MID_AGE = 65
CHADS_FEMALE_OFFSET = 1.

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
)

CLINICAL_LABEL_ATTRS = (
    'two_tier_risk',
    'three_tier_risk',
    'recommendation',
    'disease_activity',
    'risk',
    'interpretation',
)

BUNDLE_FILES = dict(
    antimicrobial = 'antimicrobial_sepsis.yml',
    abr = 'acid_base_renal.yml',
    cv = 'cardiopulm_vte.yml',
    hor = 'hepato_onco_rheum.yml',
    icu = 'icu_multiorgan.yml',
)

_ENGINES: dict[str, ExpertEngine] = {}

# helpers

def run_clinical_calculators(calculator_inputs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return run_calculators(calculator_inputs, CLINICAL_CALCULATOR_FNS, label_attrs = CLINICAL_LABEL_ATTRS)

def get_engine(name: str) -> ExpertEngine:
    if name not in _ENGINES:
        _ENGINES[name] = ExpertEngine.from_file(
            KB_DIR / BUNDLE_FILES[name],
            calculators = CLINICAL_CALCULATOR_FNS,
            label_attrs = CLINICAL_LABEL_ATTRS,
        )
    return _ENGINES[name]

def extract_prefix(facts: dict[str, Any], prefix: str) -> list[str]:
    return sorted(k.split(':', 1)[1] for k in facts if k.startswith(prefix))

# bundled clinical kbs

def build_antimicrobial_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / 'antimicrobial.yml')

def build_acid_base_aki_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / 'acid_base_aki.yml')

def build_acid_base_renal_kb() -> dict[str, Any]:
    return load_kb(KB_DIR / 'acid_base_renal.yml')['hypotheses']

def build_icu_multiorgan_engine() -> ExpertEngine:
    return ExpertEngine.from_file(
        KB_DIR / BUNDLE_FILES['icu'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )

# prepopulated expert calculators

def antimicrobial_expert(
    age: int = 55,
    temperature_c: float = 37.,
    heart_rate: float = 80.,
    resp_rate: float = 16.,
    systolic_bp: float = 120.,
    wbc_k: float = 8.,
    lactate: float = 1.2,
    creatinine_mg_dl: float = 1.,
    sodium: float = 0.,
    chloride: float = 0.,
    bicarbonate: float = 0.,
    culture_site: str = 'blood',
    culture_source: str = 'unknown',
    gram: str = 'neg',
    morphology: str = 'rod',
    aerobicity: str = 'aerobic',
    growth_conformation: str = 'none',
    immunosuppressed: bool = False,
    icu_stay: bool = False,
    indwelling_catheter: bool = False,
    penicillin_allergy: bool = False,
    vancomycin_allergy: bool = False,
    metronidazole_contraindicated: bool = False,
    blood_cultures_drawn: bool = True,
    empiric_antibiotics_ordered: bool = False,
) -> dict[str, Any]:
    calcs = (
        dict(anion_gap = dict(sodium = sodium, chloride = chloride, bicarbonate = bicarbonate))
        if sodium > 0 and chloride > 0 and bicarbonate > 0 else None
    )
    facts = [
        k for k, v in (
            ('blood_cultures_drawn', blood_cultures_drawn),
            ('empiric_antibiotics_ordered', empiric_antibiotics_ordered),
        ) if v
    ]
    out = get_engine('antimicrobial').run(
        calculators = calcs,
        backward_facts = {
            'patient.age': age,
            'patient.immunosuppressed': immunosuppressed,
            'patient.icu_stay': icu_stay,
            'patient.indwelling_catheter': indwelling_catheter,
            'patient.penicillin_allergy': penicillin_allergy,
            'patient.vancomycin_allergy': vancomycin_allergy,
            'patient.metronidazole_contraindicated': metronidazole_contraindicated,
            'culture.site': culture_site,
            'culture.source': culture_source,
            'organism.gram': gram,
            'organism.morphology': morphology,
            'organism.aerobicity': aerobicity,
            'organism.growth_conformation': growth_conformation,
        },
        backward_goals = ('organism.identity', 'therapy.regimen'),
        measurements = dict(
            temperature_c = float(temperature_c),
            heart_rate = float(heart_rate),
            resp_rate = float(resp_rate),
            systolic_bp = float(systolic_bp),
            wbc_k = float(wbc_k),
            lactate = float(lactate),
            creatinine_mg_dl = float(creatinine_mg_dl),
        ),
        reactive_facts = facts,
    )

    abx_res, reactive_state = out['backward'], out['reactive']
    organisms = abx_res['goal_findings'].get('organism.identity', [])
    therapies = abx_res['goal_findings'].get('therapy.regimen', [])
    derived = reactive_state['derived_facts']

    severity = (
        'septic_shock' if 'syndrome:septic_shock' in derived else
        'sepsis' if 'syndrome:sepsis' in derived else
        'uncomplicated_bacteremia'
    )

    return dict(
        primary_organism = organisms[0]['value'] if organisms else 'undetermined',
        primary_cf = round(float(organisms[0]['cf']), CF_DIGITS) if organisms else 0.,
        severity = severity,
        recommended_therapy = therapies[0]['value'] if therapies else 'await_cultures',
        alerts = reactive_state['alerts'],
        fired_rules = int(abx_res['rules_fired']) + len(reactive_state['active_rules']),
    )

def acid_base_renal_expert(
    sodium: float = 140.,
    chloride: float = 104.,
    bicarbonate: float = 24.,
    glucose: float = 100.,
    serum_creatinine: float = 1.,
    urine_sodium: float = 0.,
    urine_creatinine: float = 0.,
    lactate: float = 1.,
    serum_ketones_positive: bool = False,
    polyuria_polydipsia: bool = False,
    kussmaul_respirations: bool = False,
    diarrhea: bool = False,
    oliguria: bool = False,
    orthostatic_hypotension: bool = False,
    muddy_brown_casts: bool = False,
    nephrotoxin_exposure: bool = False,
    hydronephrosis_or_retention: bool = False,
    hypotension: bool = False,
) -> dict[str, Any]:
    calcs: dict[str, dict[str, Any]] = dict(
        anion_gap = dict(sodium = sodium, chloride = chloride, bicarbonate = bicarbonate),
        sodium_correction = dict(sodium = sodium, glucose = glucose),
    )
    if urine_sodium > 0 and urine_creatinine > 0:
        calcs['fena'] = dict(
            serum_sodium = sodium,
            serum_creatinine = serum_creatinine,
            urine_sodium = urine_sodium,
            urine_creatinine = urine_creatinine,
        )

    flags = dict(
        serum_ketones_positive = serum_ketones_positive,
        polyuria_polydipsia = polyuria_polydipsia,
        kussmaul_respirations = kussmaul_respirations,
        diarrhea = diarrhea,
        oliguria = oliguria,
        orthostatic_hypotension = orthostatic_hypotension,
        muddy_brown_casts = muddy_brown_casts,
        nephrotoxin_exposure = nephrotoxin_exposure,
        hydronephrosis_or_retention = hydronephrosis_or_retention,
        hypotension = hypotension,
    )
    out = get_engine('abr').run(
        calculators = calcs,
        present = [k for k, v in flags.items() if v],
        absent = [k for k in ('serum_ketones_positive', 'muddy_brown_casts', 'hydronephrosis_or_retention') if not flags[k]],
        measurements = dict(
            bicarbonate = float(bicarbonate),
            glucose = float(glucose),
            serum_creatinine = float(serum_creatinine),
            lactate = float(lactate),
        ),
    )

    calc_out, inf, reactive_state = out['calculators'], out['hypotheses'], out['reactive']
    concluded_ids = [h['hypothesis_id'] for h in inf['concluded_hypotheses']]
    derived_set = {f['finding_id'] for f in inf['derived_findings']}

    acid_base_status = (
        'High Anion Gap Metabolic Acidosis' if 'high_anion_gap_acidosis' in derived_set else
        'Normal Anion Gap Metabolic Acidosis' if 'normal_anion_gap_acidosis' in derived_set else
        'Normal Acid-Base'
    )
    aki_etiology = (
        'Postrenal Obstructive AKI' if 'postrenal_obstructive_aki' in concluded_ids else
        'Intrinsic Renal AKI (ATN)' if 'intrinsic_renal_aki' in concluded_ids else
        'Prerenal AKI' if 'prerenal_aki' in concluded_ids else
        'No AKI'
    )

    res: dict[str, Any] = dict(
        concluded_diagnoses = concluded_ids,
        acid_base_status = acid_base_status,
        aki_etiology = aki_etiology,
        anion_gap = round(float(calc_out['anion_gap']['score']), SCORE_DIGITS),
        corrected_sodium = round(float(calc_out['sodium_correction']['score']), SCORE_DIGITS),
        management = extract_prefix(reactive_state['derived_facts'], 'mgmt:'),
        fired_rules = len(inf['fired_rules']) + len(reactive_state['active_rules']),
    )
    if 'fena' in calc_out:
        res['fena'] = round(float(calc_out['fena']['score']), FENA_DIGITS)
    return res

def cardiopulm_vte_expert(
    age: int = 55,
    female_sex: bool = False,
    heart_rate: float = 80.,
    acute_dyspnea: bool = False,
    pleuritic_chest_pain: bool = False,
    hypoxia: bool = False,
    hemoptysis: bool = False,
    clinical_signs_dvt: bool = False,
    alt_diagnosis_less_likely: bool = False,
    immobilization_or_surgery: bool = False,
    previous_dvt_or_pe: bool = False,
    active_malignancy: bool = False,
    unilateral_leg_swelling: bool = False,
    calf_tenderness: bool = False,
    irregularly_irregular_pulse: bool = False,
    congestive_heart_failure: bool = False,
    hypertension: bool = False,
    diabetes: bool = False,
    stroke_or_tia: bool = False,
    vascular_disease: bool = False,
    st_elevation_or_troponin: bool = False,
    crushing_chest_pain: bool = False,
    bilateral_crackles_and_elevated_bnp: bool = False,
    active_bleeding: bool = False,
    platelets_k: float = 220.,
) -> dict[str, Any]:
    present = [
        k for k, v in dict(
            acute_dyspnea = acute_dyspnea,
            pleuritic_chest_pain = pleuritic_chest_pain,
            hypoxia = hypoxia,
            hemoptysis = hemoptysis,
            unilateral_leg_swelling = unilateral_leg_swelling,
            calf_tenderness = calf_tenderness,
            active_malignancy = active_malignancy,
            irregularly_irregular_pulse = irregularly_irregular_pulse,
            st_elevation_or_troponin = st_elevation_or_troponin,
            crushing_chest_pain = crushing_chest_pain,
            bilateral_crackles_and_elevated_bnp = bilateral_crackles_and_elevated_bnp,
        ).items() if v
    ]
    out = get_engine('cv').run(
        calculators = dict(
            wells_criteria_pe = dict(
                clinical_signs_dvt = clinical_signs_dvt or (unilateral_leg_swelling and calf_tenderness),
                alt_diagnosis_less_likely = alt_diagnosis_less_likely,
                heart_rate_over_100 = heart_rate > WELLS_PE_HR_CUTOFF,
                immobilization_or_surgery = immobilization_or_surgery,
                previous_dvt_or_pe = previous_dvt_or_pe,
                hemoptysis = hemoptysis,
                active_malignancy = active_malignancy,
            ),
            wells_criteria_dvt = dict(
                active_cancer = active_malignancy,
                bedridden_or_surgery = immobilization_or_surgery,
                calf_swelling_gt_3cm = unilateral_leg_swelling,
                entire_leg_swollen = unilateral_leg_swelling,
                localized_tenderness = calf_tenderness,
                previous_dvt = previous_dvt_or_pe,
            ),
            chads2_vasc = dict(
                congestive_heart_failure = congestive_heart_failure,
                hypertension = hypertension,
                age_75_or_older = age >= CHADS_SENIOR_AGE,
                diabetes = diabetes,
                stroke_or_tia = stroke_or_tia,
                vascular_disease = vascular_disease,
                age_65_to_74 = CHADS_MID_AGE <= age < CHADS_SENIOR_AGE,
                female_sex = female_sex,
            ),
        ),
        present = present,
        measurements = dict(
            heart_rate = float(heart_rate),
            platelets_k = float(platelets_k),
            female_sex_offset = CHADS_FEMALE_OFFSET if female_sex else 0.,
        ),
        reactive_facts = ['active_bleeding'] if active_bleeding else None,
    )

    calc_out, inf, reactive_state = out['calculators'], out['hypotheses'], out['reactive']
    anticoag_vals = extract_prefix(reactive_state['derived_facts'], 'anticoag:')

    return dict(
        concluded_diagnoses = [h['hypothesis_id'] for h in inf['concluded_hypotheses']],
        anticoagulation_decision = anticoag_vals[0] if anticoag_vals else 'no_anticoagulation_indicated',
        wells_pe_score = round(float(calc_out['wells_criteria_pe']['score']), SCORE_DIGITS),
        wells_dvt_score = round(float(calc_out['wells_criteria_dvt']['score']), SCORE_DIGITS),
        chads2_vasc_score = int(round(float(calc_out['chads2_vasc']['score']))),
        alerts = reactive_state['alerts'],
        fired_rules = len(inf['fired_rules']) + len(reactive_state['active_rules']),
    )

def hepato_onco_rheum_expert(
    age: int = 55,
    ast: float = 0.,
    alt: float = 0.,
    platelets_k: float = 0.,
    calcium: float = 0.,
    albumin: float = 4.,
    pth_elevated: bool = False,
    active_malignancy: bool = False,
    altered_mental_status: bool = False,
    constipation: bool = False,
    ascites: bool = False,
    jaundice: bool = False,
    spider_angiomata: bool = False,
    symmetric_polyarthritis: bool = False,
    morning_stiffness: bool = False,
    tender_joints: int = 0,
    swollen_joints: int = 0,
    esr: float = 0.,
    global_health: float = 0.,
    active_infection: bool = False,
) -> dict[str, Any]:
    calcs: dict[str, dict[str, Any]] = {}
    if ast > 0 and alt > 0 and platelets_k > 0:
        calcs['fib4'] = dict(age = age, ast = ast, alt = alt, platelets = platelets_k, platelets_unit = '10^9/L')
    if calcium > 0:
        calcs['calcium_correction'] = dict(calcium = calcium, albumin = albumin)
    if esr > 0:
        calcs['das28_esr'] = dict(tender_count = tender_joints, swollen_count = swollen_joints, esr = esr, global_health = global_health)

    flags = dict(
        active_malignancy = active_malignancy,
        pth_elevated = pth_elevated,
        altered_mental_status = altered_mental_status,
        constipation = constipation,
        ascites = ascites,
        jaundice = jaundice,
        spider_angiomata = spider_angiomata,
        symmetric_polyarthritis = symmetric_polyarthritis,
        morning_stiffness = morning_stiffness,
    )
    out = get_engine('hor').run(
        calculators = calcs or None,
        present = [k for k, v in flags.items() if v],
        absent = [k for k in ('pth_elevated', 'active_malignancy') if not flags[k]],
        reactive_facts = ['active_infection'] if active_infection else None,
    )

    calc_out, inf, reactive_state = out['calculators'], out['hypotheses'], out['reactive']
    res: dict[str, Any] = dict(
        concluded_diagnoses = [h['hypothesis_id'] for h in inf['concluded_hypotheses']],
        management = extract_prefix(reactive_state['derived_facts'], 'mgmt:'),
        alerts = reactive_state['alerts'],
        fired_rules = len(inf['fired_rules']) + len(reactive_state['active_rules']),
    )
    for calc_key, out_key in (('fib4', 'fib4_score'), ('calcium_correction', 'corrected_calcium'), ('das28_esr', 'das28_score')):
        if calc_key in calc_out:
            res[out_key] = round(float(calc_out[calc_key]['score']), SCORE_DIGITS)
    return res

PREPOPULATED_EXPERT_CALCULATORS = dict(
    antimicrobial_expert = antimicrobial_expert,
    acid_base_renal_expert = acid_base_renal_expert,
    cardiopulm_vte_expert = cardiopulm_vte_expert,
    hepato_onco_rheum_expert = hepato_onco_rheum_expert,
)
