from math import sqrt, log, log10, exp, erf
from enum import Enum
from typing import NamedTuple

# atrial fibrillation (cha2ds2-vasc)

class CHADSVASCRecommendation(str, Enum):
    NONE = "No Anticoagulation"
    CONSIDER = "Consider Oral Anticoagulation"
    RECOMMENDED = "Oral Anticoagulation Recommended"

class CHADSVASCResult(NamedTuple):
    score: int
    recommendation: CHADSVASCRecommendation

def chads2_vasc(
    congestive_heart_failure = False,
    hypertension = False,
    age_75_or_older = False,
    diabetes = False,
    stroke_or_tia = False,
    vascular_disease = False,
    age_65_to_74 = False,
    female_sex = False
) -> CHADSVASCResult:
    # atrial fibrillation stroke risk (2024 ESC guidelines updated to CHA2DS2-VA by removing female sex criterion)

    score = (
        congestive_heart_failure +
        hypertension +
        age_75_or_older * 2 +
        diabetes +
        stroke_or_tia * 2 +
        vascular_disease +
        age_65_to_74 +
        female_sex
    )

    # adjusted score removes female sex (CHA2DS2-VA) for unified risk thresholding
    adjusted = score - female_sex

    rec = (
        CHADSVASCRecommendation.NONE if adjusted == 0 else
        CHADSVASCRecommendation.CONSIDER if adjusted == 1 else
        CHADSVASCRecommendation.RECOMMENDED
    )

    return CHADSVASCResult(score, rec)


# wells criteria

# pulmonary embolus

class PETwoTierRisk(str, Enum):
    LIKELY = "PE Likely"
    UNLIKELY = "PE Unlikely"

class PEThreeTierRisk(str, Enum):
    LOW = "Low Risk"
    MODERATE = "Moderate Risk"
    HIGH = "High Risk"

class PEResult(NamedTuple):
    score: float
    two_tier_risk: PETwoTierRisk
    three_tier_risk: PEThreeTierRisk

PE_WEIGHTS = dict(
    clinical_signs_dvt = 3.0,
    alt_diagnosis_less_likely = 3.0,
    heart_rate_over_100 = 1.5,
    immobilization_or_surgery = 1.5,
    previous_dvt_or_pe = 1.5,
    hemoptysis = 1.0,
    active_malignancy = 1.0
)

def wells_criteria_pe(**kwargs) -> PEResult:
    unknown = set(kwargs) - set(PE_WEIGHTS)
    if unknown:
        raise ValueError(f'unknown wells_criteria_pe criteria: {sorted(unknown)}; valid: {sorted(PE_WEIGHTS)}')
    score = sum(PE_WEIGHTS[k] for k, v in kwargs.items() if v)

    two_tier = PETwoTierRisk.LIKELY if score > 4.0 else PETwoTierRisk.UNLIKELY

    three_tier = (
        PEThreeTierRisk.LOW if score < 2.0 else
        PEThreeTierRisk.MODERATE if score <= 6.0 else
        PEThreeTierRisk.HIGH
    )

    return PEResult(score, two_tier, three_tier)

# deep vein thrombosis

class DVTTwoTierRisk(str, Enum):
    LIKELY = "DVT Likely"
    UNLIKELY = "DVT Unlikely"

class DVTThreeTierRisk(str, Enum):
    LOW = "Low Risk"
    MODERATE = "Moderate Risk"
    HIGH = "High Risk"

class DVTResult(NamedTuple):
    score: float
    two_tier_risk: DVTTwoTierRisk
    three_tier_risk: DVTThreeTierRisk

DVT_WEIGHTS = dict(
    active_cancer = 1,
    paralysis_paresis_or_immobilization = 1,
    bedridden_or_surgery = 1,
    calf_swelling_gt_3cm = 1,
    collateral_superficial_veins = 1,
    entire_leg_swollen = 1,
    localized_tenderness = 1,
    pitting_edema = 1,
    previous_dvt = 1,
    alt_diagnosis_as_likely = -2
)

def wells_criteria_dvt(**kwargs) -> DVTResult:
    unknown = set(kwargs) - set(DVT_WEIGHTS)
    if unknown:
        raise ValueError(f'unknown wells_criteria_dvt criteria: {sorted(unknown)}; valid: {sorted(DVT_WEIGHTS)}')
    score = sum(DVT_WEIGHTS[k] for k, v in kwargs.items() if v)

    two_tier = DVTTwoTierRisk.LIKELY if score >= 2 else DVTTwoTierRisk.UNLIKELY

    three_tier = (
        DVTThreeTierRisk.LOW if score <= 0 else
        DVTThreeTierRisk.MODERATE if score <= 2 else
        DVTThreeTierRisk.HIGH
    )

    return DVTResult(score, two_tier, three_tier)


# rheumatoid arthritis

class DAS28DiseaseActivity(str, Enum):
    REMISSION = "Remission"
    LOW = "Low Disease Activity"
    MODERATE = "Moderate Disease Activity"
    HIGH = "High Disease Activity"

class DAS28Result(NamedTuple):
    score: float
    disease_activity: DAS28DiseaseActivity

class CDAIResult(NamedTuple):
    score: float
    disease_activity: DAS28DiseaseActivity

def das28_activity(score: float) -> DAS28DiseaseActivity:
    return (
        DAS28DiseaseActivity.REMISSION if score <= 2.6 else
        DAS28DiseaseActivity.LOW if score <= 3.2 else
        DAS28DiseaseActivity.MODERATE if score <= 5.1 else
        DAS28DiseaseActivity.HIGH
    )

def das28_esr(tender_count: int, swollen_count: int, esr: float, global_health: float) -> DAS28Result:
    # esr

    score = (
        0.56 * sqrt(tender_count) +
        0.28 * sqrt(swollen_count) +
        0.70 * log(esr) +
        0.014 * global_health
    )
    return DAS28Result(score, das28_activity(score))

def das28_crp(tender_count: int, swollen_count: int, crp: float, global_health: float) -> DAS28Result:
    # crp

    score = (
        0.56 * sqrt(tender_count) +
        0.28 * sqrt(swollen_count) +
        0.36 * log(crp + 1) +
        0.014 * global_health +
        0.96
    )
    return DAS28Result(score, das28_activity(score))

def cdai_activity(score: float) -> DAS28DiseaseActivity:
    return (
        DAS28DiseaseActivity.REMISSION if score <= 2.8 else
        DAS28DiseaseActivity.LOW if score <= 10.0 else
        DAS28DiseaseActivity.MODERATE if score <= 22.0 else
        DAS28DiseaseActivity.HIGH
    )

def cdai(tender_count: int, swollen_count: int, patient_global: float, provider_global: float) -> CDAIResult:
    # cdai (lab-free option)

    score = float(tender_count + swollen_count + patient_global + provider_global)
    return CDAIResult(score, cdai_activity(score))


# lab unit conversions

CREATININE_TO_MG_DL = {
    'mg/dl': 1.,
    'umol/l': 1. / 88.4,
    'micromol/l': 1. / 88.4
}

CALCIUM_TO_MG_DL = {
    'mg/dl': 1.,
    'mmol/l': 4.008,
    'meq/l': 2.004,
    'g/l': 100.
}

ALBUMIN_TO_G_DL = {
    'g/dl': 1.,
    'g/l': 0.1,
    'mg/dl': 1e-3
}

BILIRUBIN_TO_MG_DL = {
    'mg/dl': 1.,
    'umol/l': 1. / 17.1,
    'micromol/l': 1. / 17.1
}

GLUCOSE_TO_MG_DL = {
    'mg/dl': 1.,
    'mmol/l': 18.0182,
    'g/l': 100.
}

PLATELETS_TO_10E9_L = {
    '10^9/l': 1.,
    'x10^9/l': 1.,
    'k/ul': 1.,
    '10^3/ul': 1.,
    'x10^3/ul': 1.,
    '10^3/mm^3': 1.,
    'k/mm^3': 1.,
    'billion/l': 1.,
    '10^4/ul': 10.,
    'x10^4/ul': 10.,
    '10^4/mm^3': 10.,
    'x10^4/mm^3': 10.,
    'ul': 1e-3,
    '/ul': 1e-3,
    'mm^3': 1e-3,
    '/mm^3': 1e-3,
    'cells/ul': 1e-3,
    'perul': 1e-3,
    'l': 1e-9,
    '/l': 1e-9,
    'cells/l': 1e-9
}

ELECTROLYTE_TO_MEQ_L = {
    'meq/l': 1.,
    'mmol/l': 1.,
    'meq/dl': 10.,
    'mmol/dl': 10.,
    'mmol/ml': 1000.,
    'meq/ml': 1000.
}

def convert_unit(val: float, unit: str, factors: dict[str, float], name: str) -> float:
    key = unit.strip().lower().replace('µ', 'u').replace('μ', 'u').replace(' ', '')
    if key not in factors:
        raise ValueError(f'unsupported {name} unit: {unit}')
    return float(val) * factors[key]

def to_meq_l(val: float, unit: str = 'mEq/L', molar_mass: float | None = None) -> float:
    factors = dict(ELECTROLYTE_TO_MEQ_L)
    if molar_mass is not None:
        factors['mg/dl'] = 10. / molar_mass
    return convert_unit(val, unit, factors, 'electrolyte')

def to_mg_dl_creatinine(val: float, unit: str = 'mg/dL') -> float:
    return convert_unit(val, unit, CREATININE_TO_MG_DL, 'creatinine')

def to_mg_dl_calcium(val: float, unit: str = 'mg/dL') -> float:
    return convert_unit(val, unit, CALCIUM_TO_MG_DL, 'calcium')

def to_g_dl_albumin(val: float, unit: str = 'g/dL') -> float:
    return convert_unit(val, unit, ALBUMIN_TO_G_DL, 'albumin')

def to_mg_dl_bilirubin(val: float, unit: str = 'mg/dL') -> float:
    return convert_unit(val, unit, BILIRUBIN_TO_MG_DL, 'bilirubin')

def to_mg_dl_glucose(val: float, unit: str = 'mg/dL') -> float:
    return convert_unit(val, unit, GLUCOSE_TO_MG_DL, 'glucose')

def to_10e9_platelets(val: float, unit: str = '10^9/L') -> float:
    return convert_unit(val, unit, PLATELETS_TO_10E9_L, 'platelet')


# fractional excretion of sodium (fena)

class FENaInterpretation(str, Enum):
    PRERENAL = "Prerenal"
    INDETERMINATE = "Indeterminate"
    INTRINSIC_RENAL = "Intrinsic Renal"

class FENaResult(NamedTuple):
    score: float
    interpretation: FENaInterpretation

def fena(
    serum_sodium: float,
    serum_creatinine: float,
    urine_sodium: float,
    urine_creatinine: float,
    serum_sodium_unit: str = 'mEq/L',
    serum_creatinine_unit: str = 'mg/dL',
    urine_sodium_unit: str = 'mEq/L',
    urine_creatinine_unit: str = 'mg/dL'
) -> FENaResult:
    sna = to_meq_l(serum_sodium, serum_sodium_unit, molar_mass = 22.99)
    scr = to_mg_dl_creatinine(serum_creatinine, serum_creatinine_unit)
    una = to_meq_l(urine_sodium, urine_sodium_unit, molar_mass = 22.99)
    ucr = to_mg_dl_creatinine(urine_creatinine, urine_creatinine_unit)

    if sna <= 0 or ucr <= 0:
        raise ValueError('serum_sodium and urine_creatinine must be positive')

    pct = (100. * scr * una) / (sna * ucr)

    interp = (
        FENaInterpretation.PRERENAL if pct < 1.0 else
        FENaInterpretation.INDETERMINATE if pct <= 2.0 else
        FENaInterpretation.INTRINSIC_RENAL
    )
    return FENaResult(pct, interp)


# anion gap

class AnionGapInterpretation(str, Enum):
    LOW = "Low Anion Gap"
    NORMAL = "Normal Anion Gap"
    HIGH = "High Anion Gap"

class AnionGapResult(NamedTuple):
    score: float
    interpretation: AnionGapInterpretation

def anion_gap(
    sodium: float,
    chloride: float,
    bicarbonate: float,
    sodium_unit: str = 'mEq/L',
    chloride_unit: str = 'mEq/L',
    bicarbonate_unit: str = 'mEq/L'
) -> AnionGapResult:
    na = to_meq_l(sodium, sodium_unit, molar_mass = 22.99)
    cl = to_meq_l(chloride, chloride_unit, molar_mass = 35.45)
    hco3 = to_meq_l(bicarbonate, bicarbonate_unit, molar_mass = 61.0168)

    gap = na - (cl + hco3)

    interp = (
        AnionGapInterpretation.LOW if gap < 8.0 else
        AnionGapInterpretation.NORMAL if gap <= 12.0 else
        AnionGapInterpretation.HIGH
    )
    return AnionGapResult(gap, interp)


# calcium correction for hypoalbuminemia

class CalciumInterpretation(str, Enum):
    HYPOCALCEMIA = "Hypocalcemia"
    NORMAL = "Normal Corrected Calcium"
    HYPERCALCEMIA = "Hypercalcemia"

class CorrectedCalciumResult(NamedTuple):
    score: float
    interpretation: CalciumInterpretation

def calcium_correction(
    calcium: float,
    albumin: float,
    normal_albumin: float = 4.0,
    calcium_unit: str = 'mg/dL',
    albumin_unit: str = 'g/dL'
) -> CorrectedCalciumResult:
    ca = to_mg_dl_calcium(calcium, calcium_unit)
    alb = to_g_dl_albumin(albumin, albumin_unit)

    corrected = ca + 0.8 * (float(normal_albumin) - alb)

    interp = (
        CalciumInterpretation.HYPOCALCEMIA if corrected < 8.5 else
        CalciumInterpretation.NORMAL if corrected <= 10.5 else
        CalciumInterpretation.HYPERCALCEMIA
    )
    return CorrectedCalciumResult(corrected, interp)


# sodium correction for hyperglycemia (Hillier, 1999)

class SodiumInterpretation(str, Enum):
    HYPONATREMIA = "Hyponatremia"
    NORMAL = "Normal Corrected Sodium"
    HYPERNATREMIA = "Hypernatremia"

class CorrectedSodiumResult(NamedTuple):
    score: float
    interpretation: SodiumInterpretation

def sodium_correction(
    sodium: float,
    glucose: float,
    sodium_unit: str = 'mEq/L',
    glucose_unit: str = 'mg/dL'
) -> CorrectedSodiumResult:
    na = to_meq_l(sodium, sodium_unit, molar_mass = 22.99)
    glu = to_mg_dl_glucose(glucose, glucose_unit)

    corrected = na + 0.024 * (glu - 100.)

    interp = (
        SodiumInterpretation.HYPONATREMIA if corrected < 135. else
        SodiumInterpretation.NORMAL if corrected <= 145. else
        SodiumInterpretation.HYPERNATREMIA
    )
    return CorrectedSodiumResult(corrected, interp)


# fibrosis-4 (fib-4) index

class FIB4Risk(str, Enum):
    LOW = "Low Risk of Advanced Fibrosis"
    INDETERMINATE = "Indeterminate Risk"
    HIGH = "High Risk of Advanced Fibrosis"

class FIB4Result(NamedTuple):
    score: float
    risk: FIB4Risk

def fib4(
    age: float,
    ast: float,
    alt: float,
    platelets: float,
    platelets_unit: str = '10^9/L'
) -> FIB4Result:
    plt = to_10e9_platelets(platelets, platelets_unit)
    if plt <= 0 or float(alt) <= 0:
        raise ValueError('platelets and alt must be positive')

    score = (float(age) * float(ast)) / (plt * sqrt(float(alt)))

    risk = (
        FIB4Risk.LOW if score < 1.30 else
        FIB4Risk.INDETERMINATE if score <= 2.67 else
        FIB4Risk.HIGH
    )
    return FIB4Result(score, risk)


# ckd-epi 2021 creatinine egfr (race-free, Inker et al. NEJM 2021)

class CKDStage(str, Enum):
    G1 = "G1 Normal or High (>=90)"
    G2 = "G2 Mildly Decreased (60-89)"
    G3A = "G3a Mildly to Moderately Decreased (45-59)"
    G3B = "G3b Moderately to Severely Decreased (30-44)"
    G4 = "G4 Severely Decreased (15-29)"
    G5 = "G5 Kidney Failure (<15)"

class CKDEPIResult(NamedTuple):
    score: float
    interpretation: CKDStage

def ckd_epi_egfr(
    age: float,
    serum_creatinine: float,
    female_sex: bool = False,
    serum_creatinine_unit: str = 'mg/dL',
) -> CKDEPIResult:
    age_f = float(age)
    scr = to_mg_dl_creatinine(serum_creatinine, serum_creatinine_unit)
    if age_f <= 0 or scr <= 0:
        raise ValueError('age and serum_creatinine must be positive')

    kappa = 0.7 if female_sex else 0.9
    alpha = -0.241 if female_sex else -0.302
    sex_factor = 1.012 if female_sex else 1.0
    ratio = scr / kappa

    score = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age_f) * sex_factor

    stage = (
        CKDStage.G1 if score >= 90.0 else
        CKDStage.G2 if score >= 60.0 else
        CKDStage.G3A if score >= 45.0 else
        CKDStage.G3B if score >= 30.0 else
        CKDStage.G4 if score >= 15.0 else
        CKDStage.G5
    )
    return CKDEPIResult(score, stage)


# cockcroft-gault creatinine clearance (with AdjBW when height_cm provided and weight > IBW)

class RenalFunctionTier(str, Enum):
    NORMAL = "Normal (>=60 mL/min)"
    MODERATE = "Moderate Renal Impairment (30-59 mL/min)"
    SEVERE = "Severe Renal Impairment (15-29 mL/min)"
    KIDNEY_FAILURE = "Kidney Failure (<15 mL/min)"

class CockcroftGaultResult(NamedTuple):
    score: float
    interpretation: RenalFunctionTier

def cockcroft_gault(
    age: float,
    weight_kg: float,
    serum_creatinine: float,
    female_sex: bool = False,
    height_cm: float = 0.0,
    serum_creatinine_unit: str = 'mg/dL',
) -> CockcroftGaultResult:
    age_f = float(age)
    wt = float(weight_kg)
    scr = to_mg_dl_creatinine(serum_creatinine, serum_creatinine_unit)
    if age_f <= 0 or wt <= 0 or scr <= 0:
        raise ValueError('age, weight_kg, and serum_creatinine must be positive')

    wt_used = wt
    if float(height_cm) > 0.0:
        base = 45.5 if female_sex else 50.0
        ibw = max(30.0, base + 2.3 * (float(height_cm) / 2.54 - 60.0))
        wt_used = wt if wt <= ibw else (ibw + 0.4 * (wt - ibw))

    sex_factor = 0.85 if female_sex else 1.0
    score = max(0.0, ((140.0 - age_f) * wt_used) / (72.0 * scr) * sex_factor)

    interp = (
        RenalFunctionTier.NORMAL if score >= 60.0 else
        RenalFunctionTier.MODERATE if score >= 30.0 else
        RenalFunctionTier.SEVERE if score >= 15.0 else
        RenalFunctionTier.KIDNEY_FAILURE
    )
    return CockcroftGaultResult(score, interp)


# child-turcotte-pugh (child-pugh) cirrhosis severity score

class ChildPughClass(str, Enum):
    A = "Child-Pugh Class A (Mild Hepatic Impairment, 5-6)"
    B = "Child-Pugh Class B (Moderate Hepatic Impairment, 7-9)"
    C = "Child-Pugh Class C (Severe Hepatic Impairment, 10-15)"

class ChildPughResult(NamedTuple):
    score: int
    interpretation: ChildPughClass

_ASCITES_POINTS = {
    'none': 1, 'absent': 1, 'no': 1, '0': 1,
    'mild': 2, 'slight': 2, 'moderate': 2, 'controlled': 2, 'diuretic_responsive': 2, '1': 2, '2': 2,
    'severe': 3, 'tense': 3, 'refractory': 3, 'diuretic_refractory': 3, '3': 3,
}

_ENCEPH_POINTS = {
    'none': 1, 'absent': 1, 'no': 1, 'grade_0': 1, '0': 1,
    'mild': 2, 'moderate': 2, 'grade_1': 2, 'grade_2': 2, 'grade_1_2': 2, '1': 2, '2': 2,
    'severe': 3, 'grade_3': 3, 'grade_4': 3, 'grade_3_4': 3, 'coma': 3, '3': 3, '4': 3,
}

def child_pugh(
    bilirubin: float,
    albumin: float,
    inr: float,
    ascites: str = 'none',
    encephalopathy: str = 'none',
    bilirubin_unit: str = 'mg/dL',
    albumin_unit: str = 'g/dL',
) -> ChildPughResult:
    bili = to_mg_dl_bilirubin(bilirubin, bilirubin_unit)
    alb = to_g_dl_albumin(albumin, albumin_unit)
    inr_f = float(inr)
    if bili < 0 or alb <= 0 or inr_f <= 0:
        raise ValueError('bilirubin must be non-negative and albumin/inr must be positive')

    asc_key = str(ascites).strip().lower().replace('-', '_').replace(' ', '_')
    enc_key = str(encephalopathy).strip().lower().replace('-', '_').replace(' ', '_')
    if asc_key not in _ASCITES_POINTS:
        raise ValueError(f'unsupported ascites grade: {ascites!r}')
    if enc_key not in _ENCEPH_POINTS:
        raise ValueError(f'unsupported encephalopathy grade: {encephalopathy!r}')

    bili_pts = 1 if bili < 2.0 else (2 if bili <= 3.0 else 3)
    alb_pts = 1 if alb > 3.5 else (2 if alb >= 2.8 else 3)
    inr_pts = 1 if inr_f < 1.7 else (2 if inr_f <= 2.3 else 3)
    score = bili_pts + alb_pts + inr_pts + _ASCITES_POINTS[asc_key] + _ENCEPH_POINTS[enc_key]

    cls = (
        ChildPughClass.A if score <= 6 else
        ChildPughClass.B if score <= 9 else
        ChildPughClass.C
    )
    return ChildPughResult(score, cls)


# pediatric bedside schwartz egfr (Schwartz et al., JASN 2009; validated ages 1-17y)

HEIGHT_TO_CM = {
    'cm': 1.,
    'm': 100.,
    'mm': 0.1,
    'in': 2.54,
    'inch': 2.54,
    'inches': 2.54,
    'ft': 30.48,
    'feet': 30.48,
}

def to_cm_height(val: float, unit: str = 'cm') -> float:
    return convert_unit(val, unit, HEIGHT_TO_CM, 'height')

class BedsideSchwartzResult(NamedTuple):
    score: float
    interpretation: CKDStage

def bedside_schwartz_egfr(
    height_cm: float,
    serum_creatinine: float,
    height_unit: str = 'cm',
    serum_creatinine_unit: str = 'mg/dL',
) -> BedsideSchwartzResult:
    # CKiD Bedside Schwartz (2009): eGFR (mL/min/1.73m^2) = 0.413 * height_cm / SCr (mg/dL)
    ht = to_cm_height(height_cm, height_unit)
    scr = to_mg_dl_creatinine(serum_creatinine, serum_creatinine_unit)
    if ht <= 0 or scr <= 0:
        raise ValueError('height_cm and serum_creatinine must be positive')

    score = 0.413 * ht / scr

    stage = (
        CKDStage.G1 if score >= 90.0 else
        CKDStage.G2 if score >= 60.0 else
        CKDStage.G3A if score >= 45.0 else
        CKDStage.G3B if score >= 30.0 else
        CKDStage.G4 if score >= 15.0 else
        CKDStage.G5
    )
    return BedsideSchwartzResult(score, stage)


# phoenix pediatric sepsis & septic shock criteria (SCCM / JAMA 2024; Schlapbach & Sanchez-Pinto et al.)

class PhoenixSepsisClassification(str, Enum):
    NO_SEPSIS = "No Phoenix Sepsis (<2 points)"
    SEPSIS = "Phoenix Pediatric Sepsis (>=2 points)"
    SEPTIC_SHOCK = "Phoenix Pediatric Septic Shock (Sepsis + >=1 CV point)"

class PhoenixSepsisResult(NamedTuple):
    score: int
    classification: PhoenixSepsisClassification
    sepsis: bool
    septic_shock: bool
    respiratory_score: int
    cardiovascular_score: int
    coagulation_score: int
    neurologic_score: int
    phoenix8_score: int

def _phoenix_map_points(age_months: float, map_mmhg: float | None) -> int:
    if map_mmhg is None:
        return 0
    m = float(map_mmhg)
    if age_months < 1.0:
        return int(m < 17.0) + int(m < 31.0)
    if age_months < 12.0:
        return int(m < 25.0) + int(m < 39.0)
    if age_months < 24.0:
        return int(m < 31.0) + int(m < 44.0)
    if age_months < 60.0:
        return int(m < 32.0) + int(m < 45.0)
    if age_months < 144.0:
        return int(m < 36.0) + int(m < 49.0)
    return int(m < 38.0) + int(m < 52.0)

def _phoenix_renal_points(age_months: float, serum_creatinine: float | None) -> int:
    if serum_creatinine is None:
        return 0
    scr = float(serum_creatinine)
    if age_months < 1.0:
        return int(scr >= 0.8)
    if age_months < 12.0:
        return int(scr >= 0.3)
    if age_months < 24.0:
        return int(scr >= 0.4)
    if age_months < 60.0:
        return int(scr >= 0.6)
    if age_months < 144.0:
        return int(scr >= 0.7)
    return int(scr >= 1.0)

def phoenix_sepsis_score(
    age_months: float,
    map_mmhg: float | None = None,
    lactate: float | None = None,
    vasoactives: int = 0,
    pf_ratio: float | None = None,
    sf_ratio: float | None = None,
    imv: bool = False,
    other_respiratory_support: bool = False,
    platelets: float | None = None,
    inr: float | None = None,
    d_dimer: float | None = None,
    fibrinogen: float | None = None,
    gcs: int | None = None,
    fixed_pupils: bool = False,
    spo2: float | None = None,
    fio2: float | None = None,
    sbp: float | None = None,
    dbp: float | None = None,
    glucose: float | None = None,
    anc: float | None = None,
    alc: float | None = None,
    serum_creatinine: float | None = None,
    bilirubin: float | None = None,
    alt: float | None = None,
) -> PhoenixSepsisResult:
    am = float(age_months)
    if am < 0.0 or am >= 216.0:
        raise ValueError(f'Phoenix Pediatric Sepsis Criteria apply strictly to ages < 18y (0 <= age_months < 216), got {age_months}')

    # Auto-derive MAP from SBP/DBP if needed: MAP = (2/3)*DBP + (1/3)*SBP
    if map_mmhg is None and sbp is not None and dbp is not None:
        map_mmhg = (2.0 * float(dbp) + float(sbp)) / 3.0

    # JAMA 2024 SpO2/FiO2 validity rule: SpO2/FiO2 is ONLY valid when SpO2 <= 97%
    eff_sf = sf_ratio
    if spo2 is not None:
        if float(spo2) > 97.0:
            eff_sf = None
        elif eff_sf is None and fio2 is not None and float(fio2) > 0.0:
            eff_sf = float(spo2) / float(fio2)

    # 1. Respiratory (0-3 pts)
    pf = float(pf_ratio) if pf_ratio is not None else 500.0
    sf = float(eff_sf) if eff_sf is not None else 500.0
    has_support = bool(imv or other_respiratory_support)
    resp = (
        (int(pf < 100.0 or sf < 148.0) + int(pf < 200.0 or sf < 220.0)) if imv else 0
    ) + (int(pf < 400.0 or sf < 292.0) if has_support else 0)

    # 2. Cardiovascular (0-6 pts)
    vas = max(0, int(vasoactives))
    vas_pts = int(vas > 0) + int(vas > 1)
    lac_pts = (int(float(lactate) >= 5.0) + int(float(lactate) >= 11.0)) if lactate is not None else 0
    map_pts = _phoenix_map_points(am, map_mmhg)
    card = vas_pts + lac_pts + map_pts

    # 3. Coagulation (0-2 pts, capped at 2)
    coag = min(
        2,
        (int(float(platelets) < 100.0) if platelets is not None else 0)
        + (int(float(inr) > 1.3) if inr is not None else 0)
        + (int(float(d_dimer) > 2.0) if d_dimer is not None else 0)
        + (int(float(fibrinogen) < 100.0) if fibrinogen is not None else 0),
    )

    # 4. Neurologic (0-2 pts, capped at 2)
    neuro = min(2, (2 if fixed_pupils else 0) + (int(int(gcs) <= 10) if gcs is not None else 0))

    total = resp + card + coag + neuro
    is_sepsis = total >= 2
    is_shock = is_sepsis and card >= 1

    # Phoenix-8 extended 4 organs (each 0 or 1)
    endo = int(float(glucose) < 50.0 or float(glucose) > 150.0) if glucose is not None else 0
    immu = int((anc is not None and float(anc) < 0.5) or (alc is not None and float(alc) < 1.0))
    renal = _phoenix_renal_points(am, serum_creatinine)
    hepatic = int((bilirubin is not None and float(bilirubin) >= 4.0) or (alt is not None and float(alt) > 102.0))
    total8 = total + endo + immu + renal + hepatic

    classification = (
        PhoenixSepsisClassification.SEPTIC_SHOCK if is_shock else
        PhoenixSepsisClassification.SEPSIS if is_sepsis else
        PhoenixSepsisClassification.NO_SEPSIS
    )
    return PhoenixSepsisResult(
        score = total,
        classification = classification,
        sepsis = is_sepsis,
        septic_shock = is_shock,
        respiratory_score = resp,
        cardiovascular_score = card,
        coagulation_score = coag,
        neurologic_score = neuro,
        phoenix8_score = total8,
    )


# nephrology: ckd-epi 2021 combined cr-cysc egfr (inker et al., nejm 2021)

CYSTATIN_C_TO_MG_L = {
    'mg/l': 1.0,
    'ug/ml': 1.0,
    'mcg/ml': 1.0,
    'mg/dl': 10.0,
}

UACR_TO_MG_G = {
    'mg/g': 1.0,
    'ug/mg': 1.0,
    'mcg/mg': 1.0,
    'mg/mmol': 8.84,
    'g/g': 1000.0,
}

PHOSPHORUS_TO_MG_DL = {
    'mg/dl': 1.0,
    'mmol/l': 3.097,
}

def to_mg_l_cystatin_c(val: float, unit: str = 'mg/L') -> float:
    return convert_unit(val, unit, CYSTATIN_C_TO_MG_L, 'cystatin_c')

def to_mg_g_uacr(val: float, unit: str = 'mg/g') -> float:
    return convert_unit(val, unit, UACR_TO_MG_G, 'uacr')

def to_mg_dl_phosphorus(val: float, unit: str = 'mg/dL') -> float:
    return convert_unit(val, unit, PHOSPHORUS_TO_MG_DL, 'phosphorus')

class CKDEpiCrCysCResult(NamedTuple):
    score: float
    interpretation: CKDStage

def ckd_epi_cr_cysc_egfr(
    age: float,
    sex: str,
    serum_creatinine: float,
    cystatin_c: float,
    serum_creatinine_unit: str = 'mg/dL',
    cystatin_c_unit: str = 'mg/L',
) -> CKDEpiCrCysCResult:
    # Inker LA et al., NEJM 2021 race-free CKD-EPI combined Cr-CysC equation (KDIGO 2024 preferred confirmatory eGFR)
    age_f = float(age)
    if age_f < 18.0:
        raise ValueError('ckd_epi_cr_cysc_egfr is validated for adults >= 18 years')
    scr = to_mg_dl_creatinine(serum_creatinine, serum_creatinine_unit)
    cysc = to_mg_l_cystatin_c(cystatin_c, cystatin_c_unit)
    if scr <= 0 or cysc <= 0:
        raise ValueError('serum_creatinine and cystatin_c must be positive')

    s = str(sex).strip().lower()
    if s in ('f', 'female'):
        kappa, alpha, sex_mult = 0.7, -0.219, 0.963
    elif s in ('m', 'male'):
        kappa, alpha, sex_mult = 0.9, -0.144, 1.0
    else:
        raise ValueError(f'unsupported sex: {sex!r}; expected male/female')

    sr = scr / kappa
    cr = cysc / 0.8
    egfr = (
        135.0
        * (min(sr, 1.0) ** alpha) * (max(sr, 1.0) ** -0.544)
        * (min(cr, 1.0) ** -0.323) * (max(cr, 1.0) ** -0.778)
        * (0.9961 ** age_f) * sex_mult
    )
    stage = (
        CKDStage.G1 if egfr >= 90.0 else
        CKDStage.G2 if egfr >= 60.0 else
        CKDStage.G3A if egfr >= 45.0 else
        CKDStage.G3B if egfr >= 30.0 else
        CKDStage.G4 if egfr >= 15.0 else
        CKDStage.G5
    )
    return CKDEpiCrCysCResult(egfr, stage)


# nephrology: kidney failure risk equation (tangri et al., jama 2016; kdigo 2024 referral thresholds)

class KFRERiskTier(str, Enum):
    LOW = "Low 5-Year Risk (<3%, Primary Care Monitoring)"
    NEPHROLOGY_REFERRAL = "Elevated 5-Year Risk (3-5%+, KDIGO Nephrology Referral Threshold)"
    MULTIDISCIPLINARY = "High 2-Year Risk (>=10%, Multidisciplinary CKD Care)"
    KRT_PLANNING = "Very High 2-Year Risk (>=40%, KRT & Vascular Access Planning)"

class KFREResult(NamedTuple):
    score: float
    risk_2yr_pct: float
    risk_5yr_pct: float
    equation_vars: int
    classification: KFRERiskTier

def kfre(
    age: float,
    sex: str,
    egfr: float,
    uacr: float,
    uacr_unit: str = 'mg/g',
    region: str = 'north_america',
    albumin: float | None = None,
    phosphorus: float | None = None,
    bicarbonate: float | None = None,
    calcium: float | None = None,
    albumin_unit: str = 'g/dL',
    phosphorus_unit: str = 'mg/dL',
    calcium_unit: str = 'mg/dL',
) -> KFREResult:
    # Tangri N et al., JAMA 2016;315(2):164-174 recalibrated 4-variable & 8-variable KFRE
    age_f = float(age)
    egfr_f = float(egfr)
    acr = to_mg_g_uacr(uacr, uacr_unit)
    if age_f <= 0 or egfr_f <= 0 or acr <= 0:
        raise ValueError('age, egfr, and uacr must be positive')

    s = str(sex).strip().lower()
    if s in ('m', 'male'):
        male = 1.0
    elif s in ('f', 'female'):
        male = 0.0
    else:
        raise ValueError(f'unsupported sex: {sex!r}; expected male/female')

    reg = str(region).strip().lower().replace('-', '_').replace(' ', '_')
    if reg not in ('north_america', 'non_north_america'):
        raise ValueError(f'unsupported region: {region!r}; expected north_america or non_north_america')

    age_10 = age_f / 10.0 - 7.036
    male_c = male - 0.5642
    egfr_5 = egfr_f / 5.0 - 7.222
    ln_acr = log(max(acr, 0.1)) - 5.137

    use_8var = all(x is not None for x in (albumin, phosphorus, bicarbonate, calcium))
    if use_8var:
        alb = to_g_dl_albumin(float(albumin), albumin_unit)
        phos = to_mg_dl_phosphorus(float(phosphorus), phosphorus_unit)
        hco3 = float(bicarbonate)
        ca = to_mg_dl_calcium(float(calcium), calcium_unit)
        lp = (
            -0.1992 * age_10 + 0.1602 * male_c - 0.4919 * egfr_5 + 0.3364 * ln_acr
            - 0.3441 * (alb - 3.997) + 0.2604 * (phos - 3.916)
            - 0.07354 * (hco3 - 25.57) - 0.2228 * (ca - 9.355)
        )
        s0_2, s0_5 = (0.9830, 0.9365) if reg == 'north_america' else (0.9865, 0.9535)
        nvars = 8
    else:
        lp = -0.2201 * age_10 + 0.2467 * male_c - 0.5567 * egfr_5 + 0.4510 * ln_acr
        s0_2, s0_5 = (0.9832, 0.9365) if reg == 'north_america' else (0.9878, 0.9570)
        nvars = 4

    hr = exp(lp)
    r2 = max(0.0, min(100.0, 100.0 * (1.0 - (s0_2 ** hr))))
    r5 = max(0.0, min(100.0, 100.0 * (1.0 - (s0_5 ** hr))))

    tier = (
        KFRERiskTier.KRT_PLANNING if r2 >= 40.0 else
        KFRERiskTier.MULTIDISCIPLINARY if r2 >= 10.0 else
        KFRERiskTier.NEPHROLOGY_REFERRAL if r5 >= 3.0 else
        KFRERiskTier.LOW
    )
    return KFREResult(score = round(r5, 2), risk_2yr_pct = round(r2, 2), risk_5yr_pct = round(r5, 2), equation_vars = nvars, classification = tier)


# nephrology: kdigo 2012 acute kidney injury staging

class KDIGOAKIStage(str, Enum):
    NONE = "No AKI (Stage 0)"
    STAGE_1 = "KDIGO AKI Stage 1"
    STAGE_2 = "KDIGO AKI Stage 2"
    STAGE_3 = "KDIGO AKI Stage 3"

class KDIGOAKIResult(NamedTuple):
    score: int
    classification: KDIGOAKIStage
    scr_stage: int
    uo_stage: int
    scr_ratio: float | None

def kdigo_aki_stage(
    serum_creatinine: float,
    baseline_creatinine: float | None = None,
    creatinine_increase_48h: float | None = None,
    urine_output_ml_kg_h: float | None = None,
    oliguria_hours: float | None = None,
    on_rrt: bool = False,
    age_years: float | None = None,
    egfr: float | None = None,
    serum_creatinine_unit: str = 'mg/dL',
) -> KDIGOAKIResult:
    # KDIGO 2012 Clinical Practice Guideline for Acute Kidney Injury
    scr = to_mg_dl_creatinine(serum_creatinine, serum_creatinine_unit)
    if scr <= 0:
        raise ValueError('serum_creatinine must be positive')

    ratio: float | None = None
    scr_stage = 0
    if baseline_creatinine is not None:
        base = to_mg_dl_creatinine(baseline_creatinine, serum_creatinine_unit)
        if base <= 0:
            raise ValueError('baseline_creatinine must be positive')
        ratio = scr / base
        if ratio >= 3.0:
            scr_stage = 3
        elif ratio >= 2.0:
            scr_stage = 2
        elif ratio >= 1.5:
            scr_stage = 1

    if creatinine_increase_48h is not None:
        delta = to_mg_dl_creatinine(creatinine_increase_48h, serum_creatinine_unit)
        if delta >= 0.3:
            scr_stage = max(scr_stage, 1)

    # KDIGO Stage 3 absolute SCr >= 4.0 mg/dL (requires acute rise >= 0.3 or >= 1.5x if baseline given)
    if scr >= 4.0 and (
        (baseline_creatinine is None and creatinine_increase_48h is None)
        or (ratio is not None and ratio >= 1.5)
        or (creatinine_increase_48h is not None and to_mg_dl_creatinine(creatinine_increase_48h, serum_creatinine_unit) >= 0.3)
    ):
        scr_stage = 3
    if age_years is not None and float(age_years) < 18.0 and egfr is not None and float(egfr) < 35.0:
        scr_stage = 3
    if on_rrt:
        scr_stage = 3

    uo_stage = 0
    if urine_output_ml_kg_h is not None and oliguria_hours is not None:
        uo = float(urine_output_ml_kg_h)
        hrs = float(oliguria_hours)
        if (uo <= 0.0 and hrs >= 12.0) or (uo < 0.3 and hrs >= 24.0):
            uo_stage = 3
        elif uo < 0.5 and hrs >= 12.0:
            uo_stage = 2
        elif uo < 0.5 and hrs >= 6.0:
            uo_stage = 1

    stage_num = max(scr_stage, uo_stage)
    stage_enum = (
        KDIGOAKIStage.STAGE_3 if stage_num == 3 else
        KDIGOAKIStage.STAGE_2 if stage_num == 2 else
        KDIGOAKIStage.STAGE_1 if stage_num == 1 else
        KDIGOAKIStage.NONE
    )
    return KDIGOAKIResult(
        score = stage_num,
        classification = stage_enum,
        scr_stage = scr_stage,
        uo_stage = uo_stage,
        scr_ratio = round(ratio, 3) if ratio is not None else None,
    )


# pulmonology: curb-65 community-acquired pneumonia severity score (lim et al., thorax 2003)

BUN_TO_MG_DL = {
    'mg/dl': 1.0,
    'mmol/l': 2.801,
}

def to_mg_dl_bun(val: float, unit: str = 'mg/dL') -> float:
    return convert_unit(val, unit, BUN_TO_MG_DL, 'bun')

class CURB65Disposition(str, Enum):
    LOW = "Low Risk (0-1: Outpatient Treatment)"
    MODERATE = "Moderate Risk (2: Short Inpatient Stay or Closely Supervised Outpatient)"
    SEVERE = "Severe CAP (3-5: Hospitalization; Consider ICU if 4-5)"

class CURB65Result(NamedTuple):
    score: int
    classification: CURB65Disposition
    mortality_30d_pct: float

def curb65(
    confusion: bool = False,
    bun: float | None = None,
    bun_over_19: bool = False,
    bun_unit: str = 'mg/dL',
    respiratory_rate: float | None = None,
    rr_gte_30: bool = False,
    sbp: float | None = None,
    dbp: float | None = None,
    low_bp: bool = False,
    age: float | None = None,
    age_gte_65: bool = False,
) -> CURB65Result:
    c_pt = int(bool(confusion))
    u_pt = int(bool(bun_over_19) or (bun is not None and to_mg_dl_bun(float(bun), bun_unit) > 19.0))
    r_pt = int(bool(rr_gte_30) or (respiratory_rate is not None and float(respiratory_rate) >= 30.0))
    b_pt = int(
        bool(low_bp)
        or (sbp is not None and float(sbp) < 90.0)
        or (dbp is not None and float(dbp) <= 60.0)
    )
    a_pt = int(bool(age_gte_65) or (age is not None and float(age) >= 65.0))
    score = c_pt + u_pt + r_pt + b_pt + a_pt
    mort_table = {0: 0.6, 1: 2.7, 2: 6.8, 3: 14.0, 4: 27.8, 5: 27.8}
    disp = (
        CURB65Disposition.LOW if score <= 1 else
        CURB65Disposition.MODERATE if score == 2 else
        CURB65Disposition.SEVERE
    )
    return CURB65Result(score = score, classification = disp, mortality_30d_pct = mort_table[score])


# pulmonology: bode index for copd mortality (celli et al., nejm 2004)

class BODEQuartile(str, Enum):
    Q1 = "Quartile 1 (0-2: ~80% 4-Year Survival)"
    Q2 = "Quartile 2 (3-4: ~67% 4-Year Survival)"
    Q3 = "Quartile 3 (5-6: ~57% 4-Year Survival)"
    Q4 = "Quartile 4 (7-10: ~18% 4-Year Survival)"

class BODEIndexResult(NamedTuple):
    score: int
    classification: BODEQuartile
    survival_4yr_pct: float

def bode_index(
    fev1_pct_pred: float,
    walk_6min_m: float,
    mmrc_dyspnea: int,
    bmi: float,
) -> BODEIndexResult:
    fev = float(fev1_pct_pred)
    w6 = float(walk_6min_m)
    mmrc = int(mmrc_dyspnea)
    bmi_f = float(bmi)
    if fev <= 0 or w6 < 0 or bmi_f <= 0 or not (0 <= mmrc <= 4):
        raise ValueError('fev1_pct_pred/bmi must be positive, walk_6min_m >= 0, and mmrc_dyspnea in 0..4')

    fev_pts = 0 if fev >= 65.0 else (1 if fev >= 50.0 else (2 if fev >= 36.0 else 3))
    w_pts = 0 if w6 >= 350.0 else (1 if w6 >= 250.0 else (2 if w6 >= 150.0 else 3))
    d_pts = 0 if mmrc <= 1 else (1 if mmrc == 2 else (2 if mmrc == 3 else 3))
    b_pts = 0 if bmi_f > 21.0 else 1
    score = fev_pts + w_pts + d_pts + b_pts

    if score <= 2:
        q, surv = BODEQuartile.Q1, 80.0
    elif score <= 4:
        q, surv = BODEQuartile.Q2, 67.0
    elif score <= 6:
        q, surv = BODEQuartile.Q3, 57.0
    else:
        q, surv = BODEQuartile.Q4, 18.0
    return BODEIndexResult(score = score, classification = q, survival_4yr_pct = surv)


# pulmonology: light's criteria for pleural effusion (light et al., ann intern med 1972)

class LightsClassification(str, Enum):
    TRANSUDATE = "Transudate (0/3 Light's Criteria Met)"
    EXUDATE = "Exudate (>=1 Light's Criteria Met)"
    PSEUDO_EXUDATE = "Pseudo-Exudate (Light's Exudate, but Serum-Effusion Albumin Gradient > 1.2 g/dL -> Transudate)"

class LightsCriteriaResult(NamedTuple):
    score: int
    classification: LightsClassification
    protein_ratio: float
    ldh_ratio: float
    ldh_uln_ratio: float
    albumin_gradient: float | None

def lights_criteria(
    pleural_protein: float,
    serum_protein: float,
    pleural_ldh: float,
    serum_ldh: float,
    serum_ldh_uln: float,
    pleural_albumin: float | None = None,
    serum_albumin: float | None = None,
) -> LightsCriteriaResult:
    pp, sp = float(pleural_protein), float(serum_protein)
    pl, sl, uln = float(pleural_ldh), float(serum_ldh), float(serum_ldh_uln)
    if sp <= 0 or sl <= 0 or uln <= 0 or pp < 0 or pl < 0:
        raise ValueError('serum protein/LDH/ULN must be positive and pleural values non-negative')

    pr_ratio = pp / sp
    ldh_ratio = pl / sl
    uln_ratio = pl / uln
    met = int(pr_ratio > 0.5) + int(ldh_ratio > 0.6) + int(uln_ratio > (2.0 / 3.0))

    alb_grad: float | None = None
    if pleural_albumin is not None and serum_albumin is not None:
        alb_grad = round(float(serum_albumin) - float(pleural_albumin), 3)

    if met == 0:
        cls = LightsClassification.TRANSUDATE
    elif alb_grad is not None and alb_grad > 1.2:
        cls = LightsClassification.PSEUDO_EXUDATE
    else:
        cls = LightsClassification.EXUDATE

    return LightsCriteriaResult(
        score = met,
        classification = cls,
        protein_ratio = round(pr_ratio, 3),
        ldh_ratio = round(ldh_ratio, 3),
        ldh_uln_ratio = round(uln_ratio, 3),
        albumin_gradient = alb_grad,
    )


# pulmonology: alveolar-arterial (a-a) oxygen gradient

class AAGradientInterpretation(str, Enum):
    NORMAL = "Normal A-a Gradient (Hypoventilation or Low Inspired O2)"
    ELEVATED = "Elevated A-a Gradient (V/Q Mismatch, Shunt, or Diffusion Impairment)"

class AAGradientResult(NamedTuple):
    score: float
    interpretation: AAGradientInterpretation
    pao2_alveolar: float
    expected_upper_normal: float

def aa_gradient(
    pao2: float,
    paco2: float,
    fio2: float = 0.21,
    age: float | None = None,
    atmospheric_pressure: float = 760.0,
    ph2o: float = 47.0,
    rq: float = 0.8,
    fio2_unit: str = 'fraction',
) -> AAGradientResult:
    fio2_f = float(fio2)
    u = str(fio2_unit).strip().lower()
    if u in ('%', 'pct', 'percent') or fio2_f > 1.0:
        fio2_f = fio2_f / 100.0
    if not (0.0 < fio2_f <= 1.0) or float(rq) <= 0:
        raise ValueError('fio2 must be in (0, 1] (or 1-100%) and rq must be positive')

    pao2_alv = fio2_f * (float(atmospheric_pressure) - float(ph2o)) - (float(paco2) / float(rq))
    grad = pao2_alv - float(pao2)
    expected = (float(age) / 4.0 + 4.0) if age is not None else 15.0
    interp = AAGradientInterpretation.ELEVATED if grad > expected else AAGradientInterpretation.NORMAL
    return AAGradientResult(
        score = round(grad, 2),
        interpretation = interp,
        pao2_alveolar = round(pao2_alv, 2),
        expected_upper_normal = round(expected, 2),
    )


# pulmonology: ardsnet predicted body weight & lung-protective tidal volume (6 ml/kg pbw)

class ARDSSeverity(str, Enum):
    NOT_APPLICABLE = "P/F Not Provided"
    NO_ARDS = "No Hypoxemic ARDS (P/F > 300)"
    MILD = "Mild ARDS (200 < P/F <= 300)"
    MODERATE = "Moderate ARDS (100 < P/F <= 200)"
    SEVERE = "Severe ARDS (P/F <= 100)"

class ARDSNetResult(NamedTuple):
    score: float
    pbw_kg: float
    vt_4ml_kg: float
    vt_6ml_kg: float
    vt_8ml_kg: float
    pf_ratio: float | None
    classification: ARDSSeverity

def ardsnet_tidal_volume(
    height_cm: float,
    sex: str,
    height_unit: str = 'cm',
    pao2: float | None = None,
    fio2: float | None = None,
    fio2_unit: str = 'fraction',
) -> ARDSNetResult:
    ht_cm = to_cm_height(height_cm, height_unit)
    if ht_cm <= 0:
        raise ValueError('height_cm must be positive')
    s = str(sex).strip().lower()
    if s in ('m', 'male'):
        base = 50.0
    elif s in ('f', 'female'):
        base = 45.5
    else:
        raise ValueError(f'unsupported sex: {sex!r}; expected male/female')

    ht_in = ht_cm / 2.54
    pbw = max(25.0, base + 2.3 * (ht_in - 60.0))
    vt4, vt6, vt8 = round(4.0 * pbw, 1), round(6.0 * pbw, 1), round(8.0 * pbw, 1)

    pf: float | None = None
    sev = ARDSSeverity.NOT_APPLICABLE
    if pao2 is not None and fio2 is not None:
        fio2_f = float(fio2)
        if str(fio2_unit).strip().lower() in ('%', 'pct', 'percent') or fio2_f > 1.0:
            fio2_f /= 100.0
        if fio2_f <= 0 or fio2_f > 1.0:
            raise ValueError('fio2 must be in (0, 1] (or 1-100%)')
        pf = round(float(pao2) / fio2_f, 1)
        sev = (
            ARDSSeverity.SEVERE if pf <= 100.0 else
            ARDSSeverity.MODERATE if pf <= 200.0 else
            ARDSSeverity.MILD if pf <= 300.0 else
            ARDSSeverity.NO_ARDS
        )
    return ARDSNetResult(
        score = vt6,
        pbw_kg = round(pbw, 2),
        vt_4ml_kg = vt4,
        vt_6ml_kg = vt6,
        vt_8ml_kg = vt8,
        pf_ratio = pf,
        classification = sev,
    )


# dermatology: scorten sjs/ten mortality score (bastuji-garin et al., j invest dermatol 2000)

class SCORTENRisk(str, Enum):
    LOW = "SCORTEN 0-1 (~3.2% Predicted Mortality)"
    MODERATE = "SCORTEN 2 (~12.1% Predicted Mortality)"
    HIGH = "SCORTEN 3 (~35.3% Predicted Mortality)"
    VERY_HIGH = "SCORTEN 4 (~58.3% Predicted Mortality)"
    EXTREME = "SCORTEN 5-7 (>90% Predicted Mortality; Burn ICU Mandatory)"

class SCORTENResult(NamedTuple):
    score: int
    predicted_mortality_pct: float
    classification: SCORTENRisk

def scorten(
    age_gte_40: bool = False,
    age: float | None = None,
    hr_gte_120: bool = False,
    heart_rate: float | None = None,
    malignancy: bool = False,
    bsa_detached_gte_10pct: bool = False,
    bsa_detached_pct: float | None = None,
    bun_gt_28: bool = False,
    bun: float | None = None,
    bun_unit: str = 'mg/dL',
    bicarbonate_lt_20: bool = False,
    bicarbonate: float | None = None,
    glucose_gt_252: bool = False,
    glucose: float | None = None,
    glucose_unit: str = 'mg/dL',
) -> SCORTENResult:
    pts = (
        int(bool(age_gte_40) or (age is not None and float(age) >= 40.0))
        + int(bool(hr_gte_120) or (heart_rate is not None and float(heart_rate) >= 120.0))
        + int(bool(malignancy))
        + int(bool(bsa_detached_gte_10pct) or (bsa_detached_pct is not None and float(bsa_detached_pct) >= 10.0))
        + int(bool(bun_gt_28) or (bun is not None and to_mg_dl_bun(float(bun), bun_unit) > 28.0))
        + int(bool(bicarbonate_lt_20) or (bicarbonate is not None and float(bicarbonate) < 20.0))
        + int(bool(glucose_gt_252) or (glucose is not None and to_mg_dl_glucose(float(glucose), glucose_unit) > 252.0))
    )
    logit = -4.448 + 1.237 * pts
    mort = 100.0 * exp(logit) / (1.0 + exp(logit))
    cls = (
        SCORTENRisk.LOW if pts <= 1 else
        SCORTENRisk.MODERATE if pts == 2 else
        SCORTENRisk.HIGH if pts == 3 else
        SCORTENRisk.VERY_HIGH if pts == 4 else
        SCORTENRisk.EXTREME
    )
    return SCORTENResult(score = pts, predicted_mortality_pct = round(mort, 1), classification = cls)


# dermatology: regiscar dress validation score (kardaun et al., br j dermatol 2007/2013)

class RegiSCARDRESSClass(str, Enum):
    NO_CASE = "No DRESS Case (<2 points)"
    POSSIBLE = "Possible DRESS (2-3 points)"
    PROBABLE = "Probable DRESS (4-5 points)"
    DEFINITE = "Definite DRESS (>=6 points)"

class RegiSCARDRESSResult(NamedTuple):
    score: int
    classification: RegiSCARDRESSClass

def regiscar_dress(
    fever_gte_38_5: bool = False,
    enlarged_lymph_nodes_2_sites: bool = False,
    atypical_lymphocytes: bool = False,
    eosinophilia_grade: str = 'none',
    skin_rash_extent_gt_50pct: bool = False,
    skin_rash_suggestive_dress: bool | None = None,
    biopsy_suggestive_dress: bool | None = None,
    internal_organ_involvement_count: int = 0,
    resolution_gte_15_days: bool | None = None,
    alt_causes_excluded_gte_3: bool = False,
) -> RegiSCARDRESSResult:
    eos_key = str(eosinophilia_grade).strip().lower()
    eos_map = {'none': 0, '0': 0, 'absent': 0, 'moderate': 1, '1': 1, '700_1499': 1, 'severe': 2, '2': 2, 'gte_1500': 2}
    if eos_key not in eos_map:
        raise ValueError(f'unsupported eosinophilia_grade: {eosinophilia_grade!r}; expected none/moderate/severe')

    org = max(0, int(internal_organ_involvement_count))
    org_pts = 0 if org == 0 else (1 if org == 1 else 2)

    score = (
        (0 if fever_gte_38_5 else -1)
        + int(bool(enlarged_lymph_nodes_2_sites))
        + int(bool(atypical_lymphocytes))
        + eos_map[eos_key]
        + int(bool(skin_rash_extent_gt_50pct))
        + (0 if skin_rash_suggestive_dress is None else (1 if skin_rash_suggestive_dress else -1))
        + (-1 if biopsy_suggestive_dress is False else 0)
        + org_pts
        + (-1 if resolution_gte_15_days is False else 0)
        + int(bool(alt_causes_excluded_gte_3))
    )
    cls = (
        RegiSCARDRESSClass.NO_CASE if score < 2 else
        RegiSCARDRESSClass.POSSIBLE if score <= 3 else
        RegiSCARDRESSClass.PROBABLE if score <= 5 else
        RegiSCARDRESSClass.DEFINITE
    )
    return RegiSCARDRESSResult(score = score, classification = cls)


# dermatology: alt-70 cellulitis prediction score (raff et al., jama dermatol 2017)

class ALT70Recommendation(str, Enum):
    LOW = "Low Probability (0-2: Evaluate Pseudocellulitis; Avoid Unnecessary Antibiotics)"
    INDETERMINATE = "Indeterminate (3-4: Dermatology Consultation Recommended)"
    HIGH = "High Probability (5-7: Empiric Cellulitis Therapy Recommended)"

class ALT70Result(NamedTuple):
    score: int
    recommendation: ALT70Recommendation

def alt70_cellulitis(
    asymmetry: bool = False,
    age_gte_70: bool = False,
    age: float | None = None,
    leukocytosis_wbc_gte_10: bool = False,
    wbc: float | None = None,
    tachycardia_hr_gte_90: bool = False,
    heart_rate: float | None = None,
) -> ALT70Result:
    score = (
        (3 if asymmetry else 0)
        + (2 if (age_gte_70 or (age is not None and float(age) >= 70.0)) else 0)
        + (1 if (leukocytosis_wbc_gte_10 or (wbc is not None and float(wbc) >= 10.0)) else 0)
        + (1 if (tachycardia_hr_gte_90 or (heart_rate is not None and float(heart_rate) >= 90.0)) else 0)
    )
    rec = (
        ALT70Recommendation.LOW if score <= 2 else
        ALT70Recommendation.INDETERMINATE if score <= 4 else
        ALT70Recommendation.HIGH
    )
    return ALT70Result(score = score, recommendation = rec)


# dermatology: pasi (psoriasis area and severity index; fredriksson & pettersson 1978)

class PASISeverity(str, Enum):
    MILD = "Mild Psoriasis (PASI < 5)"
    MODERATE = "Moderate Psoriasis (PASI 5-10)"
    SEVERE = "Moderate-to-Severe Psoriasis (PASI > 10; Systemic/Biologic Candidate)"

class PASIResult(NamedTuple):
    score: float
    classification: PASISeverity

def pasi(
    head_area: int, head_erythema: int, head_induration: int, head_desquamation: int,
    upper_area: int, upper_erythema: int, upper_induration: int, upper_desquamation: int,
    trunk_area: int, trunk_erythema: int, trunk_induration: int, trunk_desquamation: int,
    lower_area: int, lower_erythema: int, lower_induration: int, lower_desquamation: int,
) -> PASIResult:
    regions = (
        (0.1, head_area, (head_erythema, head_induration, head_desquamation)),
        (0.2, upper_area, (upper_erythema, upper_induration, upper_desquamation)),
        (0.3, trunk_area, (trunk_erythema, trunk_induration, trunk_desquamation)),
        (0.4, lower_area, (lower_erythema, lower_induration, lower_desquamation)),
    )
    total = 0.0
    for w, area, signs in regions:
        a = int(area)
        if not (0 <= a <= 6) or any(not (0 <= int(s) <= 4) for s in signs):
            raise ValueError('PASI area must be in 0..6 and severity signs in 0..4')
        total += w * a * sum(int(s) for s in signs)
    total = round(total, 2)
    cls = PASISeverity.MILD if total < 5.0 else (PASISeverity.MODERATE if total <= 10.0 else PASISeverity.SEVERE)
    return PASIResult(score = total, classification = cls)


# dermatology: easi (eczema area and severity index; hanifin et al., exp dermatol 2001)

class EASISeverity(str, Enum):
    CLEAR = "Clear (0)"
    ALMOST_CLEAR = "Almost Clear (0.1-1.0)"
    MILD = "Mild Eczema (1.1-7.0)"
    MODERATE = "Moderate Eczema (7.1-21.0)"
    SEVERE = "Severe Eczema (21.1-50.0)"
    VERY_SEVERE = "Very Severe Eczema (50.1-72.0)"

class EASIResult(NamedTuple):
    score: float
    classification: EASISeverity

def easi(
    head_area: int, head_erythema: int, head_edema: int, head_excoriation: int, head_lichenification: int,
    upper_area: int, upper_erythema: int, upper_edema: int, upper_excoriation: int, upper_lichenification: int,
    trunk_area: int, trunk_erythema: int, trunk_edema: int, trunk_excoriation: int, trunk_lichenification: int,
    lower_area: int, lower_erythema: int, lower_edema: int, lower_excoriation: int, lower_lichenification: int,
    age_lt_8: bool = False,
) -> EASIResult:
    w_h, w_u, w_t, w_l = (0.2, 0.2, 0.3, 0.3) if age_lt_8 else (0.1, 0.2, 0.3, 0.4)
    regions = (
        (w_h, head_area, (head_erythema, head_edema, head_excoriation, head_lichenification)),
        (w_u, upper_area, (upper_erythema, upper_edema, upper_excoriation, upper_lichenification)),
        (w_t, trunk_area, (trunk_erythema, trunk_edema, trunk_excoriation, trunk_lichenification)),
        (w_l, lower_area, (lower_erythema, lower_edema, lower_excoriation, lower_lichenification)),
    )
    total = 0.0
    for w, area, signs in regions:
        a = int(area)
        if not (0 <= a <= 6) or any(not (0 <= int(s) <= 3) for s in signs):
            raise ValueError('EASI area must be in 0..6 and severity signs in 0..3')
        total += w * a * sum(int(s) for s in signs)
    total = round(total, 2)
    cls = (
        EASISeverity.CLEAR if total == 0.0 else
        EASISeverity.ALMOST_CLEAR if total <= 1.0 else
        EASISeverity.MILD if total <= 7.0 else
        EASISeverity.MODERATE if total <= 21.0 else
        EASISeverity.SEVERE if total <= 50.0 else
        EASISeverity.VERY_SEVERE
    )
    return EASIResult(score = total, classification = cls)


# dermatology: scorad (scoring atopic dermatitis; etfad 1993)

class SCORADSeverity(str, Enum):
    MILD = "Mild Atopic Dermatitis (<25)"
    MODERATE = "Moderate Atopic Dermatitis (25-50)"
    SEVERE = "Severe Atopic Dermatitis (>50)"

class SCORADResult(NamedTuple):
    score: float
    classification: SCORADSeverity

def scorad(
    bsa_pct: float,
    erythema: int,
    edema: int,
    oozing: int,
    excoriation: int,
    lichenification: int,
    dryness: int,
    pruritus_vas: float = 0.0,
    sleep_loss_vas: float = 0.0,
) -> SCORADResult:
    a = float(bsa_pct)
    signs = (erythema, edema, oozing, excoriation, lichenification, dryness)
    c_p, c_s = float(pruritus_vas), float(sleep_loss_vas)
    if not (0.0 <= a <= 100.0) or any(not (0 <= int(s) <= 3) for s in signs) or not (0.0 <= c_p <= 10.0) or not (0.0 <= c_s <= 10.0):
        raise ValueError('SCORAD requires BSA 0-100, intensity signs 0-3, and VAS 0-10')
    b = sum(int(s) for s in signs)
    score = round(a / 5.0 + 3.5 * b + c_p + c_s, 2)
    cls = SCORADSeverity.MILD if score < 25.0 else (SCORADSeverity.MODERATE if score <= 50.0 else SCORADSeverity.SEVERE)
    return SCORADResult(score = score, classification = cls)


# dermatology: ihs4 (international hidradenitis suppurativa severity score system; zouboulis et al., bjd 2017)

class IHS4Severity(str, Enum):
    MILD = "Mild Hidradenitis Suppurativa (<=3)"
    MODERATE = "Moderate Hidradenitis Suppurativa (4-10)"
    SEVERE = "Severe Hidradenitis Suppurativa (>=11)"

class IHS4Result(NamedTuple):
    score: int
    classification: IHS4Severity

def ihs4(nodules: int, abscesses: int, draining_tunnels: int) -> IHS4Result:
    n, ab, dt = int(nodules), int(abscesses), int(draining_tunnels)
    if n < 0 or ab < 0 or dt < 0:
        raise ValueError('IHS4 lesion counts must be non-negative')
    score = n + 2 * ab + 4 * dt
    cls = IHS4Severity.MILD if score <= 3 else (IHS4Severity.MODERATE if score <= 10 else IHS4Severity.SEVERE)
    return IHS4Result(score = score, classification = cls)


# dermatology: salt (severity of alopecia tool; olsen et al., jaad 2004)

class SALTSeverity(str, Enum):
    NONE = "No Hair Loss (0%)"
    MILD = "Mild Alopecia Areata (1-20%)"
    MODERATE = "Moderate Alopecia Areata (21-49%)"
    SEVERE = "Severe Alopecia Areata (50-94%; Systemic JAKi Threshold)"
    VERY_SEVERE = "Very Severe / Totalis-Universalis (95-100%)"

class SALTResult(NamedTuple):
    score: float
    classification: SALTSeverity

def salt_alopecia(top_pct: float, right_pct: float, left_pct: float, posterior_pct: float) -> SALTResult:
    vals = (float(top_pct), float(right_pct), float(left_pct), float(posterior_pct))
    if any(not (0.0 <= v <= 100.0) for v in vals):
        raise ValueError('SALT scalp quadrant hair loss percentages must be in 0..100')
    score = round(0.40 * vals[0] + 0.18 * vals[1] + 0.18 * vals[2] + 0.24 * vals[3], 2)
    cls = (
        SALTSeverity.NONE if score == 0.0 else
        SALTSeverity.MILD if score <= 20.0 else
        SALTSeverity.MODERATE if score < 50.0 else
        SALTSeverity.SEVERE if score < 95.0 else
        SALTSeverity.VERY_SEVERE
    )
    return SALTResult(score = score, classification = cls)


# infectious diseases: crp unit helper + 8 id calculators

CRP_TO_MG_L = {
    'mg/l': 1.0,
    'ug/ml': 1.0,
    'mg/dl': 10.0,
}

def to_mg_l_crp(val: float, unit: str = 'mg/L') -> float:
    return convert_unit(val, unit, CRP_TO_MG_L, 'crp')


# infectious diseases: sepsis-3 sofa score (vincent et al., 1996; singer et al., jama 2016)

class SOFASeverity(str, Enum):
    LOW = "Low Organ Dysfunction (SOFA 0-1; <10% Hospital Mortality)"
    SEPSIS_DYSFUNCTION = "Sepsis-3 Organ Dysfunction (Delta SOFA >= 2; >=10% Mortality Risk)"
    SEVERE = "Severe Multiorgan Dysfunction (SOFA 6-11)"
    CRITICAL = "Critical Multiorgan Failure (SOFA >= 12; >50-80% Mortality)"

class SOFAResult(NamedTuple):
    score: int
    delta_sofa: int
    sepsis3_criteria_met: bool
    classification: SOFASeverity
    respiration: int
    coagulation: int
    liver: int
    cardiovascular: int
    cns: int
    renal: int

def sofa_score(
    pao2: float | None = None,
    fio2: float = 0.21,
    fio2_unit: str = 'fraction',
    mechanical_ventilation: bool = False,
    platelets: float | None = None,
    platelets_unit: str = '10^9/L',
    bilirubin: float | None = None,
    bilirubin_unit: str = 'mg/dL',
    map_mmhg: float | None = None,
    dopamine_mcg_kg_min: float = 0.0,
    dobutamine_any: bool = False,
    epinephrine_mcg_kg_min: float = 0.0,
    norepinephrine_mcg_kg_min: float = 0.0,
    gcs: int = 15,
    serum_creatinine: float | None = None,
    serum_creatinine_unit: str = 'mg/dL',
    urine_output_ml_day: float | None = None,
    baseline_sofa: int = 0,
) -> SOFAResult:
    # 1. Respiration (PaO2/FiO2; scores 3-4 require respiratory support per Vincent 1996 / Sepsis-3)
    resp = 0
    if pao2 is not None:
        f = float(fio2)
        if str(fio2_unit).strip().lower() in ('%', 'pct', 'percent') or f > 1.0:
            f /= 100.0
        if not (0.0 < f <= 1.0):
            raise ValueError('fio2 must be in (0, 1] (or 1-100%)')
        pf = float(pao2) / f
        if pf < 100.0 and mechanical_ventilation:
            resp = 4
        elif pf < 200.0 and mechanical_ventilation:
            resp = 3
        elif pf < 300.0:
            resp = 2
        elif pf < 400.0:
            resp = 1

    # 2. Coagulation (platelets in 10^9/L)
    coag = 0
    if platelets is not None:
        plt = to_10e9_platelets(float(platelets), platelets_unit)
        coag = 4 if plt < 20.0 else (3 if plt < 50.0 else (2 if plt < 100.0 else (1 if plt < 150.0 else 0)))

    # 3. Liver (bilirubin in mg/dL)
    liver = 0
    if bilirubin is not None:
        bili = to_mg_dl_bilirubin(float(bilirubin), bilirubin_unit)
        liver = 4 if bili >= 12.0 else (3 if bili >= 6.0 else (2 if bili >= 2.0 else (1 if bili >= 1.2 else 0)))

    # 4. Cardiovascular (MAP & vasopressors in mcg/kg/min)
    dop = float(dopamine_mcg_kg_min)
    epi = float(epinephrine_mcg_kg_min)
    norepi = float(norepinephrine_mcg_kg_min)
    if dop > 15.0 or epi > 0.1 or norepi > 0.1:
        cv = 4
    elif dop > 5.0 or (0.0 < epi <= 0.1) or (0.0 < norepi <= 0.1):
        cv = 3
    elif dop > 0.0 or bool(dobutamine_any):
        cv = 2
    elif map_mmhg is not None and float(map_mmhg) < 70.0:
        cv = 1
    else:
        cv = 0

    # 5. CNS (Glasgow Coma Scale 3-15)
    g = int(gcs)
    if not (3 <= g <= 15):
        raise ValueError('gcs must be in 3..15')
    cns = 4 if g < 6 else (3 if g <= 9 else (2 if g <= 12 else (1 if g <= 14 else 0)))

    # 6. Renal (creatinine mg/dL or 24h urine output mL/day)
    renal_cr = 0
    if serum_creatinine is not None:
        scr = to_mg_dl_creatinine(float(serum_creatinine), serum_creatinine_unit)
        renal_cr = 4 if scr >= 5.0 else (3 if scr >= 3.5 else (2 if scr >= 2.0 else (1 if scr >= 1.2 else 0)))
    renal_uo = 0
    if urine_output_ml_day is not None:
        uo = float(urine_output_ml_day)
        renal_uo = 4 if uo < 200.0 else (3 if uo < 500.0 else 0)
    renal = max(renal_cr, renal_uo)

    total = resp + coag + liver + cv + cns + renal
    delta = total - int(baseline_sofa)
    sepsis3 = delta >= 2
    cls = (
        SOFASeverity.CRITICAL if total >= 12 else
        SOFASeverity.SEVERE if total >= 6 else
        SOFASeverity.SEPSIS_DYSFUNCTION if sepsis3 else
        SOFASeverity.LOW
    )
    return SOFAResult(
        score = total,
        delta_sofa = delta,
        sepsis3_criteria_met = sepsis3,
        classification = cls,
        respiration = resp,
        coagulation = coag,
        liver = liver,
        cardiovascular = cv,
        cns = cns,
        renal = renal,
    )


# infectious diseases: qsofa (quick sofa; singer et al., jama 2016)

class QSOFARisk(str, Enum):
    LOW = "Low Risk (qSOFA 0-1; Continue Clinical Surveillance)"
    HIGH = "High Risk (qSOFA >= 2; Evaluate Full SOFA for Sepsis & Urgent ICU Triage)"

class QSOFAResult(NamedTuple):
    score: int
    classification: QSOFARisk

def qsofa(
    respiratory_rate: float | None = None,
    rr_gte_22: bool = False,
    sbp: float | None = None,
    sbp_lte_100: bool = False,
    gcs: int | None = None,
    altered_mentation: bool = False,
) -> QSOFAResult:
    score = (
        int(bool(rr_gte_22) or (respiratory_rate is not None and float(respiratory_rate) >= 22.0))
        + int(bool(sbp_lte_100) or (sbp is not None and float(sbp) <= 100.0))
        + int(bool(altered_mentation) or (gcs is not None and int(gcs) < 15))
    )
    return QSOFAResult(score = score, classification = QSOFARisk.HIGH if score >= 2 else QSOFARisk.LOW)


# infectious diseases: modified centor / mcisaac score (strep pharyngitis stewardship)

class CentorRecommendation(str, Enum):
    NO_TEST_NO_ABX = "Score <= 1 (1-10% GAS Risk): No RADT Testing or Antibiotics Needed"
    RADT_TEST = "Score 2-3 (11-35% GAS Risk): Perform RADT; Treat Only If Positive"
    RADT_OR_EMPIRIC = "Score 4-5 (51-53% GAS Risk): Perform RADT (or Consider Empiric Penicillin/Amoxicillin)"

class CentorMcIsaacResult(NamedTuple):
    score: int
    recommendation: CentorRecommendation

def centor_mcisaac(
    age_years: float,
    tonsillar_exudates_or_swelling: bool = False,
    tender_anterior_cervical_adenopathy: bool = False,
    fever_history: bool = False,
    absence_of_cough: bool = False,
) -> CentorMcIsaacResult:
    age = float(age_years)
    if age < 0:
        raise ValueError('age_years must be non-negative')
    age_pts = 1 if (3.0 <= age <= 14.0) else (-1 if age >= 45.0 else 0)
    score = (
        int(bool(tonsillar_exudates_or_swelling))
        + int(bool(tender_anterior_cervical_adenopathy))
        + int(bool(fever_history))
        + int(bool(absence_of_cough))
        + age_pts
    )
    rec = (
        CentorRecommendation.NO_TEST_NO_ABX if score <= 1 else
        CentorRecommendation.RADT_TEST if score <= 3 else
        CentorRecommendation.RADT_OR_EMPIRIC
    )
    return CentorMcIsaacResult(score = score, recommendation = rec)


# infectious diseases: lrinec score for necrotizing fasciitis (wong et al., crit care med 2004)

class LRINECRisk(str, Enum):
    LOW = "Low LRINEC (<=5: <50% Probability — NOTE: Does NOT Rule Out Necrotizing Fasciitis if Clinical Suspicion High)"
    INTERMEDIATE = "Intermediate LRINEC (6-7: 50-75% Probability — Urgent Surgical Evaluation)"
    HIGH = "High LRINEC (>=8: >=75% Probability — Emergent Surgical Debridement & Broad-Spectrum + Anti-Toxin Therapy)"

class LRINECResult(NamedTuple):
    score: int
    classification: LRINECRisk

def lrinec_score(
    crp: float,
    wbc_k: float,
    hemoglobin_g_dl: float,
    sodium_meq_l: float,
    serum_creatinine: float,
    glucose: float,
    crp_unit: str = 'mg/L',
    serum_creatinine_unit: str = 'mg/dL',
    glucose_unit: str = 'mg/dL',
) -> LRINECResult:
    crp_v = to_mg_l_crp(float(crp), crp_unit)
    wbc_v = float(wbc_k)
    hb_v = float(hemoglobin_g_dl)
    na_v = float(sodium_meq_l)
    scr_v = to_mg_dl_creatinine(float(serum_creatinine), serum_creatinine_unit)
    glu_v = to_mg_dl_glucose(float(glucose), glucose_unit)

    pts = (
        (4 if crp_v >= 150.0 else 0)
        + (2 if wbc_v > 25.0 else (1 if wbc_v >= 15.0 else 0))
        + (2 if hb_v < 11.0 else (1 if hb_v <= 13.5 else 0))
        + (2 if na_v < 135.0 else 0)
        + (2 if scr_v > 1.6 else 0)
        + (1 if glu_v > 180.0 else 0)
    )
    cls = (
        LRINECRisk.HIGH if pts >= 8 else
        LRINECRisk.INTERMEDIATE if pts >= 6 else
        LRINECRisk.LOW
    )
    return LRINECResult(score = pts, classification = cls)


# infectious diseases: 2023 duke-iscvid infective endocarditis criteria (fowler et al., cid 2023)

class DukeISCVIDClass(str, Enum):
    DEFINITE = "Definite Infective Endocarditis (2023 Duke-ISCVID)"
    POSSIBLE = "Possible Infective Endocarditis (2023 Duke-ISCVID)"
    REJECTED = "Rejected / Criteria Not Met (2023 Duke-ISCVID)"

class DukeISCVIDResult(NamedTuple):
    score: int
    major_count: int
    minor_count: int
    classification: DukeISCVIDClass

def duke_iscvid_2023(
    pathologic_confirmed: bool = False,
    major_microbiologic: bool = False,
    major_imaging: bool = False,
    major_surgical: bool = False,
    minor_predisposition: bool = False,
    minor_fever_gte_38: bool = False,
    minor_vascular_phenomena: bool = False,
    minor_immunologic_phenomena: bool = False,
    minor_microbiologic: bool = False,
    minor_imaging: bool = False,
) -> DukeISCVIDResult:
    maj = int(bool(major_microbiologic)) + int(bool(major_imaging)) + int(bool(major_surgical))
    min_c = (
        int(bool(minor_predisposition))
        + int(bool(minor_fever_gte_38))
        + int(bool(minor_vascular_phenomena))
        + int(bool(minor_immunologic_phenomena))
        + int(bool(minor_microbiologic))
        + int(bool(minor_imaging))
    )
    if bool(pathologic_confirmed) or maj >= 2 or (maj == 1 and min_c >= 3) or min_c >= 5:
        cls = DukeISCVIDClass.DEFINITE
    elif (maj == 1 and min_c >= 1) or min_c >= 3:
        cls = DukeISCVIDClass.POSSIBLE
    else:
        cls = DukeISCVIDClass.REJECTED
    # Weighted summary score (3*major + minor) while preserving exact major/minor counts
    return DukeISCVIDResult(score = 3 * maj + min_c, major_count = maj, minor_count = min_c, classification = cls)


# infectious diseases: mascc febrile neutropenia risk index (klastersky et al., jco 2000)

class MASCCRisk(str, Enum):
    LOW = "Low Risk (MASCC >= 21: Candidate for Outpatient Oral Ciprofloxacin + Amoxicillin-Clavulanate)"
    HIGH = "High Risk (MASCC < 21: Inpatient Admission & Urgent IV Antipseudomonal Beta-Lactam)"

class MASCCResult(NamedTuple):
    score: int
    classification: MASCCRisk

def mascc_febrile_neutropenia(
    burden_of_illness: str = 'none_or_mild',
    no_hypotension: bool = True,
    no_copd: bool = True,
    solid_tumor_or_no_prior_fungal: bool = True,
    no_dehydration: bool = True,
    outpatient_status: bool = True,
    age_lt_60: bool = True,
) -> MASCCResult:
    b_key = str(burden_of_illness).strip().lower()
    b_map = {
        'none': 5, 'mild': 5, 'none_or_mild': 5, 'no_or_mild': 5,
        'moderate': 3,
        'severe': 0, 'moribund': 0, 'severe_or_moribund': 0,
    }
    if b_key not in b_map:
        raise ValueError(f'unsupported burden_of_illness: {burden_of_illness!r}; expected none_or_mild/moderate/severe_or_moribund')
    score = (
        b_map[b_key]
        + (5 if no_hypotension else 0)
        + (4 if no_copd else 0)
        + (4 if solid_tumor_or_no_prior_fungal else 0)
        + (3 if no_dehydration else 0)
        + (3 if outpatient_status else 0)
        + (2 if age_lt_60 else 0)
    )
    return MASCCResult(score = score, classification = MASCCRisk.LOW if score >= 21 else MASCCRisk.HIGH)


# infectious diseases: pitt bacteremia score (paterson et al., ann intern med 2004)

class PittRisk(str, Enum):
    NON_CRITICAL = "Non-Critical Illness (Pitt < 4)"
    CRITICAL = "Critical Illness (Pitt >= 4: High 14-Day Mortality Risk; Aggressive ICU & Active Combination/Targeted Therapy)"

class PittBacteremiaResult(NamedTuple):
    score: int
    classification: PittRisk

def pitt_bacteremia_score(
    temperature_c: float = 37.0,
    hypotension: bool = False,
    mechanical_ventilation: bool = False,
    cardiac_arrest: bool = False,
    mental_status: str = 'alert',
) -> PittBacteremiaResult:
    t = float(temperature_c)
    t_pts = 2 if (t <= 35.0 or t >= 40.0) else (1 if (t <= 36.0 or t >= 39.0) else 0)
    ms_key = str(mental_status).strip().lower()
    ms_map = {'alert': 0, 'disoriented': 1, 'stuporous': 2, 'comatose': 4}
    if ms_key not in ms_map:
        raise ValueError(f'unsupported mental_status: {mental_status!r}; expected alert/disoriented/stuporous/comatose')
    score = (
        t_pts
        + (2 if hypotension else 0)
        + (2 if mechanical_ventilation else 0)
        + (4 if cardiac_arrest else 0)
        + ms_map[ms_key]
    )
    return PittBacteremiaResult(score = score, classification = PittRisk.CRITICAL if score >= 4 else PittRisk.NON_CRITICAL)


# infectious diseases: 2020 idsa/ashp vancomycin 2-level sawchuk-zaske auc/mic pk calculator

class VancomycinAUCTier(str, Enum):
    SUBTHERAPEUTIC = "Subtherapeutic (AUC24/MIC < 400: Increase Dose — Risk of MRSA Failure)"
    THERAPEUTIC = "Therapeutic Target (AUC24/MIC 400-600: Optimal IDSA/ASHP 2020 Window)"
    SUPRATHERAPEUTIC = "Supratherapeutic (AUC24/MIC > 600: Reduce Dose — Elevated Vancomycin AKI Risk)"
    ALT_AGENT_MIC2 = "MIC >= 2 mg/L (IDSA 2020: Switch to Alternative Anti-MRSA Agent — AUC/MIC Target Unachievable Safely)"

class VancomycinAUCResult(NamedTuple):
    score: float
    auc24_mg_h_l: float
    auc24_mic_ratio: float
    ke_per_hr: float
    half_life_hr: float
    vd_l: float
    cmax_mg_l: float
    cmin_mg_l: float
    recommended_daily_dose_mg: float
    classification: VancomycinAUCTier

def vancomycin_auc_pk(
    dose_mg: float,
    interval_hours: float,
    infusion_hours: float,
    c1_peak_mg_l: float,
    t1_hours_post_start: float,
    c2_trough_mg_l: float,
    t2_hours_post_start: float,
    mic_mg_l: float = 1.0,
    target_auc24: float = 500.0,
) -> VancomycinAUCResult:
    # 2020 ASHP/IDSA/PIDS/SIDP Consensus Guideline (Rybak et al., AJHP 2020): 2-level Sawchuk-Zaske 1-compartment AUC
    d = float(dose_mg)
    tau = float(interval_hours)
    t_inf = float(infusion_hours)
    c1, t1 = float(c1_peak_mg_l), float(t1_hours_post_start)
    c2, t2 = float(c2_trough_mg_l), float(t2_hours_post_start)
    mic = float(mic_mg_l)
    if d <= 0 or tau <= 0 or t_inf <= 0 or t_inf >= tau or c1 <= 0 or c2 <= 0 or mic <= 0:
        raise ValueError('dose, interval, infusion_hours (<interval), levels, and mic must be positive')
    if t2 <= t1 or c1 <= c2:
        raise ValueError('requires t2_hours_post_start > t1_hours_post_start and c1_peak_mg_l > c2_trough_mg_l')

    ke = log(c1 / c2) / (t2 - t1)
    t_half = log(2.0) / ke
    cmax = c1 * exp(ke * (t1 - t_inf))
    cmin = c2 * exp(-ke * (tau - t2))

    # Exact steady-state 1-compartment Vd & linear-log trapezoidal AUC_tau
    denom = cmax - cmin * exp(-ke * t_inf)
    vd = (d / (t_inf * ke)) * ((1.0 - exp(-ke * t_inf)) / max(denom, 1e-9))
    auc_inf = 0.5 * (cmax + cmin) * t_inf
    auc_elim = (cmax - cmin) / ke
    auc_tau = auc_inf + auc_elim
    auc24 = auc_tau * (24.0 / tau)
    auc_mic = auc24 / mic

    daily_dose = d * (24.0 / tau)
    rec_daily = daily_dose * (float(target_auc24) / auc24)

    if mic >= 2.0:
        cls = VancomycinAUCTier.ALT_AGENT_MIC2
    elif auc_mic < 400.0:
        cls = VancomycinAUCTier.SUBTHERAPEUTIC
    elif auc_mic <= 600.0:
        cls = VancomycinAUCTier.THERAPEUTIC
    else:
        cls = VancomycinAUCTier.SUPRATHERAPEUTIC

    return VancomycinAUCResult(
        score = round(auc_mic, 1),
        auc24_mg_h_l = round(auc24, 1),
        auc24_mic_ratio = round(auc_mic, 1),
        ke_per_hr = round(ke, 4),
        half_life_hr = round(t_half, 2),
        vd_l = round(vd, 1),
        cmax_mg_l = round(cmax, 2),
        cmin_mg_l = round(cmin, 2),
        recommended_daily_dose_mg = round(rec_daily, 0),
        classification = cls,
    )


# =============================================================================
# GASTROENTEROLOGY & HEPATOLOGY CALCULATORS
# =============================================================================

# gastroenterology/hepatology: meld 3.0 & meld-na (kim et al., gastroenterology 2021; optn/unos 2023)

class MELD3Tier(str, Enum):
    LOW = "Low 90-Day Waitlist Mortality (MELD 3.0 <= 14)"
    MODERATE = "Moderate 90-Day Mortality (MELD 3.0 15-19: Liver Transplant Evaluation Threshold)"
    HIGH = "High 90-Day Mortality (MELD 3.0 20-29: Urgent Transplant Listing & Complication Vigilance)"
    VERY_HIGH = "Very High 90-Day Mortality (MELD 3.0 30-39: Priority Transplant Allocation)"
    CRITICAL = "Critical 90-Day Mortality (MELD 3.0 >= 40: Emergent Transplant / ICU Support)"

class MELD3Result(NamedTuple):
    score: int
    meld_3_0_raw: float
    meld_na: int
    classification: MELD3Tier

def meld_3_0(
    bilirubin: float,
    inr: float,
    serum_creatinine: float,
    sodium: float,
    albumin: float,
    sex: str,
    dialysis_twice_past_week: bool = False,
    bilirubin_unit: str = 'mg/dL',
    serum_creatinine_unit: str = 'mg/dL',
    albumin_unit: str = 'g/dL',
    sodium_unit: str = 'mEq/L',
) -> MELD3Result:
    # Kim WR et al., Gastroenterology 2021;161(6):1887-1895 & OPTN Policy 9.1.D (2023)
    s = str(sex).strip().lower()
    if s in ('f', 'female'):
        female = 1.0
    elif s in ('m', 'male'):
        female = 0.0
    else:
        raise ValueError(f'unsupported sex: {sex!r}; expected male/female')

    bili = to_mg_dl_bilirubin(float(bilirubin), bilirubin_unit)
    cr_raw = to_mg_dl_creatinine(float(serum_creatinine), serum_creatinine_unit)
    alb = to_g_dl_albumin(float(albumin), albumin_unit)
    na = to_meq_l(float(sodium), sodium_unit)
    inr_val = float(inr)
    if bili <= 0 or inr_val <= 0 or cr_raw <= 0 or alb <= 0 or na <= 0:
        raise ValueError('bilirubin, inr, serum_creatinine, albumin, and sodium must be positive')

    bili_c = max(1.0, bili)
    inr_c = max(1.0, inr_val)
    cr_m3 = 3.0 if dialysis_twice_past_week else min(3.0, max(1.0, cr_raw))
    na_c = min(137.0, max(125.0, na))
    alb_c = min(3.5, max(1.5, alb))

    ln_b = log(bili_c)
    ln_i = log(inr_c)
    ln_cr = log(cr_m3)
    na_def = 137.0 - na_c
    alb_def = 3.5 - alb_c

    m3_raw = (
        1.33 * female
        + 4.56 * ln_b
        + 0.82 * na_def
        - 0.24 * na_def * ln_b
        + 9.09 * ln_i
        + 11.14 * ln_cr
        + 1.85 * alb_def
        - 1.83 * alb_def * ln_cr
        + 6.0
    )
    m3_score = int(min(40, max(6, round(m3_raw))))

    # Companion legacy MELD-Na (UNOS 2016: Cr cap 4.0)
    cr_mna = 4.0 if dialysis_twice_past_week else min(4.0, max(1.0, cr_raw))
    meld_i = 0.957 * log(cr_mna) + 0.378 * ln_b + 1.120 * ln_i + 0.643
    meld_base = max(6.0, round(meld_i * 10.0, 1))
    if meld_base > 11.0:
        mna_raw = meld_base + 1.32 * na_def - (0.033 * meld_base * na_def)
    else:
        mna_raw = meld_base
    mna_score = int(min(40, max(6, round(mna_raw))))

    cls = (
        MELD3Tier.LOW if m3_score <= 14 else
        MELD3Tier.MODERATE if m3_score <= 19 else
        MELD3Tier.HIGH if m3_score <= 29 else
        MELD3Tier.VERY_HIGH if m3_score <= 39 else
        MELD3Tier.CRITICAL
    )
    return MELD3Result(score = m3_score, meld_3_0_raw = round(m3_raw, 2), meld_na = mna_score, classification = cls)


# gastroenterology: glasgow-blatchford bleeding score (blatchford et al., lancet 2000; acg 2021 ugib)

class GBSRisk(str, Enum):
    VERY_LOW_OUTPATIENT = "Very Low Risk (GBS 0-1: ACG 2021 Outpatient Management Eligible)"
    LOW_MODERATE = "Intermediate Risk (GBS 2-6: Admit for Inpatient Evaluation & Early EGD)"
    HIGH_RISK = "High Risk (GBS >= 7: High Probability of Transfusion, Endoscopic Intervention, or Surgery)"

class GBSResult(NamedTuple):
    score: int
    classification: GBSRisk

def glasgow_blatchford(
    bun: float,
    hemoglobin: float,
    sbp: float,
    heart_rate: float,
    sex: str,
    melena: bool = False,
    syncope: bool = False,
    hepatic_disease: bool = False,
    cardiac_failure: bool = False,
    bun_unit: str = 'mg/dL',
) -> GBSResult:
    s = str(sex).strip().lower()
    if s not in ('m', 'male', 'f', 'female'):
        raise ValueError(f'unsupported sex: {sex!r}; expected male/female')
    is_male = s in ('m', 'male')
    bun_mg = to_mg_dl_bun(float(bun), bun_unit)
    hb = float(hemoglobin)
    sbp_v = float(sbp)
    hr = float(heart_rate)
    if bun_mg < 0 or hb <= 0 or sbp_v <= 0 or hr <= 0:
        raise ValueError('bun must be >= 0 and hemoglobin, sbp, heart_rate must be positive')

    # BUN thresholds (mmol/L: 6.5, 8.0, 10.0, 25.0 -> mg/dL: 18.2, 22.4, 28.0, 70.0)
    bun_pts = 6 if bun_mg >= 70.0 else (4 if bun_mg >= 28.0 else (3 if bun_mg >= 22.4 else (2 if bun_mg >= 18.2 else 0)))
    if is_male:
        hb_pts = 6 if hb < 10.0 else (3 if hb < 12.0 else (1 if hb < 13.0 else 0))
    else:
        hb_pts = 6 if hb < 10.0 else (1 if hb < 12.0 else 0)
    sbp_pts = 3 if sbp_v < 90.0 else (2 if sbp_v < 100.0 else (1 if sbp_v < 110.0 else 0))
    hr_pts = 1 if hr >= 100.0 else 0

    score = (
        bun_pts + hb_pts + sbp_pts + hr_pts
        + (1 if melena else 0)
        + (2 if syncope else 0)
        + (2 if hepatic_disease else 0)
        + (2 if cardiac_failure else 0)
    )
    cls = (
        GBSRisk.VERY_LOW_OUTPATIENT if score <= 1 else
        GBSRisk.LOW_MODERATE if score <= 6 else
        GBSRisk.HIGH_RISK
    )
    return GBSResult(score = score, classification = cls)


# gastroenterology: rockall score for upper gi bleeding (rockall et al., gut 1996)

class RockallRisk(str, Enum):
    LOW = "Low Rebleeding/Mortality Risk (Rockall <= 2)"
    MODERATE = "Moderate Risk (Rockall 3-4)"
    HIGH = "High Rebleeding & Mortality Risk (Rockall >= 5)"

class RockallResult(NamedTuple):
    score: int
    clinical_pre_endoscopy_score: int
    full_post_endoscopy_score: int | None
    classification: RockallRisk

def rockall_score(
    age: float,
    sbp: float,
    heart_rate: float,
    comorbidity: str = 'none',
    endoscopic_diagnosis: str | None = None,
    stigmata_recent_hemorrhage: str | None = None,
) -> RockallResult:
    a = float(age)
    sbp_v, hr = float(sbp), float(heart_rate)
    if a < 0 or sbp_v <= 0 or hr <= 0:
        raise ValueError('age must be >= 0 and sbp, heart_rate must be positive')

    age_pts = 2 if a >= 80.0 else (1 if a >= 60.0 else 0)
    shock_pts = 2 if sbp_v < 100.0 else (1 if hr >= 100.0 else 0)

    cm = str(comorbidity).strip().lower()
    cm_map = {
        'none': 0,
        'cardiac_or_major': 2, 'chf': 2, 'ihd': 2, 'major': 2,
        'renal_liver_metastatic': 3, 'renal_failure': 3, 'liver_failure': 3, 'disseminated_malignancy': 3,
    }
    if cm not in cm_map:
        raise ValueError(f'unsupported comorbidity: {comorbidity!r}; expected none/cardiac_or_major/renal_liver_metastatic')
    pre = age_pts + shock_pts + cm_map[cm]

    full: int | None = None
    if endoscopic_diagnosis is not None or stigmata_recent_hemorrhage is not None:
        dx = str(endoscopic_diagnosis or 'mallory_weiss_or_none').strip().lower()
        dx_map = {'mallory_weiss_or_none': 0, 'none': 0, 'mallory_weiss': 0, 'all_other': 1, 'ulcer': 1, 'gi_malignancy': 2, 'malignancy': 2}
        if dx not in dx_map:
            raise ValueError(f'unsupported endoscopic_diagnosis: {endoscopic_diagnosis!r}')
        st = str(stigmata_recent_hemorrhage or 'none_or_dark_spot').strip().lower()
        st_map = {'none_or_dark_spot': 0, 'none': 0, 'blood_clot_vessel_spurting': 2, 'visible_vessel': 2, 'active_bleeding': 2, 'adherent_clot': 2}
        if st not in st_map:
            raise ValueError(f'unsupported stigmata_recent_hemorrhage: {stigmata_recent_hemorrhage!r}')
        full = pre + dx_map[dx] + st_map[st]

    active = full if full is not None else pre
    cls = RockallRisk.LOW if active <= 2 else (RockallRisk.MODERATE if active <= 4 else RockallRisk.HIGH)
    return RockallResult(score = active, clinical_pre_endoscopy_score = pre, full_post_endoscopy_score = full, classification = cls)


# gastroenterology: bisap acute pancreatitis severity score (wu et al., gut 2008; acg 2024)

class BISAPRisk(str, Enum):
    LOW = "Low Mortality Risk (BISAP 0-2: <2% In-Hospital Mortality)"
    HIGH = "High Mortality & Organ Failure Risk (BISAP >= 3: >15% Mortality; ICU / Aggressive Resuscitation)"

class BISAPResult(NamedTuple):
    score: int
    classification: BISAPRisk

def bisap_score(
    bun_gt_25: bool = False,
    bun: float | None = None,
    bun_unit: str = 'mg/dL',
    impaired_mental_status: bool = False,
    sirs_criteria_gte_2: bool = False,
    age_gt_60: bool = False,
    age: float | None = None,
    pleural_effusion: bool = False,
) -> BISAPResult:
    score = (
        int(bool(bun_gt_25) or (bun is not None and to_mg_dl_bun(float(bun), bun_unit) > 25.0))
        + int(bool(impaired_mental_status))
        + int(bool(sirs_criteria_gte_2))
        + int(bool(age_gt_60) or (age is not None and float(age) > 60.0))
        + int(bool(pleural_effusion))
    )
    return BISAPResult(score = score, classification = BISAPRisk.HIGH if score >= 3 else BISAPRisk.LOW)


# hepatology: maddrey discriminant function for alcoholic hepatitis (maddrey et al., gastroenterology 1978)

class MaddreySeverity(str, Enum):
    NON_SEVERE = "Non-Severe Alcoholic Hepatitis (mDF < 32: Supportive Care; Corticosteroids Not Indicated)"
    SEVERE = "Severe Alcoholic Hepatitis (mDF >= 32: High 28-Day Mortality; Evaluate Prednisolone 40 mg/d)"

class MaddreyDFResult(NamedTuple):
    score: float
    classification: MaddreySeverity

def maddrey_df(
    pt_seconds: float,
    pt_control_seconds: float,
    bilirubin: float,
    bilirubin_unit: str = 'mg/dL',
) -> MaddreyDFResult:
    pt, pt_c = float(pt_seconds), float(pt_control_seconds)
    bili = to_mg_dl_bilirubin(float(bilirubin), bilirubin_unit)
    if pt <= 0 or pt_c <= 0 or bili < 0:
        raise ValueError('pt_seconds and pt_control_seconds must be positive and bilirubin >= 0')
    mdf = 4.6 * (pt - pt_c) + bili
    return MaddreyDFResult(
        score = round(mdf, 2),
        classification = MaddreySeverity.SEVERE if mdf >= 32.0 else MaddreySeverity.NON_SEVERE,
    )


# hepatology: lille model for day-7 alcoholic hepatitis steroid response (louvet et al., hepatology 2007)

class LilleResponse(str, Enum):
    COMPLETE_RESPONDER = "Complete Steroid Responder (Lille <= 0.16: Continue 28-Day Prednisolone)"
    PARTIAL_RESPONDER = "Partial Steroid Responder (Lille 0.16-0.44: Continue Prednisolone)"
    NON_RESPONDER = "Steroid Non-Responder (Lille >= 0.45: Stop Corticosteroids; Evaluate Early Transplant)"

class LilleModelResult(NamedTuple):
    score: float
    r_logit: float
    classification: LilleResponse

def lille_model(
    age: float,
    albumin_day0: float,
    bilirubin_day0: float,
    bilirubin_day7: float,
    pt_seconds: float,
    renal_insufficiency: bool = False,
    serum_creatinine: float | None = None,
    albumin_unit: str = 'g/dL',
    bilirubin_unit: str = 'mg/dL',
    serum_creatinine_unit: str = 'mg/dL',
) -> LilleModelResult:
    # Louvet A et al., Hepatology 2007;45(6):1348-1354 (uses albumin g/L, bilirubin umol/L, RI=1 if Cr>1.3 mg/dL)
    a = float(age)
    alb_gl = to_g_dl_albumin(float(albumin_day0), albumin_unit) * 10.0
    b0_umol = to_mg_dl_bilirubin(float(bilirubin_day0), bilirubin_unit) * 17.104
    b7_umol = to_mg_dl_bilirubin(float(bilirubin_day7), bilirubin_unit) * 17.104
    pt = float(pt_seconds)
    if a <= 0 or alb_gl <= 0 or b0_umol < 0 or b7_umol < 0 or pt <= 0:
        raise ValueError('age, albumin, and pt_seconds must be positive and bilirubin >= 0')

    ri = 1.0 if (renal_insufficiency or (serum_creatinine is not None and to_mg_dl_creatinine(float(serum_creatinine), serum_creatinine_unit) > 1.3)) else 0.0
    r_val = (
        3.19
        - 0.101 * a
        + 0.147 * alb_gl
        + 0.0165 * (b0_umol - b7_umol)
        - 0.206 * ri
        - 0.0065 * b0_umol
        - 0.0096 * pt
    )
    lille = exp(-r_val) / (1.0 + exp(-r_val))
    cls = (
        LilleResponse.COMPLETE_RESPONDER if lille <= 0.16 else
        LilleResponse.PARTIAL_RESPONDER if lille < 0.45 else
        LilleResponse.NON_RESPONDER
    )
    return LilleModelResult(score = round(lille, 4), r_logit = round(r_val, 4), classification = cls)


# hepatology: acg dili r-factor pattern classification (chalasani et al., am j gastroenterol 2021)

class DILIPattern(str, Enum):
    CHOLESTATIC = "Cholestatic Liver Injury (R <= 2.0)"
    MIXED = "Mixed Hepatocellular-Cholestatic Liver Injury (2.0 < R < 5.0)"
    HEPATOCELLULAR = "Hepatocellular Liver Injury (R >= 5.0)"

class RFactorDILIResult(NamedTuple):
    score: float
    alt_ratio: float
    alp_ratio: float
    classification: DILIPattern

def r_factor_dili(
    alt: float,
    alp: float,
    alt_uln: float = 40.0,
    alp_uln: float = 120.0,
) -> RFactorDILIResult:
    alt_v, alp_v, alt_u, alp_u = float(alt), float(alp), float(alt_uln), float(alp_uln)
    if alt_v < 0 or alp_v <= 0 or alt_u <= 0 or alp_u <= 0:
        raise ValueError('alt must be >= 0 and alp, alt_uln, alp_uln must be positive')
    alt_r = alt_v / alt_u
    alp_r = alp_v / alp_u
    r_val = alt_r / alp_r
    cls = (
        DILIPattern.CHOLESTATIC if r_val <= 2.0 else
        DILIPattern.HEPATOCELLULAR if r_val >= 5.0 else
        DILIPattern.MIXED
    )
    return RFactorDILIResult(score = round(r_val, 2), alt_ratio = round(alt_r, 2), alp_ratio = round(alp_r, 2), classification = cls)


# gastroenterology/hepatology: saag serum-ascites albumin gradient (runyon et al., ann intern med 1992)

class SAAGClassification(str, Enum):
    PORTAL_HTN_CIRRHOSIS = "High SAAG >= 1.1 g/dL + Low Protein (<2.5): Portal Hypertension (Cirrhosis / Alcoholic Hepatitis)"
    PORTAL_HTN_CARDIAC = "High SAAG >= 1.1 g/dL + High Protein (>=2.5): Post-Sinusoidal Portal Hypertension (Cardiac Ascites / Early Budd-Chiari)"
    PORTAL_HTN = "High SAAG >= 1.1 g/dL: Portal Hypertension-Related Ascites"
    NON_PORTAL = "Low SAAG < 1.1 g/dL: Non-Portal Hypertension (Peritoneal Carcinomatosis, TB Peritonitis, Pancreatitis, Nephrotic)"

class SAAGResult(NamedTuple):
    score: float
    classification: SAAGClassification

def saag(
    serum_albumin: float,
    ascitic_albumin: float,
    ascitic_total_protein_g_dl: float | None = None,
    albumin_unit: str = 'g/dL',
) -> SAAGResult:
    sa = to_g_dl_albumin(float(serum_albumin), albumin_unit)
    aa = to_g_dl_albumin(float(ascitic_albumin), albumin_unit)
    if sa <= 0 or aa < 0:
        raise ValueError('serum_albumin must be positive and ascitic_albumin >= 0')
    grad = round(sa - aa, 2)
    if grad < 1.1:
        cls = SAAGClassification.NON_PORTAL
    elif ascitic_total_protein_g_dl is None:
        cls = SAAGClassification.PORTAL_HTN
    elif float(ascitic_total_protein_g_dl) >= 2.5:
        cls = SAAGClassification.PORTAL_HTN_CARDIAC
    else:
        cls = SAAGClassification.PORTAL_HTN_CIRRHOSIS
    return SAAGResult(score = grad, classification = cls)


# gastroenterology/surgery: alvarado mantrels appendicitis score (alvarado a, ann emerg med 1986)

class AlvaradoRisk(str, Enum):
    UNLIKELY = "Appendicitis Unlikely (Alvarado 0-4)"
    COMPATIBLE = "Compatible / Equivocal (Alvarado 5-6: Observation & CT/US Imaging)"
    PROBABLE = "Probable Appendicitis (Alvarado 7-8: Surgical Consult & Imaging)"
    VERY_PROBABLE = "Very Probable Appendicitis (Alvarado 9-10: Urgent Surgical Evaluation)"

class AlvaradoResult(NamedTuple):
    score: int
    classification: AlvaradoRisk

def alvarado_score(
    migratory_rlq_pain: bool = False,
    anorexia: bool = False,
    nausea_or_vomiting: bool = False,
    rlq_tenderness: bool = False,
    rebound_tenderness: bool = False,
    fever_gt_37_3: bool = False,
    leukocytosis_wbc_gt_10: bool = False,
    left_shift_neutrophils_gt_75pct: bool = False,
) -> AlvaradoResult:
    score = (
        int(bool(migratory_rlq_pain))
        + int(bool(anorexia))
        + int(bool(nausea_or_vomiting))
        + 2 * int(bool(rlq_tenderness))
        + int(bool(rebound_tenderness))
        + int(bool(fever_gt_37_3))
        + 2 * int(bool(leukocytosis_wbc_gt_10))
        + int(bool(left_shift_neutrophils_gt_75pct))
    )
    cls = (
        AlvaradoRisk.UNLIKELY if score <= 4 else
        AlvaradoRisk.COMPATIBLE if score <= 6 else
        AlvaradoRisk.PROBABLE if score <= 8 else
        AlvaradoRisk.VERY_PROBABLE
    )
    return AlvaradoResult(score = score, classification = cls)


# gastroenterology: harvey-bradshaw index for crohn's disease (harvey & bradshaw, lancet 1980)

class HBISeverity(str, Enum):
    REMISSION = "Clinical Remission (HBI < 5)"
    MILD = "Mild Crohn's Activity (HBI 5-7)"
    MODERATE = "Moderate Crohn's Activity (HBI 8-16)"
    SEVERE = "Severe Crohn's Activity (HBI > 16)"

class HBIResult(NamedTuple):
    score: int
    classification: HBISeverity

def harvey_bradshaw_index(
    general_wellbeing: int,
    abdominal_pain: int,
    liquid_stools_per_day: int,
    abdominal_mass: int = 0,
    complications_count: int = 0,
) -> HBIResult:
    wb, ap, ls, am, cc = int(general_wellbeing), int(abdominal_pain), int(liquid_stools_per_day), int(abdominal_mass), int(complications_count)
    if not (0 <= wb <= 4) or not (0 <= ap <= 3) or not (0 <= am <= 3) or ls < 0 or cc < 0:
        raise ValueError('HBI requires wellbeing 0-4, pain 0-3, mass 0-3, stools >= 0, complications >= 0')
    score = wb + ap + ls + am + cc
    cls = (
        HBISeverity.REMISSION if score < 5 else
        HBISeverity.MILD if score <= 7 else
        HBISeverity.MODERATE if score <= 16 else
        HBISeverity.SEVERE
    )
    return HBIResult(score = score, classification = cls)


# =============================================================================
# OPHTHALMOLOGY CALCULATORS
# =============================================================================

# ophthalmology: visual acuity converter & who icd-11 impairment classification (holladay 1997; who icd-11)

class WHOVisualImpairment(str, Enum):
    NORMAL = "Normal Vision (LogMAR <= 0.30; >= 20/40)"
    MILD = "Mild Visual Impairment (WHO ICD-11: <6/12 to 6/18; LogMAR 0.31-0.48)"
    MODERATE = "Moderate Visual Impairment (WHO ICD-11: <6/18 to 6/60; LogMAR 0.49-1.00)"
    SEVERE = "Severe Visual Impairment / US Legal Blindness (<=20/200 to >3/60; LogMAR 1.00-1.30)"
    BLINDNESS = "WHO Blindness (<3/60 or <20/400; LogMAR > 1.30)"

class VisualAcuityResult(NamedTuple):
    score: float
    logmar: float
    decimal: float
    snellen_20: str
    snellen_6: str
    etdrs_letters: int
    classification: WHOVisualImpairment

def visual_acuity_convert(
    snellen_20_denominator: float | None = None,
    snellen_6_denominator: float | None = None,
    logmar: float | None = None,
    decimal: float | None = None,
    etdrs_letters: int | None = None,
) -> VisualAcuityResult:
    provided = sum(x is not None for x in (snellen_20_denominator, snellen_6_denominator, logmar, decimal, etdrs_letters))
    if provided != 1:
        raise ValueError('provide exactly one of snellen_20_denominator, snellen_6_denominator, logmar, decimal, or etdrs_letters')

    if snellen_20_denominator is not None:
        d20 = float(snellen_20_denominator)
        if d20 <= 0:
            raise ValueError('snellen_20_denominator must be positive')
        lm = log10(d20 / 20.0)
    elif snellen_6_denominator is not None:
        d6 = float(snellen_6_denominator)
        if d6 <= 0:
            raise ValueError('snellen_6_denominator must be positive')
        lm = log10(d6 / 6.0)
    elif logmar is not None:
        lm = float(logmar)
    elif decimal is not None:
        dec_v = float(decimal)
        if dec_v <= 0:
            raise ValueError('decimal visual acuity must be positive')
        lm = -log10(dec_v)
    else:
        lm = (85.0 - float(etdrs_letters)) / 50.0

    dec = 10.0 ** (-lm)
    s20_den = round(20.0 / dec)
    s6_den = round(6.0 / dec, 1)
    etdrs = int(round(85.0 - 50.0 * lm))

    if lm <= 0.3011:
        cls = WHOVisualImpairment.NORMAL
    elif lm <= 0.4772:
        cls = WHOVisualImpairment.MILD
    elif lm < 0.9999:
        cls = WHOVisualImpairment.MODERATE
    elif lm <= 1.3011:
        cls = WHOVisualImpairment.SEVERE
    else:
        cls = WHOVisualImpairment.BLINDNESS

    s6_str = f'6/{int(s6_den)}' if abs(s6_den - round(s6_den)) < 0.05 else f'6/{s6_den:.1f}'
    return VisualAcuityResult(
        score = round(lm, 3),
        logmar = round(lm, 3),
        decimal = round(dec, 3),
        snellen_20 = f'20/{max(1, int(s20_den))}',
        snellen_6 = s6_str,
        etdrs_letters = max(0, etdrs),
        classification = cls,
    )


# ophthalmology: ocular trauma score (kuhn et al., ophthalmol clin north am 2002)

class OTSCategory(str, Enum):
    CAT_1 = "OTS Category 1 (Raw 0-44: 74% NLP, 15% LP/HM, 1% >=20/40 at 6 Months)"
    CAT_2 = "OTS Category 2 (Raw 45-65: 27% NLP, 26% LP/HM, 15% >=20/40 at 6 Months)"
    CAT_3 = "OTS Category 3 (Raw 66-80: 2% NLP, 11% LP/HM, 41% >=20/40 at 6 Months)"
    CAT_4 = "OTS Category 4 (Raw 81-91: 1% NLP, 2% LP/HM, 73% >=20/40 at 6 Months)"
    CAT_5 = "OTS Category 5 (Raw 92-100: 0% NLP, 1% LP/HM, 94% >=20/40 at 6 Months)"

class OTSResult(NamedTuple):
    score: int
    ots_category: int
    prob_nlp_pct: int
    prob_20_40_or_better_pct: int
    classification: OTSCategory

def ocular_trauma_score(
    initial_va: str,
    globe_rupture: bool = False,
    endophthalmitis: bool = False,
    perforating_injury: bool = False,
    retinal_detachment: bool = False,
    rapd: bool = False,
) -> OTSResult:
    va_key = str(initial_va).strip().lower()
    va_map = {
        'nlp': 60, 'no_light_perception': 60,
        'lp_hm': 70, 'lp': 70, 'hm': 70,
        '1_200_to_19_200': 80, 'cf': 80, 'counting_fingers': 80,
        '20_200_to_20_50': 90,
        'gte_20_40': 100, '20_40_or_better': 100,
    }
    if va_key not in va_map:
        raise ValueError(f'unsupported initial_va: {initial_va!r}; expected nlp/lp_hm/1_200_to_19_200/20_200_to_20_50/gte_20_40')

    raw = (
        va_map[va_key]
        - (23 if globe_rupture else 0)
        - (17 if endophthalmitis else 0)
        - (14 if perforating_injury else 0)
        - (11 if retinal_detachment else 0)
        - (10 if rapd else 0)
    )
    raw = max(0, raw)
    if raw <= 44:
        cat, p_nlp, p_good, cls = 1, 74, 1, OTSCategory.CAT_1
    elif raw <= 65:
        cat, p_nlp, p_good, cls = 2, 27, 15, OTSCategory.CAT_2
    elif raw <= 80:
        cat, p_nlp, p_good, cls = 3, 2, 41, OTSCategory.CAT_3
    elif raw <= 91:
        cat, p_nlp, p_good, cls = 4, 1, 73, OTSCategory.CAT_4
    else:
        cat, p_nlp, p_good, cls = 5, 0, 94, OTSCategory.CAT_5

    return OTSResult(
        score = raw, ots_category = cat, prob_nlp_pct = p_nlp,
        prob_20_40_or_better_pct = p_good, classification = cls,
    )


# ophthalmology: aao 2016 hydroxychloroquine retinal toxicity risk (marmor et al., ophthalmology 2016)

class HCQToxicityRisk(str, Enum):
    STANDARD = "Standard Risk (<= 5.0 mg/kg/day Real Weight; Baseline Exam, Annual Screening After 5 Years)"
    ELEVATED = "Elevated Retinal Toxicity Risk (Annual SD-OCT + 10-2 Visual Field Required; Reduce Dose if >5 mg/kg/day)"
    HIGH_RISK = "High Retinal Toxicity Risk (>5.0 mg/kg/day or Major Risk Factor: Immediate Dose Reduction & Urgent Retinal Screening)"

class HCQToxicityResult(NamedTuple):
    score: float
    daily_mg_per_kg: float
    max_safe_daily_mg: float
    cumulative_dose_g: float
    major_risk_factors: int
    classification: HCQToxicityRisk

def hydroxychloroquine_toxicity_risk(
    daily_dose_mg: float,
    weight_kg: float,
    duration_years: float = 0.0,
    egfr: float | None = None,
    concurrent_tamoxifen: bool = False,
    preexisting_maculopathy: bool = False,
) -> HCQToxicityResult:
    d, wt, dur = float(daily_dose_mg), float(weight_kg), float(duration_years)
    if d <= 0 or wt <= 0 or dur < 0:
        raise ValueError('daily_dose_mg and weight_kg must be positive and duration_years >= 0')

    mg_kg = d / wt
    max_safe = 5.0 * wt
    cum_g = (d * 365.25 * dur) / 1000.0

    rf = (
        int(mg_kg > 5.0)
        + int(dur > 5.0)
        + int(egfr is not None and float(egfr) < 60.0)
        + int(bool(concurrent_tamoxifen))
        + int(bool(preexisting_maculopathy))
    )
    if mg_kg > 5.0 or preexisting_maculopathy or concurrent_tamoxifen or (egfr is not None and float(egfr) < 60.0) or cum_g >= 1000.0:
        cls = HCQToxicityRisk.HIGH_RISK
    elif dur > 5.0:
        cls = HCQToxicityRisk.ELEVATED
    else:
        cls = HCQToxicityRisk.STANDARD

    return HCQToxicityResult(
        score = round(mg_kg, 2),
        daily_mg_per_kg = round(mg_kg, 2),
        max_safe_daily_mg = round(max_safe, 1),
        cumulative_dose_g = round(cum_g, 1),
        major_risk_factors = rf,
        classification = cls,
    )


# ophthalmology: ohts-egps 5-year poag conversion risk (gordon et al., arch ophthalmol 2007)

class OHTSRiskTier(str, Enum):
    LOW = "Low 5-Year POAG Risk (<=4%; Observation Favored)"
    MODERATE = "Moderate 5-Year POAG Risk (10-15%; Discuss Treatment vs Close Monitoring)"
    HIGH = "High 5-Year POAG Risk (>=20%; Consider Initiating Topical Ocular Hypotensive Therapy)"

class OHTSPOAGResult(NamedTuple):
    score: int
    estimated_5yr_risk_pct: float
    classification: OHTSRiskTier

def ohts_poag_risk(
    age: float,
    iop_mmhg: float,
    cct_um: float,
    vertical_cup_disc_ratio: float,
    psd_db: float,
) -> OHTSPOAGResult:
    # Gordon MO et al., Arch Ophthalmol 2007;125(1):19-28 (OHTS-EGPS Pooled 5-Factor Point System)
    a, iop, cct, vcd, psd = float(age), float(iop_mmhg), float(cct_um), float(vertical_cup_disc_ratio), float(psd_db)
    if a <= 0 or iop <= 0 or cct <= 0 or not (0.0 <= vcd <= 1.0) or psd < 0:
        raise ValueError('age, iop_mmhg, cct_um must be positive, vcd in [0,1], psd_db >= 0')

    p_age = 0 if a < 45 else (1 if a < 55 else (2 if a < 65 else (3 if a < 75 else 4)))
    p_iop = 0 if iop < 22 else (1 if iop < 24 else (2 if iop < 26 else (3 if iop < 28 else 4)))
    p_cct = 0 if cct > 600 else (1 if cct > 575 else (2 if cct > 550 else (3 if cct > 525 else 4)))
    p_vcd = 0 if vcd < 0.3 else (1 if vcd < 0.4 else (2 if vcd < 0.5 else (3 if vcd < 0.6 else 4)))
    p_psd = 0 if psd < 1.8 else (1 if psd < 2.0 else (2 if psd < 2.4 else (3 if psd < 2.8 else 4)))
    pts = p_age + p_iop + p_cct + p_vcd + p_psd

    if pts <= 6:
        risk_pct, cls = 4.0, OHTSRiskTier.LOW
    elif pts <= 8:
        risk_pct, cls = 10.0, OHTSRiskTier.MODERATE
    elif pts <= 10:
        risk_pct, cls = 15.0, OHTSRiskTier.MODERATE
    elif pts <= 12:
        risk_pct, cls = 20.0, OHTSRiskTier.HIGH
    else:
        risk_pct, cls = 33.0, OHTSRiskTier.HIGH
    return OHTSPOAGResult(score = pts, estimated_5yr_risk_pct = risk_pct, classification = cls)


# ophthalmology: areds simplified severity scale for amd (ferris et al., arch ophthalmol 2005)

class AREDSRiskTier(str, Enum):
    SCORE_0 = "AREDS Score 0 (~0.5% 5-Year Advanced AMD Risk; Routine Monitoring)"
    SCORE_1 = "AREDS Score 1 (~3% 5-Year Advanced AMD Risk; Amsler Grid & Monitoring)"
    SCORE_2 = "AREDS Score 2 (~12% 5-Year Advanced AMD Risk; AREDS2 Supplementation Recommended)"
    SCORE_3 = "AREDS Score 3 (~25% 5-Year Advanced AMD Risk; AREDS2 Supplementation Recommended)"
    SCORE_4 = "AREDS Score 4 (~50% 5-Year Advanced AMD Risk; AREDS2 Supplementation + Close Retina Surveillance)"

class AREDSAMDResult(NamedTuple):
    score: int
    risk_5yr_advanced_amd_pct: float
    areds2_recommended: bool
    classification: AREDSRiskTier

def areds_amd_score(
    right_eye_large_drusen: bool = False,
    right_eye_pigment_changes: bool = False,
    left_eye_large_drusen: bool = False,
    left_eye_pigment_changes: bool = False,
    unilateral_advanced_amd: bool = False,
) -> AREDSAMDResult:
    if unilateral_advanced_amd:
        pts = 2 + int(bool(right_eye_large_drusen or left_eye_large_drusen)) + int(bool(right_eye_pigment_changes or left_eye_pigment_changes))
        pts = min(4, pts)
    else:
        pts = (
            int(bool(right_eye_large_drusen))
            + int(bool(right_eye_pigment_changes))
            + int(bool(left_eye_large_drusen))
            + int(bool(left_eye_pigment_changes))
        )
    table = {
        0: (0.5, False, AREDSRiskTier.SCORE_0),
        1: (3.0, False, AREDSRiskTier.SCORE_1),
        2: (12.0, True, AREDSRiskTier.SCORE_2),
        3: (25.0, True, AREDSRiskTier.SCORE_3),
        4: (50.0, True, AREDSRiskTier.SCORE_4),
    }
    risk_pct, rec, cls = table[pts]
    return AREDSAMDResult(score = pts, risk_5yr_advanced_amd_pct = risk_pct, areds2_recommended = rec, classification = cls)


# ophthalmology: ocular surface disease index (osdi; schiffman et al., arch ophthalmol 2000)

class OSDISeverity(str, Enum):
    NORMAL = "Normal Ocular Surface (OSDI 0-12)"
    MILD = "Mild Dry Eye Disease (OSDI 13-22)"
    MODERATE = "Moderate Dry Eye Disease (OSDI 23-32)"
    SEVERE = "Severe Dry Eye Disease (OSDI 33-100)"

class OSDIResult(NamedTuple):
    score: float
    classification: OSDISeverity

def osdi_score(sum_of_scores: int, questions_answered: int) -> OSDIResult:
    s, n = int(sum_of_scores), int(questions_answered)
    if n <= 0 or n > 12 or s < 0 or s > 4 * n:
        raise ValueError('questions_answered must be in 1..12 and sum_of_scores in 0..(4*questions_answered)')
    val = round((s * 25.0) / n, 1)
    cls = (
        OSDISeverity.NORMAL if val <= 12.0 else
        OSDISeverity.MILD if val <= 22.0 else
        OSDISeverity.MODERATE if val <= 32.0 else
        OSDISeverity.SEVERE
    )
    return OSDIResult(score = val, classification = cls)


# ophthalmology: roper-hall ocular chemical burn classification (roper-hall 1965)

class RoperHallGrade(str, Enum):
    GRADE_I = "Roper-Hall Grade I (Clear Cornea, No Limbal Ischemia: Good Prognosis)"
    GRADE_II = "Roper-Hall Grade II (Corneal Haze with Iris Details Visible, <1/3 Limbal Ischemia: Good Prognosis)"
    GRADE_III = "Roper-Hall Grade III (Total Epithelial Loss, Stromal Haze Obscuring Iris, 1/3-1/2 Limbal Ischemia: Guarded Prognosis)"
    GRADE_IV = "Roper-Hall Grade IV (Opaque Cornea, >1/2 Limbal Ischemia: Poor Prognosis; Emergent Irrigation & Amniotic Membrane)"

class RoperHallResult(NamedTuple):
    score: int
    classification: RoperHallGrade

def roper_hall_chemical_burn(
    limbal_ischemia_pct: float,
    corneal_clarity: str = 'clear',
) -> RoperHallResult:
    li = float(limbal_ischemia_pct)
    if not (0.0 <= li <= 100.0):
        raise ValueError('limbal_ischemia_pct must be in [0, 100]')
    cc = str(corneal_clarity).strip().lower()
    cc_grade = {'clear': 1, 'haze_iris_visible': 2, 'haze_iris_obscured': 3, 'opaque': 4}
    if cc not in cc_grade:
        raise ValueError(f'unsupported corneal_clarity: {corneal_clarity!r}; expected clear/haze_iris_visible/haze_iris_obscured/opaque')
    li_grade = 1 if li == 0.0 else (2 if li < 33.3 else (3 if li <= 50.0 else 4))
    g = max(cc_grade[cc], li_grade)
    cls = {1: RoperHallGrade.GRADE_I, 2: RoperHallGrade.GRADE_II, 3: RoperHallGrade.GRADE_III, 4: RoperHallGrade.GRADE_IV}[g]
    return RoperHallResult(score = g, classification = cls)


# =============================================================================
# HEAD AND NECK (OTOLARYNGOLOGY & HNC ONCOLOGY) CALCULATORS
# =============================================================================

# head & neck / otology: who 2021 4-frequency pure-tone average (pta) & air-bone gap

class WHOHearingGrade(str, Enum):
    NORMAL = "Normal Hearing (PTA < 20 dB HL)"
    MILD = "Mild Hearing Loss (PTA 20-34 dB HL)"
    MODERATE = "Moderate Hearing Loss (PTA 35-49 dB HL)"
    MODERATELY_SEVERE = "Moderately Severe Hearing Loss (PTA 50-64 dB HL)"
    SEVERE = "Severe Hearing Loss (PTA 65-79 dB HL)"
    PROFOUND = "Profound Hearing Loss (PTA 80-94 dB HL)"
    COMPLETE = "Complete / Total Hearing Loss (PTA >= 95 dB HL)"

class PureToneAverageResult(NamedTuple):
    score: float
    air_pta_db: float
    bone_pta_db: float | None
    air_bone_gap_db: float | None
    loss_type: str
    noise_notch_4khz: bool
    classification: WHOHearingGrade

def pure_tone_average(
    air_500_hz: float,
    air_1000_hz: float,
    air_2000_hz: float,
    air_4000_hz: float,
    bone_500_hz: float | None = None,
    bone_1000_hz: float | None = None,
    bone_2000_hz: float | None = None,
    bone_4000_hz: float | None = None,
    air_8000_hz: float | None = None,
) -> PureToneAverageResult:
    # WHO World Report on Hearing 2021 4-Frequency PTA (0.5, 1, 2, 4 kHz)
    air_vals = [float(air_500_hz), float(air_1000_hz), float(air_2000_hz), float(air_4000_hz)]
    air_pta = sum(air_vals) / 4.0

    bone_raw = [bone_500_hz, bone_1000_hz, bone_2000_hz, bone_4000_hz]
    bone_pta: float | None = None
    abg: float | None = None
    if all(b is not None for b in bone_raw):
        bone_pta = sum(float(b) for b in bone_raw) / 4.0
        abg = air_pta - bone_pta

    if air_pta < 20.0:
        loss_type = 'normal'
    elif abg is None:
        loss_type = 'unspecified_no_bone_conduction'
    elif abg >= 15.0 and bone_pta is not None and bone_pta < 20.0:
        loss_type = 'conductive'
    elif abg >= 15.0:
        loss_type = 'mixed'
    else:
        loss_type = 'sensorineural'

    # Classic 4 kHz noise-induced notch (>= 15 dB worse at 4 kHz than both 2 kHz and 8 kHz if available)
    notch = bool(
        float(air_4000_hz) >= 25.0
        and (float(air_4000_hz) - float(air_2000_hz)) >= 15.0
        and (air_8000_hz is None or (float(air_4000_hz) - float(air_8000_hz)) >= 10.0)
    )

    cls = (
        WHOHearingGrade.NORMAL if air_pta < 20.0 else
        WHOHearingGrade.MILD if air_pta < 35.0 else
        WHOHearingGrade.MODERATE if air_pta < 50.0 else
        WHOHearingGrade.MODERATELY_SEVERE if air_pta < 65.0 else
        WHOHearingGrade.SEVERE if air_pta < 80.0 else
        WHOHearingGrade.PROFOUND if air_pta < 95.0 else
        WHOHearingGrade.COMPLETE
    )
    return PureToneAverageResult(
        score = round(air_pta, 1),
        air_pta_db = round(air_pta, 1),
        bone_pta_db = round(bone_pta, 1) if bone_pta is not None else None,
        air_bone_gap_db = round(abg, 1) if abg is not None else None,
        loss_type = loss_type,
        noise_notch_4khz = notch,
        classification = cls,
    )


# head & neck / sleep: stop-bang obstructive sleep apnea score (chung et al., anesthesiology 2008; chest 2016)

class STOPBANGRisk(str, Enum):
    LOW = "Low Risk of Moderate-to-Severe OSA (STOP-BANG 0-2)"
    INTERMEDIATE = "Intermediate Risk of OSA (STOP-BANG 3-4)"
    HIGH = "High Risk of Moderate-to-Severe OSA (STOP-BANG >= 5 or >= 2 STOP + Male/BMI>35/Neck>40)"

class STOPBANGResult(NamedTuple):
    score: int
    classification: STOPBANGRisk

def stop_bang(
    snoring: bool = False,
    tired: bool = False,
    observed_apnea: bool = False,
    high_blood_pressure: bool = False,
    bmi_gt_35: bool = False,
    bmi: float | None = None,
    age_gt_50: bool = False,
    age: float | None = None,
    neck_circumference_gt_40cm: bool = False,
    neck_cm: float | None = None,
    male_sex: bool = False,
) -> STOPBANGResult:
    stop_pts = int(bool(snoring)) + int(bool(tired)) + int(bool(observed_apnea)) + int(bool(high_blood_pressure))
    b_flag = bool(bmi_gt_35) or (bmi is not None and float(bmi) > 35.0)
    a_flag = bool(age_gt_50) or (age is not None and float(age) > 50.0)
    n_flag = bool(neck_circumference_gt_40cm) or (neck_cm is not None and float(neck_cm) > 40.0)
    g_flag = bool(male_sex)
    score = stop_pts + int(b_flag) + int(a_flag) + int(n_flag) + int(g_flag)

    if score >= 5 or (stop_pts >= 2 and (g_flag or b_flag or n_flag)):
        cls = STOPBANGRisk.HIGH
    elif score >= 3:
        cls = STOPBANGRisk.INTERMEDIATE
    else:
        cls = STOPBANGRisk.LOW
    return STOPBANGResult(score = score, classification = cls)


# head & neck / sleep: epworth sleepiness scale (johns mw, sleep 1991)

class EpworthSeverity(str, Enum):
    NORMAL = "Normal Daytime Sleepiness (ESS 0-10)"
    MILD = "Mild Excessive Daytime Sleepiness (ESS 11-12)"
    MODERATE = "Moderate Excessive Daytime Sleepiness (ESS 13-15)"
    SEVERE = "Severe Excessive Daytime Sleepiness (ESS 16-24)"

class EpworthResult(NamedTuple):
    score: int
    classification: EpworthSeverity

def epworth_sleepiness(
    sitting_reading: int,
    watching_tv: int,
    sitting_inactive_public: int,
    passenger_in_car: int,
    lying_down_afternoon: int,
    sitting_talking: int,
    sitting_quietly_after_lunch: int,
    in_car_stopped_traffic: int,
) -> EpworthResult:
    items = (
        sitting_reading, watching_tv, sitting_inactive_public, passenger_in_car,
        lying_down_afternoon, sitting_talking, sitting_quietly_after_lunch, in_car_stopped_traffic,
    )
    vals = [int(x) for x in items]
    if any(not (0 <= v <= 3) for v in vals):
        raise ValueError('all 8 Epworth items must be integers in 0..3')
    score = sum(vals)
    cls = (
        EpworthSeverity.NORMAL if score <= 10 else
        EpworthSeverity.MILD if score <= 12 else
        EpworthSeverity.MODERATE if score <= 15 else
        EpworthSeverity.SEVERE
    )
    return EpworthResult(score = score, classification = cls)


# head & neck / thyroid: acr ti-rads 2017 thyroid nodule risk & fna cutoff (tessler et al., jacr 2017)

class ACRTIRADSCategory(str, Enum):
    TR1 = "TR1 Benign (0 pts: No FNA)"
    TR2 = "TR2 Not Suspicious (2 pts: No FNA)"
    TR3 = "TR3 Mildly Suspicious (3 pts: FNA if >= 2.5 cm, Follow-up if >= 1.5 cm)"
    TR4 = "TR4 Moderately Suspicious (4-6 pts: FNA if >= 1.5 cm, Follow-up if >= 1.0 cm)"
    TR5 = "TR5 Highly Suspicious (>= 7 pts: FNA if >= 1.0 cm, Follow-up if >= 0.5 cm)"

class ACRTIRADSResult(NamedTuple):
    score: int
    tr_level: str
    recommendation: str
    classification: ACRTIRADSCategory

def acr_tirads(
    composition: str,
    echogenicity: str,
    shape: str,
    margin: str,
    echogenic_foci: str = 'none',
    nodule_size_cm: float | None = None,
) -> ACRTIRADSResult:
    comp_map = {'cystic': 0, 'spongiform': 0, 'mixed_cystic_solid': 1, 'solid': 2}
    echo_map = {'anechoic': 0, 'hyperechoic_or_isoechoic': 1, 'hypoechoic': 2, 'very_hypoechoic': 3}
    shape_map = {'wider_than_tall': 0, 'taller_than_wide': 3}
    marg_map = {'smooth': 0, 'ill_defined': 0, 'lobulated_or_irregular': 2, 'extrathyroidal_extension': 3}
    foci_map = {'none': 0, 'comet_tail': 0, 'macrocalcifications': 1, 'peripheral_rim_calcifications': 2, 'punctate_echogenic_foci': 3}

    c, e, sh, m, f = (
        str(composition).strip().lower(), str(echogenicity).strip().lower(),
        str(shape).strip().lower(), str(margin).strip().lower(), str(echogenic_foci).strip().lower(),
    )
    if c not in comp_map or e not in echo_map or sh not in shape_map or m not in marg_map or f not in foci_map:
        raise ValueError('invalid ACR TI-RADS ultrasound descriptor')

    pts = comp_map[c] + echo_map[e] + shape_map[sh] + marg_map[m] + foci_map[f]
    if pts <= 1:
        tr, cls, fna_cm, fu_cm = 'TR1', ACRTIRADSCategory.TR1, None, None
    elif pts == 2:
        tr, cls, fna_cm, fu_cm = 'TR2', ACRTIRADSCategory.TR2, None, None
    elif pts == 3:
        tr, cls, fna_cm, fu_cm = 'TR3', ACRTIRADSCategory.TR3, 2.5, 1.5
    elif pts <= 6:
        tr, cls, fna_cm, fu_cm = 'TR4', ACRTIRADSCategory.TR4, 1.5, 1.0
    else:
        tr, cls, fna_cm, fu_cm = 'TR5', ACRTIRADSCategory.TR5, 1.0, 0.5

    if nodule_size_cm is None:
        rec = 'No FNA' if fna_cm is None else f'FNA if >= {fna_cm} cm; follow-up US if >= {fu_cm} cm'
    else:
        sz = float(nodule_size_cm)
        if sz <= 0:
            raise ValueError('nodule_size_cm must be positive')
        if fna_cm is None:
            rec = 'No FNA or follow-up required'
        elif sz >= fna_cm:
            rec = f'FNA Biopsy Indicated ({tr}, {sz:.1f} cm >= {fna_cm} cm)'
        elif sz >= fu_cm:
            rec = f'Ultrasound Surveillance Indicated ({tr}, {sz:.1f} cm >= {fu_cm} cm)'
        else:
            rec = f'No FNA or Follow-up ({tr}, {sz:.1f} cm < {fu_cm} cm)'
    return ACRTIRADSResult(score = pts, tr_level = tr, recommendation = rec, classification = cls)


# head & neck oncology: ajcc 8th edition oropharyngeal scc tnm staging (p16/hpv-positive vs p16-negative)

class AJCC8OropharynxStage(str, Enum):
    STAGE_I = "Stage I"
    STAGE_II = "Stage II"
    STAGE_III = "Stage III"
    STAGE_IV = "Stage IV (p16+ Distant Metastasis M1)"
    STAGE_IVA = "Stage IVA (p16- Locally Advanced)"
    STAGE_IVB = "Stage IVB (p16- Very Advanced Local/Nodal Disease)"
    STAGE_IVC = "Stage IVC (p16- Distant Metastasis M1)"

class AJCC8OropharynxResult(NamedTuple):
    score: int
    stage: str
    hpv_p16_positive: bool
    classification: AJCC8OropharynxStage

def ajcc8_oropharynx_stage(
    t_category: str,
    n_category: str,
    m_category: str = 'M0',
    p16_positive: bool = True,
) -> AJCC8OropharynxResult:
    t = str(t_category).strip().upper()
    n = str(n_category).strip().upper()
    m = str(m_category).strip().upper()
    if m not in ('M0', 'M1'):
        raise ValueError(f'unsupported m_category: {m_category!r}; expected M0/M1')

    if p16_positive:
        valid_t = ('T0', 'T1', 'T2', 'T3', 'T4')
        valid_n = ('N0', 'N1', 'N2', 'N3')
        if t not in valid_t or n not in valid_n:
            raise ValueError('p16+ clinical staging expects T0-T4 and N0-N3')
        if m == 'M1':
            cls, num = AJCC8OropharynxStage.STAGE_IV, 4
        elif n == 'N3' or t in ('T3', 'T4') and n in ('N1', 'N2', 'N3'):
            cls, num = AJCC8OropharynxStage.STAGE_III, 3
        elif t in ('T3', 'T4') or n == 'N2':
            cls, num = AJCC8OropharynxStage.STAGE_II, 2
        else:
            cls, num = AJCC8OropharynxStage.STAGE_I, 1
    else:
        valid_t = ('T1', 'T2', 'T3', 'T4A', 'T4B')
        valid_n = ('N0', 'N1', 'N2', 'N2A', 'N2B', 'N2C', 'N3', 'N3A', 'N3B')
        if t not in valid_t or n not in valid_n:
            raise ValueError('p16- staging expects T1/T2/T3/T4a/T4b and N0/N1/N2a-c/N3a-b')
        if m == 'M1':
            cls, num = AJCC8OropharynxStage.STAGE_IVC, 4
        elif t == 'T4B' or n.startswith('N3'):
            cls, num = AJCC8OropharynxStage.STAGE_IVB, 4
        elif t == 'T4A' or n.startswith('N2'):
            cls, num = AJCC8OropharynxStage.STAGE_IVA, 4
        elif t == 'T3' or n == 'N1':
            cls, num = AJCC8OropharynxStage.STAGE_III, 3
        elif t == 'T2':
            cls, num = AJCC8OropharynxStage.STAGE_II, 2
        else:
            cls, num = AJCC8OropharynxStage.STAGE_I, 1

    return AJCC8OropharynxResult(score = num, stage = cls.value, hpv_p16_positive = bool(p16_positive), classification = cls)


# head & neck / neurotology: house-brackmann facial nerve grading (house & brackmann 1985)

class HouseBrackmannGrade(str, Enum):
    GRADE_I = "Grade I: Normal Facial Function"
    GRADE_II = "Grade II: Mild Dysfunction (Complete Eye Closure with Minimal Effort)"
    GRADE_III = "Grade III: Moderate Dysfunction (Complete Eye Closure with Effort; Obvious Asymmetry)"
    GRADE_IV = "Grade IV: Moderately Severe Dysfunction (Incomplete Eye Closure; Corneal Protection Required)"
    GRADE_V = "Grade V: Severe Dysfunction (Barely Perceptible Motion; Aggressive Ocular Lubrication/Tarsorrhaphy)"
    GRADE_VI = "Grade VI: Total Paralysis (No Movement; Emergent Corneal Protection)"

class HouseBrackmannResult(NamedTuple):
    score: int
    corneal_exposure_risk: bool
    classification: HouseBrackmannGrade

def house_brackmann(
    complete_eye_closure: bool,
    minimal_effort_eye_closure: bool = False,
    normal_symmetry_at_rest: bool = True,
    perceptible_motion: bool = True,
    forehead_motion_moderate_to_good: bool = True,
) -> HouseBrackmannResult:
    if not perceptible_motion:
        g = 6
    elif not complete_eye_closure and not normal_symmetry_at_rest:
        g = 5
    elif not complete_eye_closure:
        g = 4
    elif complete_eye_closure and minimal_effort_eye_closure and normal_symmetry_at_rest and forehead_motion_moderate_to_good:
        g = 1
    elif complete_eye_closure and minimal_effort_eye_closure:
        g = 2
    else:
        g = 3
    cls = {
        1: HouseBrackmannGrade.GRADE_I, 2: HouseBrackmannGrade.GRADE_II,
        3: HouseBrackmannGrade.GRADE_III, 4: HouseBrackmannGrade.GRADE_IV,
        5: HouseBrackmannGrade.GRADE_V, 6: HouseBrackmannGrade.GRADE_VI,
    }[g]
    return HouseBrackmannResult(score = g, corneal_exposure_risk = g >= 4, classification = cls)


# head & neck / rhinology: snot-22 chronic rhinosinusitis symptom burden (piccirillo et al., 2002)

class SNOT22Severity(str, Enum):
    MINIMAL = "Minimal Symptom Burden (SNOT-22 0-7)"
    MILD = "Mild Chronic Rhinosinusitis Burden (SNOT-22 8-20)"
    MODERATE = "Moderate Chronic Rhinosinusitis Burden (SNOT-22 21-50)"
    SEVERE = "Severe Chronic Rhinosinusitis Burden (SNOT-22 51-110; Surgical/Biologic Consideration)"

class SNOT22Result(NamedTuple):
    score: int
    classification: SNOT22Severity

def snot_22(
    rhinologic_sum: int,
    extranasal_rhinologic_sum: int = 0,
    ear_facial_sum: int = 0,
    psychological_sum: int = 0,
    sleep_sum: int = 0,
) -> SNOT22Result:
    vals = (int(rhinologic_sum), int(extranasal_rhinologic_sum), int(ear_facial_sum), int(psychological_sum), int(sleep_sum))
    if any(v < 0 for v in vals) or sum(vals) > 110:
        raise ValueError('SNOT-22 domain subscores must be non-negative and total <= 110')
    total = sum(vals)
    cls = (
        SNOT22Severity.MINIMAL if total <= 7 else
        SNOT22Severity.MILD if total <= 20 else
        SNOT22Severity.MODERATE if total <= 50 else
        SNOT22Severity.SEVERE
    )
    return SNOT22Result(score = total, classification = cls)


# head & neck / airway: westley clinical croup score (westley et al., am j dis child 1978)

class WestleyCroupSeverity(str, Enum):
    MILD = "Mild Croup (Westley <= 2: Single-Dose Dexamethasone; Outpatient)"
    MODERATE = "Moderate Croup (Westley 3-7: Dexamethasone + Nebulized Epinephrine; Observe)"
    SEVERE = "Severe Croup (Westley 8-11: Repeat Nebulized Epinephrine + Dexamethasone; Admit/ICU)"
    IMPENDING_FAILURE = "Impending Respiratory Failure (Westley >= 12: Emergent Airway Team / Heliox / Intubation)"

class WestleyCroupResult(NamedTuple):
    score: int
    classification: WestleyCroupSeverity

def westley_croup_score(
    inspiratory_stridor: str = 'none',
    retractions: str = 'none',
    air_entry: str = 'normal',
    cyanosis: str = 'none',
    level_of_consciousness: str = 'normal',
) -> WestleyCroupResult:
    s_map = {'none': 0, 'with_agitation': 1, 'at_rest': 2}
    r_map = {'none': 0, 'mild': 1, 'moderate': 2, 'severe': 3}
    a_map = {'normal': 0, 'decreased': 1, 'markedly_decreased': 2}
    c_map = {'none': 0, 'with_agitation': 4, 'at_rest': 5}
    l_map = {'normal': 0, 'disoriented': 5, 'altered': 5}

    sk, rk, ak, ck, lk = (
        str(inspiratory_stridor).strip().lower(), str(retractions).strip().lower(),
        str(air_entry).strip().lower(), str(cyanosis).strip().lower(), str(level_of_consciousness).strip().lower(),
    )
    if sk not in s_map or rk not in r_map or ak not in a_map or ck not in c_map or lk not in l_map:
        raise ValueError('invalid Westley croup clinical descriptor')

    score = s_map[sk] + r_map[rk] + a_map[ak] + c_map[ck] + l_map[lk]
    cls = (
        WestleyCroupSeverity.MILD if score <= 2 else
        WestleyCroupSeverity.MODERATE if score <= 7 else
        WestleyCroupSeverity.SEVERE if score <= 11 else
        WestleyCroupSeverity.IMPENDING_FAILURE
    )
    return WestleyCroupResult(score = score, classification = cls)
