from math import sqrt, log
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
