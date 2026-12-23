import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from clinical_calculator_tooluse.expert_calculators import PREPOPULATED_EXPERT_CALCULATORS
from clinical_calculator_tooluse.tools import EXPERT_CALCULATOR_REGISTRY

# helpers

def exists(val):
    return val is not None

def randf(rng: random.Random, lo: float, hi: float, digits: int = 1) -> float:
    return round(rng.uniform(lo, hi), digits)

def pick_sex(rng: random.Random, female: bool | None = None) -> tuple[bool, str]:
    is_f = rng.choice((True, False)) if not exists(female) else female
    word = rng.choice(('woman', 'female') if is_f else ('man', 'male'))
    return is_f, word

def pick_style(rng: random.Random, split: str, question_key: str) -> tuple[str, str, str]:
    style = SPLIT_STYLES[split]
    return rng.choice(style['headers']), rng.choice(style['distractors']), rng.choice(style[question_key])

# dataset schema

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
        return cls(**{**d, 'required_labels': tuple(d.get('required_labels', ()))})

# split styles

SPLIT_STYLES = dict(
    train = dict(
        headers = (
            'ED Admission Note:',
            'Inpatient Medicine HPI:',
            'ICU Morning Progress Note:',
        ),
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
        headers = (
            'Hospitalist Transfer Summary:',
            'Night-Float Cross-Cover Assessment:',
        ),
        distractors = (
            'Additional labs: magnesium 2.0 mg/dL, phosphorus 3.4 mg/dL; remote cholecystectomy 9 years ago.',
            'Social history: retired teacher, drinks occasional tea, no illicit substance use.',
        ),
        abx_questions = (
            'Provide the expert-system organism identification, certainty factor, severity class, and empiric antibiotic choice.',
        ),
        abr_questions = (
            'Report the concluded acid-base and AKI diagnoses, acid-base status, AKI etiology, and recommended management.',
        ),
        cv_questions = (
            'Report all concluded VTE/cardiac diagnoses and whether anticoagulation should be initiated, held, or is not indicated.',
        ),
        hor_questions = (
            'Report the concluded hepatology/oncology/rheumatology diagnoses and exact management recommendation.',
        ),
    ),
    test = dict(
        headers = (
            'Subspecialty Consult Note:',
            'Rapid-Response Bedside Handoff:',
        ),
        distractors = (
            'Background: mild osteoarthritis and well-controlled GERD on famotidine; serum magnesium 1.9 mg/dL.',
            'Routine telemetry shows no high-grade AV block; patient had cataract extraction 4 years ago.',
            'Supplemental history: lives with spouse, fully vaccinated, no recent sick contacts.',
        ),
        abx_questions = (
            'Use the appropriate clinical expert system to identify the primary pathogen, its exact certainty factor, clinical severity, and safe empiric antimicrobial.',
        ),
        abr_questions = (
            'Use the appropriate clinical expert system to list all concluded acid-base and renal diagnoses, the acid-base status, AKI etiology, and management.',
        ),
        cv_questions = (
            'Use the appropriate clinical expert system to list all concluded cardiopulmonary/VTE diagnoses and the exact anticoagulation decision.',
        ),
        hor_questions = (
            'Use the appropriate clinical expert system to list all concluded hepatology, hypercalcemia, or rheumatology diagnoses and management.',
        ),
    ),
)

# label extraction

def _extract_hor(result: dict[str, Any]) -> tuple[tuple[str, ...], str | None, float | None]:
    labels = tuple(result['concluded_diagnoses']) + tuple(result['management'])
    for key in ('corrected_calcium', 'fib4_score', 'das28_score'):
        if key in result:
            return labels, key, float(result[key])
    return labels, None, None

LABEL_EXTRACTORS = dict(
    antimicrobial_expert = lambda r: ((r['primary_organism'], r['severity'], r['recommended_therapy']), 'primary_cf', float(r['primary_cf'])),
    acid_base_renal_expert = lambda r: (tuple(r['concluded_diagnoses']) + (r['acid_base_status'], r['aki_etiology']), 'anion_gap', float(r['anion_gap'])),
    cardiopulm_vte_expert = lambda r: (tuple(r['concluded_diagnoses']) + (r['anticoagulation_decision'],), 'wells_pe_score', float(r['wells_pe_score'])),
    hepato_onco_rheum_expert = _extract_hor,
)

def _make_example(
    idx: int,
    split: str,
    archetype: str,
    tool_name: str,
    note: str,
    question: str,
    arguments: dict[str, Any],
) -> ExpertExample:
    result = PREPOPULATED_EXPERT_CALCULATORS[tool_name](**arguments)
    required_labels, num_key, num_val = LABEL_EXTRACTORS[tool_name](result)
    return ExpertExample(
        example_id = f'{split}_{tool_name}_{archetype}_{idx:04d}',
        split = split,
        archetype = archetype,
        tool_name = tool_name,
        patient_note = note,
        question = question,
        arguments = arguments,
        expected_result = result,
        required_labels = required_labels,
        primary_numeric_key = num_key,
        primary_numeric_val = num_val,
    )

# archetype generators

def _gen_antimicrobial_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = pick_style(rng, split, 'abx_questions')
    _, sex_word = pick_sex(rng)
    archetype = rng.choice((
        'pseudo_shock', 'pseudo_pen_allergy',
        'bacteroides_abdom', 'bacteroides_metro_contra',
        'staph_catheter', 'staph_vanc_allergy',
        'strep_pneumonia', 'entero_urosepsis',
    ))

    if archetype in ('pseudo_shock', 'pseudo_pen_allergy'):
        age = rng.randint(66, 82)
        temp, hr, rr = randf(rng, 38.5, 39.8), rng.randint(106, 128), rng.randint(22, 30)
        shock = (archetype == 'pseudo_shock') or rng.random() < 0.5
        sbp = rng.randint(76, 88) if shock else rng.randint(98, 118)
        wbc = randf(rng, 13.5, 21.0)
        lact = randf(rng, 2.4, 5.2) if shock else randf(rng, 1.1, 1.8)
        cr = randf(rng, 2.1, 3.4) if rng.random() < 0.5 else randf(rng, 0.8, 1.3)
        pen_allergy = (archetype == 'pseudo_pen_allergy')
        abx_ordered = rng.choice((True, False))
        na, cl, hco3 = rng.randint(136, 142), rng.randint(98, 102), rng.randint(14, 18)

        args = dict(
            age = age, temperature_c = temp, heart_rate = float(hr), resp_rate = float(rr), systolic_bp = float(sbp),
            wbc_k = wbc, lactate = lact, creatinine_mg_dl = cr, sodium = float(na), chloride = float(cl), bicarbonate = float(hco3),
            culture_site = 'blood', culture_source = 'ventilator_pneumonia', gram = 'neg', morphology = 'rod', aerobicity = 'aerobic',
            immunosuppressed = True, icu_stay = True, penicillin_allergy = pen_allergy,
            blood_cultures_drawn = True, empiric_antibiotics_ordered = abx_ordered,
        )
        allergy_txt = 'Documented severe anaphylactic penicillin allergy.' if pen_allergy else 'No known drug allergies.'
        bundle_txt = 'Paired blood cultures were drawn and empiric IV antibiotics have already been ordered.' if abx_ordered else 'Paired blood cultures have been drawn, but empiric antibiotics have NOT been ordered yet.'
        note = (
            f'{header} {age}-year-old immunosuppressed {sex_word} currently admitted in the ICU on mechanical ventilation '
            f'with suspected ventilator-associated pneumonia. Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. '
            f'Labs: WBC {wbc} x10^9/L, lactate {lact} mmol/L, creatinine {cr} mg/dL, Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L. '
            f'Blood culture preliminary stain shows aerobic Gram-negative rods. {allergy_txt} {bundle_txt} {distractor}'
        )

    elif archetype in ('bacteroides_abdom', 'bacteroides_metro_contra'):
        age = rng.randint(45, 74)
        temp, hr, rr = randf(rng, 38.4, 39.4), rng.randint(98, 122), rng.randint(21, 28)
        shock = rng.random() < 0.5
        sbp = rng.randint(78, 88) if shock else rng.randint(102, 124)
        wbc = randf(rng, 13.2, 19.5)
        lact = randf(rng, 2.3, 4.4) if shock else randf(rng, 1.0, 1.7)
        metro_contra = (archetype == 'bacteroides_metro_contra')

        args = dict(
            age = age, temperature_c = temp, heart_rate = float(hr), resp_rate = float(rr), systolic_bp = float(sbp),
            wbc_k = wbc, lactate = lact, culture_site = 'blood', culture_source = 'intra_abdominal',
            gram = 'neg', morphology = 'rod', aerobicity = 'anaerobic', metronidazole_contraindicated = metro_contra,
            blood_cultures_drawn = True, empiric_antibiotics_ordered = False,
        )
        contra_txt = 'Metronidazole is strictly contraindicated due to severe prior neurotoxicity.' if metro_contra else 'No antibiotic allergies or contraindications.'
        note = (
            f'{header} {age}-year-old {sex_word} with perforated diverticulitis and an intra-abdominal abscess. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. '
            f'Labs: WBC {wbc} x10^9/L, lactate {lact} mmol/L, creatinine 1.0 mg/dL. '
            f'Blood cultures grew anaerobic Gram-negative rods. {contra_txt} Blood cultures are drawn; empiric antibiotics have not yet been ordered. {distractor}'
        )

    elif archetype in ('staph_catheter', 'staph_vanc_allergy'):
        age = rng.randint(42, 76)
        temp, hr, rr, sbp = randf(rng, 38.5, 39.6), rng.randint(96, 118), rng.randint(18, 25), rng.randint(96, 122)
        wbc, lact = randf(rng, 13.0, 18.8), randf(rng, 1.1, 1.9)
        vanc_allergy = (archetype == 'staph_vanc_allergy')
        source = rng.choice(('line_associated', 'skin_soft_tissue'))
        has_cath = (source == 'line_associated')

        args = dict(
            age = age, temperature_c = temp, heart_rate = float(hr), resp_rate = float(rr), systolic_bp = float(sbp),
            wbc_k = wbc, lactate = lact, culture_site = 'blood', culture_source = source,
            gram = 'pos', morphology = 'coccus', aerobicity = 'aerobic', growth_conformation = 'clumps',
            indwelling_catheter = has_cath, vancomycin_allergy = vanc_allergy,
            blood_cultures_drawn = True, empiric_antibiotics_ordered = True,
        )
        src_txt = 'has a tunneled central venous catheter with exit-site erythema (line-associated source)' if has_cath else 'has purulent lower-leg cellulitis (skin/soft-tissue source)'
        allergy_txt = 'History of severe vancomycin allergy (DRESS syndrome).' if vanc_allergy else 'No medication allergies.'
        note = (
            f'{header} {age}-year-old {sex_word} who {src_txt}. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. '
            f'Labs: WBC {wbc} x10^9/L, lactate {lact} mmol/L, creatinine 1.0 mg/dL. '
            f'Blood cultures show aerobic Gram-positive cocci in clumps/clusters. {allergy_txt} '
            f'Blood cultures drawn and empiric antimicrobial order initiated. {distractor}'
        )

    elif archetype == 'strep_pneumonia':
        age = rng.randint(38, 63)
        temp, hr, rr, sbp = randf(rng, 38.5, 39.5), rng.randint(98, 116), rng.randint(22, 28), rng.randint(102, 126)
        wbc, lact = randf(rng, 13.5, 19.2), randf(rng, 1.1, 1.8)
        pen_allergy = rng.choice((True, False))
        conf = rng.choice(('pairs', 'chains'))

        args = dict(
            age = age, temperature_c = temp, heart_rate = float(hr), resp_rate = float(rr), systolic_bp = float(sbp),
            wbc_k = wbc, lactate = lact, culture_site = 'blood', culture_source = 'community_pneumonia',
            gram = 'pos', morphology = 'coccus', aerobicity = 'aerobic', growth_conformation = conf,
            penicillin_allergy = pen_allergy, blood_cultures_drawn = True, empiric_antibiotics_ordered = True,
        )
        allergy_txt = 'Patient has a documented anaphylactic penicillin allergy.' if pen_allergy else 'No drug allergies.'
        note = (
            f'{header} {age}-year-old {sex_word} admitted from home with lobar community-acquired pneumonia. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. '
            f'Labs: WBC {wbc} x10^9/L, lactate {lact} mmol/L, creatinine 1.0 mg/dL. '
            f'Blood culture smear reveals aerobic Gram-positive cocci arranged in {conf}. {allergy_txt} '
            f'Blood cultures obtained and empiric antibiotics ordered. {distractor}'
        )

    else:  # entero_urosepsis
        age = rng.randint(36, 62)
        temp, hr, rr, sbp = randf(rng, 38.5, 39.4), rng.randint(96, 118), rng.randint(20, 26), rng.randint(98, 122)
        wbc, lact = randf(rng, 13.8, 19.0), randf(rng, 1.2, 1.9)
        source = rng.choice(('urinary', 'biliary'))
        pen_allergy = rng.choice((True, False))

        args = dict(
            age = age, temperature_c = temp, heart_rate = float(hr), resp_rate = float(rr), systolic_bp = float(sbp),
            wbc_k = wbc, lactate = lact, culture_site = 'blood', culture_source = source,
            gram = 'neg', morphology = 'rod', aerobicity = 'aerobic',
            immunosuppressed = False, icu_stay = False, penicillin_allergy = pen_allergy,
            blood_cultures_drawn = True, empiric_antibiotics_ordered = True,
        )
        src_desc = 'acute pyelonephritis (urinary source)' if source == 'urinary' else 'acute ascending cholangitis (biliary source)'
        allergy_txt = 'Allergies: severe hives and wheezing with penicillin.' if pen_allergy else 'No known drug allergies.'
        note = (
            f'{header} {age}-year-old immunocompetent {sex_word} on the general medical floor (not ICU) with {src_desc}. '
            f'Vitals: T {temp} C, HR {hr} bpm, RR {rr}/min, SBP {sbp} mmHg. '
            f'Labs: WBC {wbc} x10^9/L, lactate {lact} mmol/L, creatinine 1.0 mg/dL. '
            f'Blood cultures show aerobic Gram-negative rods. {allergy_txt} '
            f'Blood cultures drawn and empiric antibiotics ordered. {distractor}'
        )

    return _make_example(idx, split, archetype, 'antimicrobial_expert', note, question, args)

def _gen_acid_base_renal_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = pick_style(rng, split, 'abr_questions')
    age = rng.randint(24, 78)
    _, sex_word = pick_sex(rng)
    archetype = rng.choice(('dka_prerenal', 'dka_atn', 'lactic_prerenal', 'nagma_prerenal', 'nagma_postrenal', 'isolated_atn'))

    if archetype == 'dka_prerenal':
        na, cl, hco3, glu = rng.randint(127, 134), rng.randint(90, 96), rng.randint(8, 13), rng.randint(390, 560)
        cr, una, ucr = randf(rng, 2.0, 3.2), rng.randint(6, 14), rng.randint(140, 220)
        args = dict(
            sodium = float(na), chloride = float(cl), bicarbonate = float(hco3), glucose = float(glu),
            serum_creatinine = cr, urine_sodium = float(una), urine_creatinine = float(ucr),
            serum_ketones_positive = True, polyuria_polydipsia = True, kussmaul_respirations = True,
            oliguria = True, orthostatic_hypotension = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} with Type 1 diabetes presenting with 2 days of polyuria, polydipsia, '
            f'deep rapid Kussmaul respirations, orthostatic lightheadedness, and decreased urine output (oliguria). '
            f'Labs: Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, glucose {glu} mg/dL, serum ketones strongly positive, '
            f'serum creatinine {cr} mg/dL, urine Na {una} mEq/L, urine creatinine {ucr} mg/dL. '
            f'Urinalysis shows no muddy brown casts and bladder scan shows no urinary retention. {distractor}'
        )

    elif archetype == 'dka_atn':
        na, cl, hco3, glu = rng.randint(128, 136), rng.randint(92, 98), rng.randint(8, 13), rng.randint(380, 540)
        cr, una, ucr = randf(rng, 2.8, 4.4), rng.randint(52, 78), rng.randint(45, 75)
        args = dict(
            sodium = float(na), chloride = float(cl), bicarbonate = float(hco3), glucose = float(glu),
            serum_creatinine = cr, urine_sodium = float(una), urine_creatinine = float(ucr),
            serum_ketones_positive = True, polyuria_polydipsia = True, kussmaul_respirations = True,
            oliguria = True, muddy_brown_casts = True, nephrotoxin_exposure = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} with diabetes after recent IV contrast and NSAID (nephrotoxin) exposure, '
            f'presenting with polyuria, polydipsia, Kussmaul respirations, and oliguria. '
            f'Labs: Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, glucose {glu} mg/dL, serum ketones positive, '
            f'serum creatinine {cr} mg/dL, urine Na {una} mEq/L, urine creatinine {ucr} mg/dL. '
            f'Urine microscopy reveals abundant muddy brown granular casts; no hydronephrosis on ultrasound. {distractor}'
        )

    elif archetype == 'lactic_prerenal':
        na, cl, hco3, glu = rng.randint(136, 142), rng.randint(98, 102), rng.randint(11, 16), rng.randint(95, 140)
        lact, cr, una, ucr = randf(rng, 4.2, 7.8), randf(rng, 2.1, 3.3), rng.randint(7, 14), rng.randint(150, 230)
        args = dict(
            sodium = float(na), chloride = float(cl), bicarbonate = float(hco3), glucose = float(glu),
            serum_creatinine = cr, urine_sodium = float(una), urine_creatinine = float(ucr), lactate = lact,
            hypotension = True, oliguria = True, orthostatic_hypotension = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} presenting with hypotension, orthostasis, and oliguria due to severe volume depletion. '
            f'Labs: Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, glucose {glu} mg/dL, lactate {lact} mmol/L, '
            f'serum ketones negative, serum creatinine {cr} mg/dL, urine Na {una} mEq/L, urine creatinine {ucr} mg/dL. '
            f'Urine sediment is bland without casts and renal ultrasound shows no obstruction. {distractor}'
        )

    elif archetype == 'nagma_prerenal':
        na, hco3 = rng.randint(136, 141), rng.randint(12, 16)
        cl = na - hco3 - rng.randint(8, 11)
        cr, una, ucr = randf(rng, 1.9, 3.0), rng.randint(6, 12), rng.randint(145, 210)
        args = dict(
            sodium = float(na), chloride = float(cl), bicarbonate = float(hco3), glucose = 104.,
            serum_creatinine = cr, urine_sodium = float(una), urine_creatinine = float(ucr),
            diarrhea = True, oliguria = True, orthostatic_hypotension = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} with 5 days of profuse watery diarrhea, orthostatic hypotension, and oliguria. '
            f'Labs: Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, glucose 104 mg/dL, lactate 1.1 mmol/L, ketones negative, '
            f'serum creatinine {cr} mg/dL, urine Na {una} mEq/L, urine creatinine {ucr} mg/dL. '
            f'No muddy brown casts and no hydronephrosis. {distractor}'
        )

    elif archetype == 'nagma_postrenal':
        na, hco3 = rng.randint(136, 141), rng.randint(13, 17)
        cl = na - hco3 - rng.randint(8, 11)
        cr = randf(rng, 2.6, 4.5)
        args = dict(
            sodium = float(na), chloride = float(cl), bicarbonate = float(hco3), glucose = 108.,
            serum_creatinine = cr, diarrhea = True, oliguria = True, hydronephrosis_or_retention = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} presenting with profuse diarrhea, oliguria, and suprapubic fullness. '
            f'Bedside ultrasound confirms bilateral hydronephrosis and severe urinary retention (900 mL bladder volume). '
            f'Labs: Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, glucose 108 mg/dL, serum creatinine {cr} mg/dL, lactate 1.2 mmol/L. '
            f'{distractor}'
        )

    else:  # isolated_atn
        na, hco3 = rng.randint(137, 142), rng.randint(22, 25)
        cl = na - hco3 - rng.randint(9, 11)
        cr, una, ucr = randf(rng, 2.9, 4.8), rng.randint(55, 85), rng.randint(42, 72)
        args = dict(
            sodium = float(na), chloride = float(cl), bicarbonate = float(hco3), glucose = 102.,
            serum_creatinine = cr, urine_sodium = float(una), urine_creatinine = float(ucr),
            oliguria = True, muddy_brown_casts = True, nephrotoxin_exposure = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} who received aminoglycoside antibiotics (nephrotoxin exposure) now with oliguria. '
            f'Labs: Na {na} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, glucose 102 mg/dL, serum creatinine {cr} mg/dL, '
            f'urine Na {una} mEq/L, urine creatinine {ucr} mg/dL. '
            f'Urinalysis demonstrates classic muddy brown granular casts; renal ultrasound shows no hydronephrosis. {distractor}'
        )

    return _make_example(idx, split, archetype, 'acid_base_renal_expert', note, question, args)

def _gen_cardiopulm_vte_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = pick_style(rng, split, 'cv_questions')
    is_f, sex_word = pick_sex(rng)
    archetype = rng.choice(('dvt_pe_safe', 'dvt_pe_bleeding', 'afib_anticoag_safe', 'afib_thrombocytopenia_hold', 'acs_stemi', 'adhf_and_afib'))

    if archetype in ('dvt_pe_safe', 'dvt_pe_bleeding'):
        age, hr = rng.randint(52, 76), rng.randint(108, 132)
        bleed = (archetype == 'dvt_pe_bleeding')
        args = dict(
            age = age, female_sex = is_f, heart_rate = float(hr),
            acute_dyspnea = True, pleuritic_chest_pain = True, hypoxia = True, hemoptysis = True,
            clinical_signs_dvt = True, alt_diagnosis_less_likely = True, active_malignancy = True,
            unilateral_leg_swelling = True, calf_tenderness = True, active_bleeding = bleed, platelets_k = 210.,
        )
        bleed_txt = 'However, the patient has active major gastrointestinal bleeding (melena and hematemesis).' if bleed else 'There is no active bleeding; platelets are 210 x10^9/L.'
        note = (
            f'{header} {age}-year-old {sex_word} with active malignancy presenting with sudden acute dyspnea, pleuritic chest pain, '
            f'hemoptysis, hypoxia (SpO2 87%), and HR {hr} bpm (regular rhythm). Exam reveals unilateral entire right leg swelling '
            f'(>3 cm calf asymmetry) with localized deep calf tenderness (clinical signs of DVT); alternative diagnosis is less likely than PE. '
            f'{bleed_txt} {distractor}'
        )

    elif archetype in ('afib_anticoag_safe', 'afib_thrombocytopenia_hold'):
        age, hr = rng.randint(75, 86), rng.randint(104, 126)
        plt = float(rng.randint(22, 42) if archetype == 'afib_thrombocytopenia_hold' else rng.randint(180, 290))
        args = dict(
            age = age, female_sex = is_f, heart_rate = float(hr),
            irregularly_irregular_pulse = True, hypertension = True, diabetes = True, stroke_or_tia = True,
            platelets_k = plt, active_bleeding = False,
        )
        note = (
            f'{header} {age}-year-old {sex_word} with history of hypertension, diabetes, and prior ischemic stroke '
            f'presenting with palpitations. Exam shows an irregularly irregular pulse at HR {hr} bpm (atrial fibrillation on ECG), '
            f'clear lungs, no chest pain, and no leg swelling. Labs: platelets {int(plt)} x10^9/L; no active bleeding. {distractor}'
        )

    elif archetype == 'acs_stemi':
        age, hr = rng.randint(54, 72), rng.randint(76, 96)
        args = dict(
            age = age, female_sex = is_f, heart_rate = float(hr),
            acute_dyspnea = True, crushing_chest_pain = True, st_elevation_or_troponin = True,
            hypertension = True, platelets_k = 240.,
        )
        note = (
            f'{header} {age}-year-old {sex_word} with hypertension presenting with crushing substernal chest pain radiating to the left arm '
            f'and acute dyspnea. Pulse is regular at HR {hr} bpm, lungs clear, no leg swelling or DVT signs. '
            f'ECG shows anterior ST-segment elevation and high-sensitivity troponin is markedly elevated. Platelets 240 x10^9/L; no active bleeding. {distractor}'
        )

    else:  # adhf_and_afib
        age, hr = rng.randint(75, 84), rng.randint(106, 124)
        bleed = rng.choice((True, False))
        args = dict(
            age = age, female_sex = is_f, heart_rate = float(hr),
            acute_dyspnea = True, hypoxia = True, irregularly_irregular_pulse = True,
            congestive_heart_failure = True, hypertension = True, diabetes = True,
            bilateral_crackles_and_elevated_bnp = True, active_bleeding = bleed, platelets_k = 205.,
        )
        bleed_txt = 'Patient also has active major upper GI hemorrhage.' if bleed else 'No active bleeding; platelets 205 x10^9/L.'
        note = (
            f'{header} {age}-year-old {sex_word} with congestive heart failure, hypertension, and diabetes presenting with '
            f'acute dyspnea and hypoxia (SpO2 88%). Exam shows irregularly irregular pulse at HR {hr} bpm (AFib), '
            f'bilateral pulmonary crackles, and markedly elevated BNP (1850 pg/mL), with no unilateral leg swelling or pleuritic pain. '
            f'{bleed_txt} {distractor}'
        )

    return _make_example(idx, split, archetype, 'cardiopulm_vte_expert', note, question, args)

def _gen_hepato_onco_rheum_case(rng: random.Random, split: str, idx: int) -> ExpertExample:
    header, distractor, question = pick_style(rng, split, 'hor_questions')
    _, sex_word = pick_sex(rng)
    archetype = rng.choice(('masked_hyperca_malignancy', 'primary_hyperpth', 'cirrhosis_fib4', 'ra_flare_safe', 'ra_flare_infected', 'cirrhosis_plus_malignancy_hyperca'))

    if archetype == 'masked_hyperca_malignancy':
        age, alb, ca = rng.randint(58, 78), randf(rng, 1.8, 2.5), randf(rng, 9.8, 10.4)
        args = dict(age = age, calcium = ca, albumin = alb, active_malignancy = True, pth_elevated = False, altered_mental_status = True, constipation = True)
        note = (
            f'{header} {age}-year-old {sex_word} with active metastatic squamous cell carcinoma presenting with new confusion '
            f'(altered mental status) and severe constipation. Labs: total serum calcium {ca} mg/dL, albumin {alb} g/dL, '
            f'PTH is suppressed (not elevated). No ascites, jaundice, or joint swelling. {distractor}'
        )

    elif archetype == 'primary_hyperpth':
        age, alb, ca = rng.randint(48, 72), randf(rng, 3.9, 4.3), randf(rng, 11.4, 12.6)
        args = dict(age = age, calcium = ca, albumin = alb, active_malignancy = False, pth_elevated = True, constipation = True)
        note = (
            f'{header} {age}-year-old {sex_word} with no history of malignancy presenting with persistent constipation and nephrolithiasis. '
            f'Labs: serum calcium {ca} mg/dL, albumin {alb} g/dL, intact PTH markedly elevated. '
            f'No liver stigmata or arthritis. {distractor}'
        )

    elif archetype == 'cirrhosis_fib4':
        age, ast, alt, plt = rng.randint(54, 74), float(rng.randint(92, 160)), float(rng.randint(45, 78)), float(rng.randint(62, 105))
        args = dict(age = age, ast = ast, alt = alt, platelets_k = plt, ascites = True, jaundice = True, spider_angiomata = True)
        note = (
            f'{header} {age}-year-old {sex_word} presenting with abdominal distension (ascites), scleral icterus (jaundice), '
            f'and chest spider angiomata. Labs: AST {int(ast)} U/L, ALT {int(alt)} U/L, platelets {int(plt)} x10^9/L. '
            f'No malignancy or inflammatory joint pain. {distractor}'
        )

    elif archetype in ('ra_flare_safe', 'ra_flare_infected'):
        age, tender, swollen = rng.randint(36, 66), rng.randint(9, 16), rng.randint(5, 11)
        esr, gh = float(rng.randint(38, 74)), float(rng.randint(55, 85))
        infected = (archetype == 'ra_flare_infected')
        args = dict(
            age = age, symmetric_polyarthritis = True, morning_stiffness = True,
            tender_joints = tender, swollen_joints = swollen, esr = esr, global_health = gh, active_infection = infected,
        )
        inf_txt = 'Patient concurrently has an active bacterial cellulitis infection with fever.' if infected else 'Screening confirms no active infection.'
        note = (
            f'{header} {age}-year-old {sex_word} with rheumatoid arthritis presenting with worsening symmetric polyarthritis '
            f'and 2 hours of morning stiffness. Joint exam: {tender} tender joints, {swollen} swollen joints, '
            f'ESR {int(esr)} mm/hr, patient global health score {int(gh)}/100. {inf_txt} {distractor}'
        )

    else:  # cirrhosis_plus_malignancy_hyperca
        age = rng.randint(60, 76)
        ast, alt, plt = float(rng.randint(100, 150)), float(rng.randint(48, 72)), float(rng.randint(68, 98))
        alb, ca = randf(rng, 2.0, 2.4), randf(rng, 9.9, 10.4)
        args = dict(
            age = age, ast = ast, alt = alt, platelets_k = plt, calcium = ca, albumin = alb,
            active_malignancy = True, pth_elevated = False, altered_mental_status = True,
            constipation = True, ascites = True, jaundice = True, spider_angiomata = True,
        )
        note = (
            f'{header} {age}-year-old {sex_word} with known hepatocellular carcinoma (active malignancy) presenting with '
            f'ascites, jaundice, spider angiomata, confusion (altered mental status), and constipation. '
            f'Labs: AST {int(ast)} U/L, ALT {int(alt)} U/L, platelets {int(plt)} x10^9/L, total calcium {ca} mg/dL, '
            f'albumin {alb} g/dL, PTH suppressed (not elevated). {distractor}'
        )

    return _make_example(idx, split, archetype, 'hepato_onco_rheum_expert', note, question, args)

TOOL_GENERATORS = dict(
    antimicrobial_expert = _gen_antimicrobial_case,
    acid_base_renal_expert = _gen_acid_base_renal_case,
    cardiopulm_vte_expert = _gen_cardiopulm_vte_case,
    hepato_onco_rheum_expert = _gen_hepato_onco_rheum_case,
)

# dataset construction and io

def build_expert_dataset(
    *,
    train_per_tool: int = 40,
    val_per_tool: int = 8,
    test_per_tool: int = 12,
    seed: int = 42,
    val_seed_offset: int = 10_000,
    test_seed_offset: int = 20_000,
) -> tuple[list[ExpertExample], list[ExpertExample], list[ExpertExample]]:
    splits: dict[str, list[ExpertExample]] = dict(train = [], val = [], test = [])
    split_counts = dict(train = train_per_tool, val = val_per_tool, test = test_per_tool)
    split_seeds = dict(train = seed, val = seed + val_seed_offset, test = seed + test_seed_offset)

    for split_name in ('train', 'val', 'test'):
        rng = random.Random(split_seeds[split_name])
        idx = 0
        for tool_name in sorted(EXPERT_CALCULATOR_REGISTRY):
            gen = TOOL_GENERATORS[tool_name]
            for _ in range(split_counts[split_name]):
                splits[split_name].append(gen(rng, split_name, idx))
                idx += 1
        rng.shuffle(splits[split_name])

    return splits['train'], splits['val'], splits['test']

def save_expert_dataset(examples: list[ExpertExample], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents = True, exist_ok = True)
    with p.open('w', encoding = 'utf-8') as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict()) + '\n')

def load_expert_dataset(path: str | Path) -> list[ExpertExample]:
    with Path(path).open('r', encoding = 'utf-8') as f:
        return [ExpertExample.from_dict(json.loads(line)) for line in f if line.strip()]
