#!/usr/bin/env python3
"""Interactive terminal showcase of the 4-tier Clinical CDS UX on a 7-Specialty Burn / Medical ICU stress case.

Demonstrates:
1. Tiered ANSI clinical consult card compressing ~60+ raw multi-KB alerts into consolidated per-drug
   STOP_IMMEDIATELY / DO_NOT_ORDER cards, STAT vs URGENT escalations, care gaps, evidence + latency
   ranked culprits (with UniTox background rollup + unstarted-candidate causal guard), and 10 MYCIN
   closed-loop safety backtracks (including a cross-specialty Nephro x Derm gout deadlock).
2. Longitudinal TMS clinical diff after ICU de-escalation (stopping culprits, stabilizing labs/hemodynamics).
3. Compact LLM tool-use clinical brief with exact alert and character compression ratios vs raw JSON.
"""

from __future__ import annotations

import argparse
import json
import time

from clinical_calculator_tooluse import ExpertEngine


def build_7kb_icu_case():
    profile = dict(
        age_years = 64,
        sex = 'female',
        weight_kg = 60.0,
        height_cm = 165.0,
        baselines = dict(serum_creatinine = 1.0),
    )

    measurements_t1 = dict(
        # Renal / Electrolytes
        serum_creatinine = 3.6, cystatin_c = 2.9, potassium = 5.9, uacr = 650.0,
        # Hepatology / Coags / GI Bleed / Pancreatitis / DILI
        bilirubin = 6.8, inr = 2.2, sodium = 126.0, albumin = 2.4, ascitic_albumin = 0.8,
        bun = 44.0, hemoglobin = 7.4, sbp = 84.0, heart_rate = 124.0, resp_rate = 28.0,
        alt = 540.0, alp = 110.0, pt_seconds = 22.0, pt_control_seconds = 12.0,
        # Pulmonary / ARDS / PFT
        pao2 = 62.0, fio2 = 0.70, fev1_l = 1.30, fvc_l = 2.60,
        # Dermatology (SCORTEN)
        bsa_detached_pct = 22.0, glucose = 285.0, bicarbonate = 16.0,
        # ID / HIV
        cd4_count = 42.0, platelets = 38.0,
        # Ophthalmology
        hcq_daily_mg = 400.0, iop_mmhg = 46.0,
        # Head & Neck / Audiology / Airway / Thyroid
        air_500_hz = 65.0, air_1000_hz = 70.0, air_2000_hz = 70.0, air_4000_hz = 75.0,
        bone_500_hz = 60.0, bone_1000_hz = 65.0, bone_2000_hz = 65.0, bone_4000_hz = 70.0,
        bmi = 36.5, neck_cm = 42.5, thyroid_nodule_cm = 1.5,
    )

    reactive_facts_t1 = [
        # Active multi-specialty diagnoses & syndromes (including multi-hop DOID/OCDO targets)
        'condition:alcoholic_liver_cirrhosis',
        'condition:upper_gi_bleed',
        'condition:spontaneous_bacterial_peritonitis',
        'condition:hepatic_encephalopathy',
        'condition:acute_pancreatitis',
        'condition:asthma',
        'condition:birdshot_chorioretinopathy',      # 3-hop DOID -> uveitis
        'condition:herpes_simplex_virus_keratitis',  # DOID -> viral keratitis
        'condition:cataract',
        'condition:tm_perforation',
        'condition:prior_acei_angioedema',
        'condition:toxic_diffuse_goiter',            # DOID -> hyperthyroidism/Graves
        'condition:osteoradionecrosis',
        'condition:hiv',
        'condition:sjs_ten',
        'condition:psoriasis',
        'patient_state:current_smoker',
        'patient_state:altered_mental_status',
        'gastro_state:hbsag_positive',
        'hnc_state:acute_vestibular_syndrome',
        'hints_flag:skew_deviation',
        # Structured scoring flags
        'gbs_flag:melena', 'gbs_flag:syncope', 'gbs_flag:hepatic_disease',
        'bisap_flag:impaired_mental_status', 'bisap_flag:sirs_gte_2', 'bisap_flag:pleural_effusion',
        'areds_flag:od_large_drusen', 'areds_flag:od_pigment', 'areds_flag:os_large_drusen',
        'stop_bang_flag:snoring', 'stop_bang_flag:tired', 'stop_bang_flag:observed_apnea', 'stop_bang_flag:hypertension',
        'tirads_flag:solid', 'tirads_flag:hypoechoic', 'tirads_flag:taller_than_wide', 'tirads_flag:punctate_echogenic_foci',
        # Precision Genetics (CPIC + EyeG2P + EarG2P)
        'gene:mt_rnr1', 'gene:abca4', 'gene:rpe65', 'gene:slc26a4',
        # Allergies
        'allergy:penicillin_anaphylaxis',
        # EXPOSED home / active ICU medications (with realistic start latencies!)
        'home_med:lamictal',        # brand -> lamotrigine (day 14: peak ALDEN SCAR culprit!)
        'home_med:voltaren',        # brand -> diclofenac (day 10: peak GI bleed + AKI + DILI!)
        'home_med:vancomycin',      # day 5: peak AKI nephrotoxin!
        'home_med:plaquenil',       # brand -> hydroxychloroquine (day 2200: 6.67 mg/kg/d maculopathy!)
        'home_med:linezolid',       # MAOI -> vetoes brimonidine!
        'home_med:plavix',          # brand -> clopidogrel -> vetoes omeprazole!
        'home_med:flomax',          # brand -> tamsulosin -> IFIS caution!
        'home_med:furosemide',      # loop diuretic -> ototoxic synergy!
        'home_med:sertraline',      # day 730: chronic SSRI (UniTox background noise!)
        # UNSTARTED candidate medication orders being screened (must NOT be blamed as prior culprits!)
        'drug:gentamicin',          # cross-specialty triple veto (H&N + ID + Nephro)
        'drug:rituxan',             # brand -> rituximab (HBsAg+ HBV reactivation caution)
        'drug:apixaban',            # active UGIB veto
        'drug:bleomycin',           # FiO2 70% pulmonary fibrosis veto
        'drug:morphine',            # STOP-BANG severe OSA airway veto
        'drug:cordarone',           # brand -> amiodarone (Graves thyroid storm veto)
        'drug:zometa',              # brand -> zoledronic_acid (ORN/MRONJ veto)
        'drug:spironolactone',      # K+ 5.9 hyperkalemia veto
        'drug:zosyn',               # Vanc+PipTazo AKI synergy
        'drug:vitamin_a',           # ABCA4 Stargardt veto
    ]

    drug_start_days = dict(
        lamictal = 14,
        voltaren = 10,
        vancomycin = 5,
        plaquenil = 2200,
        sertraline = 730,
        furosemide = 365,
        plavix = 400,
        linezolid = 3,
    )

    backtrack_problems = [
        ('Variceal Prophylaxis (Gastro x Pulm)', {'patient.variceal_prophylaxis': True}),
        ('Glaucoma 1st-Line (Ophthy x Pulm x ID)', {'patient.glaucoma_first_line_tx': True}),
        ('Keratitis Empiric (Ophthy DOID)', {'patient.keratitis_empiric_tx': True}),
        ('AMD Supplementation (Ophthy x Pulm)', {'patient.amd_supplementation': True}),
        ('HNC Chemoradiation (H&N x Nephro)', {'patient.hnc_chemoradiation_radiosensitizer': True}),
        ('Otitis Externa Drops (H&N)', {'patient.otitis_externa_drops': True}),
        ('HTN Airway-Safe Tx (H&N)', {'patient.htn_airway_safe_tx': True}),
        ('Cirrhosis Analgesia (Gastro)', {'patient.cirrhosis_analgesia': True}),
        ('GERD PPI on Clopidogrel (Gastro)', {'patient.gerd_ppi_on_clopidogrel': True}),
        ('Gout Flare Tx (Nephro x Derm DEADLOCK)', {'patient.ckd_gout_flare': True}),
    ]

    return profile, measurements_t1, reactive_facts_t1, drug_start_days, backtrack_problems


def main() -> None:
    parser = argparse.ArgumentParser(description = 'Showcase 7-Specialty Clinical CDS UX')
    parser.add_argument('--no-color', action = 'store_true', help = 'Disable ANSI color output')
    parser.add_argument('--show-background', action = 'store_true', help = 'Expand collapsed UniTox background culprits')
    parser.add_argument('--show-citations', action = 'store_true', help = 'Show provenance citations under Tier 1 vetoes')
    parser.add_argument('--disable-kbs', default = '', help = 'Comma-separated KB slugs to turn off at runtime (e.g. head_and_neck,ophthy)')
    parser.add_argument('--backend', default = 'nim', choices = ['nim', 'postgresql'], help = 'Engine backend')
    args = parser.parse_args()

    disable_list = [x.strip() for x in args.disable_kbs.split(',') if x.strip()]
    t0 = time.perf_counter()
    eng = ExpertEngine.from_kbs(
        'specialty',
        disable_kbs = disable_list,
        name = 'Unified 7-Specialty Clinical Expert System',
        backend = args.backend,
    )
    boot_ms = (time.perf_counter() - t0) * 1000.0

    try:
        profile, meas_t1, rf_t1, start_days, problems = build_7kb_icu_case()

        # 1. Start live stateful session (T1: ICU Admission Crisis)
        t_q = time.perf_counter()
        sess = eng.start_session(patient_profile = profile)
        res_t1 = sess.update(reactive_facts = rf_t1, measurements = meas_t1)
        res_t1['active_kbs'] = list(eng.active_kbs)
        res_t1['disabled_kbs'] = list(eng.disabled_kbs)
        t1_ms = (time.perf_counter() - t_q) * 1000.0

        # 2. Run all 10 simultaneous cross-specialty MYCIN closed-loop therapy backtracks
        therapy_backtracks = {}
        for label, bfacts in problems:
            bt_res = eng.run(
                patient_profile = profile,
                measurements = meas_t1,
                reactive_facts = rf_t1,
                backward_goals = ('therapy.regimen',),
                backward_facts = bfacts,
            )
            if bt_res.get('safety_backtrack'):
                therapy_backtracks[label] = bt_res['safety_backtrack']

        use_color = False if args.no_color else True
        triage_t1 = eng.summarize(
            res_t1,
            drug_start_days = start_days,
            therapy_backtracks = therapy_backtracks,
            title = f'7-SPECIALTY BURN / MEDICAL ICU CONSULT ({args.backend.upper()}, {t1_ms:.1f}ms)',
        )
        print(f'[Engine boot ({args.backend}): {boot_ms:.0f}ms | loaded={len(eng.kb_slugs)} KBs | active={list(eng.active_kbs)}]\n')
        print(eng.render(
            triage_t1,
            color = use_color,
            show_background_suspects = args.show_background,
            show_citations = args.show_citations,
        ))

        # 3. T2: Live ICU De-escalation via TMS Retraction (stop culprits, start entecavir + PJP/MAC ppx, stabilize labs)
        res_t2 = sess.update(
            reactive_facts = [
                'gastro_state:hbv_antiviral_prophylaxis',
                'home_med:tmp_smx',
                'home_med:azithromycin',
            ],
            retract_reactive_facts = [
                'condition:upper_gi_bleed', 'gbs_flag:melena', 'gbs_flag:syncope',
                'condition:sjs_ten', 'hnc_state:acute_vestibular_syndrome', 'hints_flag:skew_deviation',
                'home_med:lamictal', 'home_med:voltaren', 'home_med:vancomycin', 'home_med:plaquenil',
                'drug:gentamicin', 'drug:apixaban', 'drug:bleomycin', 'drug:morphine',
                'drug:cordarone', 'drug:zometa', 'drug:spironolactone', 'drug:zosyn', 'drug:vitamin_a',
            ],
            measurements = dict(
                serum_creatinine = 1.05, cystatin_c = 1.0, potassium = 4.2,
                bilirubin = 1.8, inr = 1.2, sodium = 136.0, bun = 18.0, hemoglobin = 11.4,
                sbp = 118.0, heart_rate = 80.0, resp_rate = 16.0,
                pao2 = 96.0, fio2 = 0.28, iop_mmhg = 18.0, hcq_daily_mg = 0.0,
                bsa_detached_pct = 0.0, alt = 48.0,
            ),
        )
        triage_t2 = eng.summarize(res_t2, title = 'ICU DAY 5 POST-DE-ESCALATION')
        print()
        print(eng.diff(triage_t1, triage_t2, color = use_color))

        # 4. Compact LLM Tool-Use Brief + Compression Stats
        llm_brief = eng.llm_brief(triage_t1)
        raw_json_chars = len(json.dumps(res_t1['reactive']))
        brief_chars = len(llm_brief)
        print(f'\n=== LLM TOOL-USE BRIEF ({brief_chars:,} chars vs {raw_json_chars:,} chars raw reactive JSON = {100.0 * (1.0 - brief_chars / raw_json_chars):.1f}% smaller) ===\n')
        print(llm_brief)
    finally:
        if hasattr(eng, 'rdbms') and eng.rdbms is not None:
            eng.rdbms.close()


if __name__ == '__main__':
    main()
