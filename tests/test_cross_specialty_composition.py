import pytest

from clinical_calculator_tooluse import (
    CLINICAL_TOOL_REGISTRY,
    ExpertEngine,
    ToolCall,
    attach_clinical_safety,
    compose_expert_kbs,
    execute_tool_call,
    load_derm_kb,
    load_id_kb,
    load_nephro_kb,
    load_pulm_kb,
    screen_clinical_medications,
)
from clinical_calculator_tooluse.calculators import scorten
from clinical_calculator_tooluse.rdbms_engine import PostgreSQLAdapter


def _pg_available() -> bool:
    try:
        ad = PostgreSQLAdapter(ephemeral = True)
        ad.close()
        return True
    except Exception:
        return False


def _build_unified_4kb_spec() -> dict:
    return compose_expert_kbs(
        load_nephro_kb(),
        load_pulm_kb(),
        load_derm_kb(),
        load_id_kb(),
        name = 'Unified Nephrology + Pulmonology + Dermatology + Infectious Diseases Expert System',
        merge_hypotheses = True,
        merge_backward = True,
        merge_reactive = True,
    )


def _backends() -> list[str]:
    return ['nim', 'postgresql'] if _pg_available() else ['nim']


NEW_SPECIALTY_TOOLS = (
    # Nephrology (3)
    ('ckd_epi_cr_cysc_egfr', dict(serum_creatinine = 1.6, cystatin_c = 1.4, age = 60, sex = 'male')),
    ('kfre', dict(age = 62, sex = 'male', egfr = 32.0, uacr = 450.0)),
    ('kdigo_aki_stage', dict(serum_creatinine = 2.6, baseline_creatinine = 1.0)),
    # Pulmonology (6)
    ('gli_spirometry', dict(age_years = 55, sex = 'male', height_cm = 175, fev1_l = 2.0, fvc_l = 3.8)),
    ('curb65', dict(confusion = True, bun = 26.0, respiratory_rate = 32, sbp = 85, age = 72)),
    ('bode_index', dict(fev1_pct_pred = 42.0, walk_6min_m = 220.0, mmrc_dyspnea = 3, bmi = 20.0)),
    ('lights_criteria', dict(pleural_protein = 4.0, serum_protein = 7.0, pleural_ldh = 300.0, serum_ldh = 200.0, serum_ldh_uln = 220.0)),
    ('aa_gradient', dict(pao2 = 62.0, paco2 = 34.0, fio2 = 0.40, age = 60)),
    ('ardsnet_tidal_volume', dict(height_cm = 175.0, sex = 'male', pao2 = 85.0, fio2 = 0.80)),
    # Dermatology (8)
    ('scorten', dict(age = 58, heart_rate = 126, malignancy = True, bsa_detached_pct = 30.0, bun = 34.0)),
    ('regiscar_dress', dict(fever_gte_38_5 = True, enlarged_lymph_nodes_2_sites = True, eosinophilia_grade = 'severe', skin_rash_extent_gt_50pct = True, internal_organ_involvement_count = 2)),
    ('alt70_cellulitis', dict(asymmetry = True, age = 74, wbc = 13.0, heart_rate = 96)),
    ('pasi', dict(head_area = 2, head_erythema = 2, head_induration = 2, head_desquamation = 2, upper_area = 3, upper_erythema = 2, upper_induration = 2, upper_desquamation = 2, trunk_area = 3, trunk_erythema = 3, trunk_induration = 2, trunk_desquamation = 2, lower_area = 3, lower_erythema = 3, lower_induration = 3, lower_desquamation = 2)),
    ('easi', dict(head_area = 2, head_erythema = 2, head_edema = 2, head_excoriation = 1, head_lichenification = 1, upper_area = 3, upper_erythema = 2, upper_edema = 2, upper_excoriation = 2, upper_lichenification = 1, trunk_area = 3, trunk_erythema = 2, trunk_edema = 1, trunk_excoriation = 2, trunk_lichenification = 1, lower_area = 3, lower_erythema = 2, lower_edema = 2, lower_excoriation = 2, lower_lichenification = 2)),
    ('scorad', dict(bsa_pct = 40.0, erythema = 2, edema = 2, oozing = 1, excoriation = 2, lichenification = 2, dryness = 2, pruritus_vas = 7.0, sleep_loss_vas = 6.0)),
    ('ihs4', dict(nodules = 2, abscesses = 2, draining_tunnels = 2)),
    ('salt_alopecia', dict(top_pct = 75.0, right_pct = 50.0, left_pct = 50.0, posterior_pct = 40.0)),
    # Infectious Diseases (8)
    ('sofa_score', dict(pao2 = 80, fio2 = 0.60, mechanical_ventilation = True, platelets = 75, bilirubin = 2.4, norepinephrine_mcg_kg_min = 0.12, gcs = 12, serum_creatinine = 2.2)),
    ('qsofa', dict(respiratory_rate = 25, sbp = 92, gcs = 14)),
    ('centor_mcisaac', dict(age_years = 10, tonsillar_exudates_or_swelling = True, tender_anterior_cervical_adenopathy = True, fever_history = True, absence_of_cough = True)),
    ('lrinec_score', dict(crp = 180.0, wbc_k = 26.0, hemoglobin_g_dl = 10.5, sodium_meq_l = 131.0, serum_creatinine = 2.0, glucose = 210.0)),
    ('duke_iscvid_2023', dict(major_microbiologic = True, major_imaging = True)),
    ('mascc_febrile_neutropenia', dict(burden_of_illness = 'moderate', no_hypotension = False, outpatient_status = False, age_lt_60 = False)),
    ('pitt_bacteremia_score', dict(temperature_c = 40.1, hypotension = True, mechanical_ventilation = True, mental_status = 'stuporous')),
    ('vancomycin_auc_pk', dict(dose_mg = 1250, interval_hours = 12, infusion_hours = 1.5, c1_peak_mg_l = 32.0, t1_hours_post_start = 2.5, c2_trough_mg_l = 14.0, t2_hours_post_start = 11.5, mic_mg_l = 1.0)),
)


# E2E Case 1: Complex 4-Organ Outpatient Consult (CKD G4 + Obstructive Spirometry/Asthma +
#             Chronic Plaque Psoriasis/Crohn's/Latent TB + HIV CD4 110 + Resistant E. coli UTI + Gout Deadlock)

def test_e2e_1_multiorgan_outpatient_ckd_asthma_psoriasis_hiv_uti_nim_postgres_parity():
    merged_kb = _build_unified_4kb_spec()
    assert len(merged_kb['hypotheses']['hypotheses']) == 8 + 7 + 12 + 10  # 37 specialty hypotheses
    assert len(merged_kb['backward']['rules']) == 11 + 10 + 10 + 17       # 48 backward therapy rules

    results = {}
    for bname in _backends():
        eng = ExpertEngine.from_dict(merged_kb, backend = bname)
        try:
            profile = dict(age_years = 64, sex = 'male', height_cm = 175.0)
            meas = dict(
                serum_creatinine = 2.7, cystatin_c = 2.2, uacr = 450.0,
                fev1_l = 1.65, fvc_l = 3.20,
                cd4_count = 110.0,
                mic_trimethoprim_sulfamethoxazole = 8.0,
            )
            rf = [
                'condition:chronic_plaque_psoriasis',
                'condition:crohns_disease',
                'condition:untreated_latent_tb',
                'condition:asthma',
                'condition:hiv',
            ]

            # 1a. Psoriasis biologic ladder: Nephro Cr-CysC eGFR 26.3 (<30) + KFRE + Pulm GLI-2022 +
            #     Derm DERMO closure (chronic_plaque_psoriasis -> psoriasis) + ID HIV PJP gap all fire at once!
            pso = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.psoriasis_systemic': True},
            )
            dm = pso['reactive']['derived_measurements']
            assert dm['nephro_egfr'] == pytest.approx(26.32, abs = 0.2)
            assert dm['kfre_5yr_pct'] == pytest.approx(32.11, abs = 0.3)
            assert dm['gli_fev1_z'] < -2.5 and dm['gli_fev1fvc_z'] < -1.645
            assert {'derm_cond:psoriasis', 'derm_cond:papulosquamous_disorder'} <= set(pso['reactive']['facts'])
            assert 'id_oi_prophylaxis_gap:pjp:cd4_lt_200' in pso['reactive']['alerts']
            assert pso['safety_backtrack']['selected_regimen'] == 'risankizumab'
            assert {'prednisone', 'methotrexate', 'adalimumab', 'secukinumab'} <= {
                v['regimen'] for v in pso['safety_backtrack']['vetoed_candidates']
            }

            # Live TMS: adding atovaquone closes the HIV PJP prophylaxis gap while preserving renal/pulm/derm alerts
            t_pjp = eng.reactive.update(assert_facts = ['home_med:atovaquone'])
            assert 'id_oi_prophylaxis_gap:pjp:cd4_lt_200' not in t_pjp['alerts']

            # 1b. Cross-specialty Nephro x ID UTI ladder: eGFR < 30 vetoes nitrofurantoin; EUCAST MIC 8 > 4 vetoes TMP-SMX -> fosfomycin
            uti = eng.run(
                patient_profile = profile, measurements = meas,
                reactive_facts = [*rf, 'organism:escherichia_coli'],
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.uncomplicated_cystitis_tx': True},
            )
            assert uti['safety_backtrack']['selected_regimen'] == 'fosfomycin'
            assert {v['regimen'] for v in uti['safety_backtrack']['vetoed_candidates']} == {
                'nitrofurantoin', 'trimethoprim_sulfamethoxazole',
            }

            # 1c. Cross-specialty Nephro x Derm Gout Deadlock: CKD G4 vetoes indomethacin & colchicine;
            #     DERMO chronic_plaque_psoriasis -> psoriasis vetoes prednisone -> selected_regimen is None!
            gout = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.ckd_gout_flare': True},
            )
            assert {'indomethacin', 'colchicine', 'prednisone'} <= {
                v['regimen'] for v in gout['safety_backtrack']['vetoed_candidates']
            }
            assert gout['safety_backtrack']['selected_regimen'] is None

            # 1d. Pulmonology GINA 2024 asthma controller ladder -> budesonide_formoterol
            ast = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.asthma_controller': True},
            )
            assert ast['safety_backtrack']['selected_regimen'] == 'budesonide_formoterol'

            results[bname] = dict(
                nephro_egfr = round(dm['nephro_egfr'], 4),
                kfre_5yr = round(dm['kfre_5yr_pct'], 4),
                gli_fev1_z = round(dm['gli_fev1_z'], 4),
                gli_ratio_z = round(dm['gli_fev1fvc_z'], 4),
                pjp_gap_cleared = 'id_oi_prophylaxis_gap:pjp:cd4_lt_200' not in t_pjp['alerts'],
                backtracks = (
                    pso['safety_backtrack']['selected_regimen'],
                    uti['safety_backtrack']['selected_regimen'],
                    gout['safety_backtrack']['selected_regimen'],
                    ast['safety_backtrack']['selected_regimen'],
                ),
            )
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in results:
        assert results['nim'] == results['postgresql']


# E2E Case 2: Burn/Medical ICU Triple Catastrophe + Longitudinal TMS De-escalation
#             (Lamotrigine TEN SCORTEN=5 + KDIGO AKI Stage 3 / NINJA>=3 + Severe CAP CURB65=4 / Berlin ARDS P/F=85 +
#              qSOFA=3 + WHO AWaRe Reserve + MRSA Pneumonia on SSRI with Vancomycin MIC=4 -> Ceftaroline)

def test_e2e_2_burn_micu_ten_aki_ninja_ards_mrsa_pneumonia_tms_nim_postgres_parity():
    merged_kb = _build_unified_4kb_spec()
    results = {}
    for bname in _backends():
        eng = ExpertEngine.from_dict(merged_kb, backend = bname)
        try:
            profile = dict(
                age_years = 62, sex = 'female', height_cm = 165.0,
                baselines = dict(serum_creatinine = 1.0),
            )
            # Notice measurement synonym bridge: bun/sbp/glucose/bicarbonate passed ONCE fire Pulm + Derm + ID together!
            meas = dict(
                serum_creatinine = 3.4,   # 3.4x baseline -> KDIGO Stage 3 AKI
                bun = 36.0,               # CURB-65 (+1) AND SCORTEN (+1 via bun_mg_dl mirror)
                sbp = 84.0,               # CURB-65 (+1) AND qSOFA (+1 via systolic_bp mirror)
                heart_rate = 126.0,       # SCORTEN (+1)
                respiratory_rate = 32.0,  # CURB-65 (+1) AND qSOFA (+1)
                gcs = 13.0,               # qSOFA (+1)
                pao2 = 68.0, fio2 = 0.80, # Berlin ARDS P/F = 85.0 + Bleomycin high-FiO2 veto
                bsa_detached_pct = 30.0,  # SCORTEN (+1)
                glucose = 180.0, bicarbonate = 22.0,
                mic_vancomycin = 4.0,     # EUCAST S. aureus MIC > 2 -> Resistant!
            )
            rf = [
                'condition:toxic_epidermal_necrolysis',
                'condition:active_malignancy',    # SCORTEN (+1 -> total 5 pts, 85.0% mortality!)
                'condition:cap',
                'pulm_state:bilateral_opacities_ards',
                'condition:pneumonia',
                'finding:acute_confusion',        # CURB-65 (+1 -> total 4)
                'organism:staphylococcus_aureus',
                'home_med:lamictal',              # ALDEN SCAR culprit -> lamotrigine
                'home_med:zoloft',                # SSRI -> blocks linezolid!
                'home_med:ibuprofen',             # DIRIL nephrotoxin
                'home_med:lisinopril',            # DIRIL nephrotoxin
                'home_med:lasix',                 # DIRIL nephrotoxin -> furosemide
                'home_med:vancomycin',            # DIRIL nephrotoxin -> NINJA = 4 >= 3!
                'drug:bleomycin',                 # High-FiO2 pulmonary fibrosis veto
                'drug:cefiderocol',               # WHO AWaRe 2023 Reserve (unguarded -> review!)
            ]

            out = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.mrsa_pneumonia_tx': True},
            )
            dm = out['reactive']['derived_measurements']
            outs = out['reactive']['outputs']
            alerts = set(out['reactive']['alerts'])

            # Dermatology: SCORTEN = 5 (85.0% logistic mortality) + ALDEN templated output + DERMO TEN closure
            assert dm['scorten_score'] == pytest.approx(5.0)
            exp_mort = scorten(age = 62, heart_rate = 126, malignancy = True, bun = 36, bsa_detached_pct = 30).predicted_mortality_pct
            assert dm['scorten_mortality_pct'] == pytest.approx(exp_mort, abs = 0.1)
            assert outs['scorten_triage']['value'] == 'critical_burn_icu_emergent'
            assert outs['scar_culprit_lamotrigine']['value'] == 'alden_high_notoriety_stop_immediately'
            assert 'derm_cond:exanthematous_drug_eruption' in out['reactive']['facts']

            # Nephrology: KDIGO Stage 3 AKI + NINJA >= 3 nephrotoxin burden + DIRIL AKI attribution
            assert dm['kdigo_aki_stage'] == pytest.approx(3.0)
            assert dm['ninja_nephrotoxin_count'] >= 3.0
            assert 'nephro_alert:kdigo_aki:stage_3:urgent_nephrology' in alerts
            assert 'nephro_alert:ninja:high_nephrotoxin_burden:gte_3_agents' in alerts

            # Pulmonology: CURB-65 = 4 + Berlin Severe ARDS P/F = 85 + Bleomycin high-FiO2 veto
            assert dm['curb65_score'] == pytest.approx(4.0)
            assert dm['pf_ratio'] == pytest.approx(85.0, abs = 0.1)
            assert 'pulm_alert:curb65:severe_cap_hospitalize_icu:score_gte_3' in alerts
            assert 'pulm_alert:ards:severe_berlin:proning_and_ecmo_eval' in alerts
            assert 'pulm_avoid:bleomycin:oxygen_augmented_pulmonary_fibrosis:fio2_gt_30pct_or_active_ild' in alerts

            # Infectious Diseases: qSOFA = 3 + WHO AWaRe Reserve alert + MRSA Pneumonia 3-veto backtrack -> ceftaroline!
            assert dm['qsofa_score'] == pytest.approx(3.0)
            assert 'id_alert:qsofa_high_risk:sepsis3_screen_positive_assess_full_sofa' in alerts
            assert 'id_stewardship:who_aware_reserve_review:cefiderocol:requires_mdr_or_id_approval' in alerts
            assert out['safety_backtrack']['selected_regimen'] == 'ceftaroline'
            assert {v['regimen'] for v in out['safety_backtrack']['vetoed_candidates']} == {
                'daptomycin', 'linezolid', 'vancomycin',
            }

            # Longitudinal TMS ICU De-escalation: stop lamictal + nephrotoxins + approve Reserve stewardship!
            deesc = eng.reactive.update(
                assert_facts = ['id_state:stewardship_approved'],
                retract_facts = ['home_med:lamictal', 'home_med:ibuprofen', 'home_med:vancomycin', 'home_med:lisinopril'],
            )
            assert 'scar_culprit_lamotrigine' not in deesc['outputs']
            assert deesc['derived_measurements']['ninja_nephrotoxin_count'] < 3.0
            assert 'nephro_alert:ninja:high_nephrotoxin_burden:gte_3_agents' not in deesc['alerts']
            assert not any('who_aware_reserve_review' in a for a in deesc['alerts'])
            assert deesc['outputs']['who_aware_cefiderocol']['value'] == 'Reserve_mdr_stewardship_approved'

            results[bname] = dict(
                scorten = round(dm['scorten_score'], 4),
                scorten_mort = round(dm['scorten_mortality_pct'], 2),
                aki = round(dm['kdigo_aki_stage'], 4),
                ninja_before = round(dm['ninja_nephrotoxin_count'], 4),
                ninja_after = round(deesc['derived_measurements']['ninja_nephrotoxin_count'], 4),
                curb65 = round(dm['curb65_score'], 4),
                pf = round(dm['pf_ratio'], 2),
                qsofa = round(dm['qsofa_score'], 4),
                mrsa_sel = out['safety_backtrack']['selected_regimen'],
                deesc_cefiderocol = deesc['outputs']['who_aware_cefiderocol']['value'],
            )
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in results:
        assert results['nim'] == results['postgresql']


# E2E Case 3: Immunocompromised Diagnostic & Targeted-Therapy Odyssey
#             (HIV CD4=35 + Pneumococcal Meningitis DOID->EUCAST Strict Override + Signed RegiSCAR DRESS TMS Flip +
#              Drug-Induced ILD + C. krusei Endophthalmitis + Albuminuric CKD Hyperkalemia + GOLD COPD/AERD + LRINEC/Duke)

def test_e2e_3_immunocompromised_meningitis_dress_ild_candidemia_ckd_hyperk_nim_postgres_parity():
    merged_kb = _build_unified_4kb_spec()
    results = {}
    for bname in _backends():
        eng = ExpertEngine.from_dict(merged_kb, backend = bname)
        try:
            # 3a. Pneumococcal Meningitis (DOID streptococcal_meningitis -> bacterial_meningitis -> EUCAST strict meningitis R!)
            #     Multi-drug regimen_drug: decomposes ceftriaxone_plus_vancomycin -> vetoes penicillin_g (>0.06) & cro+vanc (>1.0) -> meropenem_plus_vancomycin!
            men = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.bacterial_meningitis_tx': True},
                reactive_facts = [
                    'condition:streptococcal_meningitis', 'organism:streptococcus_pneumoniae',
                    'condition:hiv', 'condition:suspected_nsti',
                    'duke_major:micro', 'duke_major:echo',
                ],
                measurements = dict(
                    mic_penicillin_g = 0.5, mic_ceftriaxone = 2.0,
                    cd4_count = 35.0,
                    crp = 180.0, wbc = 27.0, hemoglobin = 10.5, sodium = 131.0, serum_creatinine = 2.0, glucose = 210.0,
                ),
            )
            assert men['safety_backtrack']['selected_regimen'] == 'meropenem_plus_vancomycin'
            assert {v['regimen'] for v in men['safety_backtrack']['vetoed_candidates']} == {
                'penicillin_g', 'ceftriaxone_plus_vancomycin',
            }
            assert men['reactive']['derived_measurements']['lrinec_score'] == pytest.approx(13.0)
            assert men['reactive']['outputs']['duke_iscvid_class']['value'] == 'definite_infective_endocarditis'
            assert {
                'id_oi_prophylaxis_gap:pjp:cd4_lt_200',
                'id_oi_prophylaxis_gap:toxoplasmosis:cd4_lt_100',
                'id_oi_prophylaxis_gap:mac:cd4_lt_50',
            } <= set(men['reactive']['alerts'])
            # Starting Bactrim + Zithromax closes ALL 3 HIV OI prophylaxis gaps via TMS!
            hiv_done = eng.reactive.update(assert_facts = ['home_med:bactrim', 'home_med:zithromax'])
            assert not any(a.startswith('id_oi_prophylaxis_gap:') for a in hiv_done['alerts'])

            # 3b. Signed RegiSCAR DRESS (+6 Definite -> ALDEN allopurinol culprit!) + 3 negative (-1) exclusions -> retracts active_scar!
            eng.reactive.reset()
            dr1 = eng.reactive.update(
                assert_facts = [
                    'condition:suspected_dress', 'home_med:allopurinol',
                    'regiscar_flag:lymphadenopathy', 'regiscar_flag:rash_gt_50_bsa',
                    'regiscar_flag:rash_suggestive_dress', 'regiscar_flag:organ_involvement_1',
                ],
                measurements = dict(blood_eosinophils = 1800.0),
            )
            assert dr1['derived_measurements']['regiscar_dress_score'] == pytest.approx(6.0)
            assert 'derm_suspect_scar_culprit:allopurinol:alden_high_notoriety:stop_immediately' in dr1['alerts']
            dr2 = eng.reactive.update(
                assert_facts = ['regiscar_flag:fever_absent', 'regiscar_flag:resolution_lt_15d', 'regiscar_flag:biopsy_negative_dress'],
            )
            assert dr2['derived_measurements']['regiscar_dress_score'] == pytest.approx(3.0)
            assert not any(a.startswith('derm_suspect_scar_culprit:') for a in dr2['alerts'])

            # 3c. Invasive Candidiasis (C. krusei endophthalmitis -> liposomal_amphotericin_b) +
            #     Drug-Induced ILD differential & culprit attribution (cordarone/macrobid) +
            #     GOLD low-eos COPD backtrack (tiotropium_olodaterol) +
            #     Albuminuric CKD hyperkalemia (K=5.8) backtrack (dapagliflozin) + UCI Derm differential
            cand = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.invasive_candidiasis_tx': True},
                reactive_facts = ['condition:candida_endophthalmitis', 'organism:candida_krusei'],
            )
            assert cand['safety_backtrack']['selected_regimen'] == 'liposomal_amphotericin_b'

            ild = eng.run(
                reactive_facts = ['drug:cordarone', 'drug:macrobid'],
                present = ['acute_dyspnea', 'pneumotoxic_drug_exposure', 'subacute_dry_cough_velcro_crackles', 'hrct_ground_glass_or_uip_nsip'],
            )
            assert ild['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'drug_induced_ild_pneumonitis'
            assert 'pulm_suspect_ild_culprit:amiodarone:high_notoriety_ild:hold_and_evaluate' in ild['reactive']['alerts']

            copd = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.copd_maintenance': True},
                patient_profile = dict(comorbidities = ['copd', 'recurrent_pneumonia']),
                measurements = dict(blood_eosinophils = 60.0),
            )
            assert copd['safety_backtrack']['selected_regimen'] == 'tiotropium_olodaterol'

            ckd_hk = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.ckd_albuminuria_tx': True},
                measurements = dict(egfr = 35.0, potassium = 5.8),
            )
            assert ckd_hk['safety_backtrack']['selected_regimen'] == 'dapagliflozin'
            assert {v['regimen'] for v in ckd_hk['safety_backtrack']['vetoed_candidates']} == {
                'lisinopril_plus_losartan', 'lisinopril_plus_dapagliflozin',
            }

            results[bname] = dict(
                men_sel = men['safety_backtrack']['selected_regimen'],
                lrinec = round(men['reactive']['derived_measurements']['lrinec_score'], 4),
                dress = (round(dr1['derived_measurements']['regiscar_dress_score'], 4), round(dr2['derived_measurements']['regiscar_dress_score'], 4)),
                cand_sel = cand['safety_backtrack']['selected_regimen'],
                ild_dx = ild['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'],
                copd_sel = copd['safety_backtrack']['selected_regimen'],
                ckd_hk_sel = ckd_hk['safety_backtrack']['selected_regimen'],
            )
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in results:
        assert results['nim'] == results['postgresql']


# E2E Case 4: Full 10-KB Hospital Safety Stack + Unified PostgreSQL 4-KB Cross-Analytics + All 25 New Tools

def test_e2e_4_full_hospital_stack_postgres_4kb_sql_analytics_and_25_tools():
    # 4a. All 25 new specialty tools (3 Nephro + 6 Pulm + 8 Derm + 8 ID) schema-validated & executable
    assert len(NEW_SPECIALTY_TOOLS) == 25
    for name, args in NEW_SPECIALTY_TOOLS:
        assert name in CLINICAL_TOOL_REGISTRY, f'Missing tool {name}'
        schema = CLINICAL_TOOL_REGISTRY[name].to_openai_schema()
        assert schema['type'] == 'function' and schema['function']['name'] == name
        resp = execute_tool_call(ToolCall(name = name, arguments = args))
        assert resp.get('ok', True) is not False and 'error' not in resp
        assert 'score' in resp or 'egfr' in resp or 'result' in resp

    # 4b. Full 10-KB hospital medication screening (MED-RT + OnSIDES + CPIC + Organ + PK-DDI + AMR + Nephro + Pulm + Derm + ID)
    screen = screen_clinical_medications(
        drugs = ['metformin', 'propranolol', 'secukinumab', 'daptomycin', 'allopurinol', 'ceftriaxone'],
        conditions = ['asthma', 'crohns_disease', 'pneumonia'],
        organism = 'escherichia_coli',
        resistance_genes = ['blaNDM-1'],
        pgx = ['HLA-B*58:01_positive'],
        egfr = 22.0,
        include_nephro = True,
        include_pulm = True,
        include_derm = True,
        include_id = True,
    )
    assert screen['contraindicated'] is True
    assert any(a.startswith('nephro_avoid:metformin:') for a in screen['nephrology_safety']['avoid_alerts'])
    assert any(a.startswith('pulm_avoid:propranolol:') for a in screen['pulmonology_safety']['avoid_alerts'])
    assert any(a.startswith('derm_avoid:secukinumab:') for a in screen['dermatology_safety']['avoid_alerts'])
    assert any(a.startswith('id_avoid:daptomycin:') for a in screen['infectious_diseases_safety']['avoid_alerts'])
    assert 'allopurinol' in screen['pharmacogenomics']['avoid_drugs']
    assert 'ceftriaxone' in screen['antimicrobial_resistance']['resistant_drugs']

    # 4c. attach_clinical_safety composing all 4 new specialties cleanly onto a custom base KB
    attached = attach_clinical_safety(
        dict(name = 'custom_base', reactive = dict(binds = [], rules = [])),
        include_contraindications = False, include_ades = False, include_pharmacogenomics = False,
        include_organ_dosing = False, include_pk_ddi = False, include_amr = False,
        include_nephro = True, include_pulm = True, include_derm = True, include_id = True,
    )
    att_out = attached.run(
        reactive_facts = [
            'drug:metformin', 'drug:propranolol', 'drug:secukinumab', 'drug:daptomycin',
            'condition:asthma', 'condition:crohns_disease', 'condition:pneumonia',
        ],
        measurements = dict(egfr = 22.0),
    )
    att_alerts = set(att_out['reactive']['alerts'])
    assert any(a.startswith('nephro_avoid:metformin:') for a in att_alerts)
    assert any(a.startswith('pulm_avoid:propranolol:') for a in att_alerts)
    assert any(a.startswith('derm_avoid:secukinumab:') for a in att_alerts)
    assert any(a.startswith('id_avoid:daptomycin:') for a in att_alerts)

    # 4d. Single PostgreSQL Cross-KB SQL Analytics joining ALL 4 added KBs inside one r_kb_facts table!
    if _pg_available():
        eng_pg = ExpertEngine.from_dict(_build_unified_4kb_spec(), backend = 'postgresql')
        try:
            kb_id = eng_pg.rdbms.reactive_kb_id(eng_pg.reactive._handle)
            # Join FDA DIRIL nephrotoxins ∩ UniTox (Renal ∩ Pulm ∩ Derm) ∩ EUCAST 2026 MICs ∩ WHO AWaRe 2023!
            rows = eng_pg.rdbms.adapter.fetchall(
                """
                SELECT DISTINCT
                    w.a1 AS drug,
                    w.a2 AS who_aware_tier,
                    COUNT(DISTINCT e.a1) AS eucast_organisms
                FROM r_kb_facts d
                JOIN r_kb_facts ur ON ur.kb_id = d.kb_id AND ur.pred = 'unitox_renal' AND ur.a1 = d.a1 AND ur.a2 = 'most'
                JOIN r_kb_facts up ON up.kb_id = d.kb_id AND up.pred = 'unitox_pulm'  AND up.a1 = d.a1 AND up.a2 = 'most'
                JOIN r_kb_facts ud ON ud.kb_id = d.kb_id AND ud.pred = 'unitox_derm'  AND ud.a1 = d.a1 AND ud.a2 = 'most'
                JOIN r_kb_facts w  ON w.kb_id  = d.kb_id AND w.pred  = 'who_aware'    AND w.a1  = d.a1
                JOIN r_kb_facts e  ON e.kb_id  = d.kb_id AND e.pred  = 'eucast_mic_r' AND e.a2  = d.a1
                WHERE d.kb_id = ? AND d.pred = 'diril_nephrotoxin'
                GROUP BY w.a1, w.a2
                ORDER BY eucast_organisms DESC, drug ASC
                """,
                (kb_id,),
            )
            drugs_found = {r[0]: (r[1], int(r[2])) for r in rows}
            assert {'ciprofloxacin', 'gentamicin', 'levofloxacin', 'minocycline'} <= set(drugs_found)

            # Dual recursive CTE traversing BOTH DERMO (derm_isa) AND DOID (id_doid_isa) in the same PostgreSQL KB!
            ont_hits = eng_pg.rdbms.adapter.fetchall(
                """
                WITH RECURSIVE ont(src, pred, node) AS (
                    SELECT a1, pred, a2 FROM r_kb_facts
                    WHERE kb_id = ? AND (
                        (pred = 'derm_isa' AND a1 = 'chronic_plaque_psoriasis')
                        OR (pred = 'id_doid_isa' AND a1 = 'streptococcal_meningitis')
                    )
                    UNION
                    SELECT o.src, o.pred, f.a2
                    FROM ont o
                    JOIN r_kb_facts f ON f.kb_id = ? AND f.pred = o.pred AND f.a1 = o.node
                )
                SELECT pred, node FROM ont
                """,
                (kb_id, kb_id),
            )
            assert ('derm_isa', 'psoriasis') in ont_hits
            assert ('derm_isa', 'papulosquamous_disorder') in ont_hits
            assert ('id_doid_isa', 'bacterial_meningitis') in ont_hits
        finally:
            eng_pg.rdbms.close()
