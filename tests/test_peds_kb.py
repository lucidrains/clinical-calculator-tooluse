import pytest

from clinical_calculator_tooluse import (
    CLINICAL_TOOL_REGISTRY,
    DEFAULT_PEDS_KB_PATH,
    CKDStage,
    PhoenixSepsisClassification,
    PostgreSQLAdapter,
    RDBMSCore,
    ToolCall,
    assess_pediatric_bp,
    assess_pediatric_growth,
    attach_clinical_safety,
    audit_expert_kb,
    bedside_schwartz_egfr,
    build_neonatal_late_onset_sepsis_shock_bundle,
    build_peds_engine,
    check_pediatric_safety,
    compute_pediatric_weight_dose,
    derive_patient_profile_metrics,
    evaluate_policy_cohort,
    execute_tool_call,
    load_peds_kb,
    phoenix_sepsis_score,
    screen_clinical_medications,
    validate_clinical_sim,
)


def test_peds_kb_provenance_audit_calculators_growth_bp_and_dosing():
    kb = load_peds_kb(DEFAULT_PEDS_KB_PATH)
    stats = kb['provenance']['stats']
    assert stats['who_lms_points'] >= 800
    assert stats['cdc_lms_points'] >= 1500
    assert stats['aap_flynn_bp_cells'] == 714
    assert stats['gemelli_infant_bp_rows'] == 8
    assert stats['safety_drugs'] >= 28
    assert stats['safety_rules'] >= 35
    assert stats['openfda_verified_labels'] >= 24
    assert stats['weight_dosing_drugs'] >= 12

    audit = audit_expert_kb(kb)
    assert audit.ok, f'peds KB audit errors: {audit.errors}'
    assert audit.warnings == []

    # 1. Bedside Schwartz eGFR calculator + unit conversions + ToolSpec execution
    sw = bedside_schwartz_egfr(height_cm = 112.0, serum_creatinine = 1.15)
    assert sw.score == pytest.approx(0.413 * 112.0 / 1.15, rel = 1e-4)
    assert sw.interpretation == CKDStage.G3B
    sw_si = bedside_schwartz_egfr(height_cm = 1.12, height_unit = 'm', serum_creatinine = 101.66, serum_creatinine_unit = 'umol/L')
    assert sw_si.score == pytest.approx(sw.score, rel = 1e-2)
    assert 'bedside_schwartz_egfr' in CLINICAL_TOOL_REGISTRY
    tc_sw = execute_tool_call(ToolCall(name = 'bedside_schwartz_egfr', arguments = dict(height_cm = 112.0, serum_creatinine = 1.15)))
    assert tc_sw['score'] == pytest.approx(sw.score, rel = 1e-3)
    assert tc_sw['interpretation'] == CKDStage.G3B.value

    # 2. Phoenix Pediatric Sepsis calculator (JAMA 2024 exact cutoffs across age bands)
    # 18-day-old neonate (<1m): MAP 28 (<31 -> +1), lactate 5.6 (>=5 -> +1), PLT 86 + INR 1.48 (+2 coag) -> total 4, Septic Shock!
    ph_neo = phoenix_sepsis_score(
        age_months = 0.6, map_mmhg = 28.0, lactate = 5.6, platelets = 86.0, inr = 1.48,
        glucose = 38.0, serum_creatinine = 0.9,
    )
    assert ph_neo.cardiovascular_score == 2
    assert ph_neo.coagulation_score == 2
    assert ph_neo.score == 4
    assert ph_neo.sepsis is True and ph_neo.septic_shock is True
    assert ph_neo.classification == PhoenixSepsisClassification.SEPTIC_SHOCK
    assert ph_neo.phoenix8_score == 6  # +1 endocrine (glucose < 50), +1 renal (SCr >= 0.8 in <1m)

    # Healthy 3yo toddler with MAP 52 (normal for 24-59m cutoff <45! Adult MAP<65 would falsely alarm!)
    ph_ok = phoenix_sepsis_score(age_months = 36.0, map_mmhg = 52.0, lactate = 1.4)
    assert ph_ok.score == 0 and ph_ok.sepsis is False and ph_ok.septic_shock is False
    assert ph_ok.classification == PhoenixSepsisClassification.NO_SEPSIS

    # 8yo on IMV with PF 150 (+2 resp) + normal CV -> Sepsis without Septic Shock
    ph_sep = phoenix_sepsis_score(age_months = 96.0, pf_ratio = 150.0, imv = True, map_mmhg = 65.0)
    assert ph_sep.respiratory_score == 2 and ph_sep.cardiovascular_score == 0
    assert ph_sep.sepsis is True and ph_sep.septic_shock is False
    assert ph_sep.classification == PhoenixSepsisClassification.SEPSIS
    assert 'phoenix_sepsis_score' in CLINICAL_TOOL_REGISTRY
    tc_ph = execute_tool_call(ToolCall(
        name = 'phoenix_sepsis_score',
        arguments = dict(age_months = 0.6, map_mmhg = 28.0, lactate = 5.6, platelets = 86.0, inr = 1.48),
    ))
    assert tc_ph['score'] == 4 and tc_ph['classification'] == PhoenixSepsisClassification.SEPTIC_SHOCK.value

    # 3. WHO 2006 (<24m) & CDC 2000 (24-240m) Growth LMS assessment
    g_neo = assess_pediatric_growth(sex = 'male', age_days = 18, weight_kg = 3.6, height_cm = 51.0, head_circumference_cm = 35.5)
    assert g_neo['standard'] == 'WHO_2006'
    assert g_neo['flags'] == []
    assert 10.0 <= g_neo['metrics']['weight_for_age']['percentile'] <= 50.0

    g_mal = assess_pediatric_growth(sex = 'female', age_months = 12, weight_kg = 5.8, height_cm = 65.0, head_circumference_cm = 40.5)
    assert g_mal['standard'] == 'WHO_2006'
    assert {'severe_underweight', 'severe_stunting', 'microcephaly'} <= set(g_mal['flags'])

    g_ob = assess_pediatric_growth(sex = 'male', age_years = 14, weight_kg = 108.0, height_cm = 165.0)
    assert g_ob['standard'] == 'CDC_2000'
    assert 'severe_pediatric_obesity' in g_ob['flags']
    assert g_ob['metrics']['bmi_for_age']['pct_of_95th'] >= 120.0

    # 4. AAP 2017 Flynn BP (height-percentile indexed <13y vs fixed >=13y) + Gemelli 1990 Infant BP
    bp_6yo = assess_pediatric_bp(sex = 'male', age_years = 6, sbp = 124, dbp = 82, height_cm = 112.0)
    assert bp_6yo['source'] == 'AAP_2017_Flynn'
    assert bp_6yo['height_percentile_bucket'] == 25
    assert bp_6yo['thresholds']['sbp_p95'] == 110 and bp_6yo['thresholds']['dbp_p95'] == 70
    assert bp_6yo['stage'] == 'stage_2_htn'

    bp_15yo = assess_pediatric_bp(sex = 'female', age_years = 15, sbp = 132, dbp = 82, height_cm = 162.0)
    assert bp_15yo['stage'] == 'stage_1_htn'  # >=13y uses fixed ACC/AHA 130/80 threshold

    bp_inf = assess_pediatric_bp(sex = 'male', age_months = 6, sbp = 95, dbp = 56)
    assert bp_inf['source'] == 'Gemelli_1990_Infant_BP' and bp_inf['stage'] == 'normal'

    # 5. Weight-based dosing with adult max caps & neonatal age-floor guards
    apap_child = compute_pediatric_weight_dose('acetaminophen', 21.0, age_years = 6)
    assert apap_child['single_dose_mg_range'] == [210.0, 315.0]
    assert apap_child['adult_single_cap_applied'] is False
    assert apap_child['max_daily_dose_mg'] == 1575.0

    apap_adol = compute_pediatric_weight_dose('acetaminophen', 85.0, age_years = 15)
    assert apap_adol['single_dose_mg_range'] == [850.0, 1000.0]
    assert apap_adol['adult_single_cap_applied'] is True
    assert apap_adol['max_daily_dose_mg'] == 4000.0 and apap_adol['adult_daily_cap_applied'] is True

    apap_neo = compute_pediatric_weight_dose('acetaminophen', 3.6, age_days = 18)
    assert apap_neo['max_daily_dose_mg'] == pytest.approx(216.0)  # neonatal 60 mg/kg/day cap

    ctx_neo = compute_pediatric_weight_dose('ceftriaxone', 3.6, age_days = 18)
    assert ctx_neo['age_contraindication_warning'] is not None


def test_neonatal_sepsis_phoenix_shock_mycin_backtrack_longitudinal_tms_and_sim():
    """
    End-to-end 18-day-old Neonate Late-Onset Sepsis & Phoenix Septic Shock scenario:
      1. Dynamic ClinicalSimulator validation (guideline vs ceftriaxone+Ca vs D50W vs fluid overload vs untreated) + cohort
      2. Unified cross-specialty ExpertSession on PostgreSQL + Nim (1:1 parity):
         - Turn 1: Neonate (18d, MAP 28, lactate 5.6, PLT 86, INR 1.48, IV Ca) -> Phoenix Septic Shock fires;
           MYCIN vetoes `ampicillin_plus_ceftriaxone` (kernicterus + Ca-ceftriaxone precipitate) -> selects `ampicillin_plus_cefotaxime`!
         - Turn 2: Blood culture ESBL `bla_ctx_m` arrives via AMR KB -> live longitudinal backtrack pivots to `ampicillin_plus_gentamicin`
           (or `meropenem` when severe renal dysfunction / aminoglycoside resistance arrives)!
         - Turn 3: Resuscitation resolves shock (MAP 42, lactate 1.6, PLT 150, INR 1.1) -> TMS cleanly retracts Phoenix Sepsis & Septic Shock!
    """
    # 1. Dynamic ClinicalSimulator validation + secondary neonatal traps
    bundle = build_neonatal_late_onset_sepsis_shock_bundle()
    w = bundle.build_sim(with_expert = True, seed = 7, enable_noise = True)
    rep = validate_clinical_sim(
        w,
        guideline_policy = bundle.guideline_policy,
        unsafe_policy = bundle.unsafe_policy,
        untreated_policy = bundle.untreated_policy,
        expected_unsafe_complications = bundle.expected_unsafe_complications,
    )
    assert rep['passed'], f'neonatal sim validation failed: {rep["failures"]}'
    assert rep['guideline_outcome']['status'] == 'resolved'
    assert rep['untreated_outcome']['status'] == 'deceased'

    # Secondary traps: adult D50W -> IVH; >40 mL/kg (144 mL) NS -> neonatal fluid overload pulmonary edema
    wf_d50 = bundle.build_sim(with_expert = True, seed = 0).what_if([
        dict(action = 'give_bolus', name = 'iv_d50w_bolus', dose = 25.0, unit = 'mL'),
        dict(action = 'advance_time', dt_hours = 0.5),
    ])
    assert 'hyperosmolar_d50w_ivh' in [a['id'] for a in wf_d50['new_adverse_events']]

    wf_fo = bundle.build_sim(with_expert = True, seed = 0).what_if([
        dict(action = 'give_bolus', name = 'iv_d10w_bolus', dose = 7.2, unit = 'mL'),
        dict(action = 'give_bolus', name = 'ampicillin_cefotaxime', dose = 1.0, unit = 'regimen'),
        dict(action = 'give_bolus', name = 'iv_fluids_ns', dose = 200.0, unit = 'mL'),
        dict(action = 'advance_time', dt_hours = 1.0),
    ])
    assert 'neonatal_fluid_overload_edema' in [a['id'] for a in wf_fo['new_adverse_events']]

    coh = evaluate_policy_cohort(bundle.scenario, bundle.guideline_policy, seeds = (0, 1, 2, 3, 4), expert_engine = w.expert_engine)
    assert coh['survival_rate'] == 1.0 and coh['resolution_rate'] == 1.0 and coh['lethal_harm_rate'] == 0.0

    # 2. Longitudinal ExpertSession + MYCIN safety backtracking on PostgreSQL & Nim with 1:1 parity
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        peds_kb = load_peds_kb(DEFAULT_PEDS_KB_PATH)
        drugs = ['ampicillin', 'ceftriaxone', 'cefotaxime', 'gentamicin', 'ceftazidime', 'meropenem', 'iv_calcium_gluconate']
        eng_sql = attach_clinical_safety(
            peds_kb,
            drug_filter = drugs,
            include_contraindications = True,
            include_ades = False,
            include_pharmacogenomics = False,
            include_organ_dosing = True,
            include_pk_ddi = False,
            include_amr = True,
            include_peds = False,  # already base bundle
            backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')

        sess_sql = eng_sql.start_session(
            session_id = 'neo_sepsis_sql',
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(age_days = 18, sex = 'male', weight_kg = 3.6, height_cm = 51.0),
        )
        sess_nim = eng_nim.start_session(
            session_id = 'neo_sepsis_nim',
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(age_days = 18, sex = 'male', weight_kg = 3.6, height_cm = 51.0),
        )

        # Turn 1: Phoenix Septic Shock + IV calcium gluconate -> vetoes ampicillin_plus_ceftriaxone -> selects ampicillin_plus_cefotaxime
        t1_kw = dict(
            present = ['suspected_infection', 'temp_instability', 'poor_feeding', 'neonatal_jaundice'],
            backward_facts = {'patient.neonatal_sepsis': True},
            reactive_facts = ['drug:iv_calcium_gluconate'],
            measurements = dict(map = 28.0, lactate = 5.6, platelets = 86.0, inr = 1.48, serum_creatinine = 0.5),
        )
        r1_sql = sess_sql.update(**t1_kw)
        r1_nim = sess_nim.update(**t1_kw)
        assert r1_sql['reactive']['alerts'] == r1_nim['reactive']['alerts']
        assert r1_sql['safety_backtrack']['selected_regimen'] == 'ampicillin_plus_cefotaxime'
        assert r1_nim['safety_backtrack']['selected_regimen'] == 'ampicillin_plus_cefotaxime'
        assert [v['regimen'] for v in r1_sql['safety_backtrack']['vetoed_candidates']] == ['ampicillin_plus_ceftriaxone']
        veto_alerts = set(r1_sql['safety_backtrack']['vetoed_candidates'][0]['veto_alerts'])
        assert {
            'peds_avoid:ceftriaxone:neonatal_ca_precipitate:iv_calcium',
            'peds_avoid:ceftriaxone:neonatal_kernicterus:age_lte_28d',
        } <= veto_alerts
        assert {
            'peds_alert:phoenix_sepsis:criteria_met:score_gte_2',
            'peds_alert:phoenix_septic_shock:criteria_met:cv_dysfunction',
        } <= set(r1_sql['reactive']['alerts'])
        # Zero ghost ceftriaxone alerts in committed live state
        assert not any('ceftriaxone' in a for a in r1_sql['reactive']['alerts'])

        # Turn 2: Rapid blood culture detects ESBL bla_ctx_m + aminoglycoside pan-resistance (armA) -> pivots cleanly to meropenem!
        t2_kw = dict(
            reactive_facts = ['amr_gene:bla_ctx_m', 'amr_gene:arma'],
            measurements = dict(map = 28.0, lactate = 5.6, platelets = 86.0, inr = 1.48, serum_creatinine = 0.9),
        )
        r2_sql = sess_sql.update(**t2_kw)
        r2_nim = sess_nim.update(**t2_kw)
        assert r2_sql['reactive']['alerts'] == r2_nim['reactive']['alerts']
        assert r2_sql['safety_backtrack']['selected_regimen'] == 'meropenem'
        assert r2_nim['safety_backtrack']['selected_regimen'] == 'meropenem'
        assert 'peds_alert:phoenix8_renal:aki_dysfunction:scr_gte_0_8' in r2_sql['reactive']['alerts']

        # Turn 3: Resuscitation succeeds (MAP 42, lactate 1.6, PLT 150, INR 1.1, SCr 0.4) -> TMS retracts Phoenix sepsis/shock & renal AKI!
        t3_kw = dict(measurements = dict(map = 42.0, lactate = 1.6, platelets = 150.0, inr = 1.1, serum_creatinine = 0.4))
        r3_sql = sess_sql.update(**t3_kw)
        r3_nim = sess_nim.update(**t3_kw)
        assert r3_sql['reactive']['alerts'] == r3_nim['reactive']['alerts']
        assert 'peds_alert:phoenix_septic_shock:criteria_met:cv_dysfunction' not in r3_sql['reactive']['alerts']
        assert 'peds_alert:phoenix_sepsis:criteria_met:score_gte_2' not in r3_sql['reactive']['alerts']
        assert 'peds_alert:phoenix8_renal:aki_dysfunction:scr_gte_0_8' not in r3_sql['reactive']['alerts']
    finally:
        db.close()


def test_pediatric_analgesia_schwartz_egfr_kawasaki_exception_and_sql_meta_queries():
    """
    Unified 6-year-old Pediatric Cross-Specialty Reconciliation + Kawasaki False-Positive Control + PostgreSQL SQL Audits:
      - Auto-derived Bedside Schwartz eGFR (0.413 * 112 / 1.9 = 24.35 mL/min/1.73m^2) activates FDA renal dosing
        for children without applying adult Cockcroft-Gault / CKD-EPI!
      - MYCIN analgesia ladder vetoes codeine (<12y + CPIC CYP2D6 UM), tramadol (<12y + CPIC), aspirin (Reye syndrome),
        and ibuprofen (CKD Stage 4 eGFR < 30 via Bedside Schwartz!) -> selects acetaminophen on BOTH PostgreSQL & Nim!
      - Kawasaki Disease control suppresses `peds_avoid:aspirin:reye_syndrome` (no false positive on standard-of-care ASA!).
      - PostgreSQL SQL meta-queries audit pediatric MED-RT blind spots vs KIDs List and query AAP 2017 BP reference facts.
    """
    # Verify Bedside Schwartz derivation (1-17y YES, <1y neonate NO, adult >=18y CKD-EPI/CG YES)
    dm_6yo, df_6yo = derive_patient_profile_metrics(
        dict(age_years = 6, sex = 'male', height_cm = 112.0, weight_kg = 21.0),
        current_meas = dict(serum_creatinine = 1.9),
    )
    assert dm_6yo['bedside_schwartz_egfr'] == pytest.approx(0.413 * 112.0 / 1.9, rel = 1e-4)
    assert dm_6yo['egfr'] == dm_6yo['bedside_schwartz_egfr']
    assert 'cockcroft_gault_crcl' not in dm_6yo and 'ckd_epi_egfr' not in dm_6yo
    assert df_6yo['peds_stage:middle_childhood'] == 'true'
    assert dm_6yo['age_days'] == pytest.approx(6.0 * 365.25, rel = 1e-3)
    assert dm_6yo['age_months'] == pytest.approx(72.0, rel = 1e-3)

    # Neonate (<1y) must NOT get Bedside Schwartz k=0.413
    dm_neo, df_neo = derive_patient_profile_metrics(
        dict(age_days = 18, sex = 'male', height_cm = 51.0, weight_kg = 3.6),
        current_meas = dict(serum_creatinine = 0.8),
    )
    assert 'bedside_schwartz_egfr' not in dm_neo and 'egfr' not in dm_neo
    assert df_neo['peds_stage:neonate'] == 'true'
    assert dm_neo['age_months'] == pytest.approx(18.0 / 30.4375, rel = 1e-3)

    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        peds_kb = load_peds_kb(DEFAULT_PEDS_KB_PATH)
        drugs = ['codeine', 'tramadol', 'aspirin', 'ibuprofen', 'acetaminophen', 'promethazine', 'metoclopramide', 'ondansetron', 'ceftriaxone']
        eng_sql = attach_clinical_safety(
            peds_kb,
            drug_filter = drugs,
            include_contraindications = True,
            include_ades = False,
            include_pharmacogenomics = True,
            include_organ_dosing = True,
            include_pk_ddi = False,
            include_amr = False,
            include_peds = False,
            backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')

        # 1. 6yo post-tonsillectomy + viral fever + CKD Stage 4 (SCr 1.9 -> Bedside Schwartz eGFR 24.3) + CYP2D6 UM
        case_kw = dict(
            backward_facts = {'patient.peds_analgesia': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(
                age_years = 6, sex = 'male', height_cm = 112.0, weight_kg = 21.0,
                pgx = {'CYP2D6': 'ultrarapid_metabolizer'},
            ),
            reactive_facts = ['condition:post_tonsillectomy', 'condition:viral_illness'],
            measurements = dict(serum_creatinine = 1.9),
        )
        out_sql = eng_sql.run(**case_kw)
        out_nim = eng_nim.run(**case_kw)
        assert out_sql['reactive']['alerts'] == out_nim['reactive']['alerts']
        assert out_sql['safety_backtrack']['selected_regimen'] == 'acetaminophen'
        assert out_nim['safety_backtrack']['selected_regimen'] == 'acetaminophen'
        assert [v['regimen'] for v in out_sql['safety_backtrack']['vetoed_candidates']] == [
            'codeine', 'tramadol', 'aspirin', 'ibuprofen',
        ]
        veto_map = {v['regimen']: set(v['veto_alerts']) for v in out_sql['safety_backtrack']['vetoed_candidates']}
        assert {'peds_avoid:codeine:resp_depression:age_lt_12y', 'pgx_avoid:codeine:cyp2d6:strong'} <= veto_map['codeine']
        assert {'peds_avoid:tramadol:resp_depression:age_lt_12y', 'pgx_avoid:tramadol:cyp2d6:strong'} <= veto_map['tramadol']
        assert 'peds_avoid:aspirin:reye_syndrome:viral_lt_18y' in veto_map['aspirin']
        assert 'renal_avoid:ibuprofen:crcl_lt_30_or_hd:avoid' in veto_map['ibuprofen']

        # 2. Kawasaki Disease False-Positive Control: aspirin MUST NOT trigger Reye veto when kawasaki_disease is present!
        kaw_out = check_pediatric_safety(
            'aspirin', age_years = 6,
            conditions = ['febrile_illness', 'kawasaki_disease'],
            engine = build_peds_engine(backend = db),
        )
        assert 'peds_avoid:aspirin:reye_syndrome:viral_lt_18y' not in kaw_out['alerts']
        assert kaw_out['avoid_drugs'] == []

        # 3. Unified screen_clinical_medications automatically engages pediatric safety for age < 18!
        scr_inf = screen_clinical_medications(
            ['phenergan', 'reglan'],  # brand names!
            patient_profile = dict(age_months = 9, sex = 'female', weight_kg = 8.5),
            peds_engine = build_peds_engine(backend = db),
        )
        assert scr_inf['contraindicated'] is True
        assert {'promethazine', 'metoclopramide'} <= set(scr_inf['pediatric_safety']['avoid_drugs'])

        # 4. PostgreSQL SQL Meta-Query A: AAP 2017 Flynn BP 95th percentile lookup directly in `r_kb_facts`
        bp_rows = db.adapter.fetchall(
            "SELECT DISTINCT fact_key, fact_val FROM r_kb_facts WHERE pred = 'peds_bp_p95' AND a1 = 'male' AND a2 = 'age_6' AND a3 = 'h25'"
        )
        assert bp_rows == [('peds_bp_p95:male:age_6:h25', '110/70')]

        # 5. PostgreSQL SQL Meta-Query B: Cross-KB pediatric coverage gap audit (KIDs List `peds_avoid` missing from MED-RT age CI)
        gap_sql = """
        WITH
        peds_avoid_drugs(drug) AS (
            SELECT DISTINCT split_part(alert, ':', 2)
            FROM r_alerts
            WHERE alert LIKE 'peds_avoid:%'
        ),
        medrt_age_ci(drug) AS (
            SELECT DISTINCT split_part(alert, ':', 2)
            FROM r_alerts
            WHERE alert LIKE 'contraindication:%:ci_with:infant%'
               OR alert LIKE 'contraindication:%:ci_with:child%'
        )
        SELECT drug FROM peds_avoid_drugs WHERE drug NOT IN (SELECT drug FROM medrt_age_ci) ORDER BY drug
        """
        medrt_blind_spots = {r[0] for r in db.adapter.fetchall(gap_sql)}
        assert {'ceftriaxone', 'codeine', 'tramadol', 'promethazine', 'valproic_acid', 'metoclopramide', 'loperamide', 'propofol', 'verapamil'} <= medrt_blind_spots
    finally:
        db.close()


def test_self_critique_regression_fixes_cross_kb_kawasaki_phoenix_bounds_spo2_and_30seed_cohort():
    """
    Regression tests for all 6 issues discovered during adversarial self-critique:
      1. Cross-KB Kawasaki disease aspirin override supersedes MED-RT blanket `child_preschool`/`infant` CI
         on BOTH composed ExpertEngine (Nim == PostgreSQL via TMS supersedes) AND standalone screen_clinical_medications().
      2. Strict <18y (age_months < 216) Phoenix Sepsis upper bound prevents 18.0y adults from firing pediatric sepsis.
      3. OpenFDA SPL single-ingredient purity (no multi-ingredient combo contamination on `aspirin`).
      4. JAMA 2024 Phoenix SpO2 <= 97% validity guard + raw spo2/fio2/sbp/dbp + auto vasoactive infusion detection.
      5. AAP 2017 1-12y Stage 1 HTN `min(p95, 130/80)` boundary & hypertensive crisis floor.
      6. 30-seed jittered cohort achieves 100% survival & 100% resolution on neonatal_late_onset_sepsis_shock.
    """
    # Fix 3: Single-ingredient OpenFDA SPL purity
    kb = load_peds_kb(DEFAULT_PEDS_KB_PATH)
    fda_labels = kb['provenance']['openfda_peds_labels']
    assert 'aspirin' in fda_labels and 'BUTALBITAL' not in fda_labels['aspirin']['generic_name'].upper()
    assert 'CODEINE' not in fda_labels['aspirin']['generic_name'].upper()
    for slug, meta in fda_labels.items():
        if slug not in ('sulfamethoxazole', 'trimethoprim_sulfamethoxazole'):
            assert ' AND ' not in meta['generic_name'].upper(), f'combo SPL leaked into {slug}: {meta["generic_name"]}'

    # Fix 2: Strict <18y Phoenix upper bound
    with pytest.raises(ValueError):
        phoenix_sepsis_score(age_months = 216.0, map_mmhg = 45.0, lactate = 6.0)
    adult_18 = check_pediatric_safety(
        ['codeine', 'aspirin'],
        age_years = 18.0,
        conditions = ['suspected_infection', 'viral_illness'],
        measurements = dict(map = 48.0, lactate = 6.0),
    )
    assert adult_18['avoid_drugs'] == []
    assert adult_18['phoenix_sepsis'] is False and adult_18['phoenix_septic_shock'] is False

    # Fix 4: JAMA 2024 SpO2 > 97% guard + raw sbp/dbp/spo2/fio2 + auto vasoactive infusion detection
    ph_spo2_hi = phoenix_sepsis_score(age_months = 12.0, spo2 = 99.0, fio2 = 0.50, other_respiratory_support = True)
    assert ph_spo2_hi.respiratory_score == 0  # SpO2 > 97% invalidates SpO2/FiO2
    ph_spo2_ok = phoenix_sepsis_score(age_months = 12.0, spo2 = 92.0, fio2 = 0.50, other_respiratory_support = True)
    assert ph_spo2_ok.respiratory_score == 1  # 92/0.5 = 184 < 292 with SpO2 <= 97%
    ph_bp = phoenix_sepsis_score(age_months = 6.0, sbp = 50.0, dbp = 30.0, lactate = 5.5)  # MAP = 36.67 < 39 (+1) + lac (+1)
    assert ph_bp.cardiovascular_score == 2 and ph_bp.septic_shock is True

    # Fix 5: AAP 2017 1-12y Stage 1 HTN min(p95, 130/80)
    bp_12yo_dbp80 = assess_pediatric_bp(sex = 'male', age_years = 12, sbp = 118, dbp = 80, height_percentile = 95)
    assert bp_12yo_dbp80['stage'] == 'stage_1_htn'
    bp_12yo_crisis = assess_pediatric_bp(sex = 'male', age_years = 6, sbp = 142, dbp = 85, height_percentile = 25)
    assert bp_12yo_crisis['stage'] == 'hypertensive_crisis'  # p95=110 -> +30 = 140

    # Fix 1 & Fix 4 reactive Nim == PostgreSQL parity: Kawasaki 3yo + MED-RT override & SpO2>97% + vasoactive infusion
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        # Standalone screen_clinical_medications: 3yo Kawasaki disease aspirin must NOT be vetoed by MED-RT
        scr_kaw = screen_clinical_medications(
            'aspirin',
            conditions = ['febrile_illness', 'kawasaki_disease'],
            patient_profile = dict(age_years = 3, sex = 'male', weight_kg = 15.0, height_cm = 96.0),
            peds_engine = build_peds_engine(backend = db),
        )
        assert scr_kaw['contraindicated'] is False
        assert 'contraindication:aspirin:ci_with:child_preschool' not in scr_kaw['alerts']
        assert 'contraindication:aspirin:ci_with:child_preschool' in scr_kaw['pediatric_safety']['superseded_medrt_alerts']

        # Composed ExpertEngine (MED-RT + Peds) with TMS supersedes on BOTH PostgreSQL & Nim!
        eng_sql = attach_clinical_safety(
            kb,
            drug_filter = ['aspirin'],
            include_ades = False, include_pharmacogenomics = False, include_organ_dosing = False,
            include_pk_ddi = False, include_amr = False, include_peds = False,
            backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')
        kaw_kw = dict(
            patient_profile = dict(age_years = 3, sex = 'male', weight_kg = 15.0, height_cm = 96.0),
            reactive_facts = ['drug:aspirin', 'condition:febrile_illness', 'condition:kawasaki_disease'],
        )
        ok_sql = eng_sql.run(**kaw_kw)
        ok_nim = eng_nim.run(**kaw_kw)
        assert ok_sql['reactive']['alerts'] == ok_nim['reactive']['alerts'] == []
        assert 'peds_override:aspirin:kawasaki_disease' in ok_sql['reactive']['facts']

        # Without Kawasaki disease, same 3yo febrile child STILL gets both MED-RT & Reye alerts!
        no_kaw = eng_sql.run(
            patient_profile = dict(age_years = 3, sex = 'male', weight_kg = 15.0, height_cm = 96.0),
            reactive_facts = ['drug:aspirin', 'condition:febrile_illness'],
        )
        assert {
            'contraindication:aspirin:ci_with:child_preschool',
            'peds_avoid:aspirin:reye_syndrome:viral_lt_18y',
        } <= set(no_kaw['reactive']['alerts'])

        # Reactive SpO2 > 97% guard + active epinephrine_drip vasoactive detection (Nim == PostgreSQL)
        peds_sql = build_peds_engine(backend = db)
        peds_nim = build_peds_engine(backend = 'nim')
        spo2_kw = dict(
            patient_profile = dict(age_months = 12),
            reactive_facts = ['condition:suspected_infection', 'patient_state:imv'],
            measurements = dict(spo2 = 99.0, sf_ratio = 198.0),
        )
        s_sql = peds_sql.run(**spo2_kw)
        s_nim = peds_nim.run(**spo2_kw)
        assert s_sql['reactive']['alerts'] == s_nim['reactive']['alerts'] == []

        vaso_kw = dict(
            patient_profile = dict(age_months = 12),
            reactive_facts = ['condition:suspected_infection', 'active_intervention:epinephrine_drip'],
            measurements = dict(lactate = 5.5),
        )
        v_sql = peds_sql.run(**vaso_kw)
        v_nim = peds_nim.run(**vaso_kw)
        assert v_sql['reactive']['alerts'] == v_nim['reactive']['alerts']
        assert 'peds_alert:phoenix_septic_shock:criteria_met:cv_dysfunction' in v_sql['reactive']['alerts']
    finally:
        db.close()

    # Fix 6: 30-seed jittered cohort on neonatal_late_onset_sepsis_shock = 100% survival & 100% resolution!
    bundle = build_neonatal_late_onset_sepsis_shock_bundle()
    coh30 = evaluate_policy_cohort(
        bundle.scenario, bundle.guideline_policy,
        seeds = range(30),
        expert_engine = bundle.build_sim(with_expert = True).expert_engine,
    )
    assert coh30['survival_rate'] == 1.0 and coh30['resolution_rate'] == 1.0 and coh30['lethal_harm_rate'] == 0.0


def test_caveat_fixes_preterm_fenton_ga_creatinine_obesity_dosing_and_multivisit_bp():
    """
    Verifies all 3 clinical caveat resolutions across Nim & PostgreSQL:
      1. Preterm neonates (<37w GA): Fenton 2013 LMS (22-50w PMA) with SGA/LGA flags, AAP corrected-age WHO 2006
         transition (>50w PMA up to 24m), birth GA vs maternal pregnancy disambiguation, and GA-stratified
         preterm neonatal creatinine thresholds (avoiding false-positive AKI on physiologic preterm SCr) +
         preterm <34w gentamicin extended-interval caution.
      2. Pediatric obesity dosing scalars (PPAG consensus): CDC 50th-pct BMI IBW & AdjBW for obese children
         (gentamicin -> AdjBW, acyclovir/morphine/acetaminophen -> IBW, vancomycin -> TBW w/ adult cap),
         while non-obese children use TBW across all 20 formulary drugs.
      3. AAP 2017 multi-visit BP confirmation: provisional single-visit vs confirmed 3-visit Stage 1 (+ABPM)
         vs symptomatic/TOD immediate Stage 2 vs hypertensive crisis.
    """
    kb = load_peds_kb(DEFAULT_PEDS_KB_PATH)
    assert kb['provenance']['stats']['fenton_preterm_lms_points'] == 1130
    assert kb['provenance']['stats']['weight_dosing_drugs'] >= 20
    assert audit_expert_kb(kb).ok

    # 1a. Preterm Fenton 2013 growth (<37w GA, PMA <= 50w) — 28w0d male at day 7 (29w0d PMA): 820g -> SGA (<10th), 1200g -> AGA, 1650g -> LGA (>90th)
    g_pt = assess_pediatric_growth(
        sex = 'male', age_days = 7, gestational_age_weeks = 28.0,
        weight_kg = 0.82, height_cm = 34.0, head_circumference_cm = 25.5,
    )
    assert g_pt['standard'] == 'Fenton_2013_Preterm'
    assert g_pt['postmenstrual_age_weeks'] == pytest.approx(29.0, abs = 0.05)
    assert g_pt['age_correction_applied'] is True
    assert g_pt['metrics']['weight_for_pma']['percentile'] < 10.0
    assert {'preterm_infant', 'sga'} <= set(g_pt['flags'])

    g_pt_aga = assess_pediatric_growth(sex = 'male', age_days = 7, gestational_age_weeks = 28.0, weight_kg = 1.20)
    assert g_pt_aga['flags'] == ['preterm_infant']
    g_pt_lga = assess_pediatric_growth(sex = 'male', age_days = 7, gestational_age_weeks = 28.0, weight_kg = 1.65)
    assert {'preterm_infant', 'lga'} <= set(g_pt_lga['flags'])

    # 1b. Preterm >50w PMA (<24m chronological) -> WHO 2006 using AAP corrected age (28w GA at 6mo chrono -> ~3.2mo corrected)
    g_corr = assess_pediatric_growth(
        sex = 'female', age_months = 6.0, gestational_age_weeks = 28.0,
        weight_kg = 5.9, height_cm = 60.0,
    )
    assert g_corr['standard'] == 'WHO_2006'
    assert g_corr['age_correction_applied'] is True
    assert g_corr['chronological_age_months'] == pytest.approx(6.0, abs = 0.05)
    assert 3.0 <= g_corr['corrected_age_months'] <= 3.5
    assert g_corr['flags'] == []  # normal for corrected age (~3.2m), NOT falsely flagged underweight!

    # 1c. Birth GA disambiguation (NEVER mark a preterm newborn as maternal pregnant!) & GA-stratified preterm AKI
    dm_pt, df_pt = derive_patient_profile_metrics(
        dict(age_days = 5, gestational_age_weeks = 26.0, sex = 'male', weight_kg = 0.85),
        current_meas = dict(serum_creatinine = 1.0),
    )
    assert 'patient_state:pregnant' not in df_pt and 'trimester' not in dm_pt
    assert df_pt['peds_stage:preterm'] == 'true' and df_pt['peds_preterm:extremely_preterm'] == 'true'
    assert dm_pt['birth_gestational_age_weeks'] == pytest.approx(26.0)
    assert dm_pt['postmenstrual_age_weeks'] == pytest.approx(26.0 + 5.0 / 7.0, rel = 1e-3)

    # Maternal pregnancy unchanged for adult female
    dm_mat, df_mat = derive_patient_profile_metrics(
        dict(age_years = 29, gestational_age_weeks = 32.0, sex = 'female'),
        current_meas = {},
    )
    assert df_mat['patient_state:pregnant'] == 'true' and dm_mat['trimester'] == 3.0
    assert 'peds_stage:preterm' not in df_mat

    # Reactive GA-stratified preterm AKI + gentamicin <34w extended interval (Nim == PostgreSQL parity)
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        peds_sql = build_peds_engine(backend = db)
        peds_nim = build_peds_engine(backend = 'nim')

        # 26w extremely preterm with physiologic SCr=1.0 -> NO AKI alert! (Term <1m >= 0.8 suppressed!)
        pt_norm_kw = dict(
            patient_profile = dict(age_days = 5, birth_gestational_age_weeks = 26.0, sex = 'male', weight_kg = 0.85),
            reactive_facts = ['drug:gentamicin'],
            measurements = dict(serum_creatinine = 1.0),
        )
        rn_sql = peds_sql.run(**pt_norm_kw)
        rn_nim = peds_nim.run(**pt_norm_kw)
        assert rn_sql['reactive']['alerts'] == rn_nim['reactive']['alerts']
        assert not any('aki_dysfunction' in a for a in rn_sql['reactive']['alerts'])
        assert 'peds_caution:gentamicin:preterm_extended_interval:ga_lt_34w' in rn_sql['reactive']['alerts']

        # Same 26w neonate with SCr=1.6 (>=1.5 threshold) -> fires preterm_renal AKI!
        pt_aki_kw = dict(
            patient_profile = dict(age_days = 5, birth_gestational_age_weeks = 26.0, sex = 'male', weight_kg = 0.85),
            measurements = dict(serum_creatinine = 1.6),
        )
        ra_sql = peds_sql.run(**pt_aki_kw)
        ra_nim = peds_nim.run(**pt_aki_kw)
        assert ra_sql['reactive']['alerts'] == ra_nim['reactive']['alerts']
        assert 'peds_alert:preterm_renal:aki_dysfunction:extremely_preterm_lt_28w_scr_gte_1_5' in ra_sql['reactive']['alerts']
    finally:
        db.close()

    # 2. Pediatric obesity dosing scalars (PPAG consensus: obese 10yo boy 70kg, 140cm -> IBW ~32.6kg, AdjBW ~47.6kg)
    ob_kw = dict(age_years = 10, height_cm = 140.0, sex = 'male')
    d_gent = compute_pediatric_weight_dose('gentamicin', 70.0, **ob_kw)
    assert d_gent['is_obese'] is True and d_gent['dosing_weight_basis'] == 'adj_bw'
    assert 44.0 <= d_gent['dosing_weight_kg'] <= 52.0  # AdjBW << 70kg TBW!
    assert d_gent['single_dose_mg_range'][1] < 260.0   # Prevents 350mg TBW overdose!

    d_acyc = compute_pediatric_weight_dose('acyclovir', 70.0, **ob_kw)
    assert d_acyc['is_obese'] is True and d_acyc['dosing_weight_basis'] == 'ibw'
    assert 30.0 <= d_acyc['dosing_weight_kg'] <= 36.0  # IBW prevents crystal nephropathy!

    d_morph = compute_pediatric_weight_dose('morphine', 70.0, **ob_kw)
    assert d_morph['dosing_weight_basis'] == 'ibw'
    assert d_morph['single_dose_mg_range'][1] <= 3.6    # IBW prevents opioid respiratory depression!

    d_vanc = compute_pediatric_weight_dose('vancomycin', 70.0, **ob_kw)
    assert d_vanc['dosing_weight_basis'] == 'tbw' and d_vanc['dosing_weight_kg'] == 70.0
    assert d_vanc['single_dose_mg_range'] == [1050.0, 1050.0]

    # Non-obese 10yo boy (32kg, 140cm) -> TBW for all drugs
    d_gent_lean = compute_pediatric_weight_dose('gentamicin', 32.0, **ob_kw)
    assert d_gent_lean['is_obese'] is False and d_gent_lean['dosing_weight_basis'] == 'tbw'
    assert d_gent_lean['dosing_weight_kg'] == 32.0

    # 3. AAP 2017 multi-visit BP confirmation & clinical action logic
    bp_v1 = assess_pediatric_bp(sex = 'male', age_years = 6, sbp = 114, dbp = 74, height_cm = 112.0)
    assert bp_v1['single_visit_stage'] == 'stage_1_htn'
    assert bp_v1['visits_evaluated'] == 1
    assert bp_v1['confirmed_diagnosis'] == 'provisional_stage_1_htn_pending_3_visit_confirmation'
    assert bp_v1['abpm_recommended'] is False

    bp_v3 = assess_pediatric_bp(
        sex = 'male', age_years = 6, sbp = 114, dbp = 74, height_cm = 112.0,
        prior_readings = [(112, 72), (115, 73)],
    )
    assert bp_v3['visits_evaluated'] == 3
    assert bp_v3['confirmed_diagnosis'] == 'confirmed_stage_1_htn'
    assert bp_v3['abpm_recommended'] is True

    bp_s2_asym = assess_pediatric_bp(sex = 'male', age_years = 6, sbp = 124, dbp = 82, height_cm = 112.0)
    assert bp_s2_asym['confirmed_diagnosis'] == 'provisional_stage_2_htn_pending_1wk_confirmation'
    bp_s2_symp = assess_pediatric_bp(
        sex = 'male', age_years = 6, sbp = 124, dbp = 82, height_cm = 112.0, symptomatic = True,
    )
    assert bp_s2_symp['confirmed_diagnosis'] == 'confirmed_stage_2_htn_immediate'
    bp_crisis = assess_pediatric_bp(sex = 'male', age_years = 6, sbp = 144, dbp = 88, height_cm = 112.0)
    assert bp_crisis['confirmed_diagnosis'] == 'confirmed_hypertensive_crisis'


