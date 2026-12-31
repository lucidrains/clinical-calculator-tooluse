import pytest

from clinical_calculator_tooluse.calculators import (
    AlvaradoRisk,
    BISAPRisk,
    DILIPattern,
    GBSRisk,
    HBISeverity,
    LilleResponse,
    MaddreySeverity,
    MELD3Tier,
    RockallRisk,
    SAAGClassification,
    alvarado_score,
    bisap_score,
    glasgow_blatchford,
    harvey_bradshaw_index,
    lille_model,
    maddrey_df,
    meld_3_0,
    r_factor_dili,
    rockall_score,
    saag,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.gastro_kb import (
    DEFAULT_GASTRO_KB_PATH,
    build_gastro_engine,
    check_gastro_safety,
    load_gastro_kb,
)


def test_gastro_kb_provenance_and_audit():
    assert DEFAULT_GASTRO_KB_PATH.exists()
    kb = load_gastro_kb()
    stats = kb['provenance']['stats']
    assert stats['dilirank2_total'] >= 1300
    assert stats['dilirank2_most'] >= 200
    assert stats['dilist_total'] >= 1200
    assert stats['dilist_positive'] >= 700
    assert stats['unitox_liver_total'] >= 1500
    assert stats['onsides_gi_edges'] >= 40
    assert stats['onsides_gi_bw'] >= 10
    assert stats['doid_terms'] >= 850
    assert stats['doid_isa_edges'] >= 850

    fact_keys = {f['key'] for f in kb['reactive']['facts']}
    assert 'dilirank2:isoniazid:most' in fact_keys or 'dilirank2:acetaminophen:most' in fact_keys
    assert 'dilist:acetaminophen:positive' in fact_keys
    assert 'onsides_gi:clindamycin:severe_colitis:bw' in fact_keys

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_gastro_calculators_accuracy_and_units():
    # 1. MELD 3.0 (Kim et al., Gastroenterology 2021; OPTN 2023) + SI unit parity + dialysis cap
    m3 = meld_3_0(bilirubin = 4.0, inr = 1.8, serum_creatinine = 1.6, sodium = 130.0, albumin = 2.8, sex = 'female')
    assert m3.meld_3_0_raw == pytest.approx(28.33, abs = 0.05)
    assert m3.score == 28
    assert m3.classification == MELD3Tier.HIGH
    # SI parity: 4.0 mg/dL bili = 68.4 umol/L, 1.6 mg/dL Cr = 141.44 umol/L, 2.8 g/dL alb = 28 g/L
    m3_si = meld_3_0(
        bilirubin = 4.0 * 17.104, inr = 1.8, serum_creatinine = 1.6 * 88.4,
        sodium = 130.0, albumin = 28.0, sex = 'female',
        bilirubin_unit = 'umol/L', serum_creatinine_unit = 'umol/L', albumin_unit = 'g/L',
    )
    assert m3_si.score == m3.score
    m3_dial = meld_3_0(bilirubin = 5.0, inr = 2.2, serum_creatinine = 1.2, sodium = 128.0, albumin = 2.5, sex = 'male', dialysis_twice_past_week = True)
    assert m3_dial.score >= 30

    # 2. Glasgow-Blatchford Bleeding Score (outpatient vs high-risk)
    gbs_low = glasgow_blatchford(bun = 14.0, hemoglobin = 14.2, sbp = 122, heart_rate = 78, sex = 'male')
    assert gbs_low.score == 0 and gbs_low.classification == GBSRisk.VERY_LOW_OUTPATIENT
    gbs_hi = glasgow_blatchford(
        bun = 35.0, hemoglobin = 8.4, sbp = 88, heart_rate = 114, sex = 'male',
        melena = True, syncope = True, hepatic_disease = True,
    )
    assert gbs_hi.score == 19 and gbs_hi.classification == GBSRisk.HIGH_RISK

    # 3. Rockall Score (pre- and post-endoscopy)
    rk_pre = rockall_score(age = 68, sbp = 92, heart_rate = 112, comorbidity = 'cardiac_or_major')
    assert rk_pre.clinical_pre_endoscopy_score == 5 and rk_pre.full_post_endoscopy_score is None
    rk_full = rockall_score(
        age = 68, sbp = 92, heart_rate = 112, comorbidity = 'cardiac_or_major',
        endoscopic_diagnosis = 'all_other', stigmata_recent_hemorrhage = 'visible_vessel',
    )
    assert rk_full.full_post_endoscopy_score == 8 and rk_full.classification == RockallRisk.HIGH

    # 4. BISAP Acute Pancreatitis
    bi = bisap_score(bun = 32.0, impaired_mental_status = True, sirs_criteria_gte_2 = True, age = 66, pleural_effusion = False)
    assert bi.score == 4 and bi.classification == BISAPRisk.HIGH

    # 5. Maddrey DF & Lille Model (Alcoholic Hepatitis)
    mdf = maddrey_df(pt_seconds = 20.0, pt_control_seconds = 12.0, bilirubin = 10.0)
    assert mdf.score == pytest.approx(46.8, abs = 0.05) and mdf.classification == MaddreySeverity.SEVERE
    # Steroid non-responder (rising bilirubin day 0 -> day 7, renal insufficiency)
    lille_nr = lille_model(age = 55, albumin_day0 = 2.6, bilirubin_day0 = 15.0, bilirubin_day7 = 16.5, pt_seconds = 22.0, serum_creatinine = 1.8)
    assert lille_nr.score >= 0.45 and lille_nr.classification == LilleResponse.NON_RESPONDER
    # Steroid responder (sharp bilirubin drop day 0 -> day 7, normal Cr)
    lille_r = lille_model(age = 38, albumin_day0 = 3.4, bilirubin_day0 = 14.0, bilirubin_day7 = 4.0, pt_seconds = 15.0, serum_creatinine = 0.8)
    assert lille_r.score < 0.45 and lille_r.classification in (LilleResponse.COMPLETE_RESPONDER, LilleResponse.PARTIAL_RESPONDER)

    # 6. DILI R-Factor, SAAG, Alvarado, Harvey-Bradshaw
    assert r_factor_dili(alt = 600, alp = 150).classification == DILIPattern.HEPATOCELLULAR
    assert r_factor_dili(alt = 80, alp = 480).classification == DILIPattern.CHOLESTATIC
    assert r_factor_dili(alt = 240, alp = 240).classification == DILIPattern.MIXED
    assert saag(serum_albumin = 3.4, ascitic_albumin = 1.2, ascitic_total_protein_g_dl = 1.4).classification == SAAGClassification.PORTAL_HTN_CIRRHOSIS
    assert saag(serum_albumin = 3.6, ascitic_albumin = 2.8).classification == SAAGClassification.NON_PORTAL
    assert alvarado_score(
        migratory_rlq_pain = True, anorexia = True, nausea_or_vomiting = True,
        rlq_tenderness = True, rebound_tenderness = True, fever_gt_37_3 = True, leukocytosis_wbc_gt_10 = True,
    ).score == 9
    assert alvarado_score(rlq_tenderness = True, leukocytosis_wbc_gt_10 = True).classification == AlvaradoRisk.UNLIKELY
    assert harvey_bradshaw_index(general_wellbeing = 3, abdominal_pain = 2, liquid_stools_per_day = 8, abdominal_mass = 2, complications_count = 2).classification == HBISeverity.SEVERE


def test_gastro_meld3_ugib_dili_bisap_doid_and_tms_nim_postgres_parity():
    eng_nim = build_gastro_engine(backend = 'nim')
    eng_sql = build_gastro_engine(backend = 'postgresql')
    try:
        # 1. Exact declarative MELD 3.0 + Hy's Law DILI R-Factor + DILIrank2/UniTox culprit attribution + SAAG
        prof = dict(age_years = 58, sex = 'female')
        meas = dict(
            bilirubin = 4.0, inr = 1.8, serum_creatinine = 1.6, sodium = 130.0, albumin = 2.8,
            alt = 480.0, alt_uln = 40.0, alp = 140.0, alp_uln = 120.0,
            ascitic_albumin = 1.1,
        )
        rf = ['home_med:augmentin', 'home_med:atorvastatin', 'drug:ketorolac', 'condition:cirrhosis']
        rn = eng_nim.run(patient_profile = prof, measurements = meas, reactive_facts = rf)['reactive']
        rs = eng_sql.run(patient_profile = prof, measurements = meas, reactive_facts = rf)['reactive']
        assert rs == rn
        expected_m3 = meld_3_0(4.0, 1.8, 1.6, 130.0, 2.8, 'female').meld_3_0_raw
        assert rn['derived_measurements']['meld3_score'] == pytest.approx(expected_m3, abs = 0.05)
        assert rn['derived_measurements']['dili_r_factor'] == pytest.approx((480.0 / 40.0) / (140.0 / 120.0), abs = 0.05)
        assert rn['derived_measurements']['saag_g_dl'] == pytest.approx(1.7, abs = 0.05)
        assert rn['outputs']['dili_pattern']['value'] == 'hepatocellular'
        assert rn['outputs']['dili_hys_law']['value'] == 'positive_high_alf_mortality'
        assert rn['outputs']['ascites_etiology']['value'] == 'portal_hypertension'
        assert {
            'gastro_alert:meld3:high_20_29:urgent_transplant_and_complication_surveillance',
            'gastro_alert:dili:hys_law_positive:stop_culprit_urgent_hepatology',
            'gastro_avoid:ketorolac:gi_hemorrhage_perforation_and_hrs:active_gib_pud_or_cirrhosis',
            'gastro_avoid:atorvastatin:severe_hepatotoxicity_and_rhabdomyolysis:child_pugh_c_or_acute_liver_failure',
        } <= set(rn['alerts'])
        assert any(a.startswith('gastro_suspect_dili_culprit:') for a in rn['alerts'])

        # 2. Longitudinal TMS: UGIB GBS >= 7 + OnSIDES GI bleed boxed warning culprit (diclofenac) + clean retraction
        sess_n = eng_nim.start_session(patient_profile = dict(age_years = 66, sex = 'male'))
        sess_s = eng_sql.start_session(patient_profile = dict(age_years = 66, sex = 'male'))
        t1 = dict(
            reactive_facts = ['condition:upper_gi_bleed', 'gbs_flag:melena', 'gbs_flag:syncope', 'home_med:voltaren', 'drug:apixaban'],
            measurements = dict(bun = 35.0, hemoglobin = 8.4, sbp = 88.0, heart_rate = 114.0),
        )
        o1_n, o1_s = sess_n.update(**t1)['reactive'], sess_s.update(**t1)['reactive']
        assert o1_s == o1_n
        assert o1_n['derived_measurements']['gbs_score'] == pytest.approx(17.0)
        assert {
            'gastro_alert:ugib:gbs_gte_7:high_risk_emergent_resuscitation_and_egd',
            'gastro_avoid:apixaban:fatal_gi_hemorrhage:active_gi_bleeding',
            'gastro_avoid:diclofenac:gi_hemorrhage_perforation_and_hrs:active_gib_pud_or_cirrhosis',
            'gastro_suspect_gib_culprit:diclofenac:fda_boxed_warning_gi_bleed',
        } <= set(o1_n['alerts'])

        t2 = dict(
            retract_reactive_facts = ['condition:upper_gi_bleed', 'gbs_flag:melena', 'gbs_flag:syncope', 'home_med:voltaren', 'drug:apixaban'],
            measurements = dict(bun = 14.0, hemoglobin = 13.5, sbp = 122.0, heart_rate = 76.0),
        )
        o2_n, o2_s = sess_n.update(**t2)['reactive'], sess_s.update(**t2)['reactive']
        assert o2_s == o2_n
        assert o2_n['derived_measurements']['gbs_score'] == pytest.approx(0.0)
        assert o2_n['alerts'] == []

        # 3. Direct PostgreSQL cross-dataset SQL analytics: FDA DILIrank 2.0 vMOST ∩ FDA DILIst positive ∩ UniTox Liver most!
        kb_id = eng_sql.rdbms.reactive_kb_id(eng_sql.reactive._handle)
        triple_dili = eng_sql.rdbms.adapter.fetchall(
            "SELECT r.a1 AS drug, r.fact_val AS severity "
            "FROM r_kb_facts r "
            "JOIN r_kb_facts s ON s.kb_id = r.kb_id AND s.pred = 'dilist' AND s.a1 = r.a1 AND s.a2 = 'positive' "
            "JOIN r_kb_facts u ON u.kb_id = r.kb_id AND u.pred = 'unitox_liver' AND u.a1 = r.a1 AND u.a2 = 'most' "
            "WHERE r.kb_id = ? AND r.pred = 'dilirank2' AND r.a2 = 'most' "
            "ORDER BY r.a1",
            (kb_id,),
        )
        drugs = {row[0] for row in triple_dili}
        assert len(drugs) >= 80
        assert {'acetaminophen', 'isoniazid', 'amiodarone'} & drugs
    finally:
        eng_sql.rdbms.close()


def test_gastro_mycin_backtracking_and_differential_nim_postgres_parity():
    eng_nim = build_gastro_engine(backend = 'nim')
    eng_sql = build_gastro_engine(backend = 'postgresql')
    try:
        # 1. GERD PPI on clopidogrel: vetoes omeprazole + esomeprazole -> pantoprazole
        ppi_kw = dict(
            backward_facts = {'patient.gerd_ppi_on_clopidogrel': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['home_med:plavix'],
        )
        pn, ps = eng_nim.run(**ppi_kw), eng_sql.run(**ppi_kw)
        assert pn['safety_backtrack']['selected_regimen'] == 'pantoprazole'
        assert ps['safety_backtrack']['selected_regimen'] == 'pantoprazole'
        assert [v['regimen'] for v in pn['safety_backtrack']['vetoed_candidates']] == ['omeprazole', 'esomeprazole']

        # 2. Cirrhosis + Hepatic Encephalopathy analgesia: vetoes ibuprofen + morphine -> acetaminophen_low_dose
        analg_kw = dict(
            backward_facts = {'patient.cirrhosis_analgesia': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:cirrhosis', 'condition:hepatic_encephalopathy'],
        )
        an, as_ = eng_nim.run(**analg_kw), eng_sql.run(**analg_kw)
        assert an['safety_backtrack']['selected_regimen'] == 'acetaminophen_low_dose'
        assert as_['safety_backtrack']['selected_regimen'] == 'acetaminophen_low_dose'
        assert [v['regimen'] for v in an['safety_backtrack']['vetoed_candidates']] == ['ibuprofen', 'morphine']

        # 3. Variceal bleed prophylaxis with SBP + Na 126 (Baveno VII window closed): vetoes carvedilol + propranolol -> EVL!
        var_kw = dict(
            backward_facts = {'patient.variceal_prophylaxis': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:spontaneous_bacterial_peritonitis'],
            measurements = dict(sodium = 126.0),
        )
        vn, vs = eng_nim.run(**var_kw), eng_sql.run(**var_kw)
        assert vn['safety_backtrack']['selected_regimen'] == 'evl_endoscopic_band_ligation'
        assert vs['safety_backtrack']['selected_regimen'] == 'evl_endoscopic_band_ligation'
        assert [v['regimen'] for v in vn['safety_backtrack']['vetoed_candidates']] == ['carvedilol', 'propranolol']

        # 4. C. difficile colitis diarrhea: vetoes loperamide -> fidaxomicin
        cd_kw = dict(
            backward_facts = {'patient.acute_colitis_diarrhea_tx': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:clostridioides_difficile_colitis'],
        )
        cn, cs = eng_nim.run(**cd_kw), eng_sql.run(**cd_kw)
        assert cn['safety_backtrack']['selected_regimen'] == 'fidaxomicin'
        assert cs['safety_backtrack']['selected_regimen'] == 'fidaxomicin'

        # 5. INTERNIST-1 Gastro differential + Badalov Class Ia pancreatitis check
        pan = check_gastro_safety(
            drugs = ['depakote', 'viberzi'],
            conditions = ['acute_pancreatitis', 'prior_cholecystectomy'],
            present = ['epigastric_pain_radiating_back', 'lipase_gte_3x_uln', 'gallstones_or_heavy_alcohol'],
            engine = eng_nim,
        )
        assert pan['contraindicated'] is True
        assert any('valproic_acid' in a for a in pan['avoid_alerts'])
        assert any('eluxadoline' in a for a in pan['avoid_alerts'])
        assert pan['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'acute_pancreatitis'
    finally:
        eng_sql.rdbms.close()


def test_gastro_clinical_emergency_cases_doid_closure_and_hbv_tms():
    eng_nim = build_gastro_engine(backend = 'nim')
    eng_sql = build_gastro_engine(backend = 'postgresql')
    try:
        # Case A: Alcoholic pancreatitis (DOID closure -> pancreatitis) with BISAP=4 severe acute pancreatitis,
        #         OnSIDES valproate pancreatitis Boxed Warning culprit, Badalov Class Ia azathioprine, and post-cholecystectomy Viberzi!
        pan_kw = dict(
            patient_profile = dict(age_years = 68, sex = 'male'),
            measurements = dict(bun = 34.0, gcs = 14.0),
            reactive_facts = [
                'condition:alcoholic_pancreatitis', 'condition:prior_cholecystectomy',
                'bisap_flag:sirs_gte_2', 'bisap_flag:pleural_effusion',
                'home_med:valproate', 'drug:imuran', 'drug:viberzi',
            ],
        )
        pn, ps = eng_nim.run(**pan_kw)['reactive'], eng_sql.run(**pan_kw)['reactive']
        assert ps == pn
        assert 'gastro_cond:pancreatitis' in pn['facts']
        assert pn['derived_measurements']['bisap_score'] == pytest.approx(5.0)
        assert {
            'gastro_alert:bisap:score_gte_3:severe_pancreatitis_icu_evaluation',
            'gastro_avoid:valproate:drug_induced_acute_pancreatitis:active_or_recurrent_pancreatitis',
            'gastro_avoid:azathioprine:drug_induced_acute_pancreatitis:active_or_recurrent_pancreatitis',
            'gastro_avoid:eluxadoline:sphincter_of_oddi_spasm_and_acute_pancreatitis:absent_gallbladder_alcohol_or_pancreatitis_history',
            'gastro_suspect_pancreatitis_culprit:valproate:fda_boxed_warning_pancreatitis',
        } <= set(pn['alerts'])

        # Case B: Alcoholic liver cirrhosis (DOID closure -> liver_cirrhosis -> liver_disease) + Severe Alcoholic Hepatitis (mDF=46.8)
        #         + Methotrexate / high-dose APAP / NSAID vetoes + HBsAg+ rituximab HBV reactivation caution + entecavir TMS clearance!
        sess_n = eng_nim.start_session(patient_profile = dict(age_years = 54, sex = 'male'))
        sess_s = eng_sql.start_session(patient_profile = dict(age_years = 54, sex = 'male'))
        hbv_t1 = dict(
            reactive_facts = [
                'condition:alcoholic_liver_cirrhosis', 'gastro_state:hbsag_positive',
                'drug:methotrexate', 'drug:tylenol_4g', 'drug:rituxan',
            ],
            measurements = dict(pt_seconds = 20.0, pt_control_seconds = 12.0, bilirubin = 10.0),
        )
        b1_n, b1_s = sess_n.update(**hbv_t1)['reactive'], sess_s.update(**hbv_t1)['reactive']
        assert b1_s == b1_n
        assert {'gastro_cond:liver_cirrhosis', 'gastro_cond:liver_disease'} <= set(b1_n['facts'])
        assert b1_n['derived_measurements']['maddrey_df'] == pytest.approx(46.8, abs = 0.05)
        assert {
            'gastro_alert:maddrey_df:gte_32:severe_alcoholic_hepatitis_steroid_eval',
            'gastro_avoid:methotrexate:progressive_hepatic_fibrosis_and_liver_failure:cirrhosis_chronic_hepatitis_or_alcoholism',
            'gastro_caution:rituximab:fulminant_hbv_reactivation:hbsag_or_anti_hbc_positive_without_antiviral',
        } <= set(b1_n['alerts'])
        # Start entecavir HBV prophylaxis -> rituximab HBV reactivation caution cleanly retracts via TMS!
        b2_n = sess_n.update(reactive_facts = ['gastro_state:hbv_antiviral_prophylaxis'])['reactive']
        b2_s = sess_s.update(reactive_facts = ['gastro_state:hbv_antiviral_prophylaxis'])['reactive']
        assert b2_s == b2_n
        assert not any('hbv_reactivation' in a for a in b2_n['alerts'])

        # Case C: Broad GI/Hepatology Emergency INTERNIST-1 Differential Suite (6 critical emergencies)
        cases = [
            ('acute_cholangitis', ['ruq_pain_fever_jaundice', 'biliary_ductal_dilation', 'hypotension_or_altered_mental']),
            ('spontaneous_bacterial_peritonitis', ['cirrhosis_ascites_abdominal_pain', 'ascitic_pmn_gte_250', 'saag_gte_1_1']),
            ('acute_liver_failure_dili', ['acute_coagulopathy_inr_gte_1_5', 'hepatic_encephalopathy_asterixis', 'hepatotoxin_or_apap_exposure']),
            ('acute_severe_ulcerative_colitis', ['bloody_diarrhea_gte_6_day', 'systemic_toxicity_tachy_fever_crp', 'known_ulcerative_colitis']),
            ('acute_mesenteric_ischemia', ['pain_out_of_proportion_to_exam', 'afib_or_vascular_embolic_risk', 'lactic_acidosis_cta_sma_occlusion']),
            ('variceal_upper_gi_hemorrhage', ['hematemesis_or_melena', 'portal_hypertension_stigmata', 'hypotension_or_altered_mental']),
        ]
        for expected_dx, findings in cases:
            out_n = eng_nim.run(present = findings)['hypotheses']
            out_s = eng_sql.run(present = findings)['hypotheses']
            assert out_n['concluded_hypotheses'][0]['hypothesis_id'] == expected_dx
            assert out_s['concluded_hypotheses'][0]['hypothesis_id'] == expected_dx
    finally:
        eng_sql.rdbms.close()
