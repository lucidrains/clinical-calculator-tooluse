import pytest

from clinical_calculator_tooluse.calculators import (
    AREDSRiskTier,
    HCQToxicityRisk,
    OHTSRiskTier,
    OSDISeverity,
    OTSCategory,
    RoperHallGrade,
    WHOVisualImpairment,
    areds_amd_score,
    hydroxychloroquine_toxicity_risk,
    ocular_trauma_score,
    ohts_poag_risk,
    osdi_score,
    roper_hall_chemical_burn,
    visual_acuity_convert,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.ophthy_kb import (
    DEFAULT_OPHTHY_KB_PATH,
    build_ophthy_engine,
    check_ophthy_safety,
    load_ophthy_kb,
)


def test_ophthy_kb_provenance_and_audit():
    assert DEFAULT_OPHTHY_KB_PATH.exists()
    kb = load_ophthy_kb()
    stats = kb['provenance']['stats']
    assert stats['doid_terms'] >= 800
    assert stats['doid_isa_edges'] >= 800
    assert stats['ocdo_terms'] >= 600
    assert stats['ocdo_isa_edges'] >= 550
    assert stats['eyeg2p_records'] >= 700
    assert stats['eyeg2p_genes'] >= 600
    assert stats['onsides_ocular_edges'] >= 60
    assert stats['ophthalmic_ndc_ingredients'] >= 120

    fact_keys = {f['key'] for f in kb['reactive']['facts']}
    assert 'onsides_ocular:vigabatrin:retinopathy_or_maculopathy:bw' in fact_keys
    assert any(k.startswith('eyeg2p_gene:rpe65:') for k in fact_keys)
    assert any(k.startswith('eyeg2p_gene:abca4:') for k in fact_keys)
    assert 'ophthy_fda_formulation:latanoprost:ophthalmic' in fact_keys

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_ophthy_calculators_accuracy():
    # 1. Visual Acuity Converter & WHO ICD-11 grading
    va_20 = visual_acuity_convert(snellen_20_denominator = 20)
    assert va_20.logmar == pytest.approx(0.0, abs = 1e-3)
    assert va_20.etdrs_letters == 85 and va_20.classification == WHOVisualImpairment.NORMAL
    va_200 = visual_acuity_convert(snellen_20_denominator = 200)
    assert va_200.logmar == pytest.approx(1.0, abs = 1e-3)
    assert va_200.etdrs_letters == 35 and va_200.classification == WHOVisualImpairment.SEVERE
    va_etdrs = visual_acuity_convert(etdrs_letters = 35)
    assert va_etdrs.snellen_20 == '20/200'
    va_blind = visual_acuity_convert(snellen_6_denominator = 150)
    assert va_blind.classification == WHOVisualImpairment.BLINDNESS

    # 2. Ocular Trauma Score (Kuhn 2002)
    ots1 = ocular_trauma_score('lp_hm', globe_rupture = True, retinal_detachment = True, rapd = True)
    assert ots1.score == 26 and ots1.ots_category == 1 and ots1.classification == OTSCategory.CAT_1
    ots5 = ocular_trauma_score('gte_20_40')
    assert ots5.score == 100 and ots5.ots_category == 5 and ots5.classification == OTSCategory.CAT_5

    # 3. AAO 2016 Hydroxychloroquine Retinal Toxicity Dosing
    hcq_hi = hydroxychloroquine_toxicity_risk(daily_dose_mg = 400, weight_kg = 60, duration_years = 7, egfr = 52)
    assert hcq_hi.daily_mg_per_kg == pytest.approx(6.67, abs = 0.01)
    assert hcq_hi.max_safe_daily_mg == pytest.approx(300.0)
    assert hcq_hi.classification == HCQToxicityRisk.HIGH_RISK
    hcq_ok = hydroxychloroquine_toxicity_risk(daily_dose_mg = 300, weight_kg = 70, duration_years = 2, egfr = 85)
    assert hcq_ok.daily_mg_per_kg == pytest.approx(4.29, abs = 0.01)
    assert hcq_ok.classification == HCQToxicityRisk.STANDARD

    # 4. OHTS-EGPS 5-Year POAG Risk (Gordon 2007)
    ohts_lo = ohts_poag_risk(age = 42, iop_mmhg = 21.0, cct_um = 610, vertical_cup_disc_ratio = 0.2, psd_db = 1.5)
    assert ohts_lo.score == 0 and ohts_lo.classification == OHTSRiskTier.LOW
    ohts_hi = ohts_poag_risk(age = 76, iop_mmhg = 29.0, cct_um = 510, vertical_cup_disc_ratio = 0.65, psd_db = 2.9)
    assert ohts_hi.score == 20 and ohts_hi.estimated_5yr_risk_pct == 33.0 and ohts_hi.classification == OHTSRiskTier.HIGH

    # 5. AREDS Simplified AMD Severity Scale, OSDI & Roper-Hall
    a3 = areds_amd_score(right_eye_large_drusen = True, right_eye_pigment_changes = True, left_eye_large_drusen = True)
    assert a3.score == 3 and a3.areds2_recommended is True and a3.classification == AREDSRiskTier.SCORE_3
    assert osdi_score(sum_of_scores = 24, questions_answered = 12).score == 50.0
    assert osdi_score(sum_of_scores = 24, questions_answered = 12).classification == OSDISeverity.SEVERE
    assert roper_hall_chemical_burn(limbal_ischemia_pct = 60.0, corneal_clarity = 'opaque').classification == RoperHallGrade.GRADE_IV


def test_ophthy_hcq_eyeg2p_ots_ontology_and_tms_nim_postgres_parity():
    eng_nim = build_ophthy_engine(backend = 'nim')
    eng_sql = build_ophthy_engine(backend = 'postgresql')
    try:
        # 1. AAO 2016 HCQ > 5 mg/kg/day + EyeG2P RPE65 Luxturna + ABCA4 Vitamin A veto + Sabril Boxed Warning + OCDO/DOID closure
        prof = dict(weight_kg = 60.0)
        meas = dict(hcq_daily_mg = 400.0, iop_mmhg = 46.0)
        rf = [
            'home_med:plaquenil', 'drug:vitamin_a', 'drug:sabril', 'drug:flomax',
            'gene:rpe65', 'gene:abca4', 'condition:cataract',
        ]
        rn = eng_nim.run(patient_profile = prof, measurements = meas, reactive_facts = rf)['reactive']
        rs = eng_sql.run(patient_profile = prof, measurements = meas, reactive_facts = rf)['reactive']
        assert rs == rn
        assert rn['derived_measurements']['hcq_mg_kg_day'] == pytest.approx(400.0 / 60.0, abs = 1e-3)
        assert rn['outputs']['rpe65_targeted_therapy']['value'] == 'voretigene_neparvovec_luxturna_eligible'
        assert {
            'ophthy_alert:hcq:dose_gt_5mg_kg:reduce_dose_and_urgent_sd_oct_10_2_vf',
            'ophthy_avoid:hydroxychloroquine:irreversible_bullseye_maculopathy:dose_gt_5mg_kg_or_maculopathy',
            'ophthy_avoid:vitamin_a:accelerated_a2e_lipofuscin_retinal_degeneration:abca4_stargardt_disease',
            'ophthy_alert:eyeg2p:rpe65_biallelic_eval_voretigene_neparvovec',
            'ophthy_alert:iop:gte_40_mmhg:emergent_angle_closure_vision_threat',
            'ophthy_suspect_ocular_culprit:vigabatrin:fda_boxed_warning_vision_loss',
            'ophthy_caution:tamsulosin:intraoperative_floppy_iris_syndrome:planned_cataract_surgery',
        } <= set(rn['alerts'])

        # 2. Longitudinal TMS: Ocular Trauma Score Category 1 -> dose-adjusted HCQ retracts overdose alert
        sess_n = eng_nim.start_session(patient_profile = dict(weight_kg = 60.0))
        sess_s = eng_sql.start_session(patient_profile = dict(weight_kg = 60.0))
        t1 = dict(
            reactive_facts = ['drug:hydroxychloroquine', 'ots_flag:va_lp_hm', 'ots_flag:globe_rupture', 'ots_flag:retinal_detachment', 'ots_flag:rapd'],
            measurements = dict(hcq_daily_mg = 400.0),
        )
        o1_n, o1_s = sess_n.update(**t1)['reactive'], sess_s.update(**t1)['reactive']
        assert o1_s == o1_n
        assert o1_n['derived_measurements']['ots_raw_score'] == pytest.approx(26.0)
        assert o1_n['outputs']['ots_category']['value'] == 'OTS_1_severe_74pct_nlp'
        assert 'ophthy_alert:open_globe:shield_eye_no_tonometry_npo_iv_abx' in o1_n['alerts']
        assert 'ophthy_avoid:hydroxychloroquine:irreversible_bullseye_maculopathy:dose_gt_5mg_kg_or_maculopathy' in o1_n['alerts']

        # Lower HCQ to 250 mg/day (4.17 mg/kg/day <= 5.0) -> HCQ overdose alert cleanly retracts!
        t2 = dict(measurements = dict(hcq_daily_mg = 250.0))
        o2_n, o2_s = sess_n.update(**t2)['reactive'], sess_s.update(**t2)['reactive']
        assert o2_s == o2_n
        assert not any('hydroxychloroquine' in a for a in o2_n['alerts'])

        # 3. Direct PostgreSQL recursive CTE over unified DOID Eye + Buffalo OCDO ontology!
        kb_id = eng_sql.rdbms.reactive_kb_id(eng_sql.reactive._handle)
        anc = eng_sql.rdbms.adapter.fetchall(
            """
            WITH RECURSIVE anc(node) AS (
                SELECT a2 FROM r_kb_facts WHERE kb_id = ? AND pred = 'ophthy_isa' AND a1 = 'herpes_simplex_virus_keratitis'
                UNION
                SELECT f.a2 FROM anc a JOIN r_kb_facts f ON f.kb_id = ? AND f.pred = 'ophthy_isa' AND f.a1 = a.node
            )
            SELECT node FROM anc
            """,
            (kb_id, kb_id),
        )
        anc_set = {r[0] for r in anc}
        assert 'keratitis' in anc_set and 'eye_disease' in anc_set
    finally:
        eng_sql.rdbms.close()


def test_ophthy_mycin_backtracking_and_differential_nim_postgres_parity():
    eng_nim = build_ophthy_engine(backend = 'nim')
    eng_sql = build_ophthy_engine(backend = 'postgresql')
    try:
        # 1. Glaucoma 4-tier ladder: active uveitis (vetoes latanoprost) + asthma (vetoes timolol) + concurrent linezolid MAOI (vetoes brimonidine) -> dorzolamide!
        gl_kw = dict(
            backward_facts = {'patient.glaucoma_first_line_tx': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:acute_anterior_uveitis', 'condition:asthma', 'home_med:linezolid'],
        )
        gn, gs = eng_nim.run(**gl_kw), eng_sql.run(**gl_kw)
        assert gn['safety_backtrack']['selected_regimen'] == 'dorzolamide'
        assert gs['safety_backtrack']['selected_regimen'] == 'dorzolamide'
        assert [v['regimen'] for v in gn['safety_backtrack']['vetoed_candidates']] == [
            'latanoprost', 'timolol_ophthalmic', 'brimonidine',
        ]

        # 2. HSV dendritic keratitis: vetoes topical prednisolone acetate -> ganciclovir ophthalmic!
        ker_kw = dict(
            backward_facts = {'patient.keratitis_empiric_tx': True},
            backward_goals = ('therapy.regimen',),
            present = ['dendritic_fluorescein_ulcer', 'reduced_corneal_sensation'],
        )
        kn, ks = eng_nim.run(**ker_kw), eng_sql.run(**ker_kw)
        assert kn['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'hsv_epithelial_keratitis'
        assert kn['safety_backtrack']['selected_regimen'] == 'ganciclovir_ophthalmic'
        assert ks['safety_backtrack']['selected_regimen'] == 'ganciclovir_ophthalmic'

        # 3. AMD supplementation in smoker: vetoes AREDS1 beta-carotene -> AREDS2 lutein/zeaxanthin!
        amd_kw = dict(
            backward_facts = {'patient.amd_supplementation': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['patient_state:current_smoker', 'areds_flag:od_large_drusen', 'areds_flag:os_large_drusen'],
        )
        an, as_ = eng_nim.run(**amd_kw), eng_sql.run(**amd_kw)
        assert an['safety_backtrack']['selected_regimen'] == 'areds2_lutein_zeaxanthin'
        assert as_['safety_backtrack']['selected_regimen'] == 'areds2_lutein_zeaxanthin'
        assert 'ophthy_alert:areds:score_gte_2:initiate_areds2_supplementation' in an['reactive']['alerts']

        # 4. Topiramate bilateral angle-closure + sulfa anaphylaxis: vetoes pilocarpine & acetazolamide -> mannitol_iv!
        ac_kw = dict(
            backward_facts = {'patient.angle_closure_acute_tx': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['home_med:topamax', 'allergy:sulfa_anaphylaxis'],
        )
        acn, acs = eng_nim.run(**ac_kw), eng_sql.run(**ac_kw)
        assert acn['safety_backtrack']['selected_regimen'] == 'mannitol_iv'
        assert acs['safety_backtrack']['selected_regimen'] == 'mannitol_iv'
        assert [v['regimen'] for v in acn['safety_backtrack']['vetoed_candidates']] == ['pilocarpine', 'acetazolamide']

        # 5. INTERNIST-1 Acute Angle-Closure Glaucoma differential + anticholinergic veto
        aacg = check_ophthy_safety(
            drugs = ['atropine'],
            present = ['severe_eye_pain_halos_nv', 'mid_dilated_fixed_pupil_steamy_cornea'],
            engine = eng_nim,
        )
        assert aacg['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'acute_angle_closure_glaucoma'
        assert aacg['contraindicated'] is True
        assert any('atropine' in a for a in aacg['avoid_alerts'])
    finally:
        eng_sql.rdbms.close()


def test_ophthy_clinical_emergency_cases_multihop_ontology_and_peds_safety():
    eng_nim = build_ophthy_engine(backend = 'nim')
    eng_sql = build_ophthy_engine(backend = 'postgresql')
    try:
        # Case A: 3-hop DOID/OCDO ontology closure:
        #   birdshot_chorioretinopathy -> posterior_uveitis -> panuveitis -> uveitis (blocks latanoprost & pilocarpine!)
        #   acute_closed_angle_glaucoma -> primary_angle_closure_glaucoma -> angle_closure_glaucoma -> glaucoma (blocks tropicamide & topiramate!)
        ont_kw = dict(
            reactive_facts = [
                'condition:birdshot_chorioretinopathy', 'condition:acute_closed_angle_glaucoma',
                'drug:xalatan', 'drug:pilocarpine', 'drug:tropicamide', 'drug:topamax',
            ],
        )
        on, os_ = eng_nim.run(**ont_kw)['reactive'], eng_sql.run(**ont_kw)['reactive']
        assert os_ == on
        assert {'ophthy_cond:posterior_uveitis', 'ophthy_cond:panuveitis', 'ophthy_cond:uveitis', 'ophthy_cond:angle_closure_glaucoma', 'ophthy_cond:glaucoma'} <= set(on['facts'])
        assert {
            'ophthy_avoid:latanoprost:blood_aqueous_breakdown_cme_or_hsv_reactivation:active_uveitis_cme_or_hsv_keratitis',
            'ophthy_avoid:pilocarpine:paradoxical_angle_narrowing_or_synechiae:topiramate_angle_closure_or_uveitic_glaucoma',
            'ophthy_avoid:tropicamide:acute_angle_closure_glaucoma_crisis:narrow_angle_or_untreated_angle_closure',
            'ophthy_avoid:topiramate:bilateral_ciliochoroidal_effusion_angle_closure:angle_closure_or_acute_myopia',
        } <= set(on['alerts'])

        # Case B: Infant (< 2y) brimonidine CNS apnea veto + EyeG2P RB1 retinoblastoma surveillance
        inf_kw = dict(
            patient_profile = dict(age_years = 1.2),
            reactive_facts = ['drug:alphagan', 'gene:rb1'],
        )
        in_, is_ = eng_nim.run(**inf_kw)['reactive'], eng_sql.run(**inf_kw)['reactive']
        assert is_ == in_
        assert {
            'ophthy_avoid:brimonidine:severe_cns_depression_apnea_or_hypertensive_crisis:age_lt_2y_or_concurrent_maoi',
            'ophthy_alert:eyeg2p:rb1_retinoblastoma_urgent_ocular_oncology',
        } <= set(in_['alerts'])

        # Case C: High-yield ophthalmic toxicology traps:
        #   outpatient proparacaine corneal abrasion melt, ethambutol optic neuropathy, Elmiron maculopathy, sildenafil prior NAION
        tox_kw = dict(
            reactive_facts = [
                'condition:corneal_abrasion', 'condition:optic_neuritis', 'condition:macular_degeneration', 'condition:prior_naion',
                'drug:alcaine', 'drug:myambutol', 'drug:elmiron', 'drug:viagra',
            ],
        )
        tn, ts = eng_nim.run(**tox_kw)['reactive'], eng_sql.run(**tox_kw)['reactive']
        assert ts == tn
        assert {
            'ophthy_avoid:proparacaine:toxic_keratopathy_and_corneal_melt:outpatient_analgesia_dispensing',
            'ophthy_avoid:ethambutol:irreversible_toxic_optic_neuropathy:optic_neuritis_or_neuropathy',
            'ophthy_avoid:pentosan_polysulfate:progressive_pigmentary_maculopathy:maculopathy_or_macular_degeneration',
            'ophthy_caution:sildenafil:nonarteritic_anterior_ischemic_optic_neuropathy:prior_naion_or_crowded_disc',
        } <= set(tn['alerts'])

        # Case D: Vision-Threatening Ophthalmic Emergency INTERNIST-1 Differential Suite (8 emergencies)
        cases = [
            ('central_retinal_artery_occlusion', ['sudden_painless_monocular_vision_loss', 'cherry_red_spot_retinal_whitening', 'rapd_present']),
            ('giant_cell_arteritis_aion', ['age_gte_50_jaw_claudication_headache', 'chalky_pale_swollen_disc_high_esr_crp', 'sudden_painless_monocular_vision_loss']),
            ('rhegmatogenous_retinal_detachment', ['flashes_new_floaters_curtain', 'shafer_sign_detached_retina']),
            ('acute_bacterial_endophthalmitis', ['recent_intraocular_surgery_or_injection', 'hypopyon_vitritis_severe_pain']),
            ('orbital_cellulitis', ['proptosis_painful_ophthalmoplegia', 'fever_sinusitis_decreased_va_color', 'rapd_present']),
            ('microbial_bacterial_keratitis', ['contact_lens_corneal_infiltrate', 'ciliary_flush_photophobia_cells_flare']),
            ('acute_anterior_uveitis', ['ciliary_flush_photophobia_cells_flare', 'hla_b27_or_spondyloarthritis']),
            ('demyelinating_optic_neuritis', ['subacute_monocular_loss_pain_eom', 'dyschromatopsia_young_adult_ms', 'rapd_present']),
        ]
        for expected_dx, findings in cases:
            out_n = eng_nim.run(present = findings)['hypotheses']
            out_s = eng_sql.run(present = findings)['hypotheses']
            assert out_n['concluded_hypotheses'][0]['hypothesis_id'] == expected_dx
            assert out_s['concluded_hypotheses'][0]['hypothesis_id'] == expected_dx
    finally:
        eng_sql.rdbms.close()
