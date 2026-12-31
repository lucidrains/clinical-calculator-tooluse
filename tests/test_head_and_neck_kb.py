from pathlib import Path
import pytest

from clinical_calculator_tooluse.calculators import (
    ACRTIRADSCategory,
    AJCC8OropharynxStage,
    EpworthSeverity,
    HouseBrackmannGrade,
    SNOT22Severity,
    STOPBANGRisk,
    WestleyCroupSeverity,
    WHOHearingGrade,
    acr_tirads,
    ajcc8_oropharynx_stage,
    epworth_sleepiness,
    house_brackmann,
    pure_tone_average,
    snot_22,
    stop_bang,
    westley_croup_score,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.head_and_neck_kb import (
    DEFAULT_HEAD_AND_NECK_KB_PATH,
    UCI_AUDIOLOGY_CLASSES,
    _extract_uci_audiology_features,
    build_head_and_neck_engine,
    check_head_and_neck_safety,
    load_head_and_neck_kb,
)


def test_head_and_neck_kb_provenance_and_audit():
    assert DEFAULT_HEAD_AND_NECK_KB_PATH.exists()
    kb = load_head_and_neck_kb()
    stats = kb['provenance']['stats']
    assert stats['unitox_oto_total'] >= 1500
    assert stats['unitox_oto_most'] >= 50
    assert stats['uci_audiology_cases'] == 226
    assert stats['uci_audiology_classes'] == 6
    assert stats['uci_thyroid_cases'] == 383
    assert stats['uci_thyroid_strata'] >= 12
    assert stats['earg2p_records'] >= 90
    assert stats['doid_terms'] >= 700
    assert stats['onsides_hnc_edges'] >= 50
    assert stats['otic_ndc_ingredients'] >= 50
    assert stats['nasal_ndc_ingredients'] >= 100

    fact_keys = {f['key'] for f in kb['reactive']['facts']}
    assert 'unitox_oto:gentamicin:most' in fact_keys or 'unitox_oto:cisplatin:most' in fact_keys
    assert any(k.startswith('earg2p_gene:gjb2:') for k in fact_keys)
    assert any(k.startswith('thyroid_recur_rate:ata_risk:') for k in fact_keys)
    assert 'hnc_fda_formulation:ofloxacin:otic' in fact_keys or 'hnc_fda_formulation:ciprofloxacin:otic' in fact_keys

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_head_and_neck_calculators_accuracy():
    # 1. WHO 2021 Pure-Tone Average (SNHL, Conductive, 4 kHz Noise Notch)
    pta_snhl = pure_tone_average(60, 65, 70, 75, bone_500_hz = 55, bone_1000_hz = 60, bone_2000_hz = 65, bone_4000_hz = 70)
    assert pta_snhl.air_pta_db == pytest.approx(67.5)
    assert pta_snhl.air_bone_gap_db == pytest.approx(5.0)
    assert pta_snhl.loss_type == 'sensorineural'
    assert pta_snhl.classification == WHOHearingGrade.SEVERE

    pta_cond = pure_tone_average(45, 45, 40, 35, bone_500_hz = 10, bone_1000_hz = 15, bone_2000_hz = 15, bone_4000_hz = 10)
    assert pta_cond.loss_type == 'conductive' and pta_cond.air_bone_gap_db >= 15.0

    pta_notch = pure_tone_average(15, 15, 20, 50, air_8000_hz = 25)
    assert pta_notch.noise_notch_4khz is True

    # 2. STOP-BANG & Epworth Sleepiness Scale
    sb_hi = stop_bang(snoring = True, tired = True, observed_apnea = True, high_blood_pressure = True, bmi = 37.0, age = 56, neck_cm = 43.0, male_sex = True)
    assert sb_hi.score == 8 and sb_hi.classification == STOPBANGRisk.HIGH
    sb_lo = stop_bang(snoring = True, age = 32, bmi = 24.0)
    assert sb_lo.score == 1 and sb_lo.classification == STOPBANGRisk.LOW
    assert epworth_sleepiness(2, 3, 2, 2, 3, 1, 2, 2).classification == EpworthSeverity.SEVERE

    # 3. ACR TI-RADS 2017 (TR5 >= 1.0 cm -> FNA)
    tr5 = acr_tirads('solid', 'hypoechoic', 'taller_than_wide', 'lobulated_or_irregular', 'punctate_echogenic_foci', nodule_size_cm = 1.2)
    assert tr5.score == 12 and tr5.tr_level == 'TR5' and tr5.classification == ACRTIRADSCategory.TR5
    assert 'FNA Biopsy Indicated' in tr5.recommendation
    tr3_small = acr_tirads('solid', 'hyperechoic_or_isoechoic', 'wider_than_tall', 'smooth', 'none', nodule_size_cm = 1.8)
    assert tr3_small.tr_level == 'TR3' and 'Surveillance' in tr3_small.recommendation

    # 4. AJCC 8th Edition Oropharyngeal SCC: critical p16+ vs p16- staging divergence!
    p16_pos = ajcc8_oropharynx_stage('T2', 'N2', 'M0', p16_positive = True)
    p16_neg = ajcc8_oropharynx_stage('T2', 'N2b', 'M0', p16_positive = False)
    assert p16_pos.classification == AJCC8OropharynxStage.STAGE_II
    assert p16_neg.classification == AJCC8OropharynxStage.STAGE_IVA

    # 5. House-Brackmann, SNOT-22, Westley Croup
    hb4 = house_brackmann(complete_eye_closure = False, normal_symmetry_at_rest = True, perceptible_motion = True)
    assert hb4.score == 4 and hb4.corneal_exposure_risk is True and hb4.classification == HouseBrackmannGrade.GRADE_IV
    assert snot_22(20, 10, 12, 10, 8).classification == SNOT22Severity.SEVERE
    wc = westley_croup_score('at_rest', 'severe', 'decreased', 'with_agitation', 'normal')
    assert wc.score == 10 and wc.classification == WestleyCroupSeverity.SEVERE


def test_hnc_pta_ototoxicity_stopbang_tirads_hints_and_tms_nim_postgres_parity():
    eng_nim = build_head_and_neck_engine(backend = 'nim')
    eng_sql = build_head_and_neck_engine(backend = 'postgresql')
    try:
        # 1. WHO 2021 PTA >= 65 dB SNHL + UniTox Ototoxicity + CPIC MT-RNR1 + EarG2P GJB2 + STOP-BANG >= 5 + ACR TI-RADS TR5 + HINTS stroke!
        prof = dict(age_years = 62, sex = 'male')
        meas = dict(
            air_500_hz = 60.0, air_1000_hz = 65.0, air_2000_hz = 70.0, air_4000_hz = 75.0,
            bone_500_hz = 55.0, bone_1000_hz = 60.0, bone_2000_hz = 65.0, bone_4000_hz = 70.0,
            bmi = 38.0, neck_cm = 44.0,
            thyroid_nodule_cm = 1.4,
        )
        rf = [
            'drug:gentamicin', 'drug:morphine', 'home_med:furosemide',
            'gene:mt_rnr1', 'gene:gjb2',
            'stop_bang_flag:snoring', 'stop_bang_flag:tired', 'stop_bang_flag:observed_apnea',
            'tirads_flag:solid', 'tirads_flag:hypoechoic', 'tirads_flag:taller_than_wide', 'tirads_flag:punctate_echogenic_foci',
            'hnc_state:acute_vestibular_syndrome', 'hints_flag:normal_head_impulse',
        ]
        rn = eng_nim.run(patient_profile = prof, measurements = meas, reactive_facts = rf)['reactive']
        rs = eng_sql.run(patient_profile = prof, measurements = meas, reactive_facts = rf)['reactive']
        assert rs == rn
        assert rn['derived_measurements']['hnc_pta_db'] == pytest.approx(67.5)
        assert rn['derived_measurements']['hnc_abg_db'] == pytest.approx(5.0)
        assert rn['derived_measurements']['stop_bang_score'] >= 6.0
        assert rn['derived_measurements']['tirads_points'] == pytest.approx(10.0)
        assert {
            'hnc_alert:who_hearing:severe_profound_gte_65db:avoid_ototoxins_eval_ci',
            'hnc_alert:cpic:mt_rnr1_high_risk:lifelong_aminoglycoside_contraindication',
            'hnc_avoid:gentamicin:profound_irreversible_sensorineural_deafness:mt_rnr1_variant_or_severe_snhl',
            'hnc_caution:furosemide:synergistic_stria_vascularis_ototoxicity:concurrent_aminoglycoside_or_platinum',
            'hnc_alert:stop_bang:score_gte_5:high_risk_osa_avoid_sedatives_opioids',
            'hnc_avoid:morphine:upper_airway_collapse_and_respiratory_arrest:severe_osa_stop_bang_gte_5_or_acute_stridor',
            'hnc_alert:tirads:tr5_gte_1_0cm:fna_biopsy_indicated',
            'hnc_alert:hints:central_posterior_circulation_stroke:emergent_mri_stroke_protocol',
        } <= set(rn['alerts'])
        assert any(a.startswith('hnc_suspect_ototoxin_culprit:gentamicin:') for a in rn['alerts'])
        assert any(f.startswith('hnc_g2p_disease:') for f in rn['facts'])

        # 2. Longitudinal TMS: Westley Severe Croup >= 8 blocks morphine -> resolves to mild after epinephrine/steroids!
        sess_n = eng_nim.start_session()
        sess_s = eng_sql.start_session()
        t1 = dict(reactive_facts = [
            'drug:morphine', 'westley_flag:stridor_at_rest', 'westley_flag:retractions_severe',
            'westley_flag:air_entry_markedly_decreased', 'westley_flag:cyanosis_at_rest',
        ])
        o1_n, o1_s = sess_n.update(**t1)['reactive'], sess_s.update(**t1)['reactive']
        assert o1_s == o1_n
        assert o1_n['derived_measurements']['westley_croup_score'] == pytest.approx(12.0)
        assert 'hnc_avoid:morphine:upper_airway_collapse_and_respiratory_arrest:severe_osa_stop_bang_gte_5_or_acute_stridor' in o1_n['alerts']

        t2 = dict(retract_reactive_facts = [
            'westley_flag:stridor_at_rest', 'westley_flag:retractions_severe',
            'westley_flag:air_entry_markedly_decreased', 'westley_flag:cyanosis_at_rest',
        ])
        o2_n, o2_s = sess_n.update(**t2)['reactive'], sess_s.update(**t2)['reactive']
        assert o2_s == o2_n
        assert o2_n['derived_measurements']['westley_croup_score'] == pytest.approx(0.0)
        assert o2_n['alerts'] == []

        # 3. Direct PostgreSQL SQL query over UCI Thyroid Cancer recurrence strata + DOID HNC hierarchy
        kb_id = eng_sql.rdbms.reactive_kb_id(eng_sql.reactive._handle)
        ata = eng_sql.rdbms.adapter.fetchall(
            "SELECT a2, fact_val FROM r_kb_facts WHERE kb_id = ? AND pred = 'thyroid_recur_rate' AND a1 = 'ata_risk' ORDER BY a2",
            (kb_id,),
        )
        ata_map = {k: float(v) for k, v in ata}
        assert ata_map['high'] > ata_map['intermediate'] > ata_map['low']
    finally:
        eng_sql.rdbms.close()


def test_hnc_mycin_backtracking_and_uci_audiology_differential_nim_postgres_parity():
    eng_nim = build_head_and_neck_engine(backend = 'nim')
    eng_sql = build_head_and_neck_engine(backend = 'postgresql')
    try:
        # 1. Otitis externa with TM perforation: vetoes neomycin/polymyxin B/HC otic -> ciprofloxacin/dexamethasone otic!
        oe_kw = dict(
            backward_facts = {'patient.otitis_externa_drops': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:tm_perforation'],
        )
        on, os_ = eng_nim.run(**oe_kw), eng_sql.run(**oe_kw)
        assert on['safety_backtrack']['selected_regimen'] == 'ciprofloxacin_dexamethasone_otic'
        assert os_['safety_backtrack']['selected_regimen'] == 'ciprofloxacin_dexamethasone_otic'
        assert [v['regimen'] for v in on['safety_backtrack']['vetoed_candidates']] == ['neomycin_polymyxin_b_hydrocortisone_otic']

        # 2. HNC chemoradiation with severe SNHL (PTA 70 dB) + severe thrombocytopenia (plt 38k): vetoes cisplatin + carboplatin -> cetuximab!
        crt_kw = dict(
            backward_facts = {'patient.hnc_chemoradiation_radiosensitizer': True},
            backward_goals = ('therapy.regimen',),
            measurements = dict(air_500_hz = 65.0, air_1000_hz = 70.0, air_2000_hz = 70.0, air_4000_hz = 75.0, platelets = 38.0),
        )
        cn, cs = eng_nim.run(**crt_kw), eng_sql.run(**crt_kw)
        assert cn['safety_backtrack']['selected_regimen'] == 'cetuximab'
        assert cs['safety_backtrack']['selected_regimen'] == 'cetuximab'
        assert [v['regimen'] for v in cn['safety_backtrack']['vetoed_candidates']] == ['cisplatin', 'carboplatin']

        # 3. HTN after ACEi angioedema: vetoes lisinopril -> losartan!
        htn_kw = dict(
            backward_facts = {'patient.htn_airway_safe_tx': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:prior_acei_angioedema'],
        )
        hn, hs = eng_nim.run(**htn_kw), eng_sql.run(**htn_kw)
        assert hn['safety_backtrack']['selected_regimen'] == 'losartan'
        assert hs['safety_backtrack']['selected_regimen'] == 'losartan'

        # 4. Pharyngitis with EBV mono + penicillin anaphylaxis: vetoes amoxicillin + cephalexin -> azithromycin!
        ph_kw = dict(
            backward_facts = {'patient.pharyngitis_tx': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['condition:ebv_mononucleosis', 'allergy:penicillin_anaphylaxis'],
        )
        phn, phs = eng_nim.run(**ph_kw), eng_sql.run(**ph_kw)
        assert phn['safety_backtrack']['selected_regimen'] == 'azithromycin'
        assert phs['safety_backtrack']['selected_regimen'] == 'azithromycin'
        assert [v['regimen'] for v in phn['safety_backtrack']['vetoed_candidates']] == ['amoxicillin', 'cephalexin']

        # 5. Empirical UCI Audiology differential: Otosclerosis (Type As + ABG + absent reflex) vs Noise-Induced SNHL (4k notch + noise)
        oto = check_head_and_neck_safety(
            present = ['aud_tymp_type_as', 'aud_air_bone_gap', 'aud_acoustic_reflex_absent'],
            engine = eng_nim,
        )
        assert oto['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'audiology_conductive_fixation_otosclerosis'

        noise = check_head_and_neck_safety(
            present = ['aud_history_noise', 'aud_notch_4k', 'aud_high_freq_sn_loss'],
            engine = eng_nim,
        )
        assert noise['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'audiology_noise_induced_snhl'
    finally:
        eng_sql.rdbms.close()


def test_hnc_clinical_emergency_cases_doid_closure_and_uci_audiology_cohort():
    eng_nim = build_head_and_neck_engine(backend = 'nim')
    eng_sql = build_head_and_neck_engine(backend = 'postgresql')
    try:
        # Case A: DOID closure (toxic_diffuse_goiter -> hyperthyroidism; purulent_acute_otitis_media -> otitis_media -> auditory_system_disease)
        #         + amiodarone thyroid storm veto + prolonged Afrin (>3d) + ketorolac epistaxis + Zometa MRONJ + SLC26A4 Pendred alert!
        ent_kw = dict(
            measurements = dict(nasal_decongestant_days = 7.0),
            reactive_facts = [
                'condition:toxic_diffuse_goiter', 'condition:purulent_acute_otitis_media',
                'condition:severe_epistaxis', 'condition:osteoradionecrosis',
                'gene:slc26a4',
                'drug:cordarone', 'drug:afrin', 'drug:toradol', 'drug:zometa',
            ],
        )
        en, es = eng_nim.run(**ent_kw)['reactive'], eng_sql.run(**ent_kw)['reactive']
        assert es == en
        assert {'hnc_cond:hyperthyroidism', 'hnc_cond:otitis_media', 'hnc_cond:auditory_system_disease'} <= set(en['facts'])
        assert {
            'hnc_avoid:amiodarone:amiodarone_induced_thyrotoxicosis_and_thyroid_storm:hyperthyroidism_or_graves_disease',
            'hnc_avoid:oxymetazoline:rhinitis_medicamentosa_rebound_congestion:duration_gt_3_days_or_rhinitis_medicamentosa',
            'hnc_avoid:ketorolac:catastrophic_post_tonsillectomy_or_epistaxis_hemorrhage:active_epistaxis_or_post_tonsillectomy_bleed',
            'hnc_avoid:zoledronic_acid:medication_related_osteonecrosis_of_jaw:active_onj_or_unhealed_irradiated_mandible',
            'hnc_alert:earg2p:slc26a4_pendred_eva_avoid_head_trauma_check_thyroid',
        } <= set(en['alerts'])

        # Case B: Hypothesis-coupled airway safety vetoes:
        #   1. Concluded acute_epiglottitis_supraglottitis automatically vetoes morphine!
        epi_n = eng_nim.run(present = ['tripod_drooling_muffled_stridor', 'thumbprint_sign_supraglottic_edema'], reactive_facts = ['drug:morphine'])
        epi_s = eng_sql.run(present = ['tripod_drooling_muffled_stridor', 'thumbprint_sign_supraglottic_edema'], reactive_facts = ['drug:morphine'])
        assert epi_n['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'acute_epiglottitis_supraglottitis'
        assert 'hnc_avoid:morphine:upper_airway_collapse_and_respiratory_arrest:severe_osa_stop_bang_gte_5_or_acute_stridor' in epi_n['reactive']['alerts']
        assert epi_s['reactive'] == epi_n['reactive']

        #   2. Concluded angioedema_upper_airway automatically vetoes lisinopril!
        ang_n = eng_nim.run(present = ['rapid_lip_tongue_laryngeal_swelling_no_hives', 'tripod_drooling_muffled_stridor'], reactive_facts = ['drug:lisinopril'])
        ang_s = eng_sql.run(present = ['rapid_lip_tongue_laryngeal_swelling_no_hives', 'tripod_drooling_muffled_stridor'], reactive_facts = ['drug:lisinopril'])
        assert ang_n['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'angioedema_upper_airway'
        assert 'hnc_avoid:lisinopril:fatal_laryngeal_oropharyngeal_angioedema:prior_angioedema_or_hereditary_angioedema' in ang_n['reactive']['alerts']
        assert ang_s['reactive'] == ang_n['reactive']

        # Case C: Broad ENT / Head & Neck Emergency INTERNIST-1 Differential Suite (6 emergencies)
        cases = [
            ('peritonsillar_abscess', ['hot_potato_voice_trismus_uvula_dev', 'unilateral_peritonsillar_bulge_fever']),
            ('ludwigs_angina_deep_neck_infection', ['bilateral_submandibular_brawny_edema', 'recent_mandibular_molar_infection']),
            ('sudden_sensorineural_hearing_loss', ['acute_unilateral_snhl_72h', 'weber_lateralizes_unaffected_rinne_pos']),
            ('malignant_necrotizing_otitis_externa', ['elderly_diabetic_severe_nocturnal_otalgia', 'eac_granulation_tissue_cn7_palsy']),
            ('central_posterior_circulation_vertigo', ['acute_continuous_vertigo_nystagmus', 'central_hints_infarct_sign']),
            ('hpv_positive_oropharyngeal_scc', ['painless_cystic_level2_neck_mass', 'tonsil_bot_asymmetry_p16_positive']),
        ]
        for expected_dx, findings in cases:
            out_n = eng_nim.run(present = findings)['hypotheses']
            out_s = eng_sql.run(present = findings)['hypotheses']
            assert out_n['concluded_hypotheses'][0]['hypothesis_id'] == expected_dx
            assert out_s['concluded_hypotheses'][0]['hypothesis_id'] == expected_dx

        # Case D: Empirical UCI Standardized Audiology Cohort Validation (n=146 6-class cases if cached)
        aud_dir = Path('/tmp/clinical-kb-cache/head_and_neck')
        if (aud_dir / 'audiology.standardized.data').exists() and (aud_dir / 'audiology.standardized.test').exists():
            kb = load_head_and_neck_kb()
            valid_fids = {f['id'] for f in kb['hypotheses']['findings']}
            class_aliases = {
                'cochlear_age': {'cochlear_age'},
                'cochlear_poss_noise': {'cochlear_poss_noise', 'cochlear_age_and_noise', 'cochlear_noise_and_heredity'},
                'otitis_media': {'otitis_media', 'mixed_cochlear_age_otitis_media', 'mixed_cochlear_unk_ser_om', 'mixed_poss_noise_om'},
                'conductive_fixation': {'conductive_fixation', 'mixed_cochlear_unk_fixation', 'mixed_cochlear_age_fixation'},
                'possible_menieres': {'possible_menieres'},
                'possible_brainstem_disorder': {'possible_brainstem_disorder', 'retrocochlear_unknown', 'poss_central'},
            }
            rev_map = {lbl: UCI_AUDIOLOGY_CLASSES[k][0] for k, s in class_aliases.items() for lbl in s}
            correct = total = 0
            for fn in ('audiology.standardized.data', 'audiology.standardized.test'):
                for line in (aud_dir / fn).read_text().splitlines():
                    parts = [x.strip().lower() for x in line.strip().split(',')]
                    if len(parts) < 71 or parts[-1] not in rev_map:
                        continue
                    feats = _extract_uci_audiology_features(parts[:69])
                    pres = [k for k, v in feats.items() if v and k in valid_fids]
                    absn = [k for k, v in feats.items() if not v and k in valid_fids]
                    res = eng_nim.hypotheses.infer(present = pres, absent = absn)
                    ranked = [h['hypothesis_id'] for h in res['concluded_hypotheses']] + [h['hypothesis_id'] for h in res['active_hypotheses']]
                    if ranked and ranked[0] == rev_map[parts[-1]]:
                        correct += 1
                    total += 1
            assert total == 146
            assert correct / total >= 0.90, f'UCI Audiology 6-class top-1 too low: {correct}/{total}'
    finally:
        eng_sql.rdbms.close()
