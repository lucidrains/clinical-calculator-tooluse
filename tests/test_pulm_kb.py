import csv
from pathlib import Path
import pytest

from clinical_calculator_tooluse.calculators import (
    AAGradientInterpretation,
    ARDSSeverity,
    BODEQuartile,
    CURB65Disposition,
    LightsClassification,
    aa_gradient,
    ardsnet_tidal_volume,
    bode_index,
    curb65,
    lights_criteria,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.pulm_kb import (
    DEFAULT_PULM_KB_PATH,
    assess_pulmonary_function,
    build_pulm_engine,
    check_pulm_safety,
    compute_gli_lms,
    evaluate_gli_metric,
    gli_spirometry,
    load_pulm_kb,
)


def test_pulm_kb_provenance_and_audit():
    assert DEFAULT_PULM_KB_PATH.exists()
    kb = load_pulm_kb()
    stats = kb['provenance']['stats']
    assert stats['gli_2022_metrics'] == 3
    assert stats['gli_2017_metrics'] == 5
    assert stats['gli_2021_metrics'] == 7
    assert stats['unitox_pulm_total'] >= 1500
    assert stats['reactive_binds'] >= 80

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_pulm_calculators_accuracy():
    # 1. CURB-65
    c0 = curb65(age = 45, bun = 14.0, respiratory_rate = 18, sbp = 122, dbp = 76)
    assert c0.score == 0 and c0.classification == CURB65Disposition.LOW
    c4 = curb65(confusion = True, bun = 28.0, respiratory_rate = 32, sbp = 84, age = 74)
    assert c4.score == 5 and c4.classification == CURB65Disposition.SEVERE
    c_si = curb65(bun = 8.0, bun_unit = 'mmol/L', age = 68)  # 8 * 2.801 = 22.4 > 19
    assert c_si.score == 2 and c_si.classification == CURB65Disposition.MODERATE

    # 2. BODE index (Celli NEJM 2004)
    b_low = bode_index(fev1_pct_pred = 72.0, walk_6min_m = 420.0, mmrc_dyspnea = 1, bmi = 24.0)
    assert b_low.score == 0 and b_low.classification == BODEQuartile.Q1
    b_high = bode_index(fev1_pct_pred = 30.0, walk_6min_m = 120.0, mmrc_dyspnea = 4, bmi = 19.5)
    assert b_high.score == 10 and b_high.classification == BODEQuartile.Q4

    # 3. Light's criteria + pseudo-exudate serum-effusion albumin gradient
    tr = lights_criteria(pleural_protein = 2.0, serum_protein = 7.0, pleural_ldh = 80.0, serum_ldh = 200.0, serum_ldh_uln = 220.0)
    assert tr.score == 0 and tr.classification == LightsClassification.TRANSUDATE
    ex = lights_criteria(pleural_protein = 4.2, serum_protein = 7.0, pleural_ldh = 310.0, serum_ldh = 220.0, serum_ldh_uln = 220.0)
    assert ex.score == 3 and ex.classification == LightsClassification.EXUDATE
    ps = lights_criteria(
        pleural_protein = 3.8, serum_protein = 7.0, pleural_ldh = 110.0, serum_ldh = 200.0, serum_ldh_uln = 220.0,
        pleural_albumin = 1.8, serum_albumin = 3.6,
    )
    assert ps.classification == LightsClassification.PSEUDO_EXUDATE and ps.albumin_gradient == pytest.approx(1.8, abs = 1e-3)

    # 4. A-a gradient
    aa_norm = aa_gradient(pao2 = 95.0, paco2 = 40.0, fio2 = 0.21, age = 30)
    assert aa_norm.score == pytest.approx(4.73, abs = 0.1) and aa_norm.interpretation == AAGradientInterpretation.NORMAL
    aa_hi = aa_gradient(pao2 = 58.0, paco2 = 32.0, fio2 = 40.0, age = 60, fio2_unit = '%')
    assert aa_hi.score > 180.0 and aa_hi.interpretation == AAGradientInterpretation.ELEVATED

    # 5. ARDSNet PBW & protective Vt + Berlin ARDS severity
    ar = ardsnet_tidal_volume(height_cm = 175.0, sex = 'male', pao2 = 75.0, fio2 = 0.80)
    assert ar.pbw_kg == pytest.approx(70.47, abs = 0.1)
    assert ar.vt_6ml_kg == pytest.approx(422.8, abs = 0.5)
    assert ar.pf_ratio == pytest.approx(93.8, abs = 0.2)
    assert ar.classification == ARDSSeverity.SEVERE


def test_gli_oracle_grid_and_full_pft_assessment():
    kb = load_pulm_kb()
    tables = kb['provenance']['gli_tables']

    # Verify GLI-2017 & GLI-2021 against official ERS/ATS oracle grid if cached locally
    oracle = Path('/tmp/clinical-kb-cache/pulm/gli_test_grid_GLI.csv')
    if oracle.exists():
        with oracle.open(newline = '', encoding = 'utf-8-sig') as fh:
            rows = [r for r in csv.DictReader(fh) if r.get('errors') == 'NA']
        checked = 0
        for row in rows[:200]:
            age, ht, sx = float(row['age']), float(row['height']), ('male' if row['sex'] == 'M' else 'female')
            if 5.0 <= age <= 85.0 and float(row['dlco_predicted']) > 0:
                L, M, S = compute_gli_lms(tables['gli_2017'], 'gli_2017', 'DLCO', sx, age, ht)
                ev = evaluate_gli_metric(L, M, S)
                assert abs(ev['predicted'] - float(row['dlco_predicted'])) < 0.005
                assert abs(ev['lln'] - float(row['dlco_lln'])) < 0.005
                checked += 1
            if 5.0 <= age <= 80.0 and float(row['tlc_predicted']) > 0:
                L, M, S = compute_gli_lms(tables['gli_2021'], 'gli_2021', 'TLC', sx, age, ht)
                ev = evaluate_gli_metric(L, M, S)
                assert abs(ev['predicted'] - float(row['tlc_predicted'])) < 0.005
                assert abs(ev['lln'] - float(row['tlc_lln'])) < 0.005
                checked += 1
        assert checked >= 200

    # End-to-end GLI-Global 2022 + 2017 + 2021 panel (obstructive COPD with hyperinflation + low DLCO + BDR)
    pft = assess_pulmonary_function(
        age_years = 62, sex = 'male', height_cm = 176.0,
        fev1_l = 1.65, fvc_l = 3.55, post_bd_fev1_l = 2.08,
        dlco = 12.5, tlc_l = 7.4, rv_l = 3.6,
    )
    assert 'Airflow Obstruction' in pft['pattern']
    assert pft['severity_grade'] == 'Moderate'
    assert pft['bronchodilator_response']['positive'] is True
    assert 'Impaired Gas Transfer' in pft['diffusion_status']

    # Tool-ready gli_spirometry helper
    sp = gli_spirometry(55, 'female', 165.0, fev1_l = 2.60, fvc_l = 3.25)
    assert 'Normal Spirometry' in sp['interpretation']
    assert sp['fev1_z_score'] > -1.645


def test_engine_native_gli_2022_interp1d_norm_cdf_curb65_ards_nim_postgres_parity():
    eng_nim = build_pulm_engine(backend = 'nim')
    eng_sql = build_pulm_engine(backend = 'postgresql')
    try:
        # 1. Engine-native GLI-Global 2022 via interp1d + norm_cdf inside Nim & PostgreSQL!
        profile = dict(age_years = 58, sex = 'male', height_cm = 175.0)
        meas_obs = dict(fev1_l = 1.70, fvc_l = 3.60)
        sess_n = eng_nim.start_session(patient_profile = profile)
        sess_s = eng_sql.start_session(patient_profile = profile)

        o1_n = sess_n.update(measurements = meas_obs)['reactive']
        o1_s = sess_s.update(measurements = meas_obs)['reactive']
        assert o1_s == o1_n

        # Verify engine-native Nim/Postgres GLI values match exact Python GLI-2022 reference evaluator!
        ref = assess_pulmonary_function(58, 'male', 175.0, fev1_l = 1.70, fvc_l = 3.60)['metrics']
        assert o1_n['derived_measurements']['gli_fev1_pred'] == pytest.approx(ref['FEV1']['M'], abs = 0.005)
        assert o1_n['derived_measurements']['gli_fev1_lln'] == pytest.approx(ref['FEV1']['lln'], abs = 0.005)
        assert o1_n['derived_measurements']['gli_fev1_z'] == pytest.approx(ref['FEV1']['z_score'], abs = 0.01)
        assert o1_n['derived_measurements']['gli_fev1_pctile'] == pytest.approx(ref['FEV1']['percentile'], abs = 0.05)
        assert o1_n['derived_measurements']['gli_fev1fvc_z'] == pytest.approx(ref['FEV1FVC']['z_score'], abs = 0.01)
        assert 'pulm_alert:pft:airflow_obstruction:fev1fvc_below_lln' in o1_n['alerts']
        assert 'Airflow Obstruction' in o1_n['outputs']['spirometry_pattern']['value']
        assert 'Moderate' in o1_n['outputs']['pft_severity_grade']['value']

        # TMS longitudinal retraction: spirometry normalizes -> obstruction alert retracts cleanly on both Nim & Postgres!
        o2_n = sess_n.update(measurements = dict(fev1_l = 3.45, fvc_l = 4.35))['reactive']
        o2_s = sess_s.update(measurements = dict(fev1_l = 3.45, fvc_l = 4.35))['reactive']
        assert o2_s == o2_n
        assert o2_n['outputs']['spirometry_pattern']['value'] == 'Normal Spirometry'
        assert o2_n['alerts'] == []

        # 2. Engine-native CURB-65 (fact_agg sum) + Berlin Severe ARDS (P/F <= 100) + Bleomycin FiO2 > 0.30 veto
        r_crit_kw = dict(
            patient_profile = dict(age_years = 72, sex = 'female'),
            present = ['acute_confusion'],
            reactive_facts = ['condition:cap', 'pulm_state:bilateral_opacities_ards', 'drug:blenoxane'],
            measurements = dict(bun = 28.0, respiratory_rate = 32.0, sbp = 86.0, pao2 = 68.0, fio2 = 0.80),
        )
        cn, cs = eng_nim.run(**r_crit_kw)['reactive'], eng_sql.run(**r_crit_kw)['reactive']
        assert cs == cn
        assert cn['derived_measurements']['curb65_score'] == 5.0
        assert cn['derived_measurements']['pf_ratio'] == pytest.approx(85.0, abs = 0.1)
        assert {
            'pulm_alert:curb65:severe_cap_hospitalize_icu:score_gte_3',
            'pulm_alert:ards:severe_berlin:proning_and_ecmo_eval',
            'pulm_avoid:bleomycin:oxygen_augmented_pulmonary_fibrosis:fio2_gt_30pct_or_active_ild',
        } <= set(cn['alerts'])
    finally:
        eng_sql.rdbms.close()


def test_pulm_mycin_backtracking_ild_attribution_and_sql_queries():
    eng_nim = build_pulm_engine(backend = 'nim')
    eng_sql = build_pulm_engine(backend = 'postgresql')
    try:
        # 1. GINA 2024 asthma controller backtrack: SABA-only -> LABA-only -> budesonide_formoterol (MART)!
        ast_kw = dict(
            backward_facts = {'patient.asthma_controller': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(comorbidities = ['asthma']),
        )
        an, as_ = eng_nim.run(**ast_kw), eng_sql.run(**ast_kw)
        assert an['safety_backtrack']['selected_regimen'] == 'budesonide_formoterol'
        assert as_['safety_backtrack']['selected_regimen'] == 'budesonide_formoterol'
        assert [v['regimen'] for v in an['safety_backtrack']['vetoed_candidates']] == [
            'albuterol_monotherapy', 'salmeterol_monotherapy',
        ]

        # 2. GOLD COPD maintenance backtrack with low eosinophils (<100) + recurrent pneumonia: ICS-LABA -> LAMA-LABA!
        copd_kw = dict(
            backward_facts = {'patient.copd_maintenance': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(comorbidities = ['copd', 'recurrent_pneumonia']),
            measurements = dict(blood_eosinophils = 60.0),
        )
        gn, gs = eng_nim.run(**copd_kw), eng_sql.run(**copd_kw)
        assert gn['safety_backtrack']['selected_regimen'] == 'tiotropium_olodaterol'
        assert gs['safety_backtrack']['selected_regimen'] == 'tiotropium_olodaterol'

        # 3. AERD analgesia backtrack: ibuprofen -> aspirin -> acetaminophen!
        aerd_kw = dict(
            backward_facts = {'patient.aerd_analgesia': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(comorbidities = ['aerd']),
        )
        rn, rs = eng_nim.run(**aerd_kw), eng_sql.run(**aerd_kw)
        assert rn['safety_backtrack']['selected_regimen'] == 'acetaminophen'
        assert rs['safety_backtrack']['selected_regimen'] == 'acetaminophen'

        # 4. Drug-induced ILD differential + syndrome-gated high-notoriety & UniTox Pulmonary culprit attribution
        ild = check_pulm_safety(
            drugs = ['cordarone', 'macrobid'],
            present = ['acute_dyspnea', 'pneumotoxic_drug_exposure', 'subacute_dry_cough_velcro_crackles', 'hrct_ground_glass_or_uip_nsip'],
            engine = eng_nim,
        )
        assert ild['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'drug_induced_ild_pneumonitis'
        assert 'pulm_suspect_ild_culprit:amiodarone:high_notoriety_ild:hold_and_evaluate' in ild['ild_suspect_alerts']
        assert 'pulm_suspect_ild_culprit:nitrofurantoin:high_notoriety_ild:hold_and_evaluate' in ild['ild_suspect_alerts']
        assert any('unitox_pulmonary:most' in a for a in ild['ild_suspect_alerts'])

        # 5. Direct PostgreSQL SQL query over UniTox Pulmonary facts in r_kb_facts
        kb_id = eng_sql.rdbms.reactive_kb_id(eng_sql.reactive._handle)
        most_drugs = {
            r[0] for r in eng_sql.rdbms.adapter.fetchall(
                "SELECT a1 FROM r_kb_facts WHERE kb_id = ? AND pred = 'unitox_pulm' AND a2 = 'most'",
                (kb_id,),
            )
        }
        assert len(most_drugs) >= 400
        assert {'amiodarone', 'bleomycin', 'methotrexate'} <= most_drugs
    finally:
        eng_sql.rdbms.close()
