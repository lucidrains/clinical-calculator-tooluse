import pytest

from clinical_calculator_tooluse.calculators import (
    CKDStage,
    KDIGOAKIStage,
    KFRERiskTier,
    ckd_epi_cr_cysc_egfr,
    kdigo_aki_stage,
    kfre,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.nephro_kb import (
    DEFAULT_NEPHRO_KB_PATH,
    build_nephro_engine,
    check_nephro_safety,
    load_nephro_kb,
)


def test_nephro_kb_provenance_and_audit():
    assert DEFAULT_NEPHRO_KB_PATH.exists()
    kb = load_nephro_kb()
    stats = kb['provenance']['stats']
    assert stats['diril_total'] == 317
    assert stats['diril_nephrotoxic'] == 171
    assert stats['diril_non_nephrotoxic'] == 146
    assert stats['unitox_renal_total'] >= 1500
    # Verify noisy IV fluids were filtered out of UniTox facts
    fact_keys = {f['key'] for f in kb['reactive']['facts']}
    assert not any(k.startswith(('unitox_renal:sodium_chloride:', 'unitox_renal:water:', 'unitox_renal:dextrose:')) for k in fact_keys)
    assert 'diril_status:vancomycin:nephrotoxic' in fact_keys
    assert 'diril_status:acetaminophen:non_nephrotoxic' in fact_keys

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_nephro_calculators_accuracy_and_units():
    # 1. CKD-EPI 2021 Cr-CysC (Inker NEJM 2021)
    r_cc = ckd_epi_cr_cysc_egfr(60, 'female', 1.2, 1.4)
    assert r_cc.score == pytest.approx(49.626, abs = 0.05)
    assert r_cc.interpretation == CKDStage.G3A
    # SI unit parity: 1.2 mg/dL = 106.08 umol/L; 1.4 mg/L = 0.14 mg/dL
    r_cc_si = ckd_epi_cr_cysc_egfr(60, 'female', 106.08, 0.14, serum_creatinine_unit = 'umol/L', cystatin_c_unit = 'mg/dL')
    assert r_cc_si.score == pytest.approx(r_cc.score, abs = 0.05)

    # 2. Tangri JAMA 2016 KFRE (4-var & 8-var, North America & Non-North America, mg/g & mg/mmol)
    k4 = kfre(60, 'male', 35.0, 300.0)
    assert k4.equation_vars == 4
    assert k4.risk_2yr_pct == pytest.approx(3.40, abs = 0.05)
    assert k4.risk_5yr_pct == pytest.approx(12.56, abs = 0.10)
    assert k4.classification == KFRERiskTier.NEPHROLOGY_REFERRAL

    k4_si = kfre(60, 'male', 35.0, 300.0 / 8.84, uacr_unit = 'mg/mmol')
    assert k4_si.risk_5yr_pct == pytest.approx(k4.risk_5yr_pct, abs = 0.05)

    k4_non_na = kfre(60, 'male', 35.0, 300.0, region = 'non_north_america')
    assert k4_non_na.risk_5yr_pct < k4.risk_5yr_pct

    k8 = kfre(65, 'male', 22.0, 800.0, albumin = 3.2, phosphorus = 5.1, bicarbonate = 19.0, calcium = 8.4)
    assert k8.equation_vars == 8
    assert k8.risk_2yr_pct > 25.0
    assert k8.classification in (KFRERiskTier.MULTIDISCIPLINARY, KFRERiskTier.KRT_PLANNING)

    # 3. KDIGO 2012 AKI staging
    assert kdigo_aki_stage(1.0, baseline_creatinine = 0.9).score == 0
    assert kdigo_aki_stage(1.3, baseline_creatinine = 1.0, creatinine_increase_48h = 0.3).classification == KDIGOAKIStage.STAGE_1
    assert kdigo_aki_stage(2.2, baseline_creatinine = 1.0).classification == KDIGOAKIStage.STAGE_2
    assert kdigo_aki_stage(3.1, baseline_creatinine = 1.0).classification == KDIGOAKIStage.STAGE_3
    assert kdigo_aki_stage(1.2, urine_output_ml_kg_h = 0.25, oliguria_hours = 24.0).classification == KDIGOAKIStage.STAGE_3
    assert kdigo_aki_stage(1.5, on_rrt = True).classification == KDIGOAKIStage.STAGE_3


def test_nephro_kdigo_aki_kfre_ninja_triple_whammy_nim_postgres_parity():
    eng_nim = build_nephro_engine(backend = 'nim')
    eng_sql = build_nephro_engine(backend = 'postgresql')
    try:
        # 1. Declarative KFRE 4-var & CKD CGA + Cr-CysC coalesce parity
        profile = dict(age_years = 60, sex = 'male', baselines = dict(serum_creatinine = 1.0))
        meas_ckd = dict(serum_creatinine = 2.1, cystatin_c = 1.85, uacr = 300.0)
        rn = eng_nim.run(patient_profile = profile, measurements = meas_ckd)['reactive']
        rs = eng_sql.run(patient_profile = profile, measurements = meas_ckd)['reactive']
        assert rs == rn
        egfr_cc = rn['derived_measurements']['nephro_egfr']
        expected_kfre = kfre(60, 'male', egfr_cc, 300.0)
        assert rn['derived_measurements']['kfre_2yr_pct'] == pytest.approx(expected_kfre.risk_2yr_pct, abs = 0.05)
        assert rn['derived_measurements']['kfre_5yr_pct'] == pytest.approx(expected_kfre.risk_5yr_pct, abs = 0.05)
        assert 'nephro_alert:kfre:nephrology_referral_5yr_gte_5pct' in rn['alerts']
        assert rn['outputs']['ckd_a_stage']['value'] == 'A3'
        # Baseline 1.0 -> current 2.1 = 2.1x -> KDIGO AKI Stage 2 via fact_agg(max)!
        assert rn['derived_measurements']['kdigo_aki_stage'] == 2.0
        assert rn['outputs']['kdigo_aki_stage']['value'] == 'Stage 2'

        # 2. NINJA >=3 nephrotoxins + Triple Whammy + Vanc/Pip-Tazo + syndrome-gated UniTox culprit + TMS retraction
        sess_n = eng_nim.start_session(patient_profile = dict(age_years = 68, sex = 'male', baselines = dict(serum_creatinine = 1.0)))
        sess_s = eng_sql.start_session(patient_profile = dict(age_years = 68, sex = 'male', baselines = dict(serum_creatinine = 1.0)))

        t1 = dict(
            reactive_facts = ['drug:vancomycin', 'drug:zosyn', 'drug:toradol', 'home_med:lisinopril', 'home_med:lasix'],
            measurements = dict(serum_creatinine = 2.2),
        )
        o1_n, o1_s = sess_n.update(**t1)['reactive'], sess_s.update(**t1)['reactive']
        assert o1_s == o1_n
        assert o1_n['derived_measurements']['kdigo_aki_stage'] == 2.0
        assert o1_n['derived_measurements']['ninja_nephrotoxin_count'] >= 3.0
        assert {
            'nephro_alert:ninja:high_nephrotoxin_burden:gte_3_agents',
            'nephro_avoid:ketorolac:nsaid_nephrotoxicity:aki_or_ckd_g3b_g5',
            'nephro_avoid:ketorolac:triple_whammy:ras_plus_diuretic_plus_nsaid',
            'nephro_caution:vancomycin:vancomycin_piptazo_aki_synergy:concurrent_piperacillin_tazobactam',
        } <= set(o1_n['alerts'])
        # Syndrome-gated UniTox culprit output fires during AKI
        assert any(a.startswith('nephro_suspect_aki_culprit:') for a in o1_n['alerts'])
        assert o1_n['outputs']['diril_nephrotoxin_vancomycin']['value'] == 'nephrotoxic'

        # Retract acute nephrotoxins & recover SCr -> AKI, NINJA >=3, Triple Whammy, and UniTox alerts cleanly retract!
        # (home_med furosemide/lisinopril remain below NINJA threshold <3)
        t2 = dict(
            retract_reactive_facts = ['drug:vancomycin', 'drug:zosyn', 'drug:toradol'],
            measurements = dict(serum_creatinine = 1.05),
        )
        o2_n, o2_s = sess_n.update(**t2)['reactive'], sess_s.update(**t2)['reactive']
        assert o2_s == o2_n
        assert o2_n['derived_measurements']['kdigo_aki_stage'] == 0.0
        assert o2_n['derived_measurements']['ninja_nephrotoxin_count'] < 3.0
        assert o2_n['alerts'] == []

        # 3. Direct PostgreSQL SQL query over FDA DIRIL + UniTox Renal facts in r_kb_facts
        kb_id = eng_sql.rdbms.reactive_kb_id(eng_sql.reactive._handle)
        overlap = eng_sql.rdbms.adapter.fetchall(
            "SELECT d.a1 AS drug, d.a2 AS diril_cls, u.a2 AS unitox_tier "
            "FROM r_kb_facts d "
            "JOIN r_kb_facts u ON u.kb_id = d.kb_id AND u.pred = 'unitox_renal' AND u.a1 = d.a1 "
            "WHERE d.kb_id = ? AND d.pred = 'diril_status' AND d.a2 = 'nephrotoxic' AND u.a2 = 'most' "
            "ORDER BY d.a1",
            (kb_id,),
        )
        assert len(overlap) >= 60
        assert ('vancomycin', 'nephrotoxic', 'most') in overlap
    finally:
        eng_sql.rdbms.close()


def test_nephro_mycin_backtracking_and_differential_nim_postgres_parity():
    eng_nim = build_nephro_engine(backend = 'nim')
    eng_sql = build_nephro_engine(backend = 'postgresql')
    try:
        # 1. Gout flare in CKD G4 (eGFR ~22): vetoes indomethacin + colchicine -> pivots to prednisone
        gout_kw = dict(
            backward_facts = {'patient.ckd_gout_flare': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(age_years = 72, sex = 'male'),
            measurements = dict(serum_creatinine = 3.0),
        )
        gn, gs = eng_nim.run(**gout_kw), eng_sql.run(**gout_kw)
        assert gn['safety_backtrack']['selected_regimen'] == 'prednisone'
        assert gs['safety_backtrack']['selected_regimen'] == 'prednisone'
        assert [v['regimen'] for v in gn['safety_backtrack']['vetoed_candidates']] == ['indomethacin', 'colchicine']

        # 2. CKD + Albuminuria with K+ 5.7: vetoes dual RAS + lisinopril+dapagliflozin -> pivots to dapagliflozin
        ckd_kw = dict(
            backward_facts = {'patient.ckd_albuminuria_tx': True},
            backward_goals = ('therapy.regimen',),
            measurements = dict(egfr = 38.0, potassium = 5.7),
        )
        cn, cs = eng_nim.run(**ckd_kw), eng_sql.run(**ckd_kw)
        assert cn['safety_backtrack']['selected_regimen'] == 'dapagliflozin'
        assert cs['safety_backtrack']['selected_regimen'] == 'dapagliflozin'
        assert [v['regimen'] for v in cn['safety_backtrack']['vetoed_candidates']] == [
            'lisinopril_plus_losartan', 'lisinopril_plus_dapagliflozin',
        ]

        # 3. Hyperkalemia binder with constipation: vetoes Kayexalate (SPS) -> pivots to Lokelma (SZC)
        hk_kw = dict(
            backward_facts = {'patient.hyperkalemia_binder': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(comorbidities = ['constipation']),
        )
        hn, hs = eng_nim.run(**hk_kw), eng_sql.run(**hk_kw)
        assert hn['safety_backtrack']['selected_regimen'] == 'sodium_zirconium_cyclosilicate'
        assert hs['safety_backtrack']['selected_regimen'] == 'sodium_zirconium_cyclosilicate'

        # 4. INTERNIST-1 Nephrology differential: Drug-induced AIN vs Glomerulonephritis
        ain_res = check_nephro_safety(
            drugs = ['gadodiamide'],
            measurements = dict(egfr = 22.0),
            present = ['aki_present', 'recent_culprit_drug_exposure', 'fever_rash_eosinophilia', 'sterile_pyuria_wbc_casts'],
            engine = eng_nim,
        )
        assert ain_res['contraindicated'] is True
        assert 'nephro_avoid:gadodiamide:nephrogenic_systemic_fibrosis:aki_or_egfr_lt_30' in ain_res['avoid_alerts']
        assert ain_res['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'acute_interstitial_nephritis'
    finally:
        eng_sql.rdbms.close()
