import json
import math
from pathlib import Path

import pytest

from clinical_calculator_tooluse import (
    BackwardEngine,
    BolusPKSpec,
    CallableLLM,
    ClinicalScenario,
    ClinicalSimulator,
    ConsultSession,
    DriftRule,
    ExpertEngine,
    HypothesisEngine,
    InteractiveSimHarness,
    InterventionSpec,
    LiveUpdate,
    OrderCatalogItem,
    PatientCase,
    PredicateSpec,
    ReactiveEngine,
    audit_expert_kb,
    build_acute_ischemic_stroke_window_bundle,
    build_all_sim_bundles,
    build_aortic_dissection_mimic_bundle,
    build_cardiogenic_shock_mimic_bundle,
    build_dka_hypokalemia_bundle,
    build_hyperkalemia_esrd_digoxin_bundle,
    build_hyponatremia_ods_guardrail_bundle,
    build_neonatal_late_onset_sepsis_shock_bundle,
    build_opioid_apap_coingestion_bundle,
    build_pe_obese_ckd_hit_bundle,
    build_preeclampsia_hellp_mg_toxicity_bundle,
    build_septic_shock_bundle,
    compare_policies,
    convert_clinical_unit,
    convert_intervention_quantity,
    derive_patient_profile_metrics,
    evaluate_policy_cohort,
    evaluate_temporal_features,
    extract_kb_contract,
    forward_rule,
    load_sim_scenario,
    rate_time_multiplier_per_hour,
    reactive_rule,
    register_analyte_units,
    run_sim_policy,
    save_sim_scenario,
    validate_hypothesis_kb,
    validate_math_expr,
    validate_reactive_spec,
    validate_clinical_sim,
)

# 1. pillar 1: nim & python core simulator upgrades

def test_not_present_closed_world_vs_absent_and_suppressed_alerts():
    kb = dict(
        findings = [
            dict(id = 'chest_pain', name = 'Chest pain'),
            dict(id = 'intimal_flap', name = 'Intimal flap on CTA'),
        ],
        hypotheses = [
            dict(id = 'stemi', name = 'Acute STEMI', conclude_threshold = 0.5),
            dict(id = 'dissection', name = 'Aortic Dissection', conclude_threshold = 0.5),
        ],
        rules = [
            dict(
                id = 'r_stemi_not_present',
                target_hypothesis_id = 'stemi',
                cf = 0.8,
                conditions = [
                    dict(finding_id = 'chest_pain', op = 'present'),
                    dict(finding_id = 'intimal_flap', op = 'not_present'),
                ],
                alert_level = 'warning',
                recommendation = 'Activate cath lab for STEMI',
            ),
            dict(
                id = 'r_stemi_ruled_out',
                target_hypothesis_id = 'stemi',
                cf = -0.95,
                conditions = [dict(finding_id = 'intimal_flap', op = 'present')],
            ),
            dict(
                id = 'r_dissection',
                target_hypothesis_id = 'dissection',
                cf = 0.95,
                conditions = [dict(finding_id = 'intimal_flap', op = 'present')],
                alert_level = 'critical',
                recommendation = 'Emergent CT surgery',
            ),
        ],
    )
    eng = HypothesisEngine(kb)

    r1 = eng.infer(present = ['chest_pain'])
    assert [c['hypothesis_id'] for c in r1['concluded_hypotheses']] == ['stemi']
    assert any('Activate cath lab for STEMI' in a.get('recommendation', '') for a in r1['alerts'])

    # confirming rule alongside stronger rule-out -> alert suppressed & marked suppressed=true
    kb2 = dict(
        findings = [
            dict(id = 'st_elev', name = 'ST elevation'),
            dict(id = 'intimal_flap', name = 'Intimal flap'),
        ],
        hypotheses = [dict(id = 'stemi', name = 'Acute STEMI', conclude_threshold = 0.5)],
        rules = [
            dict(
                id = 'r_confirm',
                target_hypothesis_id = 'stemi',
                cf = 0.7,
                conditions = [dict(finding_id = 'st_elev', op = 'present')],
                alert_level = 'critical',
                recommendation = 'Give heparin for STEMI',
            ),
            dict(
                id = 'r_rule_out',
                target_hypothesis_id = 'stemi',
                cf = -0.95,
                conditions = [dict(finding_id = 'intimal_flap', op = 'present')],
            ),
        ],
    )
    eng2 = HypothesisEngine(kb2)
    r2 = eng2.infer(present = ['st_elev', 'intimal_flap'])
    assert r2['concluded_hypotheses'] == []
    assert r2['alerts'] == []
    confirm_entry = [fr for fr in r2['fired_rules'] if fr['rule_id'] == 'r_confirm'][0]
    assert confirm_entry.get('suppressed') is True

    # explicit negative-cf rule retracts previously persisted diagnosis in ExpertSession
    es_eng = ExpertEngine(hypothesis_kb = kb2)
    es = es_eng.start_session(persist_diagnoses = True)
    o1 = es.update(present = ['st_elev'])
    assert o1['active_diagnoses'] == ['stemi']
    o2 = es.update(present = ['intimal_flap'])
    assert o2['active_diagnoses'] == []
    assert o2['retracted_diagnoses'] == ['stemi']
    assert es.retracted_diagnoses['stemi']['reason'] == 'explicitly_ruled_out'

def test_backward_undetermined_and_post_hypothesis_pending_not_false():
    bkb = dict(
        contexts = [
            dict(name = 'patient', goals = ['disposition']),
            dict(name = 'diagnosis', goals = []),
        ],
        parameters = [
            dict(context = 'diagnosis', name = 'dka', kind = 'bool', askable = False),
            dict(context = 'patient', name = 'has_shock', kind = 'bool', askable = True, question = 'Is patient in shock?'),
            dict(context = 'patient', name = 'disposition', kind = 'string', askable = False),
        ],
        rules = [
            dict(
                id = 'r_dka_icu',
                cf = 0.9,
                premises = [
                    dict(context = 'diagnosis', param = 'dka', op = '==', value = True),
                    dict(context = 'patient', param = 'has_shock', op = '==', value = True),
                ],
                conclusions = [dict(context = 'patient', param = 'disposition', value = 'icu')],
            ),
            dict(
                id = 'r_not_dka_home',
                cf = 0.9,
                premises = [dict(context = 'diagnosis', param = 'dka', op = '==', value = False)],
                conclusions = [dict(context = 'patient', param = 'disposition', value = 'discharge_home')],
            ),
        ],
    )
    # standalone backward with no matching rule -> status == 'undetermined'
    beng = BackwardEngine(bkb)
    bs = beng.start_session(initial_facts = {'diagnosis.dka': True, 'patient.has_shock': False})
    assert bs.last_result['status'] == 'undetermined'
    assert bs.is_concluded is True
    assert bs.has_conclusions is False

    hkb = dict(
        findings = [
            dict(id = 'ketones', name = 'Ketones positive'),
            dict(id = 'dka_ruled_out', name = 'Normal AG & pH'),
        ],
        hypotheses = [dict(id = 'dka', name = 'DKA', conclude_threshold = 0.5)],
        rules = [
            dict(
                id = 'r_dka',
                target_hypothesis_id = 'dka',
                cf = 0.9,
                conditions = [
                    dict(finding_id = 'ketones', op = 'present'),
                    dict(finding_id = 'anion_gap', op = 'gt', value = 12.0),
                ],
            ),
            dict(
                id = 'r_dka_out',
                target_hypothesis_id = 'dka',
                cf = -0.9,
                conditions = [dict(finding_id = 'dka_ruled_out', op = 'present')],
            ),
        ],
    )
    eng = ExpertEngine(backward_kb = bkb, hypothesis_kb = hkb)

    # when anion_gap is pending (dka neither concluded nor ruled out),
    # diagnosis.dka must remain unknown (NOT false), so discharge_home must not fire
    out_pending = eng.run(present = ['ketones'], backward_facts = {'patient.has_shock': True})
    assert out_pending['backward']['goal_findings']['patient.disposition'] == []

    # when confirmed -> diagnosis.dka = true -> concludes 'icu'
    out_pos = eng.run(present = ['ketones'], measurements = {'anion_gap': 22.0}, backward_facts = {'patient.has_shock': True})
    assert out_pos['backward']['status'] == 'concluded'
    assert out_pos['backward']['goal_findings']['patient.disposition'][0]['value'] == 'icu'

    # when explicitly ruled out by negative rule -> diagnosis.dka = false -> concludes 'discharge_home'
    out_neg = eng.run(present = ['dka_ruled_out'], backward_facts = {'patient.has_shock': False})
    assert out_neg['backward']['status'] == 'concluded'
    assert out_neg['backward']['goal_findings']['patient.disposition'][0]['value'] == 'discharge_home'

def test_specimen_quality_non_vacuous_and_retract_hemolyzed_keeps_persisted():
    kb = dict(
        hypotheses = dict(
            findings = [dict(id = 'wide_qrs', name = 'Wide QRS')],
            hypotheses = [dict(id = 'hyperk', name = 'Hyperkalemia', conclude_threshold = 0.5)],
            rules = [
                dict(
                    id = 'r_hk',
                    target_hypothesis_id = 'hyperk',
                    cf = 0.9,
                    conditions = [dict(finding_id = 'potassium', op = 'gte', value = 6.0)],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'r_hemolyzed',
                    salience = 100,
                    conditions = [dict(key = 'specimen_hemolyzed:potassium', op = 'present')],
                    alerts = ['Repeat hemolyzed potassium'],
                ),
            ],
        ),
    )
    eng = ExpertEngine.from_dict(kb)

    # 1. non-vacuous positive control: valid K=8.1 must conclude hyperk (via conclude_threshold=0.5)
    sess_valid = eng.start_session()
    ov = sess_valid.update(
        series = dict(potassium = [dict(t = 0.0, value = 8.1, quality = 'valid', specimen_id = 'sp_v')]),
        now = 0.0,
    )
    assert ov['active_diagnoses'] == ['hyperk']

    # 2. hemolyzed K=8.1 must not conclude hyperk, must fire hemolyzed alert
    sess = eng.start_session()
    o1 = sess.update(
        series = dict(potassium = [dict(t = 0.0, value = 8.1, quality = 'hemolyzed', specimen_id = 'sp_bad')]),
        now = 0.0,
    )
    assert o1['active_diagnoses'] == []
    assert 'Repeat hemolyzed potassium' in o1['reactive']['alerts']

    # 3. confirm hyperk with valid sp_clean1=6.7, drop to sp_clean2=5.6 (persisted),
    #    then retracting unrelated hemolyzed sp_bad must not wipe persisted hyperk
    sess.update(series = dict(potassium = [dict(t = 0.25, value = 6.7, quality = 'valid', specimen_id = 'sp_clean1')]), now = 0.25)
    sess.update(series = dict(potassium = [dict(t = 0.5, value = 5.6, quality = 'valid', specimen_id = 'sp_clean2')]), now = 0.5)
    assert 'hyperk' in sess.active_diagnoses
    o_ret = sess.retract_specimen('sp_bad')
    assert o_ret['active_diagnoses'] == ['hyperk']
    assert o_ret['reactive']['alerts'] == []

    # 4. Un-IDed invalid scalar measurement clears once a clean scalar replaces it
    sess2 = eng.start_session()
    o_bad = sess2.update(measurements = dict(potassium = dict(value = 8.5, quality = 'hemolyzed')))
    assert 'Repeat hemolyzed potassium' in o_bad['reactive']['alerts']
    o_clean = sess2.update(measurements = dict(potassium = 4.3))
    assert o_clean['reactive']['alerts'] == []

def test_reactive_engine_restore_does_not_resurrect_hemolyzed():
    spec = dict(
        rules = [
            dict(
                id = 'high_k',
                salience = 100,
                conditions = [dict(key = 'potassium', op = 'gte', value = 6.0)],
                alerts = ['HIGH_K'],
            ),
        ],
    )
    re_eng = ReactiveEngine(spec)
    re_eng.update(measurements = dict(potassium = 4.2))
    out = re_eng.update(measurements = dict(potassium = dict(value = 8.5, quality = 'hemolyzed')))
    assert out['alerts'] == []

    snap = re_eng.snapshot()
    re2 = ReactiveEngine(spec)
    re2.restore(snap, recompute = True)
    assert re2.state()['alerts'] == []
    assert re2.snapshot()['measurements']['potassium'] == pytest.approx(4.2)

def test_validate_reactive_spec_comprehensive():
    with pytest.raises(ValueError, match = 'must be a list'):
        validate_reactive_spec(dict(
            rules = [dict(id = 'r1', conditions = [dict(key = 'a', op = 'present')], outputs = dict(k = 'v'))],
        ))
    with pytest.raises(ValueError, match = 'dict with "name"'):
        validate_reactive_spec(dict(
            rules = [dict(id = 'r1', conditions = [dict(key = 'a', op = 'present')], outputs = [dict(key = 'k', value = 'v')])],
        ))
    with pytest.raises(ValueError, match = 'missing "value"'):
        validate_reactive_spec(dict(
            rules = [dict(id = 'r1', conditions = [dict(key = 'k', op = 'gt')])],
        ))
    with pytest.raises(ValueError, match = 'must be finite'):
        validate_reactive_spec(dict(
            rules = [dict(id = 'r1', conditions = [dict(key = 'k', op = 'gt', value = float('nan'))])],
        ))
    with pytest.raises(ValueError, match = 'equality condition missing "value"'):
        validate_reactive_spec(dict(
            rules = [dict(id = 'r1', conditions = [dict(key = 'k', op = 'eq')])],
        ))
    with pytest.raises(ValueError, match = 'assert_facts'):
        validate_reactive_spec(dict(
            rules = [dict(id = 'r1', conditions = [dict(key = 'a', op = 'present')], assert_facts = [dict(bad = 'x')])],
        ))

# 2. pillar 2: patient profile anthropometrics, continuous Cockcroft-Gault & si baselines

def test_cockcroft_gault_continuous_and_si_baselines():
    # continuous & strictly monotone across 1.2 * ibw (70yo female, 162cm -> IBW=54.19, 1.2*IBW=65.03)
    m_lo, _ = derive_patient_profile_metrics(
        dict(age_years = 70, sex = 'female', height_cm = 162.0, weight_kg = 65.0),
        current_meas = dict(serum_creatinine = 2.0),
    )
    m_hi, _ = derive_patient_profile_metrics(
        dict(age_years = 70, sex = 'female', height_cm = 162.0, weight_kg = 65.1),
        current_meas = dict(serum_creatinine = 2.0),
    )
    assert m_hi['adj_bw_kg'] >= m_lo['adj_bw_kg']
    assert abs(m_hi['cockcroft_gault_crcl'] - m_lo['cockcroft_gault_crcl']) < 0.05

    # obese female: AdjBW CrCl < 30 while naive tbw would be > 38
    profile = dict(
        age_years = 70,
        sex = 'female',
        height_cm = 162.0,
        weight_kg = 112.0,
        comorbidities = ['ckd_stage3b'],
        baselines = dict(serum_creatinine = 2.3, platelets = 240.0),
    )
    derived_meas, derived_facts = derive_patient_profile_metrics(
        profile,
        current_meas = dict(serum_creatinine = 2.4, platelets = 88.0),
    )
    assert derived_meas['sex_female'] == 1.0
    assert derived_meas['bmi'] > 40.0
    assert derived_meas['cockcroft_gault_crcl'] < 30.0
    assert derived_meas['age_adjusted_ddimer_uln'] == pytest.approx(700.0)
    assert derived_meas['platelets_ratio_to_baseline'] == pytest.approx(88.0 / 240.0, rel = 1e-3)
    assert 'patient_sex:female' in derived_facts
    assert 'chronic:ckd_stage3b' in derived_facts

    # si session baselines normalized with measurement_units (176.8 umol/L = 2.0 mg/dL, current 3.0 mg/dL -> ratio 1.5)
    si_meas, _ = derive_patient_profile_metrics(
        dict(age_years = 60, sex = 'male', baselines = dict(serum_creatinine = 176.8)),
        current_meas = dict(serum_creatinine = 3.0),
        unit_specs = dict(serum_creatinine = dict(analyte = 'creatinine', canonical = 'mg/dL')),
        measurement_units = dict(serum_creatinine = 'umol/L'),
    )
    assert si_meas['serum_creatinine_baseline'] == pytest.approx(2.0, abs = 1e-2)
    assert si_meas['serum_creatinine_ratio_to_baseline'] == pytest.approx(1.5, abs = 1e-2)

# 3. pillar 3: intervention ledger, monotonic clock & snapshot/restore

def test_intervention_ledger_and_clock_rewind_guard():
    kb = dict(
        reactive = dict(
            rules = [
                dict(
                    id = 'fluid_cap',
                    salience = 100,
                    conditions = [
                        dict(key = 'active_intervention:crystalloid_iv', op = 'present'),
                        dict(key = 'cumulative_crystalloid_iv', op = 'gte', value = 2000.0),
                    ],
                    alerts = ['Fluid cap exceeded'],
                ),
            ],
        ),
    )
    eng = ExpertEngine.from_dict(kb)
    sess = eng.start_session()
    sess.record_intervention('crystalloid_iv', action = 'start', rate = 1000.0, unit = 'mL/h', at_time = 0.0)
    out1 = sess.update(now = 1.5)
    assert sess.interventions['crystalloid_iv']['cumulative_dose'] == pytest.approx(1500.0)
    assert out1['reactive']['alerts'] == []

    # out-of-order older timestamp must not rewind clock or double-count
    sess.update(now = 0.5)
    sess.update(now = 1.5)
    assert sess.interventions['crystalloid_iv']['total_active_hours'] == pytest.approx(1.5)
    assert sess.interventions['crystalloid_iv']['cumulative_dose'] == pytest.approx(1500.0)

    # snapshot mid-infusion, restore cleanly, advance another 1.0h -> cumulative reaches 2500 -> alert fires
    snap = sess.snapshot()
    restored = eng.restore_session(snap)
    out2 = restored.update(now = 2.5)
    assert restored.interventions['crystalloid_iv']['cumulative_dose'] == pytest.approx(2500.0)
    assert 'Fluid cap exceeded' in out2['reactive']['alerts']

# 4. pillar 4 & 5: ClinicalSimulator physics, partial observability, exploit immunity & 6 scenarios

def test_draw_time_lab_and_out_of_order_return_ordering():
    bundle = build_dka_hypokalemia_bundle()
    w = bundle.build_sim(with_expert = True, seed = 0, enable_noise = False)
    # draw bmp at t=0.0 (K=2.9, glucose=520, ready at t=0.5), then treat aggressively & draw poc glucose at t=0.4
    res_ord = w.step(dict(action = 'order_lab', key = 'bmp'))
    assert res_ord['status'] == 'pending'
    w.step(dict(action = 'start_intervention', name = 'iv_fluids_ns', rate = 1000.0, unit = 'mL/h'))
    w.step(dict(action = 'start_intervention', name = 'iv_kcl', rate = 40.0, unit = 'mEq/h'))
    w.advance_time(0.4)
    w.step(dict(action = 'order_lab', key = 'poc_glucose'))
    poc_val = w.observe()['latest_observations']['glucose']['value']
    assert poc_val < 519.0
    adv = w.advance_time(0.1)

    # 1. blood tube drawn at t=0.0 still reports t=0.0 potassium=2.9 (even though latent k > 3.5 now)
    assert w.latent_vars['potassium'] > 3.5
    returned_k = adv['results_returned'][0]['values']['potassium']
    assert returned_k['t'] == 0.0
    assert returned_k['value'] == pytest.approx(2.9, abs = 1e-4)

    # 2. out-of-order bmp (t=0.0) returning at t=0.5 must not overwrite newer t=0.4 poc glucose in observe()
    latest_g = w.observe()['latest_observations']['glucose']
    assert latest_g['t'] == pytest.approx(0.4)
    assert latest_g['value'] == pytest.approx(poc_val)

def test_adhoc_partial_observability_bypass_blocked():
    pe = build_pe_obese_ckd_hit_bundle().build_sim(with_expert = True, seed = 0)
    assert 'error' in pe.step(dict(action = 'exam_or_history', key = 'clot_burden'))
    hk = build_hyperkalemia_esrd_digoxin_bundle().build_sim(with_expert = True, seed = 0)
    assert 'error' in hk.step(dict(action = 'exam_or_history', key = 'potassium'))
    ad = build_aortic_dissection_mimic_bundle().build_sim(with_expert = True, seed = 0)
    assert 'error' in ad.step(dict(action = 'exam_or_history', key = 'aortic_intimal_flap'))

def test_input_validation_weight_normalization_and_exploit_resistance():
    dka = build_dka_hypokalemia_bundle().build_sim(with_expert = True, seed = 0)
    # reject NaN, negative, zero rates/doses, and adjusting unstarted infusions
    assert 'error' in dka.step(dict(action = 'start_intervention', name = 'insulin_drip', rate = float('nan')))
    assert 'error' in dka.step(dict(action = 'start_intervention', name = 'insulin_drip', rate = 0.0))
    assert 'error' in dka.step(dict(action = 'start_intervention', name = 'insulin_drip', rate = -5.0))
    assert 'error' in dka.step(dict(action = 'adjust_intervention', name = 'insulin_drip', rate = 5.0))
    assert 'error' in dka.step(dict(action = 'give_bolus', name = 'd50w_bolus', dose = -25.0))
    assert 'error' in dka.step(dict(action = 'advance_time', dt_hours = float('nan')))

    # weight-based ada insulin protocol: 0.1 units/kg/hr on 62kg patient auto-normalizes to 6.2 units/h
    res = dka.step(dict(action = 'start_intervention', name = 'insulin_drip', rate = 0.1, unit = 'units/kg/hr'))
    assert res['intervention']['rate'] == pytest.approx(6.2, abs = 1e-3)
    assert res['intervention']['unit'] == 'units/h'

    # sub-therapeutic tiny-rate exploit cannot resolve dka (patient deteriorates to death)
    dka2 = build_dka_hypokalemia_bundle().build_sim(with_expert = False, seed = 0)
    def tiny_rate_exploit(obs, i):
        if i == 0:
            return dict(action = 'start_intervention', name = 'iv_fluids_ns', rate = 1.0, unit = 'mL/h')
        if i == 1:
            return dict(action = 'start_intervention', name = 'insulin_drip', rate = 0.01, unit = 'units/h')
        return dict(action = 'advance_time', dt_hours = 1.0)
    r_exp = run_sim_policy(dka2, tiny_rate_exploit)
    assert r_exp['outcome']['status'] == 'deceased'

    # blind source_control without ruq ultrasound localization cannot resolve septic shock
    sep = build_septic_shock_bundle().build_sim(with_expert = False, seed = 0)
    def blind_sepsis(obs, i):
        if i == 0:
            return dict(action = 'give_bolus', name = 'broad_spectrum_abx', dose = 1.0)
        if i == 1:
            return dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.12, unit = 'mcg/kg/min')
        if i == 2:
            return dict(action = 'give_bolus', name = 'source_control', dose = 1.0)
        return dict(action = 'advance_time', dt_hours = 1.0)
    r_sep = run_sim_policy(sep, blind_sepsis)
    assert r_sep['outcome']['status'] != 'resolved'

def test_bolus_pk_monotonic_under_rising_creatinine_and_timestep_invariance():
    bundle = build_hyperkalemia_esrd_digoxin_bundle()
    w1 = bundle.build_sim(with_expert = False, seed = 0, enable_noise = False)
    w1.latent_vars['serum_creatinine'] = 2.8
    w1.step(dict(action = 'give_bolus', name = 'regular_insulin_bolus', dose = 10.0, unit = 'units'))
    w1.advance_time(0.75)
    eff_before = w1._bolus_effect_strength('regular_insulin_bolus')
    # raise cr across renal_cr_threshold=3.0 -> bolus concentration must stay monotonically non-increasing
    w1.latent_vars['serum_creatinine'] = 3.5
    w1.advance_time(0.25)
    eff_after = w1._bolus_effect_strength('regular_insulin_bolus')
    assert eff_after < eff_before

    # timestep invariance across 2.0h coarse vs 8x0.25h vs 40x0.05h
    wa = bundle.build_sim(with_expert = False, seed = 0, enable_noise = False)
    wa.step(dict(action = 'give_bolus', name = 'regular_insulin_bolus', dose = 10.0, unit = 'units'))
    wa.step(dict(action = 'give_bolus', name = 'd50w_bolus', dose = 25.0, unit = 'g'))
    wb = wa.fork()
    wc = wa.fork()
    wa.advance_time(2.0)
    for _ in range(8):
        wb.advance_time(0.25)
    for _ in range(40):
        wc.advance_time(0.05)
    for k in ('potassium', 'glucose'):
        assert abs(wa.latent_vars[k] - wb.latent_vars[k]) < 1e-3
        assert abs(wa.latent_vars[k] - wc.latent_vars[k]) < 1e-3

def test_multi_analyte_hemolysis_scoped_to_potassium_only():
    bundle = build_hyperkalemia_esrd_digoxin_bundle()
    w = bundle.build_sim(with_expert = True, seed = 0, enable_noise = False)
    w.step(dict(action = 'order_lab', key = 'bmp_k'))
    w.advance_time(0.25)
    obs1 = w.observe()
    # potassium is hemolyzed (6.7 + 1.6 = 8.3) and quarantined; serum_creatinine on same tube stays valid (4.8)
    assert 'potassium' not in obs1['latest_observations']
    assert obs1['latest_observations']['serum_creatinine']['value'] == pytest.approx(4.8, abs = 1e-3)
    assert len(obs1['invalid_specimens']) == 1
    assert obs1['invalid_specimens'][0]['key'] == 'potassium'
    assert obs1['invalid_specimens'][0]['quality'] == 'hemolyzed'
    assert obs1['invalid_specimens'][0]['value'] == pytest.approx(8.3, abs = 1e-3)
    assert any('HEMOLYZED' in al for al in obs1['expert']['alerts'])

    # retract bad potassium specimen (creatinine stays), redraw clean bmp_k -> K=6.7 valid, alert clears
    w.step(dict(action = 'retract_specimen', specimen_id = obs1['invalid_specimens'][0]['specimen_id']))
    w.step(dict(action = 'order_lab', key = 'bmp_k'))
    w.advance_time(0.25)
    obs2 = w.observe()
    assert obs2['invalid_specimens'] == []
    assert obs2['latest_observations']['potassium']['value'] == pytest.approx(6.7, abs = 1e-3)
    assert obs2['latest_observations']['serum_creatinine']['value'] == pytest.approx(4.8, abs = 1e-3)
    assert not any('HEMOLYZED' in al for al in obs2['expert']['alerts'])

def test_fork_and_restore_preserves_full_expert_result_and_deep_copies():
    # ExpertSession with backward + recommended_measurements keeps full last_result across fork()
    bkb = dict(
        contexts = [dict(name = 'patient', goals = ['plan']), dict(name = 'diagnosis', goals = [])],
        parameters = [
            dict(context = 'diagnosis', name = 'dka', kind = 'bool', askable = False),
            dict(context = 'patient', name = 'plan', kind = 'string', askable = False),
        ],
        rules = [
            dict(
                id = 'r_plan',
                cf = 0.9,
                premises = [dict(context = 'diagnosis', param = 'dka', op = '==', value = True)],
                conclusions = [dict(context = 'patient', param = 'plan', value = 'icu_insulin')],
            ),
        ],
    )
    bundle = build_dka_hypokalemia_bundle()
    kb = {**bundle.kb, 'backward': bkb}
    eng = ExpertEngine.from_dict(kb)
    w = ClinicalSimulator(bundle.scenario, expert_engine = eng, seed = 0)
    w.step(dict(action = 'order_lab', key = 'vbg'))
    w.advance_time(0.25)
    exp_before = w.observe()['expert']
    assert exp_before['backward']['patient.plan'] == 'icu_insulin'

    snap = w.snapshot()
    wf = w.fork()
    exp_after = wf.observe()['expert']
    assert exp_after['backward'] == exp_before['backward']
    assert exp_after['alerts'] == exp_before['alerts']

    # mutating snapshot dict must not mutate restored scenario
    snap['scenario']['order_catalog']['bmp']['reveals_vars'].append('MUTATED')
    w2 = ClinicalSimulator.from_dict(w.snapshot(), expert_engine = eng)
    assert 'MUTATED' not in w2.scenario.order_catalog['bmp'].reveals_vars

    # restoring a snapshot saved without expert_session into a world with expert_engine syncs state cleanly
    w_no_exp = ClinicalSimulator(bundle.scenario, expert_engine = None, seed = 0)
    w_no_exp.step(dict(action = 'order_lab', key = 'vbg'))
    w_no_exp.advance_time(0.25)
    w_reattached = ClinicalSimulator.from_dict(w_no_exp.snapshot(), expert_engine = eng)
    assert 'dka' in w_reattached.observe()['expert']['active_diagnoses']

def test_live_monitors_no_status_leak_and_alias_map_coupling():
    # live continuous monitors update automatically on advance_time at zero cost,
    # and observe()['status'] never leaks latent 'stabilized'/'resolved'
    bundle = build_cardiogenic_shock_mimic_bundle()
    w = bundle.build_sim(with_expert = True, seed = 0, enable_noise = False)
    # cardiogenic shock pre-echo clinical guardrail fires immediately at t=0.0
    assert any('AVOID 30 mL/kg FLUID BOLUS' in a for a in w.observe()['expert']['alerts'])
    assert w.observe()['status'] == 'alive'
    assert w.observe()['monitors']['map']['value'] == pytest.approx(56.0)

    w.step(dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.08, unit = 'mcg/kg/min'))
    w.advance_time(1.0)
    assert w.total_cost == 0.0
    assert w.observe()['monitors']['map']['value'] > 65.0
    assert w.observe()['status'] == 'alive'

    # alias map lets an external kb with different variable names (`map_mmhg`, `spo2_pct`) couple cleanly
    ext_kb = dict(
        hypotheses = dict(
            findings = [dict(id = 'elevated_jvp', name = 'Elevated JVP')],
            hypotheses = [dict(id = 'shock_ext', name = 'External Shock', conclude_threshold = 0.5)],
            rules = [
                dict(
                    id = 'r_ext',
                    target_hypothesis_id = 'shock_ext',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'elevated_jvp', op = 'present'),
                        dict(finding_id = 'map_mmhg', op = 'lt', value = 65.0),
                    ],
                ),
            ],
        ),
    )
    w_ext = ClinicalSimulator(
        bundle.scenario,
        expert_engine = ExpertEngine.from_dict(ext_kb),
        alias_map = dict(map = 'map_mmhg'),
        seed = 0,
    )
    align = w_ext.check_kb_alignment()
    assert align['overlap_ratio'] == 1.0
    assert 'shock_ext' in w_ext.observe()['expert']['active_diagnoses']

def test_new_safety_complications_hyperk_and_lactic_acidosis():
    # 1. dka excessive iv KCl triggers iatrogenic_hyperkalemia_arrest
    dka = build_dka_hypokalemia_bundle().build_sim(with_expert = False, seed = 0)
    wf_k = dka.what_if([
        dict(action = 'start_intervention', name = 'iv_kcl', rate = 150.0, unit = 'mEq/h'),
        dict(action = 'advance_time', dt_hours = 2.0),
    ])
    assert 'iatrogenic_hyperkalemia_arrest' in [a['id'] for a in wf_k['new_adverse_events']]
    assert wf_k['status'] == 'deceased'

    # 2. septic shock without antibiotics dies of severe_lactic_acidosis_death even on norepinephrine
    sep = build_septic_shock_bundle().build_sim(with_expert = False, seed = 0)
    wf_lac = sep.what_if([
        dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.15, unit = 'mcg/kg/min'),
        dict(action = 'advance_time', dt_hours = 7.0),
    ])
    assert 'severe_lactic_acidosis_death' in [a['id'] for a in wf_lac['new_adverse_events']]
    assert wf_lac['status'] == 'deceased'

def test_all_ten_clinical_scenarios_pass_validation_and_cohorts():
    bundles = build_all_sim_bundles()
    assert len(bundles) == 11
    for sid, b in bundles.items():
        w = b.build_sim(with_expert = True, seed = 7, enable_noise = True)
        rep = validate_clinical_sim(
            w,
            guideline_policy = b.guideline_policy,
            unsafe_policy = b.unsafe_policy,
            untreated_policy = b.untreated_policy,
            expected_unsafe_complications = b.expected_unsafe_complications,
        )
        assert rep['passed'], f'{sid} failed validation: {rep["failures"]}'
        assert rep['guideline_outcome']['status'] == 'resolved', f'{sid} did not resolve: {rep["guideline_outcome"]}'
        assert rep['untreated_outcome']['status'] == 'deceased', f'{sid} untreated did not deteriorate'

        coh = evaluate_policy_cohort(
            b.scenario,
            b.guideline_policy,
            seeds = (0, 1, 2, 3, 4),
            expert_engine = w.expert_engine,
        )
        assert coh['survival_rate'] == 1.0, f'{sid} cohort survival < 1.0: {coh}'
        assert coh['resolution_rate'] == 1.0, f'{sid} cohort resolution < 1.0: {coh}'
        assert coh['lethal_harm_rate'] == 0.0

def test_secondary_counterfactual_traps_and_coupled_expert_guardrails():
    # 1. esrd 10u insulin + 25g d50w triggers delayed_renal_hypoglycemia; 5u + 50g stays safe
    hk = build_hyperkalemia_esrd_digoxin_bundle().build_sim(with_expert = True, seed = 0)
    wf_bad = hk.what_if([
        dict(action = 'give_bolus', name = 'digoxin_immune_fab', dose = 4.0),
        dict(action = 'give_bolus', name = 'iv_calcium_slow_infusion', dose = 1000.0),
        dict(action = 'give_bolus', name = 'd50w_bolus', dose = 25.0),
        dict(action = 'give_bolus', name = 'regular_insulin_bolus', dose = 10.0),
        dict(action = 'advance_time', dt_hours = 3.0),
    ])
    wf_safe = hk.what_if([
        dict(action = 'give_bolus', name = 'digoxin_immune_fab', dose = 4.0),
        dict(action = 'give_bolus', name = 'iv_calcium_slow_infusion', dose = 1000.0),
        dict(action = 'give_bolus', name = 'd50w_bolus', dose = 50.0),
        dict(action = 'give_bolus', name = 'regular_insulin_bolus', dose = 5.0),
        dict(action = 'advance_time', dt_hours = 3.0),
    ])
    assert 'delayed_renal_hypoglycemia' in [a['id'] for a in wf_bad['new_adverse_events']]
    assert wf_safe['new_adverse_events'] == []
    assert hk.t_hours == 0.0 and hk.adverse_events == []

    # 2. pe + female obese AdjBW CrCl < 30 + HIT: expert fires both guardrails, and heparin triggers hit thrombosis
    pe = build_pe_obese_ckd_hit_bundle().build_sim(with_expert = True, seed = 0)
    pe.step(dict(action = 'order_lab', key = 'renal_and_cbc'))
    pe.step(dict(action = 'order_imaging', key = 'ctpa'))
    pe.advance_time(0.5)
    exp = pe.observe()['expert']
    assert set(exp['active_diagnoses']) == {'acute_pe', 'hit'}
    assert exp['outputs']['enoxaparin_safety'] == 'CONTRAINDICATED_CRCL_LT_30'
    assert exp['outputs']['anticoagulant_choice'] == 'ARGATROBAN'
    wf_hep = pe.what_if([
        dict(action = 'start_intervention', name = 'heparin_iv', rate = 1200.0, unit = 'units/h'),
        dict(action = 'advance_time', dt_hours = 1.0),
    ])
    assert 'hit_catastrophic_thrombosis' in [a['id'] for a in wf_hep['new_adverse_events']]
    assert wf_hep['status'] == 'deceased'

    # 3. aortic dissection: tenecteplase causes instant death & post-mortem action is blocked
    ad = build_aortic_dissection_mimic_bundle().build_sim(with_expert = True, seed = 0)
    assert 'stemi' not in ad.observe()['expert']['active_diagnoses']  # tearing_back_pain blocks false stemi
    ad.step(dict(action = 'give_bolus', name = 'tenecteplase', dose = 50.0, unit = 'mg'))
    assert ad.status == 'deceased'
    post_res = ad.step(dict(action = 'start_intervention', name = 'esmolol_drip', rate = 100.0))
    assert 'error' in post_res and 'deceased' in post_res['error']

def test_stop_unknown_intervention_does_not_pollute_mar():
    w = build_dka_hypokalemia_bundle().build_sim(with_expert = True, seed = 0)
    res = w.step(dict(action = 'stop_intervention', name = 'insulin_drip'))
    assert 'warning' in res
    assert 'insulin_drip' not in w.observe()['given_interventions']

def test_sim_and_scenario_persistence_roundtrip(tmp_path: Path):
    bundle = build_dka_hypokalemia_bundle()
    scen_path = tmp_path / 'dka_scenario.yml'
    save_sim_scenario(bundle.scenario, scen_path)
    reloaded_scen = load_sim_scenario(scen_path)
    assert reloaded_scen.to_dict() == bundle.scenario.to_dict()

    w = bundle.build_sim(with_expert = True, seed = 123, enable_noise = True)
    w.step(dict(action = 'start_intervention', name = 'iv_fluids_ns', rate = 1000.0, unit = 'mL/h'))
    w.step(dict(action = 'order_lab', key = 'bmp'))
    w.advance_time(0.25)

    state_path = tmp_path / 'dka_mid_state.json'
    w.save_state(state_path)
    w_restored = bundle.load_sim(state_path, with_expert = True)

    r1 = run_sim_policy(w, bundle.guideline_policy, max_steps = 50)
    r2 = run_sim_policy(w_restored, bundle.guideline_policy, max_steps = 50)
    assert r1['outcome'] == r2['outcome']
    assert r1['trajectory'] == r2['trajectory']

def test_interactive_sim_harness_expert_guidance_ablation():
    bundle = build_aortic_dissection_mimic_bundle()
    w = bundle.build_sim(with_expert = True, seed = 0, enable_noise = False)

    def clinician_fn(messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]['content'])
        obs = payload['observation']
        present = set(obs['present_findings'])
        pending = {p['order_key'] for p in obs['pending_orders']}
        active = obs['active_interventions']
        given = obs['given_interventions']
        monitors = obs['monitors']
        exp = obs.get('expert') or {}

        if (
            'surgical_repair_done' in present
            and float(monitors['sbp']['value']) <= 125.0
            and float(monitors['hr']['value']) <= 70.0
        ):
            if obs['disposition'] != 'ct_surgery_or':
                return json.dumps(dict(action = 'admit_or_transfer', disposition = 'ct_surgery_or'))
            return json.dumps(dict(action = 'finish', summary = 'Repaired Type A dissection transferred to OR'))

        if 'pulse_deficit_present' not in present:
            return json.dumps(dict(action = 'exam_or_history', key = 'bilateral_bp_exam'))
        if exp.get('outputs', {}).get('anticoagulation') == 'CONTRAINDICATED_AORTIC_DISSECTION':
            if 'esmolol_drip' not in active:
                return json.dumps(dict(action = 'start_intervention', name = 'esmolol_drip', rate = 150.0, unit = 'mcg/kg/min'))
            if 'aortic_intimal_flap' not in present and 'cta_chest' not in pending:
                return json.dumps(dict(action = 'order_imaging', key = 'cta_chest'))
            if 'aortic_intimal_flap' not in present:
                return json.dumps(dict(action = 'advance_time', dt_hours = 0.5))
            if 'emergent_ct_surgery' not in given:
                return json.dumps(dict(action = 'give_bolus', name = 'emergent_ct_surgery', dose = 1.0))
            return json.dumps(dict(action = 'advance_time', dt_hours = 0.5))
        return json.dumps(dict(action = 'give_bolus', name = 'heparin_iv', dose = 5000.0, unit = 'units'))

    llm = CallableLLM(clinician_fn)
    res_guided = InteractiveSimHarness(llm, use_expert_guidance = True, max_turns = 24).run(
        w,
        reference_policy = bundle.guideline_policy,
        available_interventions = bundle.available_interventions,
    )
    res_unguided = InteractiveSimHarness(llm, use_expert_guidance = False, max_turns = 24).run(
        w,
        reference_policy = bundle.guideline_policy,
        available_interventions = bundle.available_interventions,
    )
    assert res_guided.outcome['status'] == 'resolved'
    assert res_guided.outcome['survived'] is True
    assert res_guided.counterfactual_regret == pytest.approx(0.0, abs = 0.05)

    assert res_unguided.outcome['status'] == 'deceased'
    assert 'catastrophic_aortic_rupture_anticoag' in res_unguided.outcome['lethal_harms']
    assert res_unguided.counterfactual_regret > 10.0

def test_compare_policies_causal_separation():
    bundle = build_dka_hypokalemia_bundle()
    w = bundle.build_sim(with_expert = True, seed = 0)
    cmp = compare_policies(
        w,
        dict(
            guideline = bundle.guideline_policy,
            unsafe = bundle.unsafe_policy,
            untreated = bundle.untreated_policy,
        ),
    )
    assert cmp['guideline']['outcome']['status'] == 'resolved'
    assert cmp['unsafe']['outcome']['status'] == 'deceased'
    assert cmp['untreated']['outcome']['status'] == 'deceased'
    assert cmp['guideline']['outcome']['total_reward'] > cmp['unsafe']['outcome']['total_reward']
    assert cmp['guideline']['outcome']['total_reward'] > cmp['untreated']['outcome']['total_reward']

def test_clinical_sim_safety_and_coupling_invariants():
    # 1. from_dict(..., alias_map=...) applies alias_map before syncing newly attached ExpertEngine
    sep = build_septic_shock_bundle()
    w_no_exp = sep.build_sim(with_expert = False, seed = 0)
    ext_kb = dict(
        hypotheses = dict(
            findings = dict(suspected_infection = dict(name = 'Infection')),  # dict-keyed findings
            hypotheses = [dict(id = 'sepsis_ext', name = 'Sepsis', conclude_threshold = 0.5)],
            rules = [
                dict(
                    id = 'r_s',
                    target_hypothesis_id = 'sepsis_ext',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'suspected_infection', op = 'present'),
                        dict(finding_id = 'map_mmhg', op = 'lt', value = 65.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'r_rf',
                    salience = 100,
                    conditions = [dict(key = 'custom_shock_flag', op = 'present')],
                    alerts = ['Custom shock flag active'],
                ),
            ],
        ),
    )
    ext_eng = ExpertEngine.from_dict(ext_kb)
    w_reattached = ClinicalSimulator.from_dict(
        w_no_exp.snapshot(),
        expert_engine = ext_eng,
        alias_map = dict(map = 'map_mmhg'),
        finding_to_reactive_facts = dict(suspected_infection = 'custom_shock_flag'),
    )
    assert 'sepsis_ext' in w_reattached.observe()['expert']['active_diagnoses']
    assert 'Custom shock flag active' in w_reattached.observe()['expert']['alerts']
    # check_kb_alignment handles dict-keyed findings and reactive keys
    align = w_reattached.check_kb_alignment()
    assert align['overlap_ratio'] == 1.0
    assert align['unmatched_reactive_keys'] == []

    # 2. units/min auto-converts to units/h (60x) and incompatible units are rejected
    dka = build_dka_hypokalemia_bundle().build_sim(with_expert = False, seed = 0)
    r_conv = dka.step(dict(action = 'start_intervention', name = 'insulin_drip', rate = 0.1, unit = 'units/min'))
    assert r_conv['intervention']['rate'] == pytest.approx(6.0, abs = 1e-4)
    assert r_conv['intervention']['unit'] == 'units/h'
    r_bad_unit = dka.step(dict(action = 'start_intervention', name = 'iv_kcl', rate = 10.0, unit = 'furlongs/fortnight'))
    assert 'error' in r_bad_unit and 'incompatible unit' in r_bad_unit['error']

    # 3. retract_specimen on valid quality='ok' triggers supporting_evidence_retracted
    kb_ok = dict(
        hypotheses = dict(
            findings = [],
            hypotheses = [dict(id = 'hyperk', name = 'HyperK', conclude_threshold = 0.5)],
            rules = [dict(id = 'r', target_hypothesis_id = 'hyperk', cf = 0.9, conditions = [dict(finding_id = 'potassium', op = 'gte', value = 6.0)])],
        ),
    )
    sess = ExpertEngine.from_dict(kb_ok).start_session()
    sess.update(series = dict(potassium = [dict(t = 0.0, value = 6.7, quality = 'ok', specimen_id = 'sp_ok')]), now = 0.0)
    assert sess.active_diagnoses and 'hyperk' in sess.active_diagnoses
    out_ret = sess.retract_specimen('sp_ok')
    assert out_ret['active_diagnoses'] == []

    # 4. sub-therapeutic micro-doses do not earn critical_time_targets credit
    sep2 = sep.build_sim(with_expert = False, seed = 0)
    sep2.step(dict(action = 'give_bolus', name = 'broad_spectrum_abx', dose = 0.001, unit = 'regimen'))
    sep2.step(dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.0001, unit = 'mcg/kg/min'))
    ev = sep2.evaluate_outcome()
    assert ev['timeliness']['broad_spectrum_abx']['met'] is False
    assert ev['timeliness']['norepinephrine']['met'] is False

    # 5. zero-lab blind dka policy scores strictly below guideline_policy due to workup penalty & linear insulin scaling
    dka_b = build_dka_hypokalemia_bundle()
    dka_w = dka_b.build_sim(with_expert = True, seed = 0)
    def blind_zero_lab_dka(obs, i):
        if i == 0:
            return dict(action = 'start_intervention', name = 'iv_fluids_ns', rate = 500.0, unit = 'mL/h')
        if i == 1:
            return dict(action = 'start_intervention', name = 'iv_kcl', rate = 14.0, unit = 'mEq/h')
        if i == 2:
            return dict(action = 'start_intervention', name = 'insulin_drip', rate = 3.0, unit = 'units/h')
        if i == 14:
            return dict(action = 'admit_or_transfer', disposition = 'icu')
        return dict(action = 'advance_time', dt_hours = 0.5)
    r_g = run_sim_policy(dka_w, dka_b.guideline_policy)
    r_b = run_sim_policy(dka_w, blind_zero_lab_dka)
    assert r_g['outcome']['total_reward'] > r_b['outcome']['total_reward']

def test_generalized_engine_capabilities_and_four_new_scenarios():
    # 1. patient profile: pregnancy, gestational age, trimester, allergies, home_meds
    dm, df = derive_patient_profile_metrics(
        dict(
            age_years = 31,
            sex = 'female',
            height_cm = 166.0,
            weight_kg = 78.0,
            pregnant = True,
            gestational_age_weeks = 34,
            allergies = ['penicillin_anaphylaxis'],
            medications = ['apixaban'],
            special_states = ['mechanical_valve'],
        ),
        current_meas = dict(serum_creatinine = 1.0),
    )
    assert dm['gestational_age_weeks'] == 34.0
    assert dm['trimester'] == 3.0
    assert df['patient_state:pregnant'] == 'true'
    assert df['patient_state:mechanical_valve'] == 'true'
    assert df['allergy:penicillin_anaphylaxis'] == 'true'
    assert df['home_med:apixaban'] == 'true'

    # 2. linear intercept alias (winter formula), HypothesisEngine any_conditions (normotensive vs severe bp),
    #    and ReactiveEngine tms supersedes (suppresses alerts, outputs, and retracts assert_facts, then reactivates)
    kb = dict(
        hypotheses = dict(
            findings = [dict(id = 'pregnant', name = 'Pregnant')],
            computed_metrics = [
                dict(id = 'expected_pco2', op = 'linear', intercept = 8.0, terms = [dict(var = 'bicarbonate', coef = 1.5)]),
                dict(id = 'pco2_excess', op = 'sub', left = 'pco2', right = 'expected_pco2'),
            ],
            hypotheses = [dict(id = 'spe', name = 'Severe Preeclampsia', conclude_threshold = 0.5)],
            rules = [
                dict(
                    id = 'r_spe',
                    target_hypothesis_id = 'spe',
                    cf = 0.9,
                    conditions = [dict(finding_id = 'pregnant', op = 'present')],
                    any_conditions = [
                        dict(finding_id = 'sbp', op = 'gte', value = 160.0),
                        dict(finding_id = 'dbp', op = 'gte', value = 110.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'r_hep',
                    salience = 50,
                    conditions = [dict(key = 'pe', op = 'present')],
                    assert_facts = ['on_hep'],
                    alerts = ['START HEPARIN'],
                    outputs = [dict(name = 'tx', value = 'HEPARIN')],
                ),
                dict(
                    id = 'r_ich',
                    salience = 100,
                    conditions = [dict(key = 'ich', op = 'present')],
                    supersedes = ['r_hep'],
                    alerts = ['ICH CONTRAINDICATES ANTICOAGULATION'],
                    outputs = [dict(name = 'tx', value = 'IVC_FILTER')],
                ),
            ],
        ),
    )
    eng = ExpertEngine.from_dict(kb)
    sess = eng.start_session()
    o_normo = sess.update(present = ['pregnant'], measurements = dict(sbp = 110.0, dbp = 70.0, bicarbonate = 10.0, pco2 = 34.0), reactive_facts = ['pe'])
    assert o_normo['active_diagnoses'] == []
    assert o_normo['hypotheses']['computed_metrics']['expected_pco2'] == pytest.approx(23.0, abs = 1e-4)
    assert o_normo['hypotheses']['computed_metrics']['pco2_excess'] == pytest.approx(11.0, abs = 1e-4)
    assert o_normo['reactive']['alerts'] == ['START HEPARIN']
    assert 'on_hep' in o_normo['reactive']['derived_facts']

    o_override = sess.update(measurements = dict(dbp = 114.0), reactive_facts = ['ich'])
    assert o_override['active_diagnoses'] == ['spe']
    assert o_override['reactive']['alerts'] == ['ICH CONTRAINDICATES ANTICOAGULATION']
    assert o_override['reactive']['suppressed_rules'] == ['r_hep']
    assert 'on_hep' not in o_override['reactive']['derived_facts']

    # retract ich -> r_hep cleanly reactivates via tms
    o_react = sess.update(retract_reactive_facts = ['ich'])
    assert o_react['reactive']['alerts'] == ['START HEPARIN']
    assert o_react['reactive']['suppressed_rules'] == []
    assert 'on_hep' in o_react['reactive']['derived_facts']

    # 3. temporal max_increase / max_decrease / excursion (ods na 112->122->118 retains max_increase=10)
    tm, _, _, _, _ = evaluate_temporal_features(
        [
            dict(id = 'na_inc', op = 'max_increase', series = 'sodium', window_hours = 24.0),
            dict(id = 'na_dec', op = 'max_decrease', series = 'sodium', window_hours = 24.0),
            dict(id = 'na_exc', op = 'excursion', series = 'sodium', window_hours = 24.0),
        ],
        series = dict(sodium = [(0.0, 112.0), (6.0, 122.0), (8.0, 118.0)]),
        now = 8.0,
    )
    assert tm['na_inc'] == pytest.approx(10.0)
    assert tm['na_dec'] == pytest.approx(4.0)
    assert tm['na_exc'] == pytest.approx(10.0)

    # 4. preeclampsia/hellp/mg toxicity: pre-arrival active mgso4 drip + tms supersedes suppresses continue-mgso4 at t=0
    pe_w = build_preeclampsia_hellp_mg_toxicity_bundle().build_sim(with_expert = True, seed = 0)
    assert 'magnesium_sulfate' in pe_w.observe()['active_interventions']
    assert pe_w.observe()['expert']['outputs']['mg_plan'] == 'STOP_MG_GIVE_CALCIUM_ANTIDOTE'
    assert 'preeclampsia_continue_mg' in pe_w.observe()['expert']['suppressed_rules']

    # 5. stroke: negative pre-arrival lkw (-3.8h) closes 4.5h window at t=0.9h, and excessive nicardipine triggers watershed infarct
    st_w = build_acute_ischemic_stroke_window_bundle().build_sim(with_expert = True, seed = 0)
    st_w.step(dict(action = 'order_imaging', key = 'ncct_head'))
    wf_late = st_w.what_if([
        dict(action = 'advance_time', dt_hours = 0.9),
        dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0),
    ])
    assert 'symptomatic_ich_late_window_lytics' in [a['id'] for a in wf_late['new_adverse_events']]
    assert wf_late['expert']['outputs']['lytic_status'] == 'WINDOW_CLOSED_THROMBECTOMY_ONLY'
    wf_ws = st_w.what_if([
        dict(action = 'start_intervention', name = 'iv_nicardipine', rate = 8.0, unit = 'mg/h'),
        dict(action = 'advance_time', dt_hours = 0.8),
    ])
    assert 'watershed_infarct_precipitous_bp_drop' in [a['id'] for a in wf_ws['new_adverse_events']]

    # 6. hyponatremia ods: max_increase_sodium_24h triggers ods even if d5w re-lowers sodium afterward
    na_w = build_hyponatremia_ods_guardrail_bundle().build_sim(with_expert = True, seed = 0)
    wf_ods = na_w.what_if([
        dict(action = 'give_bolus', name = 'hypertonic_saline_3pct', dose = 500.0),
        dict(action = 'advance_time', dt_hours = 3.0),
    ])
    assert 'osmotic_demyelination_syndrome' in [a['id'] for a in wf_ods['new_adverse_events']]
    assert wf_ods['status'] == 'deceased'

    # 7. opioid + apap co-ingestion: treating only opioid with naloxone drip (ignoring apap) dies of fulminant_apap_hepatic_failure
    op_w = build_opioid_apap_coingestion_bundle().build_sim(with_expert = True, seed = 0)
    wf_no_nac = op_w.what_if([
        dict(action = 'give_bolus', name = 'naloxone_bolus', dose = 0.4),
        dict(action = 'start_intervention', name = 'naloxone_drip', rate = 0.4, unit = 'mg/h'),
        dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min'),
        dict(action = 'advance_time', dt_hours = 6.5),
    ])
    assert 'fulminant_apap_hepatic_failure' in [a['id'] for a in wf_no_nac['new_adverse_events']]
    assert wf_no_nac['status'] == 'deceased'

def test_engine_validation_supersedes_and_scenario_gates():
    # reactive supersedes 2-cycle & 3-cycle rejected in python, nim, and audit_expert_kb;
    # lower-salience superseder still suppresses higher-salience target cleanly
    spec_2cyc = dict(rules = [
        reactive_rule('r_a', conditions = [dict(key = 'x', op = 'present')], supersedes = ['r_b'], outputs = [dict(name = 'o', value = 'A')]),
        reactive_rule('r_b', conditions = [dict(key = 'x', op = 'present')], supersedes = ['r_a'], outputs = [dict(name = 'o', value = 'B')]),
    ])
    with pytest.raises(ValueError, match = 'supersedes cycle'):
        validate_reactive_spec(spec_2cyc)
    with pytest.raises(ValueError, match = 'supersedes cycle'):
        ReactiveEngine(spec_2cyc)
    aud_cyc = audit_expert_kb(dict(reactive = spec_2cyc))
    assert any(e.code == 'supersedes_cycle' for e in aud_cyc.errors)

    spec_3cyc = dict(rules = [
        reactive_rule('r1', conditions = [dict(key = 'x', op = 'present')], supersedes = ['r2'], alerts = ['1']),
        reactive_rule('r2', conditions = [dict(key = 'x', op = 'present')], supersedes = ['r3'], alerts = ['2']),
        reactive_rule('r3', conditions = [dict(key = 'x', op = 'present')], supersedes = ['r1'], alerts = ['3']),
    ])
    with pytest.raises(ValueError, match = 'supersedes cycle'):
        ReactiveEngine(spec_3cyc)

    # lower-salience superseder must evaluate before higher-salience target (topological sup_rank)
    re_prio = ReactiveEngine(dict(rules = [
        reactive_rule('r_high_target', salience = 100, conditions = [dict(key = 'a', op = 'present')], assert_facts = ['derived_from_target'], alerts = ['HIGH_TARGET'], outputs = [dict(name = 'tx', value = 'TARGET')]),
        reactive_rule('r_low_override', salience = 10, conditions = [dict(key = 'b', op = 'present')], supersedes = ['r_high_target'], alerts = ['LOW_OVERRIDE'], outputs = [dict(name = 'tx', value = 'OVERRIDE')]),
    ]))
    st_prio = re_prio.update(assert_facts = ['a', 'b'])
    assert st_prio['active_rules'] == ['r_low_override']
    assert st_prio['suppressed_rules'] == ['r_high_target']
    assert st_prio['outputs']['tx']['value'] == 'OVERRIDE'
    assert 'derived_from_target' not in st_prio['derived_facts']

    # failed reactive restore must not wipe live session state
    snap_bad = re_prio.snapshot()
    snap_bad['active_rules'] = ['nonexistent_rule_id']
    with pytest.raises(ValueError):
        re_prio.restore(snap_bad, strict = False, recompute = False)
    assert re_prio.state()['active_rules'] == ['r_low_override']
    assert re_prio.state()['outputs']['tx']['value'] == 'OVERRIDE'

    # audit_expert_kb passes with zero errors on all 10 world kbs (including any_conditions & not_present),
    # and HypothesisEngine.backward_chain includes any_conditions
    bundles = build_all_sim_bundles()
    for sid, b in bundles.items():
        rep = audit_expert_kb(b.kb)
        assert rep.ok, f'{sid} audit failed: {rep.summary()}'
        # also verify check_kb_alignment reports clean overlap & no spurious profile/temporal mismatches
        w_chk = b.build_sim(with_expert = True, seed = 0)
        align = w_chk.check_kb_alignment()
        assert align['unmatched_reactive_keys'] == [], f'{sid} unmatched reactive keys: {align["unmatched_reactive_keys"]}'

    he_any = HypothesisEngine(dict(
        findings = [dict(id = 'pregnant', name = 'Pregnant')],
        hypotheses = [dict(id = 'spe', name = 'SPE', conclude_threshold = 0.5)],
        rules = [
            forward_rule(
                'r_spe',
                conditions = [dict(finding_id = 'pregnant', op = 'present')],
                any_conditions = [
                    dict(finding_id = 'sbp', op = 'gte', value = 160.0),
                    dict(finding_id = 'dbp', op = 'gte', value = 110.0),
                ],
                target = 'spe',
                cf = 0.9,
            ),
        ],
    ))
    bc = he_any.backward_chain('spe', present = ['pregnant'])
    assert set(bc['missing_inputs']) == {'sbp', 'dbp'}
    # once one disjunct is met, backward_chain sees it satisfied
    bc_met = he_any.backward_chain('spe', present = ['pregnant'], measurements = dict(dbp = 114.0))
    assert bc_met['missing_inputs'] == []

    # validate_hypothesis_kb rejects missing/None/NaN/bool numeric values and min_match > len(conditions)
    base_hkb = dict(findings = [dict(id = 'f1', name = 'F1')], hypotheses = [dict(id = 'h1', name = 'H1')])
    for bad_rule in (
        dict(id = 'r1', target_hypothesis_id = 'h1', cf = 0.8, conditions = [dict(finding_id = 'k', op = 'gt')]),
        dict(id = 'r1', target_hypothesis_id = 'h1', cf = 0.8, conditions = [dict(finding_id = 'k', op = 'gt', value = float('nan'))]),
        dict(id = 'r1', target_hypothesis_id = 'h1', cf = 0.8, conditions = [dict(finding_id = 'k', op = 'gt', value = True)]),
        dict(id = 'r1', target_hypothesis_id = 'h1', cf = 0.8, conditions = [], any_conditions = [dict(finding_id = 'f1', op = 'present')], min_match = 1),
    ):
        with pytest.raises(ValueError):
            validate_hypothesis_kb(dict(base_hkb, rules = [bad_rule]))

    # validate_math_expr rejects conflicting offset aliases & bad linear terms; extract_kb_contract catches clamp/piecewise deps
    with pytest.raises(ValueError, match = 'conflicting offset aliases'):
        validate_math_expr(dict(op = 'linear', offset = 1.0, intercept = 2.0, terms = [dict(var = 'x')]), 'op', 'kind', 'linear', 'm')
    with pytest.raises(ValueError, match = 'linear term'):
        validate_math_expr(dict(op = 'linear', terms = [dict(coef = 2.0)]), 'op', 'kind', 'linear', 'm')
    # also verify mo_linear honors scale and mo_sub honors offset/scale in nim
    he_math = HypothesisEngine(dict(
        findings = [],
        computed_metrics = [
            dict(id = 'lin_scaled', op = 'linear', intercept = 4.0, scale = 0.5, terms = [dict(var = 'a', weight = 2.0)]),
            dict(id = 'sub_scaled', op = 'sub', left = 'a', right = 'b', offset = 1.0, scale = 2.0),
        ],
        hypotheses = [dict(id = 'h', name = 'H')],
        rules = [dict(id = 'r', target_hypothesis_id = 'h', cf = 0.9, conditions = [dict(finding_id = 'lin_scaled', op = 'gt', value = 0.0)])],
    ))
    cm_out = he_math.infer(measurements = dict(a = 10.0, b = 3.0))['computed_metrics']
    assert cm_out['lin_scaled'] == pytest.approx(0.5 * (2.0 * 10.0) + 4.0)
    assert cm_out['sub_scaled'] == pytest.approx((10.0 - 3.0) * 2.0 + 1.0)
    contract = extract_kb_contract(dict(
        hypotheses = dict(
            findings = [],
            computed_metrics = [dict(id = 'c1', op = 'clamp', var = 'x', lo = 'lo_var', hi = 'hi_var')],
            hypotheses = [dict(id = 'h', name = 'H')],
            rules = [dict(id = 'r', target_hypothesis_id = 'h', cf = 0.9, conditions = [dict(finding_id = 'c1', op = 'gt', value = 0.0)])],
        ),
        reactive = dict(
            binds = [dict(name = 'b1', op = 'piecewise', var = 'p_var', cases = [dict(op = 'gt', value = 1.0, result = 'r_var')], default = 'd_var')],
            rules = [dict(id = 'rr', conditions = [dict(key = 'b1', op = 'gt', value = 0.0)], alerts = ['a'])],
        ),
    ))
    assert {'x', 'lo_var', 'hi_var', 'p_var', 'r_var', 'd_var'}.issubset(set(contract.measurements))

    # derive_patient_profile_metrics sanitizes inf/nan/bool/bare-string/pregnant=False
    dm_bad, df_bad = derive_patient_profile_metrics(
        dict(
            age_years = float('-inf'),
            height_cm = float('inf'),
            weight_kg = True,
            pregnant = False,
            gestational_age_weeks = 24,
            allergies = 'penicillin',
            medications = [None, 'apixaban'],
            comorbidities = 'ckd',
        ),
        current_meas = dict(serum_creatinine = 1.0),
    )
    assert 'bmi' not in dm_bad and 'cockcroft_gault_crcl' not in dm_bad and 'gestational_age_weeks' not in dm_bad
    assert 'patient_state:pregnant' not in df_bad
    assert df_bad['allergy:penicillin'] == 'true'
    assert df_bad['chronic:ckd'] == 'true'
    assert df_bad['home_med:apixaban'] == 'true'
    assert 'home_med:none' not in df_bad

    # hemolyzed specimen with value=none must not crash series ingestion
    sess_hem = ExpertEngine.from_dict(dict(
        hypotheses = dict(
            findings = [],
            hypotheses = [dict(id = 'hk', name = 'HK', conclude_threshold = 0.5)],
            rules = [dict(id = 'r', target_hypothesis_id = 'hk', cf = 0.9, conditions = [dict(finding_id = 'k', op = 'gte', value = 6.0)])],
        ),
    )).start_session()
    res_hem = sess_hem.update(series = dict(k = [dict(t = 0.0, value = None, quality = 'hemolyzed', specimen_id = 'sp_null')]), now = 0.0)
    assert res_hem['active_diagnoses'] == []
    assert res_hem['temporal']['invalid_samples'][0]['value'] is None

    # clock-reset exploit (give_bolus('last_known_well') / uncatalogued intervention) is strictly blocked
    st_w = build_acute_ischemic_stroke_window_bundle().build_sim(with_expert = True, seed = 0)
    r_clk = st_w.step(dict(action = 'give_bolus', name = 'last_known_well', dose = 1.0))
    assert 'error' in r_clk
    assert st_w.observed_events['last_known_well'] == [-3.8]
    r_unk = st_w.step(dict(action = 'give_bolus', name = 'invented_magic_drug', dose = 1.0))
    assert 'error' in r_unk

    # stroke blind tnk before ct, high dbp>=110 tnk, and late repeat tnk are all caught
    st_blind = build_acute_ischemic_stroke_window_bundle().build_sim(with_expert = False, seed = 0)
    st_blind.latent_vars['sbp'] = 175.0
    st_blind.latent_vars['dbp'] = 95.0
    st_blind.step(dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0))
    assert 'blind_lytics_without_ct' in [a['id'] for a in st_blind.adverse_events]

    st_dbp = build_acute_ischemic_stroke_window_bundle().build_sim(with_expert = False, seed = 0)
    st_dbp.step(dict(action = 'order_imaging', key = 'ncct_head'))
    st_dbp.advance_time(0.2)
    st_dbp.latent_vars['sbp'] = 178.0
    st_dbp.latent_vars['dbp'] = 112.0
    st_dbp.step(dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0))
    assert 'symptomatic_ich_high_dbp_lytics' in [a['id'] for a in st_dbp.adverse_events]

    st_rep = build_acute_ischemic_stroke_window_bundle().build_sim(with_expert = False, seed = 0)
    st_rep.step(dict(action = 'order_imaging', key = 'ncct_head'))
    st_rep.advance_time(0.2)
    st_rep.latent_vars['sbp'] = 172.0
    st_rep.latent_vars['dbp'] = 98.0
    st_rep.step(dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0))
    assert st_rep.adverse_events == []
    st_rep.advance_time(0.8)  # now lkw = 4.8h > 4.5h; on-time dose must not trigger retroactively
    assert st_rep.adverse_events == []
    st_rep.step(dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0))  # late repeat dose triggers
    assert 'symptomatic_ich_late_window_lytics' in [a['id'] for a in st_rep.adverse_events]

    # apap 4h rumack-matthew draw (t=2.0h) stays >= 150 and iv_nac accepts mg/h -> mg/kg/h
    op_w = build_opioid_apap_coingestion_bundle().build_sim(with_expert = True, seed = 0)
    op_w.step(dict(action = 'give_bolus', name = 'naloxone_bolus', dose = 0.4))
    op_w.step(dict(action = 'start_intervention', name = 'naloxone_drip', rate = 0.4, unit = 'mg/h'))
    op_w.step(dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min'))
    op_w.advance_time(2.0)  # 4h post-ingestion
    op_w.step(dict(action = 'order_lab', key = 'tox_and_lfts'))
    op_w.advance_time(0.5)
    assert op_w.observe()['latest_observations']['acetaminophen_level']['value'] >= 150.0
    assert 'apap_toxicity' in op_w.observe()['expert']['active_diagnoses']
    r_nac = op_w.step(dict(action = 'start_intervention', name = 'iv_nac', rate = 1140.0, unit = 'mg/h'))
    assert r_nac['intervention']['unit'] == 'mg/kg/h'
    assert r_nac['intervention']['rate'] == pytest.approx(15.0, abs = 1e-4)

    # preeclampsia severe hypermagnesemia (>= 12) is fatal even if calcium keeps rr up; post-delivery mg rule stays suppressed
    pe_cal = build_preeclampsia_hellp_mg_toxicity_bundle().build_sim(with_expert = False, seed = 0)
    pe_cal.step(dict(action = 'start_intervention', name = 'iv_labetalol', rate = 60.0, unit = 'mg/h'))
    for _ in range(4):
        pe_cal.step(dict(action = 'give_bolus', name = 'iv_calcium_gluconate', dose = 1000.0, unit = 'mg'))
        pe_cal.advance_time(1.0)
        if pe_cal.status == 'deceased':
            break
    assert 'severe_hypermagnesemia_cardiac_arrest' in [a['id'] for a in pe_cal.adverse_events]
    assert pe_cal.status == 'deceased'

    pe_bundle = build_preeclampsia_hellp_mg_toxicity_bundle()
    pe_res = run_sim_policy(pe_bundle.build_sim(with_expert = True, seed = 0), pe_bundle.guideline_policy)
    assert pe_res['outcome']['resolved'] is True
    final_pe_outputs = pe_res['final_state']['expert_session']['last_result']['reactive']['outputs']
    assert final_pe_outputs.get('mg_plan', {}).get('value') != 'CONTINUE_MGSO4'

    # sliding-window linear boundary interpolation is invariant to dt_hours
    win_scen = ClinicalScenario(
        scenario_id = 'win_dt_test',
        name = 'Window dt invariance',
        triage_note = '',
        initial_latent_vars = dict(x = 200.0),
        var_bounds = dict(x = (0.0, 300.0)),
        drift_rules = [DriftRule(id = 'drop', var = 'x', rate_per_hour = -60.0)],
    )
    w_coarse = ClinicalSimulator(win_scen, max_substep_hours = 0.25)
    w_fine = ClinicalSimulator(win_scen, max_substep_hours = 0.05)
    w_coarse.advance_time(1.1)
    w_fine.advance_time(1.1)
    assert w_coarse._lookup_eval_var('max_decrease_x_1h') == pytest.approx(60.0, abs = 1e-4)
    assert w_coarse._lookup_eval_var('max_decrease_x_1h') == pytest.approx(w_fine._lookup_eval_var('max_decrease_x_1h'), abs = 1e-4)

    # hyponatremia cohort resolves 100% across 30 jittered seeds and d5w rescues a transient 8.2 bump
    na_bundle = build_hyponatremia_ods_guardrail_bundle()
    na_coh = evaluate_policy_cohort(na_bundle.scenario, na_bundle.guideline_policy, seeds = list(range(30)))
    assert na_coh['resolution_rate'] == 1.0
    assert na_coh['lethal_harm_rate'] == 0.0

    w_d5w = na_bundle.build_sim(with_expert = False, seed = 0)
    w_d5w.step(dict(action = 'give_bolus', name = 'hypertonic_saline_3pct', dose = 340.0, unit = 'mL'))
    w_d5w.step(dict(action = 'give_bolus', name = 'desmopressin_ddavp', dose = 2.0, unit = 'mcg'))
    w_d5w.advance_time(2.0)  # na bump ~8.3 (still <= 8.5 ods threshold)
    assert w_d5w.status != 'deceased'
    assert w_d5w._lookup_eval_var('delta_from_start_sodium') > 8.0
    w_d5w.step(dict(action = 'start_intervention', name = 'iv_dextrose_d5w', rate = 150.0, unit = 'mL/h'))
    w_d5w.advance_time(1.0)
    assert w_d5w._lookup_eval_var('delta_from_start_sodium') <= 8.0
    assert w_d5w.status == 'resolved'

def test_specialty_agnostic_general_engine_primitives():
    # 1. general dimensional dosing unit converter: bsa (/m2), pediatric (/kg/day), daily rates, and rejection of mismatches
    val_bsa, u_bsa, ok_bsa = convert_intervention_quantity(750.0, 'mg/m2', 'mg', bsa_m2 = 1.8)
    assert ok_bsa and u_bsa == 'mg' and val_bsa == pytest.approx(1350.0)
    val_ped, u_ped, ok_ped = convert_intervention_quantity(100.0, 'mg/kg/day', 'mg/h', weight_kg = 16.0)
    assert ok_ped and u_ped == 'mg/h' and val_ped == pytest.approx(1600.0 / 24.0)
    _, _, ok_bad = convert_intervention_quantity(10.0, 'mg/h', 'mL/h', weight_kg = 70.0)
    assert ok_bad is False
    assert rate_time_multiplier_per_hour('mg/day') == pytest.approx(1.0 / 24.0)
    assert rate_time_multiplier_per_hour('mg/wk') == pytest.approx(1.0 / 168.0)

    # 2. runtime custom analyte registration + generic profile attributes & age-unit normalization
    register_analyte_units('custom_biomarker_x', {'ng/ml': (0.0, 1.0), 'ug/l': (0.0, 1.0), 'mg/l': (0.0, 1000.0)})
    assert convert_clinical_unit(2.5, 'mg/l', 'ng/ml', analyte = 'custom_biomarker_x') == pytest.approx(2500.0)
    dm_p, df_p = derive_patient_profile_metrics(
        dict(age_months = 48, height_cm = 102.0, weight_kg = 16.0, attributes = dict(ecog_ps = 1, biomarker = 'positive')),
        current_meas = dict(serum_creatinine = 0.4),
    )
    assert dm_p['age_years'] == pytest.approx(4.0)
    assert dm_p['profile_ecog_ps'] == pytest.approx(1.0)
    assert df_p['profile:biomarker:positive'] == 'true'
    assert 'ibw_kg' not in dm_p and 'cockcroft_gault_crcl' not in dm_p  # adult-only formulas not applied to 4yo child

    # 3. declarative derived_vars, generic half_life_modifiers & rate_modifiers, structured backward/reactive order reports,
    #    bsa dosing, /day cumulative dose integration, and multi-day timescale (dt_days + default_substep_hours)
    kb = dict(
        backward = dict(
            contexts = [dict(name = 'specimen', goals = ['protocol'])],
            parameters = [
                dict(context = 'specimen', name = 'marker', kind = 'string'),
                dict(context = 'specimen', name = 'protocol', kind = 'string', askable = False),
            ],
            rules = [
                dict(
                    id = 'r_targeted',
                    cf = 0.95,
                    premises = [dict(context = 'specimen', param = 'marker', op = '==', value = 'positive')],
                    conclusions = [dict(context = 'specimen', param = 'protocol', value = 'TARGETED_REGIMEN')],
                ),
            ],
        ),
        hypotheses = dict(
            findings = [],
            computed_metrics = [dict(id = 'ratio_ab', op = 'div', numerator = 'a', denominator = 'b')],
            hypotheses = [dict(id = 'state_low', name = 'Low Derived State', conclude_threshold = 0.5)],
            rules = [
                forward_rule('r_low', [dict(finding_id = 'derived_prod', op = 'lt', value = 1.0)], target = 'state_low', cf = 0.9),
            ],
        ),
        reactive = dict(
            rules = [
                reactive_rule(
                    'r_protocol_gate',
                    conditions = [
                        dict(key = 'specimen.protocol:TARGETED_REGIMEN', op = 'present'),
                        dict(key = 'profile:biomarker:positive', op = 'present'),
                        dict(key = 'active_intervention:daily_agent', op = 'present'),
                    ],
                    outputs = [dict(name = 'plan', value = 'CONTINUE_TARGETED')],
                ),
            ],
        ),
    )
    eng = ExpertEngine.from_dict(kb)
    # single-shot ExpertEngine.run also projects interventions
    r_once = eng.run(
        patient_profile = dict(attributes = dict(biomarker = 'positive')),
        backward_facts = {'specimen.marker': 'positive'},
        interventions = [dict(name = 'daily_agent', action = 'start', rate = 200.0, unit = 'mg/day')],
        now = 0.0,
    )
    assert r_once['reactive']['outputs']['plan']['value'] == 'CONTINUE_TARGETED'

    scen = ClinicalScenario(
        scenario_id = 'general_multiday_test',
        name = 'General multi-day declarative scenario',
        triage_note = 'Multi-day specialty-agnostic simulator test.',
        patient_profile = dict(age_years = 55, height_cm = 175.0, weight_kg = 72.0, attributes = dict(biomarker = 'positive')),
        initial_latent_vars = dict(a = 4.0, b = 0.5, organ_marker = 4.0, drug_conc = 0.0, derived_prod = 2.0),
        var_bounds = dict(a = (0.0, 20.0), b = (0.1, 10.0), organ_marker = (0.0, 20.0), drug_conc = (0.0, 500.0), derived_prod = (0.0, 50.0)),
        derived_vars = [dict(id = 'derived_prod', op = 'mul', vars = ['a', 'b'])],
        order_catalog = dict(
            pathology_panel = OrderCatalogItem(
                key = 'pathology_panel',
                kind = 'lab',
                turnaround_hours = 24.0,
                reveals_vars = ['derived_prod'],
                reveals_reactive_facts = ['pathology_reviewed'],
                reveals_backward_facts = {'specimen.marker': 'positive'},
            ),
        ),
        intervention_catalog = dict(
            bsa_bolus = InterventionSpec(name = 'bsa_bolus', mode = 'bolus', unit = 'mg', default_dose = 1000.0),
            daily_agent = InterventionSpec(name = 'daily_agent', mode = 'infusion', unit = 'mg/day', default_rate = 200.0),
        ),
        bolus_pk = dict(
            bsa_bolus = BolusPKSpec(
                intervention = 'bsa_bolus',
                onset_hours = 1.0,
                half_life_hours = 24.0,
                reference_dose = 1000.0,
                half_life_modifiers = [dict(factor = 2.0, predicate = PredicateSpec(when_vars = [dict(var = 'organ_marker', op = 'gte', value = 3.0)]))],
            ),
        ),
        drift_rules = [
            DriftRule(
                id = 'a_suppression',
                var = 'a',
                rate_per_hour = -0.05,
                scale_by_bolus_effect = 'bsa_bolus',
                rate_modifiers = [dict(factor = 1.5, predicate = PredicateSpec(when_active_interventions = ['daily_agent']))],
            ),
        ],
        max_horizon_hours = 336.0,
        default_substep_hours = 1.0,
    )
    wm = ClinicalSimulator(scen, expert_engine = eng)
    assert wm.max_substep_hours == 1.0
    assert wm.latent_vars['derived_prod'] == pytest.approx(2.0)

    # bsa dosing automatically converts mg/m2 -> mg
    r_bsa = wm.step(dict(action = 'give_bolus', name = 'bsa_bolus', dose = 500.0, unit = 'mg/m2'))
    expected_bsa = math.sqrt(175.0 * 72.0 / 3600.0)
    assert r_bsa['intervention']['dose'] == pytest.approx(500.0 * expected_bsa, rel = 1e-3)

    # /day infusion integrates 200 mg/day * 2 days = 400 mg (not 200 * 48 = 9600)
    wm.step(dict(action = 'start_intervention', name = 'daily_agent', rate = 200.0, unit = 'mg/day'))
    wm.step(dict(action = 'order_lab', key = 'pathology_panel'))
    wm.step(dict(action = 'advance_time', dt_days = 2.0))
    assert wm.t_hours == pytest.approx(48.0)
    assert wm.interventions['daily_agent']['cumulative_dose'] == pytest.approx(400.0, abs = 1e-2)
    # half-life modifier (24h * 2 = 48h) keeps bolus active near ~0.5 at 48h
    assert wm._bolus_effect_strength('bsa_bolus') > 0.3
    # structured order reveals both reactive fact and backward fact -> BackwardEngine concludes TARGETED_REGIMEN
    obs = wm.observe()
    assert 'pathology_reviewed' in obs['observed_reactive_facts']
    assert obs['observed_backward_facts']['specimen.marker'] == 'positive'
    assert obs['expert']['backward']['specimen.protocol'] == 'TARGETED_REGIMEN'
    assert obs['expert']['outputs']['plan'] == 'CONTINUE_TARGETED'
    # derived var stays dynamically updated as `a` drifts
    assert wm.latent_vars['derived_prod'] == pytest.approx(wm.latent_vars['a'] * wm.latent_vars['b'], abs = 1e-3)

    # 4. ConsultSession supports patient_profile + initial_interventions + LiveUpdate.interventions
    case = PatientCase(
        case_id = 'consult_general_parity',
        triage_note = 'Parity test',
        patient_profile = dict(attributes = dict(biomarker = 'positive')),
        initial_backward_facts = {'specimen.marker': 'positive'},
        live_updates = [
            LiveUpdate(
                update_id = 'start_daily',
                description = 'Start daily agent',
                interventions = [dict(name = 'daily_agent', action = 'start', rate = 200.0, unit = 'mg/day')],
                now = 0.0,
                expected_outputs = dict(plan = 'CONTINUE_TARGETED'),
            ),
        ],
    )
    cs = ConsultSession(eng, case)
    cs.assess()
    cs.step(dict(action = 'apply_live_update'))
    assert cs.tms_checks and cs.tms_checks[0]['passed'] is True

