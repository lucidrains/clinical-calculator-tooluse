import math
import pytest

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine,
    HypothesisEngine,
    ReactiveEngine,
    audit_expert_kb,
    compose_expert_kbs,
    convert_clinical_unit,
    derive_patient_profile_metrics,
    eval_math_expr_py,
    reactive_cond,
    reactive_rule,
)


def test_math_ops_coalesce_norm_cdf_interp1d_nim_postgres_parity():
    knots = [[10.0, 1.0], [20.0, 3.0], [40.0, 11.0]]
    spec = dict(
        binds = [
            dict(name = 'best_egfr', op = 'coalesce', vars = ['ckd_epi_cr_cysc_egfr', 'ckd_epi_egfr', 'egfr']),
            dict(name = 'spline_val', op = 'interp1d', var = 'age', knots = knots, scale = 1.0, offset = 0.0),
            dict(name = 'pct_prob', op = 'norm_cdf', var = 'z_score', scale = 100.0),
        ],
        rules = [
            reactive_rule(
                'LOW_EGFR_GATE', salience = 50,
                conditions = [reactive_cond('best_egfr', op = 'lt', value = 45.0)],
                outputs = [dict(name = 'active_egfr', from_bind = 'best_egfr', unit = 'mL/min/1.73m2')],
                alerts = ['egfr_below_45'],
            ),
            reactive_rule(
                'LOW_PCT_GATE', salience = 40,
                conditions = [reactive_cond('pct_prob', op = 'lt', value = 5.5)],
                outputs = [
                    dict(name = 'percentile', from_bind = 'pct_prob', unit = '%'),
                    dict(name = 'spline_out', from_bind = 'spline_val'),
                ],
                alerts = ['below_lln'],
            ),
        ],
    )

    r_nim = ReactiveEngine(spec, backend = 'nim')
    r_sql = ReactiveEngine(spec, backend = 'postgresql')
    try:
        # Step 1: only fallback egfr present, interior spline interpolation age=25 -> 3 + 0.25*8 = 5.0, z=-1.6448536 -> 5.0%
        m1 = dict(egfr = 52.0, age = 25.0, z_score = -1.6448536269514722)
        sn1, ss1 = r_nim.update(measurements = m1), r_sql.update(measurements = m1)
        assert ss1 == sn1
        assert sn1['derived_measurements']['best_egfr'] == pytest.approx(52.0, abs = 1e-4)
        assert sn1['derived_measurements']['spline_val'] == pytest.approx(5.0, abs = 1e-4)
        assert sn1['derived_measurements']['pct_prob'] == pytest.approx(5.0, abs = 1e-3)
        assert sn1['alerts'] == ['below_lln']

        # Step 2: higher-priority Cr-CysC eGFR arrives (<45) -> coalesce overrides fallback -> alert fires; age clamped at right bound
        m2 = dict(ckd_epi_cr_cysc_egfr = 38.5, age = 60.0, z_score = 0.0)
        sn2, ss2 = r_nim.update(measurements = m2), r_sql.update(measurements = m2)
        assert ss2 == sn2
        assert sn2['derived_measurements']['best_egfr'] == pytest.approx(38.5, abs = 1e-4)
        assert sn2['derived_measurements']['spline_val'] == pytest.approx(11.0, abs = 1e-4)
        assert sn2['derived_measurements']['pct_prob'] == pytest.approx(50.0, abs = 1e-4)
        assert sn2['alerts'] == ['egfr_below_45']

        # Step 3: retract higher-priority eGFR -> coalesce seamlessly reverts to egfr=52 -> alert retracts
        sn3 = r_nim.update(retract_measurements = ['ckd_epi_cr_cysc_egfr'], measurements = dict(age = 2.0))
        ss3 = r_sql.update(retract_measurements = ['ckd_epi_cr_cysc_egfr'], measurements = dict(age = 2.0))
        assert ss3 == sn3
        assert sn3['derived_measurements']['best_egfr'] == pytest.approx(52.0, abs = 1e-4)
        assert sn3['derived_measurements']['spline_val'] == pytest.approx(1.0, abs = 1e-4)
        assert sn3['alerts'] == []

        # Also verify Python eval_math_expr_py parity and HypothesisEngine computed_metrics parity
        assert eval_math_expr_py(spec['binds'][1], dict(age = 25.0)) == pytest.approx(5.0, abs = 1e-6)
        assert eval_math_expr_py(spec['binds'][2], dict(z_score = 1.9599639845)) == pytest.approx(97.5, abs = 1e-3)

        hkb = dict(
            name = 'math_ops_hyp_test',
            findings = dict(abnormal = dict(name = 'Abnormal')),
            computed_metrics = [
                dict(id = 'sp', op = 'interp1d', var = 'age', knots = knots),
                dict(id = 'cdf', op = 'norm_cdf', var = 'z_score'),
                dict(id = 'eff', op = 'coalesce', vars = ['a', 'b']),
            ],
            hypotheses = dict(h1 = dict(name = 'H1', profile = [dict(finding_id = 'abnormal', evoking = 5, frequency = 5)])),
            rules = [dict(
                id = 'HR1',
                conditions = [dict(finding_id = 'sp', op = 'gte', value = 5.0), dict(finding_id = 'cdf', op = 'lt', value = 0.06)],
                derive_finding = 'abnormal', target_hypothesis_id = 'h1', cf = 0.9, conclude = True,
            )],
        )
        hn = HypothesisEngine(hkb, backend = 'nim').infer(measurements = dict(age = 25.0, z_score = -1.6448536, b = 7.0))
        hs = HypothesisEngine(hkb, backend = 'postgresql').infer(measurements = dict(age = 25.0, z_score = -1.6448536, b = 7.0))
        assert hs['computed_metrics'] == hn['computed_metrics']
        assert hn['computed_metrics']['sp'] == pytest.approx(5.0, abs = 1e-4)
        assert hn['computed_metrics']['cdf'] == pytest.approx(0.05, abs = 1e-3)
        assert hn['computed_metrics']['eff'] == pytest.approx(7.0, abs = 1e-4)
        assert [c['hypothesis_id'] for c in hs['concluded_hypotheses']] == ['h1']
    finally:
        r_sql.rdbms.close()


def test_fact_agg_reactive_binds_tms_and_lineage_nim_postgres_parity():
    spec = dict(
        binds = [
            dict(name = 'score_sum', op = 'fact_agg', prefix = 'pt:', agg = 'sum', default = 0.0),
            dict(name = 'toxin_count', op = 'fact_agg', prefix = 'toxin:', agg = 'count'),
            dict(name = 'aki_stage', op = 'fact_agg', prefix = 'aki_stage:', agg = 'max', default = 0.0),
            dict(name = 'min_marker', op = 'fact_agg', prefix = 'marker:', agg = 'min', omit_if_empty = True),
            # Chained downstream math bind consuming fact_agg output (e.g. logistic transform)
            dict(name = 'logit_lin', op = 'linear', terms = [dict(var = 'score_sum', coef = 1.0)], offset = -3.0),
            dict(name = 'odds_val', op = 'exp', var = 'logit_lin'),
        ],
        rules = [
            reactive_rule(
                'ADD_PT_A', salience = 80,
                conditions = [reactive_cond('feat:a')],
                assert_facts = [dict(key = 'pt:a', value = 2)],
            ),
            reactive_rule(
                'ADD_PT_B', salience = 80,
                conditions = [reactive_cond('feat:b')],
                assert_facts = [dict(key = 'pt:b', value = 2)],
            ),
            reactive_rule(
                'SUB_PT_NEG', salience = 80,
                conditions = [reactive_cond('feat:exclude')],
                assert_facts = [dict(key = 'pt:exclude', value = -1)],
            ),
            reactive_rule(
                'AKI_STAGE_2_RULE', salience = 80,
                conditions = [reactive_cond('scr_doubled')],
                assert_facts = [dict(key = 'aki_stage:scr', value = 2)],
            ),
            reactive_rule(
                'AKI_STAGE_3_RULE', salience = 80,
                conditions = [reactive_cond('anuria_12h')],
                assert_facts = [dict(key = 'aki_stage:uo', value = 3)],
            ),
            reactive_rule(
                'HIGH_SCORE_ALERT', salience = 50,
                conditions = [reactive_cond('score_sum', op = 'gte', value = 4.0)],
                outputs = [
                    dict(name = 'total_score', from_bind = 'score_sum'),
                    dict(name = 'odds_ratio', from_bind = 'odds_val'),
                ],
                alerts = ['high_score_alert'],
            ),
            reactive_rule(
                'NINJA_BURDEN', salience = 50,
                conditions = [reactive_cond('toxin_count', op = 'gte', value = 3.0)],
                alerts = ['ninja_high_burden'],
            ),
            reactive_rule(
                'SEVERE_AKI_ALERT', salience = 50,
                conditions = [reactive_cond('aki_stage', op = 'gte', value = 3.0)],
                alerts = ['kdigo_aki_stage_3'],
            ),
        ],
    )

    r_nim = ReactiveEngine(spec, backend = 'nim')
    r_sql = ReactiveEngine(spec, backend = 'postgresql')
    try:
        # Turn 1: empty defaults
        sn0, ss0 = r_nim.update(assert_facts = []), r_sql.update(assert_facts = [])
        assert ss0 == sn0
        assert sn0['derived_measurements']['score_sum'] == 0.0
        assert sn0['derived_measurements']['toxin_count'] == 0.0
        assert sn0['derived_measurements']['aki_stage'] == 0.0
        assert 'min_marker' not in sn0['derived_measurements']
        assert sn0['alerts'] == []

        # Turn 2: assert points (2+2=4 -> odds=exp(1)), 3 toxins, AKI stage 2+3 -> max=3, min markers
        f1 = {
            'feat:a': 'true', 'feat:b': 'true',
            'toxin:vanc': 'true', 'toxin:nsaids': 'true', 'toxin:gent': 'true',
            'scr_doubled': 'true', 'anuria_12h': 'true',
            'marker:x': '7.5', 'marker:y': '2.25',
        }
        sn1, ss1 = r_nim.update(assert_facts = f1), r_sql.update(assert_facts = f1)
        assert ss1 == sn1
        assert sn1['derived_measurements']['score_sum'] == 4.0
        assert sn1['derived_measurements']['odds_val'] == pytest.approx(math.e, abs = 1e-3)
        assert sn1['derived_measurements']['toxin_count'] == 3.0
        assert sn1['derived_measurements']['aki_stage'] == 3.0
        assert sn1['derived_measurements']['min_marker'] == 2.25
        assert set(sn1['alerts']) == {'high_score_alert', 'ninja_high_burden', 'kdigo_aki_stage_3'}

        # Verify SQL recursive-CTE lineage traverses fact_agg bind edges
        lin = r_sql.rdbms.reactive_session_lineage(r_sql._handle, 'alert:high_score_alert')
        assert {'feat:a', 'pt:a', 'score_sum'} <= {e['src_fact'] for e in lin}

        # Turn 3: signed negative criterion (-1 -> sum=3 < 4 -> alert retracts!), retract 1 toxin & anuria (max -> 2)
        sn2 = r_nim.update(assert_facts = ['feat:exclude'], retract_facts = ['toxin:gent', 'anuria_12h', 'marker:x', 'marker:y'])
        ss2 = r_sql.update(assert_facts = ['feat:exclude'], retract_facts = ['toxin:gent', 'anuria_12h', 'marker:x', 'marker:y'])
        assert ss2 == sn2
        assert sn2['derived_measurements']['score_sum'] == 3.0
        assert sn2['derived_measurements']['toxin_count'] == 2.0
        assert sn2['derived_measurements']['aki_stage'] == 2.0
        assert 'min_marker' not in sn2['derived_measurements']
        assert sn2['alerts'] == []
    finally:
        r_sql.rdbms.close()


def test_pattern_rule_templated_outputs_conflicts_and_snapshot_parity():
    spec = dict(
        facts = [
            dict(key = 'diril:vancomycin:nephrotoxic', citation = 'FDA DIRIL v1', quote = 'Vancomycin is classified Nephrotoxic in FDA DIRIL.'),
            dict(key = 'diril:acetaminophen:non_nephrotoxic', citation = 'FDA DIRIL v1'),
        ],
        rules = [
            dict(
                id = 'PAT_TOX_OUT',
                salience = 60,
                conditions = [dict(key = 'drug:{d}'), dict(key = 'diril:{d}:{cls}')],
                assert_facts = ['diril_hit:{d}:{cls}'],
                outputs = [
                    dict(name = 'diril_status_{d}', value = '{cls}'),
                    dict(name = 'renal_plan', value = 'avoid_{d}'),
                ],
                alerts = ['diril_flag:{d}:{cls}'],
            ),
            reactive_rule(
                'PROP_LOWER_PLAN', salience = 40,
                conditions = [reactive_cond('drug:vancomycin')],
                outputs = [dict(name = 'renal_plan', value = 'standard_monitoring')],
            ),
        ],
    )

    r_nim = ReactiveEngine(spec, backend = 'nim')
    r_sql = ReactiveEngine(spec, backend = 'postgresql')
    try:
        sn1, ss1 = r_nim.assert_fact('drug:vancomycin'), r_sql.assert_fact('drug:vancomycin')
        assert ss1 == sn1
        assert sn1['outputs']['diril_status_vancomycin']['value'] == 'nephrotoxic'
        assert sn1['outputs']['diril_status_vancomycin']['rule_id'] == 'PAT_TOX_OUT(cls=nephrotoxic,d=vancomycin)'
        # Pattern rule (salience=60) beats propositional rule (salience=40) on shared output 'renal_plan'
        assert sn1['outputs']['renal_plan']['value'] == 'avoid_vancomycin'
        assert len(sn1['output_conflicts']) == 1
        assert sn1['output_conflicts'][0]['winner_salience'] == 60
        assert sn1['output_conflicts'][0]['overridden_rule_id'] == 'PROP_LOWER_PLAN'

        # Cross-backend snapshot -> restore parity preserves pattern outputs
        snap_nim = r_nim.snapshot()
        r_clone = r_sql.clone_session()
        st_direct = r_clone.restore(snap_nim, recompute = False)
        assert st_direct['outputs'] == ss1['outputs']
        assert st_direct['output_conflicts'] == ss1['output_conflicts']
        st_recomp = r_clone.restore(snap_nim, recompute = True)
        assert st_recomp['outputs'] == ss1['outputs']

        # TMS retraction clears templated outputs cleanly
        sn2, ss2 = r_nim.retract_fact('drug:vancomycin'), r_sql.retract_fact('drug:vancomycin')
        assert ss2 == sn2
        assert sn2['outputs'] == {}
        assert sn2['alerts'] == []
    finally:
        r_sql.rdbms.close()


def test_compose_expert_kbs_lossless_and_supersedes_if_present_parity():
    kb_a = dict(
        name = 'kb_alpha',
        units = dict(serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine')),
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'cond_a', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [dict(
                id = 'BA_1', cf = 0.9,
                premises = [dict(context = 'patient', param = 'cond_a', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'drug_a')],
            )],
        ),
        hypotheses = dict(
            findings = dict(f_a = dict(name = 'Finding A')),
            hypotheses = dict(hyp_a = dict(name = 'Hyp A', profile = [dict(finding_id = 'f_a', evoking = 5, frequency = 5)])),
            rules = [dict(id = 'HA_1', conditions = [dict(finding_id = 'f_a')], target_hypothesis_id = 'hyp_a', cf = 0.9, conclude = True)],
        ),
        reactive = dict(
            binds = [dict(name = 'ratio_a', op = 'div', left = 'x', right = 2.0)],
            facts = [dict(key = 'tag:alpha:1', citation = 'Alpha Ref')],
            rules = [
                reactive_rule('BASE_BLANKET_VETO', salience = 50, conditions = [reactive_cond('drug:aspirin')], alerts = ['blanket_avoid:aspirin']),
            ],
        ),
    )

    kb_b = dict(
        name = 'kb_beta',
        units = dict(uacr = dict(canonical = 'mg/g', analyte = 'uacr')),
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'cond_b', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [dict(
                id = 'BB_1', cf = 0.85,
                premises = [dict(context = 'patient', param = 'cond_b', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'drug_b')],
            )],
        ),
        hypotheses = dict(
            findings = dict(f_b = dict(name = 'Finding B')),
            hypotheses = dict(hyp_b = dict(name = 'Hyp B', profile = [dict(finding_id = 'f_b', evoking = 5, frequency = 5)])),
            rules = [dict(id = 'HB_1', conditions = [dict(finding_id = 'f_b')], target_hypothesis_id = 'hyp_b', cf = 0.9, conclude = True)],
        ),
        reactive = dict(
            binds = [dict(name = 'ratio_b', op = 'div', left = 'y', right = 4.0)],
            facts = [dict(key = 'tag:beta:2', citation = 'Beta Ref')],
            rules = [
                reactive_rule(
                    'SPECIALTY_OVERRIDE', salience = 90,
                    conditions = [reactive_cond('drug:aspirin'), reactive_cond('indication:kawasaki')],
                    supersedes_if_present = ['BASE_BLANKET_VETO'],
                    outputs = [dict(name = 'override_status', value = 'ACTIVE')],
                ),
            ],
        ),
    )

    # Standalone kb_b must pass audit cleanly even though BASE_BLANKET_VETO is not present yet
    audit_b = audit_expert_kb(kb_b)
    assert audit_b.ok and not audit_b.warnings

    # Composing kb_a + kb_b preserves ALL sections AND activates supersedes_if_present!
    composed = compose_expert_kbs(kb_a, kb_b)
    audit_c = audit_expert_kb(composed)
    assert audit_c.ok and not audit_c.warnings
    assert set(composed['units']) == {'serum_creatinine', 'uacr'}
    assert set(composed['hypotheses']['hypotheses']) == {'hyp_a', 'hyp_b'}
    assert {r['id'] for r in composed['backward']['rules']} == {'BA_1', 'BB_1'}
    assert {b['name'] for b in composed['reactive']['binds']} == {'ratio_a', 'ratio_b'}

    eng_nim = ExpertEngine.from_dict(kb_a, backend = 'nim').compose(kb_b)
    eng_sql = eng_nim.with_backend('postgresql')
    try:
        # Without override indication -> BASE_BLANKET_VETO fires
        o1_n = eng_nim.run(present = ['f_a', 'f_b'], reactive_facts = ['drug:aspirin'], measurements = dict(x = 10.0, y = 20.0))
        o1_s = eng_sql.run(present = ['f_a', 'f_b'], reactive_facts = ['drug:aspirin'], measurements = dict(x = 10.0, y = 20.0))
        assert {c['hypothesis_id'] for c in o1_n['hypotheses']['concluded_hypotheses']} == {'hyp_a', 'hyp_b'}
        assert o1_s['reactive']['alerts'] == o1_n['reactive']['alerts'] == ['blanket_avoid:aspirin']
        assert o1_s['reactive']['derived_measurements'] == o1_n['reactive']['derived_measurements'] == dict(ratio_a = 5.0, ratio_b = 5.0)

        # With override indication -> SPECIALTY_OVERRIDE supersedes BASE_BLANKET_VETO identically on Nim & Postgres!
        o2_n = eng_nim.run(reactive_facts = ['drug:aspirin', 'indication:kawasaki'])
        o2_s = eng_sql.run(reactive_facts = ['drug:aspirin', 'indication:kawasaki'])
        assert o2_s['reactive']['alerts'] == o2_n['reactive']['alerts'] == []
        assert o2_s['reactive']['suppressed_rules'] == o2_n['reactive']['suppressed_rules'] == ['BASE_BLANKET_VETO']
        assert o2_s['reactive']['outputs']['override_status']['value'] == 'ACTIVE'
    finally:
        eng_sql.rdbms.close()


def test_generic_veto_prefix_backtracking_and_ckd_epi_cr_cysc_profile():
    # 1. Generic *_avoid / *_veto backtracking works for any new specialty without engine hardcoding
    kb = dict(
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'need_tx', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(
                    id = 'TX_1', cf = 0.92,
                    premises = [dict(context = 'patient', param = 'need_tx', op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = 'secukinumab')],
                ),
                dict(
                    id = 'TX_2', cf = 0.85,
                    premises = [dict(context = 'patient', param = 'need_tx', op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = 'risankizumab')],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                reactive_rule(
                    'BRIDGE_SECU', salience = 95,
                    conditions = [reactive_cond('therapy.regimen:secukinumab')],
                    assert_facts = ['derm_drug:secukinumab'],
                ),
                reactive_rule(
                    'BRIDGE_RISA', salience = 95,
                    conditions = [reactive_cond('therapy.regimen:risankizumab')],
                    assert_facts = ['derm_drug:risankizumab'],
                ),
                reactive_rule(
                    'DERM_IL17_IBD_VETO', salience = 70,
                    conditions = [reactive_cond('derm_drug:secukinumab'), reactive_cond('chronic:crohns_disease')],
                    alerts = ['derm_avoid:secukinumab:ibd_exacerbation:crohns_disease'],
                    citation = 'AAD-NPF Psoriasis Biologic Guideline',
                    quote = 'IL-17 inhibitors are contraindicated in active IBD.',
                ),
            ],
        ),
    )

    eng_nim = ExpertEngine.from_dict(kb, backend = 'nim')
    eng_sql = eng_nim.with_backend('postgresql')
    try:
        out_n = eng_nim.run(
            backward_facts = {'patient.need_tx': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(comorbidities = ['crohns_disease']),
        )
        out_s = eng_sql.run(
            backward_facts = {'patient.need_tx': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(comorbidities = ['crohns_disease']),
        )
        for out in (out_n, out_s):
            sb = out['safety_backtrack']
            assert sb['triggered'] is True
            assert sb['status'] == 'backtracked_to_safe_alternative'
            assert sb['initial_regimen'] == 'secukinumab'
            assert sb['selected_regimen'] == 'risankizumab'
            detail = sb['vetoed_candidates'][0]['veto_details'][0]
            assert detail['rule_id'] == 'DERM_IL17_IBD_VETO'
            assert 'AAD-NPF' in detail['citation']
    finally:
        eng_sql.rdbms.close()

    # 2. Adult 2021 CKD-EPI Cr-CysC & new specialty ANALYTE_UNITS conversions
    #    142 * (1.2/0.7)^(-1.2) * 0.9938^60 * 1.012 = 51.82133
    #    135 * (1.2/0.7)^(-0.544) * (1.4/0.8)^(-0.778) * 0.9961^60 * 0.963 = 49.62627
    p_meas, _ = derive_patient_profile_metrics(
        dict(age_years = 60, sex = 'female'),
        dict(serum_creatinine = 1.2, cystatin_c = 1.4),
    )
    assert p_meas['ckd_epi_egfr'] == pytest.approx(51.82133, abs = 1e-4)
    assert p_meas['ckd_epi_cr_cysc_egfr'] == pytest.approx(49.62627, abs = 1e-4)
    assert p_meas['egfr'] == p_meas['ckd_epi_cr_cysc_egfr']

    assert convert_clinical_unit(3.4, 'mg/mmol', 'mg/g', analyte = 'uacr') == pytest.approx(30.056, abs = 0.05)
    assert convert_clinical_unit(0.14, 'mg/dL', 'mg/L', analyte = 'cystatin_c') == pytest.approx(1.4, abs = 1e-4)
    assert convert_clinical_unit(10.0, 'mmol/min/kPa', 'mL/min/mmHg', analyte = 'dlco') == pytest.approx(29.87, abs = 0.05)
    assert convert_clinical_unit(40.0, '%', 'fraction', analyte = 'fio2') == pytest.approx(0.4, abs = 1e-4)
    assert convert_clinical_unit(0.35, '10^9/L', 'cells/uL', analyte = 'eosinophils') == pytest.approx(350.0, abs = 1e-4)
    assert convert_clinical_unit(15.0, 'mg/dL', 'mg/L', analyte = 'crp') == pytest.approx(150.0, abs = 1e-4)
    assert convert_clinical_unit(0.18, '10^9/L', 'cells/uL', analyte = 'cd4') == pytest.approx(180.0, abs = 1e-4)


def test_dynamic_bound_thresholds_and_regimen_drug_auto_decomposition_parity():
    # Tests:
    # 1. val_var + value_var / '{var}' dynamic threshold comparisons in pattern rules (EUCAST-style table lookup)
    # 2. Stratified not_present + dynamic threshold (HIV OI prophylaxis gap detection & TMS retraction)
    # 3. Data-driven regimen_drug:{regimen}:{drug} multi-drug auto-decomposition in MYCIN safety backtracking
    kb = dict(
        name = 'dynamic_threshold_test',
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'sepsis_tx', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(
                    id = 'TX_COMBO_R', cf = 0.92,
                    premises = [dict(context = 'patient', param = 'sepsis_tx', op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = 'vancomycin_plus_ceftriaxone')],
                ),
                dict(
                    id = 'TX_COMBO_S', cf = 0.84,
                    premises = [dict(context = 'patient', param = 'sepsis_tx', op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = 'vancomycin_plus_meropenem')],
                ),
            ],
        ),
        reactive = dict(
            facts = [
                dict(key = 'eucast_mic_r:escherichia_coli:ceftriaxone', value = '2.0', citation = 'EUCAST 2026'),
                dict(key = 'eucast_mic_r:escherichia_coli:meropenem', value = '8.0', citation = 'EUCAST 2026'),
                dict(key = 'oi_cd4_cutoff:pjp', value = '200.0', citation = 'NIH/CDC OI'),
                dict(key = 'oi_cd4_cutoff:mac', value = '50.0', citation = 'NIH/CDC OI'),
                dict(key = 'regimen_drug:vancomycin_plus_ceftriaxone:vancomycin', citation = 'Combo'),
                dict(key = 'regimen_drug:vancomycin_plus_ceftriaxone:ceftriaxone', citation = 'Combo'),
                dict(key = 'regimen_drug:vancomycin_plus_meropenem:vancomycin', citation = 'Combo'),
                dict(key = 'regimen_drug:vancomycin_plus_meropenem:meropenem', citation = 'Combo'),
            ],
            rules = [
                dict(
                    id = 'DECOMPOSE_REGIMEN', salience = 95,
                    conditions = [dict(key = 'therapy.regimen:{r}'), dict(key = 'regimen_drug:{r}:{d}')],
                    assert_facts = ['id_drug:{d}'],
                ),
                dict(
                    id = 'EUCAST_MIC_R', salience = 80,
                    conditions = [
                        dict(key = 'id_org:{org}'),
                        dict(key = 'id_drug:{d}'),
                        dict(key = 'eucast_mic_r:{org}:{d}', op = 'present', val_var = 'r_bp'),
                        dict(key = 'mic_{d}', op = 'gt', value_var = 'r_bp'),
                    ],
                    alerts = ['id_avoid:{d}:eucast_mic_resistant:{org}_gt_{r_bp}'],
                    outputs = [dict(name = 'ast_{d}', value = 'R_gt_{r_bp}', unit = 'mg/L')],
                ),
                dict(
                    id = 'HIV_OI_GAP', salience = 70,
                    conditions = [
                        dict(key = 'condition:hiv'),
                        dict(key = 'oi_cd4_cutoff:{oi}', op = 'eq', value = '{cutoff}'),
                        dict(key = 'cd4_count', op = 'lt', value = '{cutoff}'),
                        dict(key = 'oi_prophylaxis_active:{oi}', op = 'not_present'),
                    ],
                    alerts = ['id_oi_gap:{oi}:cd4_lt_{cutoff}'],
                    outputs = [dict(name = 'oi_gap_{oi}', value = 'start_prophylaxis')],
                ),
            ],
        ),
    )

    # Audit cleanly handles dynamic value_var / '{var}' thresholds without error or warning
    rep = audit_expert_kb(kb)
    assert rep.ok, rep.summary()

    eng_nim = ExpertEngine.from_dict(kb, backend = 'nim')
    eng_sql = eng_nim.with_backend('postgresql')
    try:
        # 1. Dynamic MIC table check + multi-drug regimen_drug: backtracking:
        #    mic_ceftriaxone = 4.0 > 2.0 (R -> veto vancomycin_plus_ceftriaxone), mic_meropenem = 0.25 <= 8.0 (S -> select!)
        kw = dict(
            backward_facts = {'patient.sepsis_tx': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = ['id_org:escherichia_coli', 'condition:hiv'],
            measurements = dict(mic_ceftriaxone = 4.0, mic_meropenem = 0.25, cd4_count = 120.0),
        )
        out_n, out_s = eng_nim.run(**kw), eng_sql.run(**kw)
        assert out_n['safety_backtrack']['selected_regimen'] == 'vancomycin_plus_meropenem'
        assert out_s['safety_backtrack']['selected_regimen'] == 'vancomycin_plus_meropenem'
        assert out_n['safety_backtrack']['vetoed_candidates'][0]['regimen'] == 'vancomycin_plus_ceftriaxone'
        assert out_n['safety_backtrack']['vetoed_candidates'][0]['veto_alerts'] == [
            'id_avoid:ceftriaxone:eucast_mic_resistant:escherichia_coli_gt_2.0',
        ]
        assert out_s['safety_backtrack']['vetoed_candidates'][0]['veto_alerts'] == (
            out_n['safety_backtrack']['vetoed_candidates'][0]['veto_alerts']
        )
        # CD4 = 120 < 200 (PJP gap fires), NOT < 50 (MAC does not fire)
        assert 'id_oi_gap:pjp:cd4_lt_200.0' in out_n['reactive']['alerts']
        assert 'id_oi_gap:mac:cd4_lt_50.0' not in out_n['reactive']['alerts']
        assert out_n['reactive']['alerts'] == out_s['reactive']['alerts']
        assert out_n['reactive']['outputs'] == out_s['reactive']['outputs']

        # 2. Live TMS update: start PJP prophylaxis -> gap retracts; drop CD4 to 35 -> MAC gap fires!
        sn2 = eng_nim.reactive.update(assert_facts = ['oi_prophylaxis_active:pjp'], measurements = dict(cd4_count = 35.0))
        ss2 = eng_sql.reactive.update(assert_facts = ['oi_prophylaxis_active:pjp'], measurements = dict(cd4_count = 35.0))
        assert sn2['alerts'] == ss2['alerts']
        assert sn2['outputs'] == ss2['outputs']
        assert 'id_oi_gap:pjp:cd4_lt_200.0' not in sn2['alerts']
        assert 'id_oi_gap:mac:cd4_lt_50.0' in sn2['alerts']
    finally:
        eng_sql.rdbms.close()
