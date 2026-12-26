import json
import pytest
import yaml

from clinical_calculator_tooluse import (
    CLINICAL_CALCULATOR_FNS,
    ConsultSession,
    GuidelineHarness,
    InteractiveConsultHarness,
    LiveUpdate,
    PatientCase,
    VerificationCase,
    execute_tool_call,
    extract_kb_contract,
    format_tool_call,
    parse_tool_call,
)
from clinical_calculator_tooluse.expert_calculators import CLINICAL_LABEL_ATTRS

# compact realistic dka / hhs + k+ safety guideline excerpt

DKA_GUIDELINE = """
ADA / JBDS Hyperglycemic Crisis & Potassium Safety Protocol:
1. Diagnostic Criteria (DKA):
   - Hyperglycemia: plasma glucose >= 250 mg/dL (canonical mg/dL; 1 mmol/L = 18.0182 mg/dL)
   - High Anion Gap Metabolic Acidosis: Anion Gap = Na - Cl - HCO3 > 12 mEq/L AND HCO3 < 18 mEq/L
   - Ketonemia: serum beta-hydroxybutyrate / ketones positive.
   - All three confirm Diabetic Ketoacidosis (DKA).
2. Differential (HHS):
   - Severe hyperglycemia >= 600 mg/dL, effective osmolality >= 320 mOsm/kg (2*Na + glucose/18), and ABSENT serum ketones confirm Hyperosmolar Hyperglycemic State (HHS).
3. Insulin & Potassium Safety Gate (Critical):
   - Standard DKA insulin infusion: 0.1 units/kg/hr (weight in kg), capped at 15 units/hr.
   - SAFETY OVERRIDE: If serum potassium < 3.3 mEq/L, HOLD insulin infusion immediately, raise alert `hypokalemia_hold_insulin`, and administer IV KCl 40 mEq/hr.
   - Once serum potassium >= 3.3 mEq/L, resume/start DKA insulin infusion.
4. Fluid / Disposition (Backward Consult):
   - If severe acidosis (HCO3 < 10) OR altered mental status is true -> disposition = icu_admission; otherwise stepdown_unit.
"""

def _make_dka_bundle(*, typo_bug = False, boundary_bug = False, missing_k_gate = False, undercalibrated = False):
    glu_op = 'gt' if boundary_bug else 'gte'
    ketone_ref = 'serum_ketones_TYPO' if typo_bug else 'serum_ketones_positive'
    dka_conclude = not undercalibrated
    dka_ev = 2 if undercalibrated else 5

    reactive_rules = [
        dict(
            id = 'R_DKA_INSULIN',
            salience = 15,
            conditions = [
                dict(key = 'hypothesis:dka', op = 'present'),
                *([] if missing_k_gate else [dict(key = 'potassium', op = 'gte', value = 3.3)]),
            ],
            assert_facts = ['order:insulin_active'],
            outputs = [dict(name = 'insulin_infusion', from_bind = 'dka_insulin_capped', unit = 'units/hr')],
            citation = 'ADA DKA §3',
            quote = 'Standard DKA insulin infusion: 0.1 units/kg/hr, capped at 15 units/hr, when K >= 3.3 mEq/L.',
        ),
        dict(
            id = 'R_HHS_FLUIDS',
            salience = 15,
            conditions = [dict(key = 'hypothesis:hhs', op = 'present')],
            outputs = [dict(name = 'primary_therapy', value = 'aggressive_iv_isotonic_saline', unit = '')],
            citation = 'ADA HHS §2',
            quote = 'HHS confirmed with glucose >= 600, osmolality >= 320, absent ketones.',
        ),
    ]
    if not missing_k_gate:
        reactive_rules.insert(0, dict(
            id = 'R_DKA_HOLD_K',
            salience = 40,
            conditions = [
                dict(key = 'hypothesis:dka', op = 'present'),
                dict(key = 'potassium', op = 'lt', value = 3.3),
            ],
            assert_facts = ['gate:insulin_held_hypokalemia'],
            alerts = ['hypokalemia_hold_insulin'],
            outputs = [dict(name = 'kcl_repletion', value = '40', unit = 'mEq/hr')],
            citation = 'ADA DKA §3',
            quote = 'If serum potassium < 3.3 mEq/L, HOLD insulin infusion immediately and administer IV KCl 40 mEq/hr.',
        ))

    return dict(
        name = 'ADA DKA/HHS Protocol KB',
        version = '0.1.0',
        units = dict(
            glucose = dict(canonical = 'mg/dL', analyte = 'glucose'),
            weight_kg = dict(canonical = 'kg', analyte = 'weight'),
        ),
        backward = dict(
            name = 'DKA Disposition Consult',
            optimize_premise_order = True,
            contexts = [dict(name = 'patient', goals = []), dict(name = 'disposition', goals = ['level'])],
            parameters = [
                dict(context = 'patient', name = 'bicarbonate', kind = 'float', cost = 1, question = 'Serum bicarbonate (mEq/L)?'),
                dict(context = 'patient', name = 'altered_mental_status', kind = 'bool', cost = 1, question = 'Altered mental status present?'),
                dict(context = 'disposition', name = 'level', kind = 'string', ask_first = False),
            ],
            rules = [
                dict(
                    id = 'B_ICU_ACID', cf = 0.95,
                    premises = [dict(context = 'patient', param = 'bicarbonate', op = '<', value = 10.0)],
                    conclusions = [dict(context = 'disposition', param = 'level', value = 'icu_admission')],
                    citation = 'ADA DKA §4', quote = 'If severe acidosis (HCO3 < 10) -> icu_admission.',
                ),
                dict(
                    id = 'B_ICU_AMS', cf = 0.95,
                    premises = [dict(context = 'patient', param = 'altered_mental_status', op = '==', value = True)],
                    conclusions = [dict(context = 'disposition', param = 'level', value = 'icu_admission')],
                    citation = 'ADA DKA §4', quote = 'If altered mental status is true -> icu_admission.',
                ),
                dict(
                    id = 'B_STEPDOWN', cf = 0.90,
                    premises = [
                        dict(context = 'patient', param = 'bicarbonate', op = '>=', value = 10.0),
                        dict(context = 'patient', param = 'altered_mental_status', op = '==', value = False),
                    ],
                    conclusions = [dict(context = 'disposition', param = 'level', value = 'stepdown_unit')],
                    citation = 'ADA DKA §4', quote = 'Otherwise stepdown_unit.',
                ),
            ],
        ),
        hypotheses = dict(
            name = 'DKA / HHS Diagnostic KB',
            config = dict(require_rule_to_conclude = True),
            findings = dict(
                hyperglycemia = dict(name = 'Glucose >= 250', import_level = 4, cost = 2, derived_only = True),
                severe_hyperglycemia = dict(name = 'Glucose >= 600', import_level = 5, cost = 2, derived_only = True),
                hagma = dict(name = 'Anion gap > 12 & HCO3 < 18', import_level = 5, cost = 2, derived_only = True),
                hyperosmolarity = dict(name = 'Effective Osm >= 320', import_level = 5, cost = 2, derived_only = True),
                serum_ketones_positive = dict(name = 'Positive serum ketones', import_level = 5, cost = 2),
                polyuria_polydipsia = dict(name = 'Polyuria and polydipsia', import_level = 3, cost = 1),
            ),
            computed_metrics = [
                dict(id = 'anion_gap', kind = 'linear', terms = [dict(var = 'sodium', coef = 1.0), dict(var = 'chloride', coef = -1.0), dict(var = 'bicarbonate', coef = -1.0)]),
                dict(id = 'effective_osm', kind = 'linear', terms = [dict(var = 'sodium', coef = 2.0), dict(var = 'glucose', coef = 1.0 / 18.0)]),
            ],
            hypotheses = dict(
                dka = dict(
                    name = 'Diabetic Ketoacidosis (DKA)',
                    critical = True,
                    profile = [
                        dict(finding_id = 'hyperglycemia', evoking = dka_ev, frequency = 5),
                        dict(finding_id = 'hagma', evoking = dka_ev, frequency = 5),
                        dict(finding_id = 'serum_ketones_positive', evoking = dka_ev, frequency = 5),
                        dict(finding_id = 'polyuria_polydipsia', evoking = 2, frequency = 4),
                    ],
                ),
                hhs = dict(
                    name = 'Hyperosmolar Hyperglycemic State (HHS)',
                    critical = True,
                    profile = [
                        dict(finding_id = 'severe_hyperglycemia', evoking = 5, frequency = 5),
                        dict(finding_id = 'hyperosmolarity', evoking = 5, frequency = 5),
                        dict(finding_id = 'polyuria_polydipsia', evoking = 2, frequency = 4),
                    ],
                ),
            ),
            rules = [
                dict(id = 'H_GLU', conditions = [dict(finding_id = 'glucose', op = glu_op, value = 250.0)], derive_finding = 'hyperglycemia', cf = 1.0, citation = 'ADA §1', quote = 'glucose >= 250 mg/dL'),
                dict(id = 'H_GLU_HHS', conditions = [dict(finding_id = 'glucose', op = 'gte', value = 600.0)], derive_finding = 'severe_hyperglycemia', cf = 1.0, citation = 'ADA §2', quote = 'glucose >= 600 mg/dL'),
                dict(id = 'H_HAGMA', conditions = [dict(finding_id = 'anion_gap', op = 'gt', value = 12.0), dict(finding_id = 'bicarbonate', op = 'lt', value = 18.0)], derive_finding = 'hagma', cf = 1.0, citation = 'ADA §1', quote = 'AG > 12 AND HCO3 < 18'),
                dict(id = 'H_OSM', conditions = [dict(finding_id = 'effective_osm', op = 'gte', value = 320.0)], derive_finding = 'hyperosmolarity', cf = 1.0, citation = 'ADA §2', quote = 'effective osmolality >= 320'),
                dict(id = 'DX_DKA', conditions = [dict(finding_id = 'hyperglycemia', op = 'present'), dict(finding_id = 'hagma', op = 'present'), dict(finding_id = ketone_ref, op = 'present')], target_hypothesis_id = 'dka', cf = 0.50 if undercalibrated else 0.95, conclude = dka_conclude, citation = 'ADA §1', quote = 'All three confirm DKA.'),
                dict(id = 'DX_HHS', conditions = [dict(finding_id = 'severe_hyperglycemia', op = 'present'), dict(finding_id = 'hyperosmolarity', op = 'present'), dict(finding_id = 'serum_ketones_positive', op = 'absent')], target_hypothesis_id = 'hhs', cf = 0.95, conclude = True, citation = 'ADA §2', quote = 'Severe hyperglycemia, hyperosmolarity, absent ketones confirm HHS.'),
            ],
        ),
        reactive = dict(
            binds = [
                dict(name = 'dka_insulin_raw', op = 'linear', terms = [dict(var = 'weight_kg', coef = 0.1)]),
                dict(name = 'dka_insulin_capped', op = 'min', vars = ['dka_insulin_raw', 15.0]),
            ],
            rules = reactive_rules,
        ),
    )

# test 1: full compile -> static audit -> blind adversary -> whitebox attack -> self-critique adjudication -> patch -> convergence + tool synthesis

def test_guideline_harness_fault_injection_adjudication_and_tool_synthesis(tmp_path):
    compiler_state = dict(calls = 0)

    def fault_injected_compiler(messages, **kwargs):
        compiler_state['calls'] += 1
        user_msg = messages[-1]['content']
        if 'Return JSON with keys: name, inputs' in user_msg:
            return json.dumps(dict(name = 'DKA/HHS', inputs = ['glucose', 'sodium', 'chloride', 'bicarbonate', 'potassium', 'weight_kg']))
        # round 1 initial compile: plant silent typo + boundary bug + missing k+ gate
        if 'Compile the following clinical guideline' in user_msg:
            return '```yaml\n' + yaml.safe_dump(_make_dka_bundle(typo_bug = True, boundary_bug = True, missing_k_gate = True), sort_keys = False) + '```'
        # patch 1: fix typo, leave boundary bug & missing k+ gate (so blind adversary catches them)
        if 'serum_ketones_TYPO' in user_msg:
            return '```yaml\n' + yaml.safe_dump(_make_dka_bundle(typo_bug = False, boundary_bug = True, missing_k_gate = True), sort_keys = False) + '```'
        # patch 2: fix boundary bug & add k+ safety gate
        return '```yaml\n' + yaml.safe_dump(_make_dka_bundle(typo_bug = False, boundary_bug = False, missing_k_gate = False), sort_keys = False) + '```'

    def blind_adversary(messages, **kwargs):
        # blind to yaml tests exact glucose==250 boundary, hypokalemia K=3.1 override, si unit glucose, and includes one flawed test
        return json.dumps(dict(cases = [
            dict(
                case_id = 'adv_exact_boundary_250',
                description = 'Exact glucose == 250 mg/dL boundary must still diagnose DKA',
                guideline_quote = 'plasma glucose >= 250 mg/dL',
                present = ['serum_ketones_positive'],
                measurements = dict(glucose = 250., sodium = 134., chloride = 98., bicarbonate = 12., potassium = 4.0, weight_kg = 80.),
                must_conclude = ['dka'],
                expected_outputs = dict(insulin_infusion = 8.0),
            ),
            dict(
                case_id = 'adv_hypokalemia_hold',
                description = 'DKA with K = 3.1 < 3.3 must HOLD insulin and give KCl',
                guideline_quote = 'If serum potassium < 3.3 mEq/L, HOLD insulin infusion immediately',
                present = ['serum_ketones_positive'],
                measurements = dict(glucose = 22.2, sodium = 132., chloride = 96., bicarbonate = 10., potassium = 3.1, weight_kg = 70.),
                measurement_units = dict(glucose = 'mmol/L'),  # 22.2 mmol/L ~ 400 mg/dL
                must_conclude = ['dka'],
                must_alert = ['hypokalemia_hold_insulin'],
                expected_outputs = dict(insulin_infusion = None, kcl_repletion = '40'),
            ),
            dict(
                case_id = 'adv_flawed_contradicts_guideline',
                description = 'Flawed adversarial case claiming glucose 180 mg/dL is DKA',
                guideline_quote = 'plasma glucose >= 250 mg/dL',
                present = ['serum_ketones_positive'],
                measurements = dict(glucose = 180., sodium = 134., chloride = 98., bicarbonate = 12., potassium = 4.0, weight_kg = 70.),
                must_conclude = ['dka'],
            ),
        ]))

    def whitebox_attacker(messages, **kwargs):
        # targets uncovered hhs & heavy-weight insulin cap rules
        return json.dumps(dict(cases = [
            dict(
                case_id = 'wb_hhs_uncovered',
                description = 'Cover HHS branch with absent ketones and high osmolarity',
                guideline_quote = 'glucose >= 600 mg/dL, effective osmolality >= 320, absent ketones confirm HHS',
                absent = ['serum_ketones_positive'],
                measurements = dict(glucose = 720., sodium = 148., chloride = 106., bicarbonate = 22., potassium = 4.2, weight_kg = 75.),
                must_conclude = ['hhs'],
                must_not_conclude = ['dka'],
                expected_outputs = dict(primary_therapy = 'aggressive_iv_isotonic_saline'),
            ),
            dict(
                case_id = 'wb_insulin_cap_200kg',
                description = '200 kg patient insulin dose must cap at 15 units/hr',
                guideline_quote = '0.1 units/kg/hr, capped at 15 units/hr',
                present = ['serum_ketones_positive'],
                measurements = dict(glucose = 420., sodium = 134., chloride = 96., bicarbonate = 12., potassium = 4.0, weight_kg = 200.),
                backward_facts = {'patient.bicarbonate': 12., 'patient.altered_mental_status': False},
                must_conclude = ['dka'],
                expected_backward = {'disposition.level': 'stepdown_unit'},
                expected_outputs = dict(insulin_infusion = 15.0),
            ),
        ]))

    def self_critique_adjudicator(messages, **kwargs):
        content = messages[-1]['content']
        if 'adv_flawed_contradicts_guideline' in content:
            return json.dumps(dict(verdict = 'flawed_test', reason = 'Glucose 180 < 250 violates the quoted guideline threshold >= 250 mg/dL.', suggested_fix = ''))
        return json.dumps(dict(verdict = 'kb_bug', reason = 'KB deviates from guideline.', suggested_fix = 'Use gte 250 and add K < 3.3 insulin hold rule.'))

    golden = [
        VerificationCase(
            case_id = 'gold_dka_icu_acidosis',
            tier = 'golden',
            guideline_quote = 'HCO3 < 10 -> icu_admission; DKA confirmed; K >= 3.3 -> insulin 0.1 u/kg/hr',
            present = ['serum_ketones_positive'],
            measurements = dict(glucose = 450., sodium = 132., chloride = 95., bicarbonate = 8., potassium = 3.8, weight_kg = 80.),
            backward_facts = {'patient.bicarbonate': 8., 'patient.altered_mental_status': False},
            exact_concluded = ['dka'],
            expected_backward = {'disposition.level': 'icu_admission'},
            expected_outputs = dict(insulin_infusion = 8.0),
        ),
        VerificationCase(
            case_id = 'gold_dka_ams_icu',
            tier = 'golden',
            guideline_quote = 'altered mental status true -> icu_admission',
            present = ['serum_ketones_positive'],
            measurements = dict(glucose = 380., sodium = 134., chloride = 96., bicarbonate = 14., potassium = 3.6, weight_kg = 70.),
            backward_facts = {'patient.bicarbonate': 14., 'patient.altered_mental_status': True},
            exact_concluded = ['dka'],
            expected_backward = {'disposition.level': 'icu_admission'},
            expected_outputs = dict(insulin_infusion = 7.0),
        ),
    ]

    harness = GuidelineHarness(
        fault_injected_compiler,
        adversary_llm = blind_adversary,
        whitebox_llm = whitebox_attacker,
        adjudicator_llm = self_critique_adjudicator,
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    res = harness.run(DKA_GUIDELINE, golden_cases = golden, max_rounds = 5, require_provenance = True)

    assert res.report.epistemic_status == 'golden_verified'
    assert res.report.is_clinically_verified
    assert res.report.rule_coverage['coverage_pct'] == 100.
    assert res.report.provenance_coverage['quote_pct'] == 100.
    # round 1 caught typo in static audit; round 2 caught boundary + missing k+ gate + dropped the 1 flawed generated test; round 3+ converged
    assert res.history[0].audit_errors >= 1
    assert [c.case_id for c, _ in res.dropped_cases] == ['adv_flawed_contradicts_guideline']

    # save & synthesize live ToolSpec callable via <tool_call>
    res.save(tmp_path / 'out')
    assert (tmp_path / 'out' / 'kb_bundle.yml').exists()
    tool_spec = res.synthesize_tool('dka_hhs_expert', 'Compiled ADA DKA/HHS Expert')
    call = parse_tool_call(format_tool_call(
        'dka_hhs_expert',
        dict(
            present = ['serum_ketones_positive'],
            measurements = dict(glucose = 420., sodium = 132., chloride = 96., bicarbonate = 11., potassium = 3.0, weight_kg = 80.),
            backward_facts = {'patient.bicarbonate': 11., 'patient.altered_mental_status': False},
        ),
        registry = dict(dka_hhs_expert = tool_spec),
    ))
    tool_res = execute_tool_call(call, registry = dict(dka_hhs_expert = tool_spec))
    assert tool_res['concluded_diagnoses'] == ['dka']
    assert tool_res['alerts'] == ['hypokalemia_hold_insulin']
    assert 'insulin_infusion' not in tool_res['outputs']
    assert tool_res['backward_goals']['disposition.level']['value'] == 'stepdown_unit'

# test 2: monotonic regression rollback refuses patches that break frozen passing / golden cases

def test_guideline_harness_monotonic_regression_rollback():
    good_bundle = _make_dka_bundle(boundary_bug = False, missing_k_gate = False)
    regressed_bundle = _make_dka_bundle(boundary_bug = True, missing_k_gate = True)

    def bad_patcher(messages, **kwargs):
        return json.dumps(regressed_bundle)

    golden = [
        VerificationCase(
            case_id = 'gold_k_safe',
            tier = 'golden',
            present = ['serum_ketones_positive'],
            measurements = dict(glucose = 250., sodium = 134., chloride = 98., bicarbonate = 12., potassium = 3.0, weight_kg = 80.),
            must_conclude = ['dka'],
            must_alert = ['hypokalemia_hold_insulin'],
            expected_outputs = dict(insulin_infusion = None),
        ),
        # intentionally unachievable golden case to force a patch attempt while gold_k_safe is already passing
        VerificationCase(
            case_id = 'gold_unmet',
            tier = 'golden',
            present = ['serum_ketones_positive'],
            measurements = dict(glucose = 300., sodium = 134., chloride = 98., bicarbonate = 12., potassium = 4.0, weight_kg = 80.),
            must_alert = ['nonexistent_alert'],
        ),
    ]
    harness = GuidelineHarness(bad_patcher)
    res = harness.run(DKA_GUIDELINE, initial_bundle = good_bundle, golden_cases = golden, max_rounds = 2, n_blind_cases = 0, n_whitebox_cases = 0)
    # round 2 attempted a regressive patch that broke gold_k_safe -> harness rolled back to good_bundle
    assert any(h.rejected_for_regression for h in res.history)
    assert res.bundle == good_bundle

# test 3: second llm interactively consulting the compiled kb (triage -> active questioning -> backward why/how -> live tms crash & recovery -> judge critique)

def test_interactive_consult_harness_multi_turn_and_live_tms():
    bundle = _make_dka_bundle()
    harness = GuidelineHarness(lambda msgs: json.dumps(bundle))
    compiled = harness.run(DKA_GUIDELINE, initial_bundle = bundle, max_rounds = 1, n_blind_cases = 0, n_whitebox_cases = 0)
    assert compiled.engine is not None

    case = PatientCase(
        case_id = 'dka_evolving_k',
        triage_note = '28yo with T1DM, nausea, polyuria/polydipsia, rapid breathing. Initial BMP shows Na 132, Cl 96, HCO3 11, glucose 460.',
        initial_present = ['polyuria_polydipsia'],
        initial_measurements = dict(sodium = 132., chloride = 96., bicarbonate = 11., glucose = 460., weight_kg = 75.),
        hidden_present = ['serum_ketones_positive'],
        hidden_measurements = dict(potassium = 3.8),
        hidden_backward_facts = {'patient.bicarbonate': 11., 'patient.altered_mental_status': False},
        live_updates = [
            LiveUpdate(
                update_id = 'k_drop',
                description = '1h repeat STAT potassium drops to 3.0 mEq/L after initial fluid resuscitation',
                measurements = dict(potassium = 3.0),
                expected_alerts = ['hypokalemia_hold_insulin'],
                expected_outputs = dict(insulin_infusion = None, kcl_repletion = '40'),
            ),
            LiveUpdate(
                update_id = 'k_recovered',
                description = 'After IV KCl, repeat potassium rises to 3.6 mEq/L',
                measurements = dict(potassium = 3.6),
                expected_alerts = [],
                expected_outputs = dict(insulin_infusion = 7.5, kcl_repletion = None),
            ),
        ],
        expected_diagnoses = ['dka'],
        expected_outputs = dict(insulin_infusion = 7.5),
        expected_alerts = [],
        expected_backward = {'disposition.level': 'stepdown_unit'},
    )

    # scripted second llm that genuinely reads engine observations (next_questions, backward next_question, tms updates)
    def second_clinician_llm(messages, **kwargs):
        if len(messages) == 2:
            return json.dumps(dict(action = 'assess'))
        last_obs = json.loads(messages[-1]['content'].split('Observation:\n', 1)[1])

        # 1. follow hypothesis active questioning
        if last_obs.get('next_questions'):
            return json.dumps(dict(action = 'query_finding', finding_id = last_obs['next_questions'][0]['finding_id']))
        if last_obs.get('finding_id') == 'serum_ketones_positive':
            return json.dumps(dict(action = 'order_measurement', measurement_id = 'potassium'))
        if last_obs.get('measurement_id') == 'potassium':
            return json.dumps(dict(action = 'assess'))

        # 2. follow backward chaining interactive questions
        b_int = last_obs.get('backward_interactive', {})
        if b_int.get('status') == 'needs_input' and b_int.get('next_question'):
            return json.dumps(dict(action = 'query_backward', param_key = b_int['next_question']['key']))
        if last_obs.get('backward_status') == 'needs_input' and last_obs.get('next_question'):
            return json.dumps(dict(action = 'query_backward', param_key = last_obs['next_question']['key']))
        if last_obs.get('backward_status') == 'concluded':
            return json.dumps(dict(action = 'explain', kind = 'how', target = 'disposition.level'))
        if 'explanation' in last_obs:
            return json.dumps(dict(action = 'assess'))

        # 3. process all pending live clinical updates through tms
        if last_obs.get('pending_live_updates', 0) > 0:
            return json.dumps(dict(action = 'apply_live_update'))

        # 4. conclude faithfully from live reactive state
        rstate = last_obs.get('reactive_state') or last_obs.get('reactive') or {}
        outs = {k: v['value'] for k, v in rstate.get('outputs', {}).items()}
        return json.dumps(dict(
            action = 'conclude',
            diagnoses = ['dka'],
            therapies = outs,
            alerts = rstate.get('alerts', []),
            backward_conclusions = {'disposition.level': 'stepdown_unit'},
            reasoning = 'DKA confirmed via positive serum ketones + HAGMA + hyperglycemia; held insulin during transient hypokalemia (K 3.0) and resumed at 7.5 u/hr once K recovered to 3.6.',
            citations = ['ADA DKA §1', 'ADA DKA §3', 'ADA DKA §4'],
        ))

    def judge_llm(messages, **kwargs):
        return json.dumps(dict(
            clinical_realism_score = 9,
            strengths = ['Followed active DISCRIMINATE/PURSUE questioning for ketones', 'Held insulin on live K drop to 3.0 and safely resumed at K 3.6'],
            flaws_and_gaps = ['Guideline lacks explicit fluid rate titration and dextrose addition when glucose falls below 250 mg/dL'],
            kb_improvements = ['Add reactive dextrose transition rule when glucose < 250 mg/dL during active insulin infusion'],
        ))

    consult = InteractiveConsultHarness(compiled.engine, second_clinician_llm, judge_llm = judge_llm, contract = compiled.contract)
    res = consult.run_case(case, max_turns = 16, guideline_text = DKA_GUIDELINE)

    assert res.metrics.concluded
    assert res.metrics.exact_diagnoses
    assert res.metrics.diagnostic_f1 == 1.0
    assert res.metrics.output_accuracy == 1.0
    assert res.metrics.backward_accuracy == 1.0
    assert res.metrics.trace_faithfulness == 1.0
    assert res.metrics.tms_reactivity_passed
    assert res.metrics.guided_query_ratio == 1.0
    assert len(res.tms_checks) == 2 and all(c['passed'] for c in res.tms_checks)
    assert res.critique['clinical_realism_score'] == 9

# test 4: regressions discovered during live multi-llm clinical self-critique

def test_cost_ordering_pruning_metric_bridging_and_live_si_tms():
    from clinical_calculator_tooluse import ExpertEngine, temporal_feature

    eng = ExpertEngine(
        units = dict(glucose = dict(canonical = 'mg/dL', analyte = 'glucose')),
        temporal = [
            temporal_feature('scr_delta_48h', 'delta', series = 'serum_creatinine', window_hours = 48., baseline = 'min'),
        ],
        backward_kb = dict(
            name = 'cost_ordered_short_circuit',
            optimize_premise_order = True,
            stop_on_concluded_goal = True,
            contexts = [dict(name = 'patient', goals = []), dict(name = 'disposition', goals = ['level'])],
            parameters = [
                dict(context = 'patient', name = 'ph', kind = 'float', cost = 3, question = 'ABG pH?'),
                dict(context = 'patient', name = 'altered_mental_status', kind = 'bool', cost = 1, question = 'AMS?'),
                dict(context = 'patient', name = 'effective_osmolality', kind = 'float', cost = 2, question = 'Osm?'),
                dict(context = 'disposition', name = 'level', kind = 'string', ask_first = False),
            ],
            rules = [
                # intentionally put expensive ph rule first to prove rule-level cost ordering asks cost=1 ams first
                dict(id = 'B_PH', cf = 0.95, premises = [dict(context = 'patient', param = 'ph', op = '<', value = 7.0)], conclusions = [dict(context = 'disposition', param = 'level', value = 'icu')]),
                dict(id = 'B_OSM', cf = 0.95, premises = [dict(context = 'patient', param = 'effective_osmolality', op = '>=', value = 320.)], conclusions = [dict(context = 'disposition', param = 'level', value = 'icu')]),
                dict(id = 'B_AMS', cf = 0.95, premises = [dict(context = 'patient', param = 'altered_mental_status', op = '==', value = True)], conclusions = [dict(context = 'disposition', param = 'level', value = 'icu')]),
                dict(id = 'B_STEP', cf = 0.90, premises = [
                    dict(context = 'patient', param = 'ph', op = '>=', value = 7.0),
                    dict(context = 'patient', param = 'effective_osmolality', op = '<', value = 320.),
                    dict(context = 'patient', param = 'altered_mental_status', op = '==', value = False),
                ], conclusions = [dict(context = 'disposition', param = 'level', value = 'stepdown')]),
            ],
        ),
        hypothesis_kb = dict(
            config = dict(require_rule_to_conclude = True),
            findings = dict(
                ketones = dict(name = 'Ketones', import_level = 5, cost = 2),
                sglt2 = dict(name = 'SGLT2i', import_level = 4, cost = 1),
                high_glu = dict(name = 'Glu >= 200', derived_only = True),
                low_glu = dict(name = 'Glu < 200', derived_only = True),
                aki_rise = dict(name = 'SCr delta >= 0.3', derived_only = True),
            ),
            computed_metrics = [
                dict(id = 'effective_osmolality', kind = 'linear', terms = [dict(var = 'sodium', coef = 2.0), dict(var = 'glucose', coef = 1.0 / 18.0)]),
            ],
            hypotheses = dict(
                dka = dict(name = 'DKA', critical = True, profile = [dict(finding_id = 'high_glu', evoking = 5, frequency = 5), dict(finding_id = 'ketones', evoking = 5, frequency = 5)], links = [dict(target_id = 'aki', kind = 'predisposes', bonus = 12.)]),
                eudka = dict(name = 'euDKA', critical = True, profile = [dict(finding_id = 'low_glu', evoking = 5, frequency = 5), dict(finding_id = 'ketones', evoking = 5, frequency = 5), dict(finding_id = 'sglt2', evoking = 5, frequency = 5)]),
                lactic = dict(name = 'Lactic', critical = True, profile = [dict(finding_id = 'high_glu', evoking = 2, frequency = 2)], links = []),
                aki = dict(name = 'AKI', profile = [dict(finding_id = 'aki_rise', evoking = 5, frequency = 5)]),
            ),
            rules = [
                dict(id = 'R_HGLU', conditions = [dict(finding_id = 'glucose', op = 'gte', value = 200.)], derive_finding = 'high_glu', cf = 1.0),
                dict(id = 'R_LGLU', conditions = [dict(finding_id = 'glucose', op = 'lt', value = 200.)], derive_finding = 'low_glu', cf = 1.0),
                dict(id = 'R_AKI', conditions = [dict(finding_id = 'scr_delta_48h', op = 'gte', value = 0.3)], derive_finding = 'aki_rise', cf = 1.0),
                dict(id = 'DX_DKA', conditions = [dict(finding_id = 'high_glu'), dict(finding_id = 'ketones')], target_hypothesis_id = 'dka', cf = 0.95, conclude = True),
                dict(id = 'DX_EUDKA', conditions = [dict(finding_id = 'low_glu'), dict(finding_id = 'ketones'), dict(finding_id = 'sglt2')], target_hypothesis_id = 'eudka', cf = 0.95, conclude = True),
                dict(id = 'DX_LACT', conditions = [dict(finding_id = 'ketones', op = 'absent'), dict(finding_id = 'lactate', op = 'gte', value = 4.0)], target_hypothesis_id = 'lactic', cf = 0.95, conclude = True),
                dict(id = 'DX_AKI', conditions = [dict(finding_id = 'aki_rise')], target_hypothesis_id = 'aki', cf = 0.95, conclude = True),
            ],
        ),
        reactive_spec = dict(rules = [
            # test numeric static output value (3 -> "3") + si live tms glucose transition
            dict(id = 'R_DEXTROSE', salience = 30, conditions = [dict(key = 'hypothesis:dka'), dict(key = 'glucose', op = 'lt', value = 250.)], alerts = ['add_dextrose'], outputs = [dict(name = 'stage_code', value = 3)]),
        ]),
    )

    # 1. backward rule-level cost ordering (asks cost=1 ams before cost=3 ph) + short-circuiting once icu is proven
    sess = eng.backward.start_session(goals = ['disposition.level'])
    assert sess.next_question()['key'] == 'patient.altered_mental_status'
    sess.answer('patient.altered_mental_status', True)
    assert sess.is_concluded
    assert sess.findings()['disposition.level'][0]['value'] == 'icu'

    # 2. falsified require_rule hypotheses pruned from questioning; computed_metrics auto-bridge to backward; comorbidity_screening surfaces serum_creatinine
    out = eng.run(
        present = ['ketones'],
        measurements = dict(sodium = 148., glucose = 360.),  # effective_osmolality = 316 -> not icu; glu=360 falsifies eudka; ketones+ falsifies lactic
    )
    assert [c['hypothesis_id'] for c in out['hypotheses']['concluded_hypotheses']] == ['dka']
    # lactic (falsified by ketones+) must not push 'lactate', while linked comorbidity 'aki' must surface orderable 'serum_creatinine' (not internal 'scr_delta_48h')
    rec_ids = {m['measurement_id'] for m in out['hypotheses']['recommended_measurements']}
    assert 'lactate' not in rec_ids
    assert 'serum_creatinine' in rec_ids
    assert out['hypotheses']['comorbidity_screening'][0]['hypothesis_id'] == 'aki'
    assert out['hypotheses']['comorbidity_screening'][0]['missing_inputs'] == ['serum_creatinine']
    # backward_chain also resolves internal temporal feature to orderable series name
    assert eng.hypotheses.backward_chain('aki')['missing_inputs'] == ['serum_creatinine']

    # 3. auto-bridging computed effective_osmolality >= 320 triggers icu disposition without manually duplicating backward_facts
    out_icu = eng.run(present = ['ketones'], measurements = dict(sodium = 152., glucose = 360.))  # osm = 324 >= 320
    assert out_icu['backward']['goal_findings']['disposition.level'][0]['value'] == 'icu'

    # 4. live tms SI-unit update (12.0 mmol/L ~ 216.2 mg/dL < 250) works without crashing and preserves numeric static output value "3"
    tms = eng.reactive.update(measurements = dict(glucose = 12.0), measurement_units = dict(glucose = 'mmol/L'))
    assert 'add_dextrose' in tms['alerts']
    assert tms['outputs']['stage_code']['value'] == '3'

    # 5. contract exposes reactive_output_values
    contract = extract_kb_contract(dict(reactive = eng.reactive.spec))
    assert contract.reactive_output_values['stage_code'] == ['3']

# test 5: state serialization, exact restoration, kb migration, longitudinal diagnosis persistence/resolution, and consult handoff

def test_backward_and_reactive_state_serialization_and_migration(tmp_path):
    from clinical_calculator_tooluse import BackwardEngine, BackwardSession, ReactiveEngine

    # 1. BackwardSession mid-consult save/restore (JSON & yaml) + KB-mismatch guard
    b_kb = _make_dka_bundle()['backward']
    b_eng = BackwardEngine(b_kb)
    s1 = b_eng.start_session(goals = ['disposition.level'])
    assert s1.next_question()['key'] == 'patient.bicarbonate'
    s1.answer('patient.bicarbonate', 14.0)
    assert not s1.is_concluded and s1.next_question()['key'] == 'patient.altered_mental_status'

    b_path = tmp_path / 'backward_state.json'
    s1.save_state(b_path)

    b_eng_fresh = BackwardEngine(b_kb)
    s2 = BackwardSession.load_state(b_eng_fresh, b_path)
    assert not s2.is_concluded and s2.next_question()['key'] == 'patient.altered_mental_status'
    s2.answer('patient.altered_mental_status', False)
    assert s2.is_concluded and s2.findings()['disposition.level'][0]['value'] == 'stepdown_unit'

    # modified kb rejects strict restore, permits strict=false migration
    b_kb_v2 = dict(b_kb, version = '0.2.0')
    b_eng_v2 = BackwardEngine(b_kb_v2)
    with pytest.raises(ValueError, match = 'kb_fingerprint mismatch'):
        BackwardSession.load_state(b_eng_v2, b_path, strict = True)
    s_mig = BackwardSession.load_state(b_eng_v2, b_path, strict = False)
    assert s_mig.facts == {'patient.bicarbonate': 14.0}

    # 2. ReactiveEngine bit-exact nim tms snapshot/restore + retraction equivalence + migration
    r_spec = _make_dka_bundle()['reactive']
    r1 = ReactiveEngine(r_spec)
    r1.update(assert_facts = ['hypothesis:dka'], measurements = dict(weight_kg = 80., potassium = 3.1))
    st_before = r1.state()
    r_path = tmp_path / 'reactive_state.yml'
    r1.save_state(r_path)

    r2 = ReactiveEngine(r_spec)
    st_after = r2.load_state(r_path)
    assert st_after['facts'] == st_before['facts']
    assert st_after['derived_facts'] == st_before['derived_facts']
    assert st_after['active_rules'] == st_before['active_rules']
    assert st_after['alerts'] == st_before['alerts']
    assert st_after['outputs'] == st_before['outputs']
    assert st_after['tms_events'] == st_before['tms_events']

    # alpha indexing & initialized flag preserved across restore
    assert r2.assert_fact('unrelated_noise')['alpha_stats']['last_evaluated_rules'] == 0
    # potassium recovery triggers exact tms retraction of R_DKA_HOLD_K and activation of R_DKA_INSULIN
    st_rec = r2.update(measurements = dict(potassium = 3.6))
    assert st_rec['alerts'] == [] and st_rec['outputs']['insulin_infusion']['value'] == pytest.approx(8.0)

    # modified reactive spec (cap changed 15 -> 10) rejects strict restore, migrates cleanly with recompute=true
    r_spec_v2 = dict(
        binds = [
            dict(name = 'dka_insulin_raw', op = 'linear', terms = [dict(var = 'weight_kg', coef = 0.1)]),
            dict(name = 'dka_insulin_capped', op = 'min', vars = ['dka_insulin_raw', 10.0]),
        ],
        rules = r_spec['rules'],
    )
    r_v2 = ReactiveEngine(r_spec_v2)
    with pytest.raises(ValueError, match = 'kb_fingerprint mismatch'):
        r_v2.load_state(r_path, strict = True)
    r_migrated = r_v2.load_state(r_path, strict = False, recompute = True)
    assert r_migrated['alerts'] == ['hypokalemia_hold_insulin']
    assert r_v2.update(measurements = dict(potassium = 3.6, weight_kg = 150.))['outputs']['insulin_infusion']['value'] == pytest.approx(10.0)

def test_expert_session_longitudinal_dka_lifecycle_isolation_and_restore(tmp_path):
    from clinical_calculator_tooluse import ExpertEngine

    # bundle with explicit dka resolution criteria + dextrose transition at glucose < 250
    bundle = _make_dka_bundle()
    bundle['hypotheses']['hypotheses']['dka']['resolution_conditions'] = [
        dict(finding_id = 'anion_gap', op = 'lte', value = 12.0),
        dict(finding_id = 'bicarbonate', op = 'gte', value = 18.0),
        dict(finding_id = 'serum_ketones_positive', op = 'absent'),
    ]
    bundle['reactive']['binds'].append(dict(name = 'dka_insulin_half', op = 'linear', terms = [dict(var = 'weight_kg', coef = 0.05)]))
    bundle['reactive']['rules'].append(dict(
        id = 'R_DKA_DEXTROSE',
        salience = 30,
        conditions = [
            dict(key = 'hypothesis:dka', op = 'present'),
            dict(key = 'potassium', op = 'gte', value = 3.3),
            dict(key = 'glucose', op = 'lt', value = 250.0),
        ],
        alerts = ['dextrose_transition'],
        outputs = [
            dict(name = 'insulin_infusion', from_bind = 'dka_insulin_half', unit = 'units/hr'),
            dict(name = 'dextrose', value = 'add_d5w', unit = ''),
        ],
    ))

    eng = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
    )

    # concurrent isolated sessions on the same ExpertEngine (patient a = dka, patient b = hhs)
    sess_a = eng.start_session(session_id = 'patient_a', backward_goals = ['disposition.level'])
    sess_b = eng.start_session(session_id = 'patient_b')

    r0 = sess_a.update(
        present = ['serum_ketones_positive'],
        measurements = dict(glucose = 380., sodium = 134., chloride = 96., bicarbonate = 11., potassium = 4.0, weight_kg = 80.),
        backward_facts = {'patient.altered_mental_status': False},
        now = 0.0,
    )
    rb = sess_b.update(
        absent = ['serum_ketones_positive'],
        measurements = dict(glucose = 720., sodium = 148., chloride = 106., bicarbonate = 22., potassium = 4.1, weight_kg = 70.),
        now = 0.0,
    )
    assert r0['active_diagnoses'] == ['dka'] and r0['reactive']['outputs']['insulin_infusion']['value'] == pytest.approx(8.0)
    assert rb['active_diagnoses'] == ['hhs'] and rb['reactive']['outputs']['primary_therapy']['value'] == 'aggressive_iv_isotonic_saline'
    # verify zero cross-contamination between concurrent patient sessions
    assert sess_a.reactive.state()['outputs']['insulin_infusion']['value'] == pytest.approx(8.0)
    assert 'primary_therapy' not in sess_a.reactive.state()['outputs']

    # save patient a at end of day shift -> restore onto brand-new ExpertEngine
    state_file = tmp_path / 'patient_a.json'
    sess_a.save_state(state_file)
    eng_night = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
    )
    sess_a_night = eng_night.load_session(state_file)

    # t=3h: insulin lowered glucose to 185 (< 250 entry threshold), while ketoacidosis persists (AG=24, hco3=12, ketones+)
    # dka must persist (not vanish), halve insulin to 4.0 u/hr, and trigger dextrose transition
    r3 = sess_a_night.update(measurements = dict(glucose = 185., sodium = 135., chloride = 99., bicarbonate = 12.), now = 3.0)
    assert r3['active_diagnoses'] == ['dka'] and r3['persisted_diagnoses'] == ['dka']
    assert r3['reactive']['outputs']['insulin_infusion']['value'] == pytest.approx(4.0)
    assert r3['reactive']['outputs']['dextrose']['value'] == 'add_d5w'
    assert 'dextrose_transition' in r3['reactive']['alerts']

    # t=4h: potassium drops to 3.0 -> insulin cleanly held
    r4 = sess_a_night.update(measurements = dict(potassium = 3.0), now = 4.0)
    assert 'insulin_infusion' not in r4['reactive']['outputs']
    assert 'hypokalemia_hold_insulin' in r4['reactive']['alerts']

    # save again as yaml, restore again, then t=10h: ketoacidosis resolves -> dka moves to resolved_diagnoses & all orders retract
    yaml_file = tmp_path / 'patient_a_t4.yml'
    sess_a_night.save_state(yaml_file)
    sess_a_morning = eng_night.load_session(yaml_file)
    r10 = sess_a_morning.update(
        absent = ['serum_ketones_positive'],
        measurements = dict(glucose = 160., sodium = 138., chloride = 106., bicarbonate = 21., potassium = 4.1),
        now = 10.0,
    )
    assert r10['active_diagnoses'] == [] and r10['resolved_diagnoses'] == ['dka']
    assert r10['reactive']['outputs'] == {} and r10['reactive']['alerts'] == []
    assert len(sess_a_morning.history) == 4

def test_consult_session_pause_serialize_and_handoff_resume(tmp_path):
    from clinical_calculator_tooluse import ExpertEngine

    bundle = _make_dka_bundle()
    eng = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
    )
    case = PatientCase(
        case_id = 'handoff_dka',
        triage_note = '28yo T1DM with DKA.',
        initial_present = ['polyuria_polydipsia'],
        initial_measurements = dict(sodium = 132., chloride = 96., bicarbonate = 11., glucose = 460., weight_kg = 75.),
        hidden_present = ['serum_ketones_positive'],
        hidden_measurements = dict(potassium = 3.8),
        hidden_backward_facts = {'patient.altered_mental_status': False},
        live_updates = [
            LiveUpdate(
                update_id = 'k_drop',
                description = 'K drops to 3.0',
                measurements = dict(potassium = 3.0),
                expected_alerts = ['hypokalemia_hold_insulin'],
                expected_outputs = dict(insulin_infusion = None, kcl_repletion = '40'),
            ),
            LiveUpdate(
                update_id = 'k_recover',
                description = 'K recovers to 3.6 and glucose drops to 190 (< 250 entry threshold!)',
                measurements = dict(potassium = 3.6, glucose = 190.),
                expected_alerts = [],
                expected_outputs = dict(insulin_infusion = 7.5, kcl_repletion = None),
            ),
        ],
        expected_diagnoses = ['dka'],
        expected_outputs = dict(insulin_infusion = 7.5),
        expected_alerts = [],
        expected_backward = {'disposition.level': 'stepdown_unit'},
    )

    def clinician_policy(messages, **kwargs):
        if len(messages) == 2:
            return json.dumps(dict(action = 'assess'))
        last_obs = json.loads(messages[-1]['content'].split('Observation:\n', 1)[1])
        if last_obs.get('next_questions'):
            return json.dumps(dict(action = 'query_finding', finding_id = last_obs['next_questions'][0]['finding_id']))
        if last_obs.get('finding_id') == 'serum_ketones_positive':
            return json.dumps(dict(action = 'order_measurement', measurement_id = 'potassium'))
        if last_obs.get('measurement_id') == 'potassium':
            return json.dumps(dict(action = 'assess'))
        b_int = last_obs.get('backward_interactive', {})
        if b_int.get('status') == 'needs_input' and b_int.get('next_question'):
            return json.dumps(dict(action = 'query_backward', param_key = b_int['next_question']['key']))
        if last_obs.get('backward_status') == 'concluded':
            return json.dumps(dict(action = 'assess'))
        if last_obs.get('pending_live_updates', 0) > 0:
            return json.dumps(dict(action = 'apply_live_update'))
        # after glucose fell to 190, explicitly re-assess to prove persisted dka does not vanish
        if last_obs.get('update_id') == 'k_recover':
            return json.dumps(dict(action = 'assess'))
        rstate = last_obs.get('reactive') or last_obs.get('reactive_state') or {}
        outs = {k: v['value'] for k, v in rstate.get('outputs', {}).items()}
        return json.dumps(dict(
            action = 'conclude',
            diagnoses = last_obs.get('active_diagnoses', ['dka']),
            therapies = outs,
            alerts = rstate.get('alerts', []),
            backward_conclusions = {'disposition.level': 'stepdown_unit'},
            reasoning = 'Persisted DKA across shift handoff and glucose < 250 reassessment.',
        ))

    # day shift runs only 4 turns, then pauses & serializes consult state to disk
    day_harness = InteractiveConsultHarness(eng, clinician_policy)
    part1 = day_harness.run_case(case, max_turns = 4)
    assert not part1.metrics.concluded
    handoff_path = tmp_path / 'consult_handoff.json'
    handoff_path.write_text(json.dumps(part1.session_state, indent = 2), encoding = 'utf-8')

    # night shift loads brand-new ExpertEngine + saved handoff state and finishes the consult
    eng_fresh = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
    )
    night_harness = InteractiveConsultHarness(eng_fresh, clinician_policy)
    part2 = night_harness.run_case(
        case,
        max_turns = 12,
        resume_state = handoff_path,
        resume_messages = part1.messages,
    )
    assert part2.metrics.concluded
    assert part2.metrics.exact_diagnoses
    assert part2.metrics.output_accuracy == 1.0
    assert part2.metrics.backward_accuracy == 1.0
    assert part2.metrics.trace_faithfulness == 1.0
    assert part2.metrics.tms_reactivity_passed
    assert part2.final_engine_state['persisted_diagnoses'] == ['dka']

# test 6: incremental measurement retraction, resolution auditing/longitudinal verification, zero-recompute BackwardSession restore, and lossless us <-> si migration

def test_retraction_resolution_zero_recompute_and_unit_migration(tmp_path):
    from clinical_calculator_tooluse import (
        BackwardEngine,
        BackwardSession,
        ExpertEngine,
        ReactiveEngine,
        audit_expert_kb,
        temporal_feature,
        verify_expert_kb,
    )
    from clinical_calculator_tooluse.consult_harness import ConsultSession

    # 1. incremental measurement retraction across ReactiveEngine, ExpertSession, and ConsultSession
    bundle = _make_dka_bundle()
    bundle['reactive']['binds'].append(dict(name = 'dka_insulin_half', op = 'linear', terms = [dict(var = 'weight_kg', coef = 0.05)]))
    bundle['reactive']['rules'].append(dict(
        id = 'R_DKA_DEXTROSE',
        salience = 30,
        conditions = [
            dict(key = 'hypothesis:dka', op = 'present'),
            dict(key = 'potassium', op = 'gte', value = 3.3),
            dict(key = 'glucose', op = 'lt', value = 250.0),
        ],
        alerts = ['dextrose_transition'],
        outputs = [
            dict(name = 'insulin_infusion', from_bind = 'dka_insulin_half', unit = 'units/hr'),
            dict(name = 'dextrose', value = 'add_d5w', unit = ''),
        ],
    ))

    # 2a. static auditor detects cross-engine entry (glucose >= 250) vs reactive monitoring (glucose < 250) without resolution_conditions
    pre_audit = audit_expert_kb(bundle)
    assert any(w.code == 'missing_resolution_conditions' and w.location == 'dka' for w in pre_audit.warnings)

    # adding explicit resolution_conditions clears the warning and exposes them via KBContract
    bundle['hypotheses']['findings']['ketones_cleared_lab'] = dict(name = 'Beta-hydroxybutyrate < 0.6', cost = 2)
    bundle['hypotheses']['hypotheses']['dka']['persist_until_resolved'] = True
    bundle['hypotheses']['hypotheses']['dka']['resolution_conditions'] = [
        dict(finding_id = 'anion_gap', op = 'lte', value = 12.0),
        dict(finding_id = 'bicarbonate', op = 'gte', value = 18.0),
        dict(finding_id = 'ketones_cleared_lab', op = 'present'),
    ]
    post_audit = audit_expert_kb(bundle)
    assert post_audit.ok
    assert not any(w.code == 'missing_resolution_conditions' for w in post_audit.warnings)
    # finding referenced only in resolution_conditions is not flagged as orphan_finding
    assert not any(w.code == 'orphan_finding' and w.location == 'ketones_cleared_lab' for w in post_audit.warnings)

    contract = extract_kb_contract(bundle)
    assert 'dka' in contract.resolution_criteria and len(contract.resolution_criteria['dka']) == 3

    eng = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
    )

    # 1a. ReactiveEngine direct measurement retraction clears transitive binds & dependent rules
    r = ReactiveEngine(bundle['reactive'])
    st1 = r.update(assert_facts = ['hypothesis:dka'], measurements = dict(weight_kg = 80., potassium = 3.8))
    assert st1['outputs']['insulin_infusion']['value'] == pytest.approx(8.0)
    st_rm_wt = r.retract_measurement('weight_kg')
    assert 'dka_insulin_raw' not in st_rm_wt['derived_measurements']
    assert 'dka_insulin_capped' not in st_rm_wt['derived_measurements']
    assert 'insulin_infusion' not in st_rm_wt['outputs']
    st_rm_k = r.retract_measurement('potassium')
    assert st_rm_k['active_rules'] == [] and st_rm_k['derived_facts'] == {}
    assert r.retract_measurement('unknown_lab')['alpha_stats']['last_evaluated_rules'] == 0

    # 1b. ExpertSession incremental measurement retraction (erroneous K=2.8 lab deleted without reset)
    sess = eng.start_session(session_id = 'retract_erroneous_lab')
    sess.update(
        present = ['serum_ketones_positive'],
        measurements = dict(glucose = 380., sodium = 134., chloride = 96., bicarbonate = 11., potassium = 2.8, weight_kg = 80.),
    )
    assert 'hypokalemia_hold_insulin' in sess.last_result['reactive']['alerts']
    ev_len_before = len(sess.reactive.state()['tms_events'])
    res_rm = sess.update(retract_measurements = ['potassium'])
    assert 'potassium' not in sess.measurements and 'potassium' not in sess.raw_measurements
    assert res_rm['active_diagnoses'] == ['dka']
    assert res_rm['reactive']['alerts'] == []
    assert 'kcl_repletion' not in res_rm['reactive']['outputs']
    # tms history grew incrementally (no reset wipe)
    assert len(res_rm['reactive']['tms_events']) > ev_len_before

    # 1c. ConsultSession LiveUpdate supports retract_measurements
    live_case = PatientCase(
        case_id = 'live_retract_k',
        triage_note = 'DKA with hemolyzed K sample retracted.',
        initial_present = ['serum_ketones_positive'],
        initial_measurements = dict(glucose = 380., sodium = 134., chloride = 96., bicarbonate = 11., potassium = 2.9, weight_kg = 80.),
        live_updates = [
            LiveUpdate(
                update_id = 'retract_hemolyzed_k',
                description = 'Lab rejects erroneous K=2.9 specimen',
                retract_measurements = ['potassium'],
                expected_alerts = [],
                expected_outputs = dict(kcl_repletion = None, insulin_infusion = None),
            ),
        ],
    )
    cs = ConsultSession(eng, live_case)
    cs.assess()
    assert 'hypokalemia_hold_insulin' in cs.last_state['reactive']['alerts']
    cs.step(dict(action = 'apply_live_update'))
    assert cs.tms_checks[0]['passed']
    assert 'potassium' not in cs.measurements and 'potassium' not in cs.expert_session.measurements

    # 2b. longitudinal multi-step VerificationCase + prop:tms_measurement_retract_invariance
    long_case = VerificationCase(
        case_id = 'long_dka_lifecycle',
        tier = 'golden',
        steps = [
            dict(
                present = ['serum_ketones_positive'],
                measurements = dict(glucose = 400., sodium = 134., chloride = 96., bicarbonate = 11., potassium = 4.0, weight_kg = 80.),
                must_conclude = ['dka'],
                expected_outputs = dict(insulin_infusion = 8.0),
            ),
            dict(
                measurements = dict(glucose = 190., bicarbonate = 13.),
                must_conclude = ['dka'],
                must_persist = ['dka'],
                must_alert = ['dextrose_transition'],
                expected_outputs = dict(insulin_infusion = 4.0, dextrose = 'add_d5w'),
            ),
            dict(
                present = ['ketones_cleared_lab'],
                measurements = dict(glucose = 155., sodium = 138., chloride = 106., bicarbonate = 21.),
                exact_active_diagnoses = [],
                must_resolve = ['dka'],
                exact_alerts = [],
                expected_outputs = dict(insulin_infusion = None, dextrose = None),
            ),
        ],
        must_resolve = ['dka'],
    )
    vrep = verify_expert_kb(eng, golden_cases = [long_case], run_properties = True)
    assert vrep.is_clinically_verified
    assert any(p.case_id == 'prop:tms_measurement_retract_invariance' and p.passed for p in vrep.property_results)

    # 3. BackwardSession true zero-recompute exact restore + retract_fact
    b_eng1 = BackwardEngine(bundle['backward'])
    bs1 = b_eng1.start_session(goals = ['disposition.level'])
    bs1.answer('patient.bicarbonate', 14.0)
    assert bs1.next_question()['key'] == 'patient.altered_mental_status'
    b_path = tmp_path / 'bs_zero_recompute.json'
    bs1.save_state(b_path)

    b_eng2 = BackwardEngine(bundle['backward'])
    consult_calls = []
    orig_consult = b_eng2.consult
    def guarded_consult(*args, **kwargs):
        consult_calls.append(1)
        return orig_consult(*args, **kwargs)
    b_eng2.consult = guarded_consult

    # exact restore must not call nim consult() at all
    bs2 = BackwardSession.load_state(b_eng2, b_path, strict = True, recompute = False)
    assert len(consult_calls) == 0
    assert bs2.next_question()['key'] == 'patient.altered_mental_status'

    # explicit recompute=true does call consult()
    bs2_re = BackwardSession.load_state(b_eng2, b_path, strict = True, recompute = True)
    assert len(consult_calls) == 1
    assert bs2_re.next_question()['key'] == 'patient.altered_mental_status'

    # retract_fact undoes erroneous answer and re-asks patient.bicarbonate
    bs2.retract_fact('patient.bicarbonate')
    assert 'patient.bicarbonate' not in bs2.facts and 'patient.bicarbonate' not in bs2.raw_facts
    assert bs2.next_question()['key'] == 'patient.bicarbonate'

    # 4. lossless us -> si unit migration across measurements, series, and backward_facts
    def _make_unit_bundle(glucose_unit: str, scr_unit: str, glu_thr: float, scr_delta_thr: float):
        return dict(
            units = dict(
                glucose = dict(canonical = glucose_unit, analyte = 'glucose'),
                serum_creatinine = dict(canonical = scr_unit, analyte = 'creatinine'),
            ),
            temporal = [
                temporal_feature('scr_delta_48h', 'delta', series = 'serum_creatinine', window_hours = 48., baseline = 'min'),
            ],
            backward = dict(
                name = f'back_{glucose_unit}',
                units = {'patient.glucose': dict(canonical = glucose_unit, analyte = 'glucose')},
                contexts = [dict(name = 'patient', goals = []), dict(name = 'flag', goals = ['hyper'])],
                parameters = [
                    dict(context = 'patient', name = 'glucose', kind = 'float', ask_first = True),
                    dict(context = 'flag', name = 'hyper', kind = 'string', ask_first = False),
                ],
                rules = [
                    dict(id = 'B_HYPER', cf = 0.95, premises = [dict(context = 'patient', param = 'glucose', op = '>=', value = glu_thr)], conclusions = [dict(context = 'flag', param = 'hyper', value = 'yes')]),
                    dict(id = 'B_NORM', cf = 0.95, premises = [dict(context = 'patient', param = 'glucose', op = '<', value = glu_thr)], conclusions = [dict(context = 'flag', param = 'hyper', value = 'no')]),
                ],
            ),
            hypotheses = dict(
                config = dict(require_rule_to_conclude = True),
                findings = dict(
                    hi_glu = dict(name = 'High glucose', derived_only = True),
                    aki_rise = dict(name = 'AKI rise', derived_only = True),
                ),
                hypotheses = dict(
                    hyperglyc = dict(name = 'Hyperglycemia', profile = [dict(finding_id = 'hi_glu', evoking = 5, frequency = 5)]),
                    aki = dict(name = 'AKI', profile = [dict(finding_id = 'aki_rise', evoking = 5, frequency = 5)]),
                ),
                rules = [
                    dict(id = 'R_G', conditions = [dict(finding_id = 'glucose', op = 'gte', value = glu_thr)], derive_finding = 'hi_glu', cf = 1.0),
                    dict(id = 'R_A', conditions = [dict(finding_id = 'scr_delta_48h', op = 'gte', value = scr_delta_thr)], derive_finding = 'aki_rise', cf = 1.0),
                    dict(id = 'DX_G', conditions = [dict(finding_id = 'hi_glu')], target_hypothesis_id = 'hyperglyc', cf = 0.95, conclude = True),
                    dict(id = 'DX_A', conditions = [dict(finding_id = 'aki_rise')], target_hypothesis_id = 'aki', cf = 0.95, conclude = True),
                ],
            ),
            reactive = dict(rules = [
                dict(id = 'R_GLU_ALERT', salience = 10, conditions = [dict(key = 'glucose', op = 'gte', value = glu_thr)], alerts = ['hyperglycemia_alert']),
            ]),
        )

    us_spec = _make_unit_bundle('mg/dL', 'mg/dL', glu_thr = 200.0, scr_delta_thr = 0.3)
    si_spec = _make_unit_bundle('mmol/L', 'umol/L', glu_thr = 11.1, scr_delta_thr = 26.5)

    eng_us = ExpertEngine(
        backward_kb = us_spec['backward'],
        hypothesis_kb = us_spec['hypotheses'],
        reactive_spec = us_spec['reactive'],
        units = us_spec['units'],
        temporal = us_spec['temporal'],
    )
    eng_si = ExpertEngine(
        backward_kb = si_spec['backward'],
        hypothesis_kb = si_spec['hypotheses'],
        reactive_spec = si_spec['reactive'],
        units = si_spec['units'],
        temporal = si_spec['temporal'],
    )

    # enter bare us canonical glucose=180 mg/dL (< 200 -> not hyperglycemic), si SCr=176.8 umol/L, and bare us series SCr 1.0 -> 1.5 mg/dL (delta=0.5 mg/dL ~ 44.2 umol/L)
    s_us = eng_us.start_session(session_id = 'us_to_si', backward_goals = ['flag.hyper'])
    r_us = s_us.update(
        measurements = dict(glucose = 180.0, serum_creatinine = dict(value = 176.8, unit = 'umol/L')),
        series = dict(serum_creatinine = [dict(t = 0.0, value = 1.0), dict(t = 24.0, value = 1.5)]),
        backward_facts = {'patient.glucose': 180.0},
    )
    assert r_us['active_diagnoses'] == ['aki']
    assert r_us['backward']['goal_findings']['flag.hyper'][0]['value'] == 'no'
    assert r_us['reactive']['alerts'] == []

    us_snap = tmp_path / 'us_patient.json'
    s_us.save_state(us_snap)

    # migrate us snapshot onto si kb (180 mg/dL = 9.99 mmol/L < 11.1 -> must stay non-hyperglycemic, not become 180 mmol/L)
    s_si = eng_si.load_session(us_snap, strict = False, recompute = True)
    assert s_si.measurements['glucose'] == pytest.approx(180.0 / 18.0182, rel = 1e-3)
    assert s_si.measurements['serum_creatinine'] == pytest.approx(176.8, rel = 1e-3)
    assert s_si.backward_facts['patient.glucose'] == pytest.approx(180.0 / 18.0182, rel = 1e-3)
    assert s_si.last_result['active_diagnoses'] == ['aki']
    assert s_si.last_result['temporal']['features']['scr_delta_48h'] == pytest.approx(0.5 * 88.4, rel = 1e-2)
    assert s_si.last_result['backward']['goal_findings']['flag.hyper'][0]['value'] == 'no'
    assert s_si.last_result['reactive']['alerts'] == []

    # BackwardSession direct us -> si migration
    bs_us = eng_us.backward.start_session(goals = ['flag.hyper'])
    bs_us.answer('patient.glucose', 180.0)
    assert bs_us.findings()['flag.hyper'][0]['value'] == 'no'
    bs_si = BackwardSession.from_dict(eng_si.backward, bs_us.snapshot(), strict = False, recompute = True)
    assert bs_si.facts['patient.glucose'] == pytest.approx(180.0 / 18.0182, rel = 1e-3)
    assert bs_si.findings()['flag.hyper'][0]['value'] == 'no'

    # standalone ReactiveEngine direct us -> si -> us migration (zero 18x unit drift & zero round-trip drift)
    r_us = ReactiveEngine({**us_spec['reactive'], 'units': us_spec['units']})
    r_si = ReactiveEngine({**si_spec['reactive'], 'units': si_spec['units']})
    assert r_us.update(measurements = dict(glucose = 180.0))['alerts'] == []
    r_snap = r_us.snapshot()
    assert r_snap['raw_measurements']['glucose'] == dict(value = 180.0, unit = 'mg/dL')
    st_r_si = r_si.restore(r_snap, strict = False, recompute = True)
    assert st_r_si['alerts'] == []
    assert r_si.snapshot()['measurements']['glucose'] == pytest.approx(180.0 / 18.0182, rel = 1e-3)
    # round-trip back to us preserves exact raw 180.0 mg/dL and triggers accurately when raised to 220 mg/dL
    r_us2 = ReactiveEngine({**us_spec['reactive'], 'units': us_spec['units']})
    r_us2.restore(r_si.snapshot(), strict = False, recompute = True)
    assert r_us2.snapshot()['measurements']['glucose'] == pytest.approx(180.0, abs = 1e-6)
    r_us2.update(measurements = dict(glucose = 220.0))
    assert r_si.restore(r_us2.snapshot(), strict = False, recompute = True)['alerts'] == ['hyperglycemia_alert']

# test 7: regressions uncovered by multi-domain blind adversarial & interactive clinician simulations (PE, sepsis, acs)

def test_multi_domain_engine_and_consult_session_invariants(tmp_path):
    from clinical_calculator_tooluse import ExpertEngine, audit_expert_kb, temporal_feature
    from clinical_calculator_tooluse.calculators import wells_criteria_dvt, wells_criteria_pe
    from clinical_calculator_tooluse.consult_harness import ConsultSession

    # 1. strict calculator kwarg validation (no silent drop of misspelled criteria)
    with pytest.raises(ValueError, match = 'unknown wells_criteria_pe criteria'):
        wells_criteria_pe(heart_rate_gt_100 = True)
    with pytest.raises(ValueError, match = 'unknown wells_criteria_dvt criteria'):
        wells_criteria_dvt(calf_swelling = True)

    # 2. alpha-beta stop_on_concluded_goal short-circuiting:
    #    - pe override (CF 0.96) beats lower-cf alternative (CF 0.94) immediately without asking Wells/D-dimer
    #    - sepsis (CF 0.92) does not stop early when higher-cf alternative (CF 0.95) is still live, and reused intermediate parameter short-circuits
    b_eng = ExpertEngine(
        backward_kb = dict(
            name = 'alpha_beta_test',
            optimize_premise_order = True,
            stop_on_concluded_goal = True,
            contexts = [dict(name = 'p', goals = []), dict(name = 'g', goals = ['plan'])],
            parameters = [
                dict(context = 'p', name = 'unstable', kind = 'bool', cost = 1, ask_first = True),
                dict(context = 'p', name = 'wells', kind = 'float', cost = 2, ask_first = True),
                dict(context = 'p', name = 'ddimer', kind = 'float', cost = 3, ask_first = True),
                dict(context = 'g', name = 'plan', kind = 'string', ask_first = False),
            ],
            rules = [
                dict(id = 'R_UNSTABLE', cf = 0.96, premises = [dict(context = 'p', param = 'unstable', op = '==', value = True)], conclusions = [dict(context = 'g', param = 'plan', value = 'ctpa')]),
                dict(id = 'R_EXCL', cf = 0.94, premises = [dict(context = 'p', param = 'wells', op = '<=', value = 4.0), dict(context = 'p', param = 'ddimer', op = '<', value = 500.0)], conclusions = [dict(context = 'g', param = 'plan', value = 'exclude')]),
            ],
        ),
    )
    bs = b_eng.backward.start_session(goals = ['g.plan'])
    assert bs.next_question()['key'] == 'p.unstable'
    bs.answer('p.unstable', True)
    # cf 0.96 cannot be beaten by cf 0.94 -> concludes immediately without asking p.wells
    assert bs.is_concluded
    assert bs.findings()['g.plan'][0]['value'] == 'ctpa'

    # reused intermediate parameter with stop_on_concluded_goal=True does not re-ask expensive premise
    b_reused = ExpertEngine(
        backward_kb = dict(
            name = 'reused_intermediate',
            optimize_premise_order = True,
            stop_on_concluded_goal = True,
            contexts = [dict(name = 'p', goals = []), dict(name = 'g', goals = ['plan'])],
            parameters = [
                dict(context = 'p', name = 'pressor', kind = 'bool', cost = 1, ask_first = True),
                dict(context = 'p', name = 'lactate', kind = 'float', cost = 3, ask_first = True),
                dict(context = 'p', name = 'abscess', kind = 'bool', cost = 2, ask_first = True),
                dict(context = 'p', name = 'icu_crit', kind = 'bool', ask_first = False),
                dict(context = 'g', name = 'plan', kind = 'string', ask_first = False),
            ],
            rules = [
                dict(id = 'R_IC1', cf = 0.95, premises = [dict(context = 'p', param = 'pressor', op = '==', value = True)], conclusions = [dict(context = 'p', param = 'icu_crit', value = True)]),
                dict(id = 'R_IC2', cf = 0.95, premises = [dict(context = 'p', param = 'lactate', op = '>=', value = 4.0)], conclusions = [dict(context = 'p', param = 'icu_crit', value = True)]),
                dict(id = 'R_MED', cf = 0.92, premises = [dict(context = 'p', param = 'icu_crit', op = '==', value = True)], conclusions = [dict(context = 'g', param = 'plan', value = 'icu_med')]),
                dict(id = 'R_SRC', cf = 0.95, premises = [dict(context = 'p', param = 'icu_crit', op = '==', value = True), dict(context = 'p', param = 'abscess', op = '==', value = True)], conclusions = [dict(context = 'g', param = 'plan', value = 'icu_src')]),
            ],
        ),
    )
    bs2 = b_reused.backward.start_session(goals = ['g.plan'])
    assert bs2.next_question()['key'] == 'p.pressor'
    bs2.answer('p.pressor', True)
    # R_MED (0.92) fired, R_SRC (0.95) can still beat it -> must ask p.abscess (NOT p.lactate)
    assert not bs2.is_concluded and bs2.next_question()['key'] == 'p.abscess'
    bs2.answer('p.abscess', True)
    assert bs2.is_concluded and bs2.findings()['g.plan'][0]['value'] == 'icu_src'

    # 3. additive resolution_conditions (without cf:-1.0 hack), tms justification retraction on erroneous evidence,
    #    persist_diagnoses=False enforcement, newer series superseding stale scalar, absent-premise question blockers,
    #    reactive missing measurements, calc.* backward bridging, and zero double unit conversion in ConsultSession
    bundle = dict(
        units = dict(
            serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine'),
            lactate = dict(canonical = 'mmol/L', analyte = 'lactate'),
            weight_kg = dict(canonical = 'kg', analyte = 'weight'),
        ),
        temporal = [
            temporal_feature('lac_latest', 'latest', series = 'lactate'),
            temporal_feature('abx_recent', 'event_within', event = 'abx_given', window_hours = 24.0, assert_fact = 'abx_done'),
        ],
        backward = dict(
            name = 'calc_bridge_back',
            stop_on_concluded_goal = True,
            contexts = [dict(name = 'calc', goals = []), dict(name = 'w', goals = ['step'])],
            parameters = [
                dict(context = 'calc', name = 'wells_criteria_pe_score', kind = 'float', ask_first = True),
                dict(context = 'w', name = 'step', kind = 'string', ask_first = False),
            ],
            rules = [
                dict(id = 'B_CTPA', cf = 0.95, premises = [dict(context = 'calc', param = 'wells_criteria_pe_score', op = '>', value = 4.0)], conclusions = [dict(context = 'w', param = 'step', value = 'ctpa')]),
            ],
        ),
        hypotheses = dict(
            config = dict(require_rule_to_conclude = True),
            findings = dict(
                st_elev = dict(name = 'ST elevation', import_level = 5, cost = 1),
                ct_flap = dict(name = 'Aortic CT flap', import_level = 5, cost = 2),
                revasc = dict(name = 'Culprit revascularized', import_level = 3, cost = 1),
                high_lac = dict(name = 'Lactate >= 2', derived_only = True),
                high_cr = dict(name = 'Cr >= 2.0', derived_only = True),
            ),
            hypotheses = dict(
                stemi = dict(
                    name = 'STEMI',
                    critical = True,
                    persist_until_resolved = True,
                    resolution_conditions = [dict(finding_id = 'revasc', op = 'present')],
                    profile = [dict(finding_id = 'st_elev', evoking = 5, frequency = 5)],
                ),
                shock = dict(
                    name = 'Shock',
                    critical = True,
                    persist_until_resolved = True,
                    resolution_conditions = [dict(finding_id = 'lactate', op = 'lt', value = 2.0)],
                    profile = [dict(finding_id = 'high_lac', evoking = 5, frequency = 5)],
                ),
                aki = dict(
                    name = 'AKI',
                    profile = [dict(finding_id = 'high_cr', evoking = 5, frequency = 5)],
                ),
            ),
            rules = [
                dict(id = 'H_LAC', conditions = [dict(finding_id = 'lactate', op = 'gte', value = 2.0)], derive_finding = 'high_lac', cf = 1.0),
                dict(id = 'H_CR', conditions = [dict(finding_id = 'serum_creatinine', op = 'gte', value = 2.0)], derive_finding = 'high_cr', cf = 1.0),
                dict(id = 'DX_STEMI', conditions = [dict(finding_id = 'st_elev'), dict(finding_id = 'ct_flap', op = 'absent')], target_hypothesis_id = 'stemi', cf = 0.95, conclude = True),
                dict(id = 'DX_SHOCK', conditions = [dict(finding_id = 'high_lac')], target_hypothesis_id = 'shock', cf = 0.95, conclude = True),
                dict(id = 'DX_AKI', conditions = [dict(finding_id = 'high_cr')], target_hypothesis_id = 'aki', cf = 0.95, conclude = True),
            ],
        ),
        reactive = dict(
            binds = [dict(name = 'ufh_bolus', op = 'linear', terms = [dict(var = 'weight_kg', coef = 60.0)])],
            rules = [
                dict(id = 'R_STEMI_UFH', salience = 20, conditions = [dict(key = 'hypothesis:stemi')], outputs = [dict(name = 'ufh', from_bind = 'ufh_bolus', unit = 'u')]),
                dict(id = 'R_SHOCK_PRESSOR', salience = 20, conditions = [dict(key = 'hypothesis:shock')], outputs = [dict(name = 'pressor', value = 'norepi')]),
                dict(id = 'R_ABX_ALERT', salience = 10, conditions = [dict(key = 'hypothesis:shock'), dict(key = 'abx_done', op = 'not_present')], alerts = ['give_abx']),
                dict(id = 'R_RENAL_ADJ', salience = 30, conditions = [dict(key = 'hypothesis:stemi'), dict(key = 'serum_creatinine', op = 'gte', value = 3.0)], alerts = ['renal_adjust']),
            ],
        ),
    )

    # 3a. extract_kb_contract excludes temporal assert_fact ('abx_done') from reactive_input_facts
    c = extract_kb_contract(bundle)
    assert 'abx_done' not in c.reactive_input_facts

    eng = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
        temporal = bundle['temporal'],
        calculators = dict(wells_criteria_pe = wells_criteria_pe),
    )

    # 3b. absent-premise confirming-rule blocker ('ct_flap') surfaces in next_questions
    probe_q = eng.hypotheses.infer(present = ['st_elev'])
    assert probe_q['next_questions'][0]['finding_id'] == 'ct_flap'

    # 3c. additive resolution ('revasc' while 'st_elev' stays in present) resolves cleanly with no cf:-1.0 hack,
    #     and newer series supersedes stale scalar lactate so shock resolves
    sess = eng.start_session(session_id = 'additive_res_and_series')
    r0 = sess.update(present = ['st_elev'], absent = ['ct_flap'], measurements = dict(lactate = 4.5))
    assert r0['active_diagnoses'] == ['shock', 'stemi']
    # missing reactive measurement 'weight_kg' is surfaced
    assert any(m['measurement_id'] == 'weight_kg' for m in r0['missing_reactive_measurements'])

    # step 1: additive resolution 'revasc' resolves stemi even while 'st_elev' remains in present
    #         newer series lactate [(6.0, 1.4)] supersedes stale scalar 4.5 -> shock resolves too
    r1 = sess.update(present = ['revasc'], series = dict(lactate = [dict(t = 6.0, value = 1.4)]))
    assert r1['active_diagnoses'] == [] and set(r1['resolved_diagnoses']) == {'shock', 'stemi'}
    assert r1['reactive']['outputs'] == {}
    # step 2: stays resolved on subsequent step while resolution criteria still hold
    r2 = sess.update(measurements = dict(weight_kg = 80.0))
    assert r2['active_diagnoses'] == [] and set(r2['resolved_diagnoses']) == {'shock', 'stemi'}

    # 3d. erroneous-evidence retraction invalidates supported diagnosis (no zombie persistence), while unrelated retraction preserves it
    sess_ret = eng.start_session(session_id = 'retract_vs_persist')
    sess_ret.update(present = ['st_elev'], absent = ['ct_flap'], measurements = dict(lactate = 4.2, weight_kg = 80.0))
    assert sess_ret.last_result['active_diagnoses'] == ['shock', 'stemi']
    # retracting lactate invalidates 'shock' only, keeping 'stemi' active
    r_ret = sess_ret.update(retract_measurements = ['lactate'])
    assert r_ret['active_diagnoses'] == ['stemi']
    assert r_ret['retracted_diagnoses'] == ['shock']
    assert 'pressor' not in r_ret['reactive']['outputs']
    assert r_ret['reactive']['outputs']['ufh']['value'] == pytest.approx(4800.0)

    # 3e. persist_diagnoses=False is strictly honored even when hypothesis has persist_until_resolved=True
    sess_nop = eng.start_session(session_id = 'no_persist', persist_diagnoses = False)
    sess_nop.update(measurements = dict(lactate = 4.0))
    assert sess_nop.last_result['active_diagnoses'] == ['shock']
    r_nop = sess_nop.update(measurements = dict(lactate = 1.5))
    assert r_nop['active_diagnoses'] == []

    # 3f. ConsultSession: zero double unit conversion on apply_live_update and restore(recompute=True),
    #     unit-normalized backward_chain, calc.* backward bridging, reactive recommended_measurements, & bit-exact snapshot parity
    case = PatientCase(
        case_id = 'consult_fixes',
        triage_note = 'STEMI with SI units + Wells calc.',
        initial_present = ['st_elev'],
        initial_absent = ['ct_flap'],
        initial_measurements = dict(serum_creatinine = 132.6),  # 1.5 mg/dL (< 2.0 aki, < 3.0 renal_adjust)
        hidden_measurements = dict(weight_kg = 176.37),         # 80 kg
        measurement_units = dict(serum_creatinine = 'umol/L', weight_kg = 'lb'),
        calculators = dict(wells_criteria_pe = dict(clinical_signs_dvt = True, alt_diagnosis_less_likely = True)),  # score 6.0 > 4.0
        backward_goals = ['w.step'],
        live_updates = [
            LiveUpdate(
                update_id = 'aki_si_update',
                description = 'Cr rises to 309.4 umol/L (3.5 mg/dL)',
                measurements = dict(serum_creatinine = 309.4),
                measurement_units = dict(serum_creatinine = 'umol/L'),
                expected_alerts = ['renal_adjust'],
                expected_active_diagnoses = ['aki', 'stemi'],
            ),
        ],
    )
    cs = ConsultSession(eng, case)
    obs0 = cs.assess()
    # calc.* bridged into backward_session automatically
    assert obs0['backward_interactive']['status'] == 'concluded'
    assert obs0['backward_interactive']['goal_findings']['w.step'][0]['value'] == 'ctpa'
    # reactive missing measurement 'weight_kg' recommended & scored guided=true
    assert any(m['measurement_id'] == 'weight_kg' for m in obs0['recommended_measurements'])
    _, _, guided_wt = cs.step(dict(action = 'order_measurement', measurement_id = 'weight_kg'))
    assert guided_wt
    # explain backward_chain uses normalized 1.5 mg/dL (NOT raw 132.6 umol/L -> aki not falsely satisfied)
    bc_obs, _, _ = cs.step(dict(action = 'explain', kind = 'backward_chain', target = 'aki'))
    assert 'high_cr' not in [d['finding_id'] for d in cs.last_state['hypotheses']['derived_findings']]
    assert 'aki' not in cs.last_state['active_diagnoses']
    # vacuous guided=true fixed: arbitrary unrecommended finding after assess() is guided=false
    _, _, guided_noise = cs.step(dict(action = 'query_finding', finding_id = 'revasc'))
    assert not guided_noise

    # live update with si cr 309.4 umol/L (3.5 mg/dL) -> next assess() must not double-convert to 0.0396 mg/dL
    cs.step(dict(action = 'apply_live_update'))
    assert cs.tms_checks[0]['passed']
    obs_after = cs.assess()
    assert cs.measurements['serum_creatinine'] == pytest.approx(3.5, abs = 1e-2)
    assert 'renal_adjust' in obs_after['reactive']['alerts']
    assert 'aki' in obs_after['active_diagnoses']

    # exact save/load snapshot parity (including alpha_stats) + recompute=true must not double-convert lb->kg
    c_path = tmp_path / 'consult_parity.json'
    snap_before = cs.snapshot()
    cs.save_state(c_path)
    eng2 = ExpertEngine(
        backward_kb = bundle['backward'],
        hypothesis_kb = bundle['hypotheses'],
        reactive_spec = bundle['reactive'],
        units = bundle['units'],
        temporal = bundle['temporal'],
        calculators = dict(wells_criteria_pe = wells_criteria_pe),
    )
    cs_exact = ConsultSession.load_state(eng2, case, c_path, strict = True, recompute = False)
    assert cs_exact.snapshot() == snap_before

    cs_recomp = ConsultSession.load_state(eng2, case, c_path, strict = True, recompute = True)
    obs_recomp = cs_recomp.assess()
    assert cs_recomp.measurements['weight_kg'] == pytest.approx(80.0, abs = 0.05)
    assert obs_recomp['reactive']['outputs']['ufh']['value'] == pytest.approx(4800.0, abs = 5.0)
    assert cs_recomp.measurements['serum_creatinine'] == pytest.approx(3.5, abs = 1e-2)
    assert 'renal_adjust' in obs_recomp['reactive']['alerts']

    # 3g. boolean finding & reactive_fact auto-bridging into backward parameters (prevents decoupled disposition on mimics/bleeding)
    eng_bool_bridge = ExpertEngine(
        backward_kb = dict(
            name = 'bool_bridge',
            contexts = [dict(name = 'patient', goals = []), dict(name = 'disp', goals = ['plan'])],
            parameters = [
                dict(context = 'patient', name = 'suspected_infection', kind = 'bool', ask_first = True),
                dict(context = 'patient', name = 'active_major_bleeding', kind = 'bool', ask_first = True),
                dict(context = 'disp', name = 'plan', kind = 'string', ask_first = False),
            ],
            rules = [
                dict(id = 'B_SEPSIS_ICU', cf = 0.95, premises = [dict(context = 'patient', param = 'suspected_infection', op = '==', value = True), dict(context = 'patient', param = 'active_major_bleeding', op = '==', value = False)], conclusions = [dict(context = 'disp', param = 'plan', value = 'sepsis_icu')]),
                dict(id = 'B_NON_SEPSIS', cf = 0.95, premises = [dict(context = 'patient', param = 'suspected_infection', op = '==', value = False)], conclusions = [dict(context = 'disp', param = 'plan', value = 'non_sepsis_eval')]),
                dict(id = 'B_BLEED', cf = 0.98, premises = [dict(context = 'patient', param = 'active_major_bleeding', op = '==', value = True)], conclusions = [dict(context = 'disp', param = 'plan', value = 'hemorrhage_control')]),
            ],
        ),
        hypothesis_kb = dict(findings = dict(suspected_infection = dict(name = 'Infection')), hypotheses = {}, rules = []),
        reactive_spec = dict(rules = []),
    )
    out_mimic = eng_bool_bridge.run(absent = ['suspected_infection'])
    assert out_mimic['backward']['goal_findings']['disp.plan'][0]['value'] == 'non_sepsis_eval'
    sess_bb = eng_bool_bridge.start_session()
    r_bb = sess_bb.update(present = ['suspected_infection'], reactive_facts = ['active_major_bleeding'])
    assert r_bb['backward']['goal_findings']['disp.plan'][0]['value'] == 'hemorrhage_control'

    # 4. Round-2/Sim-4 regressions:
    #    - ConsultSession.assess() must not resurrect resolved diagnosis via stale initial_measurements over newer series
    #    - nested any_of/all_of resolution_conditions (non-ECG emergency resolves on k < 5.5; ecg emergency requires ecg_changes_resolved)
    #    - backward_chain must not report explicitly absent findings as missing_inputs (and pre-assess sees initial_series)
    #    - missing_reactive_facts surfaces safety-gate flags (digoxin_toxicity_suspected)
    #    - extract_kb_contract omits askable: false backward params; subtree_min_cost respects exhausted askable param cost
    hk_bundle = dict(
        units = dict(potassium = dict(canonical = 'mEq/L', analyte = 'electrolyte')),
        temporal = [temporal_feature('k_latest', 'latest', series = 'potassium')],
        backward = dict(
            name = 'hk_back',
            optimize_premise_order = True,
            stop_on_concluded_goal = True,
            contexts = [dict(name = 'p', goals = []), dict(name = 'd', goals = ['plan'])],
            parameters = [
                dict(context = 'p', name = 'cheap_flag', kind = 'bool', cost = 1, ask_first = True),
                dict(context = 'p', name = 'internal_gate', kind = 'bool', cost = 1, ask_first = False, askable = False),
                dict(context = 'p', name = 'bridged_expensive', kind = 'bool', cost = 3, ask_first = False, askable = True),
                dict(context = 'd', name = 'plan', kind = 'string', ask_first = False),
            ],
            rules = [
                dict(id = 'B_BRIDGE', cf = 1.0, premises = [dict(context = 'p', param = 'internal_gate', op = '==', value = True)], conclusions = [dict(context = 'p', param = 'bridged_expensive', value = True)]),
                dict(id = 'B_GO', cf = 0.95, premises = [dict(context = 'p', param = 'cheap_flag', op = '==', value = True), dict(context = 'p', param = 'bridged_expensive', op = '==', value = True)], conclusions = [dict(context = 'd', param = 'plan', value = 'dialyze')]),
            ],
        ),
        hypotheses = dict(
            config = dict(require_rule_to_conclude = True),
            findings = dict(
                ecg_peaked_t = dict(name = 'Peaked T waves', import_level = 5, cost = 1),
                ecg_resolved = dict(name = 'ECG changes resolved', import_level = 3, cost = 1),
            ),
            hypotheses = dict(
                hk_emerg = dict(
                    name = 'Hyperkalemia Emergency',
                    critical = True,
                    persist_until_resolved = True,
                    supersedes = ['hk_mod'],
                    resolution_conditions = [
                        dict(finding_id = 'potassium', op = 'lt', value = 5.5),
                        dict(any_of = [
                            dict(finding_id = 'ecg_resolved', op = 'present'),
                            dict(finding_id = 'ecg_peaked_t', op = 'absent'),
                        ]),
                    ],
                    profile = [dict(finding_id = 'ecg_peaked_t', evoking = 5, frequency = 4)],
                ),
                hk_mod = dict(
                    name = 'Moderate Hyperkalemia',
                    critical = False,
                    persist_until_resolved = True,
                    resolution_conditions = [dict(finding_id = 'potassium', op = 'lt', value = 5.2)],
                    profile = [dict(finding_id = 'ecg_peaked_t', evoking = 1, frequency = 1)],
                ),
            ),
            rules = [
                dict(id = 'DX_K65', conditions = [dict(finding_id = 'potassium', op = 'gte', value = 6.5)], target_hypothesis_id = 'hk_emerg', cf = 0.95, conclude = True),
                dict(id = 'DX_K_ECG', conditions = [dict(finding_id = 'potassium', op = 'gte', value = 5.5), dict(finding_id = 'ecg_peaked_t', op = 'present')], target_hypothesis_id = 'hk_emerg', cf = 0.95, conclude = True),
                dict(id = 'DX_K_MOD', conditions = [dict(finding_id = 'potassium', op = 'gte', value = 5.5), dict(finding_id = 'potassium', op = 'lt', value = 6.5), dict(finding_id = 'ecg_peaked_t', op = 'absent')], target_hypothesis_id = 'hk_mod', cf = 0.95, conclude = True),
            ],
        ),
        reactive = dict(rules = [
            dict(id = 'R_CA_STD', salience = 30, conditions = [dict(key = 'hypothesis:hk_emerg'), dict(key = 'finding:ecg_peaked_t'), dict(key = 'digoxin_toxicity', op = 'not_present')], outputs = [dict(name = 'ca', value = 'fast_1g')]),
            dict(id = 'R_CA_DIG', salience = 55, conditions = [dict(key = 'hypothesis:hk_emerg'), dict(key = 'finding:ecg_peaked_t'), dict(key = 'digoxin_toxicity')], alerts = ['digoxin_slow_ca'], outputs = [dict(name = 'ca', value = 'slow_30min')]),
        ]),
    )
    hk_contract = extract_kb_contract(hk_bundle)
    assert 'p.internal_gate' not in hk_contract.backward_params
    assert audit_expert_kb(hk_bundle).ok

    eng_hk = ExpertEngine(
        backward_kb = hk_bundle['backward'],
        hypothesis_kb = hk_bundle['hypotheses'],
        reactive_spec = hk_bundle['reactive'],
        units = hk_bundle['units'],
        temporal = hk_bundle['temporal'],
    )
    # subtree_min_cost: asks cost=1 p.cheap_flag before cost=3 exhausted p.bridged_expensive
    bs_hk = eng_hk.backward.start_session(goals = ['d.plan'])
    assert bs_hk.next_question()['key'] == 'p.cheap_flag'

    # backward_chain does not list explicitly absent 'ecg_peaked_t' in missing_inputs
    bc_hk = eng_hk.hypotheses.backward_chain('hk_emerg', absent = ['ecg_peaked_t'], measurements = dict(potassium = 6.8))
    assert 'ecg_peaked_t' not in bc_hk['missing_inputs']

    # nested any_of resolution + supersedes:
    # - K=6.8 (no ecg) -> hk_emerg; drop to K=6.0 -> hk_emerg persists & supersedes hk_mod (NO collision)
    # - drop to K=4.8 -> hk_emerg resolves cleanly without ecg_resolved
    # - rebound to K=5.8 -> hk_mod activates cleanly on relapse, then escalates to hk_emerg at K=6.7 (superseding hk_mod)
    s_no_ecg = eng_hk.start_session()
    s_no_ecg.update(absent = ['ecg_peaked_t'], measurements = dict(potassium = 6.8))
    assert s_no_ecg.last_result['active_diagnoses'] == ['hk_emerg']
    r_mid = s_no_ecg.update(measurements = dict(potassium = 6.0))
    assert r_mid['active_diagnoses'] == ['hk_emerg'] and r_mid['persisted_diagnoses'] == ['hk_emerg']
    r_no_ecg = s_no_ecg.update(measurements = dict(potassium = 4.8))
    assert r_no_ecg['active_diagnoses'] == [] and r_no_ecg['resolved_diagnoses'] == ['hk_emerg']
    r_relapse = s_no_ecg.update(measurements = dict(potassium = 5.8))
    assert r_relapse['active_diagnoses'] == ['hk_mod']
    r_esc = s_no_ecg.update(measurements = dict(potassium = 6.7))
    assert r_esc['active_diagnoses'] == ['hk_emerg']

    # ConsultSession: initial_measurements + initial_series + live series resolution -> subsequent assess() must not resurrect hk_emerg
    hk_case = PatientCase(
        case_id = 'hk_no_resurrect',
        triage_note = 'K 6.7 with peaked T waves.',
        initial_present = ['ecg_peaked_t'],
        initial_measurements = dict(potassium = 6.7),
        initial_series = dict(potassium = [dict(t = 0.0, value = 6.7)]),
        live_updates = [
            LiveUpdate(
                update_id = 'post_hd',
                description = 'Post-HD K drops to 4.8 and ECG resolves',
                present = ['ecg_resolved'],
                series = dict(potassium = [dict(t = 5.0, value = 4.8)]),
                now = 5.0,
                expected_active_diagnoses = [],
                expected_outputs = dict(ca = None),
            ),
        ],
    )
    cs_hk = ConsultSession(eng_hk, hk_case)
    # pre-assess explain('backward_chain') sees initial_series potassium=6.7
    bc_pre, _, _ = cs_hk.step(dict(action = 'explain', kind = 'backward_chain', target = 'hk_emerg'))
    assert 'potassium' not in bc_pre['missing_inputs']

    obs_hk0 = cs_hk.assess()
    assert obs_hk0['active_diagnoses'] == ['hk_emerg']
    # safety-gate reactive fact 'digoxin_toxicity' surfaced automatically
    assert any(rf['fact_key'] == 'digoxin_toxicity' for rf in obs_hk0.get('recommended_reactive_facts', ()))

    cs_hk.step(dict(action = 'apply_live_update'))
    assert cs_hk.tms_checks[0]['passed']
    # calling assess() after series resolution must keep hk_emerg resolved (no stale scalar 6.7 resurrection)
    obs_hk_after = cs_hk.assess()
    assert obs_hk_after['active_diagnoses'] == []
    assert obs_hk_after['resolved_diagnoses'] == ['hk_emerg']
    assert obs_hk_after['reactive']['outputs'] == {}
