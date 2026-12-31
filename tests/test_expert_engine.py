import json
import re
import pytest

import torch
from torch import nn
from torch.nn import Module

from clinical_calculator_tooluse import (
    CLINICAL_CALCULATOR_FNS,
    CLINICAL_TOOL_REGISTRY,
    EXPERT_CALCULATOR_REGISTRY,
    EXPERT_SYSTEM_TOOL_REGISTRY,
    BackwardEngine,
    ExpertEngine,
    HypothesisEngine,
    ReactiveEngine,
    VerificationCase,
    acid_base_renal_expert,
    analyze_hypothesis_calibration,
    antimicrobial_expert,
    audit_expert_kb,
    build_acid_base_aki_kb,
    build_antimicrobial_kb,
    build_expert_dataset,
    build_icu_multiorgan_engine,
    cardiopulm_vte_expert,
    combine_cf,
    convert_clinical_unit,
    execute_tool_call,
    format_tool_call,
    load_expert_dataset,
    load_kb,
    load_verification_suite,
    parse_tool_call,
    save_expert_dataset,
    save_kb,
    save_verification_suite,
    temporal_feature,
    verify_expert_kb,
)
from clinical_calculator_tooluse.expert_clinical import CLINICAL_LABEL_ATTRS, build_acid_base_renal_kb
from clinical_calculator_tooluse.expert_engine import (
    backward_rule,
    causal_link,
    concl,
    cond,
    exists,
    finding,
    forward_rule,
    hypothesis,
    ncc,
    param,
    prem,
    profile_entry,
    reactive_cond,
    reactive_rule,
)
from clinical_calculator_tooluse.sgrpo import GRPOLoss, compute_grpo_advantages
from clinical_calculator_tooluse.tools import TOOL_RESP_OPEN, ToolCall, ToolRunTrace
from train_expert_grpo import (
    build_expert_dataset as build_multi_expert_dataset,
    build_expert_registry,
    compute_reward as compute_expert_reward,
    evaluate as evaluate_expert,
    evaluate_counterfactual as evaluate_expert_counterfactual,
    make_system_prompt,
    required_tokens,
)
from train_grpo import compute_active_logprobs, right_pad_trajectories

# mocks

class ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens = False):
        return [b + 2 for b in text.encode('utf-8')]

    def decode(self, ids, skip_special_tokens = True):
        return bytes(i - 2 for i in ids if i >= 2).decode('utf-8', errors = 'ignore')

class TinyLM(Module):
    def __init__(self, vocab = 260, dim = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask = None, use_cache = False):
        class Out: pass
        out = Out()
        out.logits = self.head(self.emb(input_ids))
        return out

class ScriptedExpertModel(Module):
    def __init__(self, tokenizer, examples, registry):
        super().__init__()
        self.tokenizer = tokenizer
        self.by_note = {ex.patient_note: ex for ex in examples}
        self.registry = registry

    def generate(self, input_ids, attention_mask = None, max_new_tokens = 1024, **kwargs):
        outs = []

        for row in input_ids:
            text = self.tokenizer.decode(row.tolist())

            if TOOL_RESP_OPEN in text:
                res = json.loads(re.search(r'<tool_response>\s*(\{.*?\})\s*</tool_response>', text, re.DOTALL).group(1))
                reply = 'Conclusion: ' + '; '.join(required_tokens(res)) + '.'
            else:
                ex = next(ex for note, ex in self.by_note.items() if note in text)
                reply = format_tool_call(ex.tool_name, ex.arguments, registry = self.registry)

            gen = (self.tokenizer.encode(reply) + [self.tokenizer.eos_token_id])[:max_new_tokens]
            outs.append(row.tolist() + gen)

        max_len = max(len(o) for o in outs)
        return torch.tensor([o + [0] * (max_len - len(o)) for o in outs], dtype = torch.long)

def run_session(session, answers):
    asked = []
    max_why = 0
    while not session.is_concluded:
        q = session.next_question()
        assert exists(q)
        asked.append(q['key'])
        max_why = max(max_why, len(session.why()))
        session.answer(q['key'], answers.get(q['key'], 'unknown'))
    return asked, max_why

# domain-agnostic engine test (distributed-service incident triage)

def test_general_domain_service_incident_triage():
    def error_budget_burn(errors: float, total: float) -> float:
        return 100. * errors / max(1., total)

    eng = ExpertEngine(
        calculators = dict(error_budget_burn = error_budget_burn),
        backward_kb = dict(
            name = 'service_mitigation',
            contexts = [dict(name = 'deploy', goals = []), dict(name = 'service', goals = ['action'])],
            parameters = [
                param('deploy', 'recent', 'bool', question = 'Was there a deploy in the last 30 min?'),
                param('service', 'canary_healthy', 'bool', question = 'Is the canary cluster healthy?'),
                param('service', 'action', ask_first = False),
            ],
            rules = [
                backward_rule('MIT_ROLLBACK', 0.95, [prem('deploy', 'recent', '==', True), prem('service', 'canary_healthy', '==', False)], [concl('service', 'action', 'rollback_release')]),
                backward_rule('MIT_FAILOVER', 0.90, [prem('deploy', 'recent', '==', False)], [concl('service', 'action', 'failover_region')]),
            ],
        ),
        hypothesis_kb = dict(
            name = 'service_incident_kb',
            findings = dict(
                db_deadlock = finding('DB lock waits', import_level = 5, cost = 2, implies = ['p99_spike']),
                p99_spike = finding('P99 latency > 2s', import_level = 4, cost = 1),
                traffic_surge = finding('Traffic surge', import_level = 3, cost = 1, predisposing = True),
                timeout_errors = finding('Upstream 504 timeouts', import_level = 5, cost = 1),
                retry_storm = finding('Client retry amplification', import_level = 4, cost = 1),
                cache_miss_storm = finding('Cache hit rate collapse', import_level = 5, cost = 2, requires = ['p99_spike']),
                pool_saturated = finding('Pool util >= 90%', import_level = 5, cost = 2, derived_only = True),
                burn_critical = finding('Error budget burn >= 5%', import_level = 5, cost = 2, derived_only = True),
            ),
            computed_metrics = [
                dict(id = 'pool_util', kind = 'ratio', numerator = 'active_conns', denominator = 'max_conns'),
            ],
            hypotheses = dict(
                db_pool_exhaustion = hypothesis(
                    'Database Connection Pool Exhaustion',
                    [profile_entry('pool_saturated', 5, 5), profile_entry('db_deadlock', 5, 5), profile_entry('p99_spike', 3, 5)],
                    critical = True,
                    links = [causal_link('cascade_timeout', 'causes', 20.)],
                ),
                cascade_timeout = hypothesis(
                    'Upstream Cascade Timeout',
                    [profile_entry('timeout_errors', 5, 5), profile_entry('retry_storm', 4, 5), profile_entry('burn_critical', 4, 5)],
                    critical = True,
                ),
                cache_stampede = hypothesis(
                    'Cache Stampede',
                    [profile_entry('cache_miss_storm', 5, 5), profile_entry('p99_spike', 3, 5)],
                ),
            ),
            rules = [
                forward_rule('R_POOL', [cond('pool_util', 'gte', 0.9)], derive = 'pool_saturated'),
                forward_rule('R_BURN', [cond('calc_error_budget_burn_score', 'gte', 5.)], derive = 'burn_critical'),
                forward_rule('H_DB', [cond('pool_saturated'), cond('db_deadlock')], target = 'db_pool_exhaustion', cf = 0.94),
                forward_rule('H_TMO', [cond('timeout_errors'), cond('burn_critical')], target = 'cascade_timeout', cf = 0.90),
            ],
        ),
        reactive_spec = dict(
            binds = [dict(name = 'shed_pct', op = 'linear', terms = [dict(var = 'load_factor', coef = 25.)])],
            rules = [
                reactive_rule('ACT_NCC', salience = 20, conditions = [reactive_cond('hypothesis:db_pool_exhaustion'), ncc('read_replica_promoted', 'traffic_shed_enabled')], alerts = ['mitigation_incomplete']),
                reactive_rule('ACT_SHED', salience = 15, conditions = [reactive_cond('hypothesis:db_pool_exhaustion'), reactive_cond('manual_freeze', 'not_present')], outputs = [dict(name = 'shed_traffic', from_bind = 'shed_pct', unit = '%')]),
                reactive_rule('ACT_FREEZE', salience = 25, conditions = [reactive_cond('manual_freeze')], alerts = ['manual_freeze_active']),
            ],
        ),
    )

    out = eng.run(
        calculators = dict(error_budget_burn = dict(errors = 120, total = 1000)),
        backward_facts = {'deploy.recent': True, 'service.canary_healthy': False},
        present = ['db_deadlock', 'timeout_errors', 'retry_storm', 'traffic_surge'],
        measurements = dict(active_conns = 192., max_conns = 200., load_factor = 1.6),
        reactive_facts = ['read_replica_promoted'],
    )
    assert out['calculators']['error_budget_burn']['score'] == pytest.approx(12.)
    assert out['backward']['goal_findings']['service.action'][0]['value'] == 'rollback_release'
    assert 'p99_spike' in {f['finding_id'] for f in out['hypotheses']['derived_findings']}
    concl_hyps = {h['hypothesis_id']: h for h in out['hypotheses']['concluded_hypotheses']}
    assert set(concl_hyps) == {'db_pool_exhaustion', 'cascade_timeout'}
    assert concl_hyps['cascade_timeout']['round'] == 1 and concl_hyps['db_pool_exhaustion']['causal_bonus'] == pytest.approx(10.)
    assert out['reactive']['alerts'] == ['mitigation_incomplete']
    assert out['reactive']['outputs']['shed_traffic']['value'] == pytest.approx(40.)

    s1 = eng.reactive.assert_fact('traffic_shed_enabled')
    assert s1['alerts'] == []

    s2 = eng.reactive.assert_fact('manual_freeze')
    assert s2['alerts'] == ['manual_freeze_active'] and 'shed_traffic' not in s2['outputs']

    s3 = eng.reactive.retract_fact('manual_freeze')
    assert s3['alerts'] == [] and s3['outputs']['shed_traffic']['value'] == pytest.approx(40.)

    sess = eng.backward.start_session(goals = ['service.action'])
    asked, max_why = run_session(sess, {'deploy.recent': True, 'service.canary_healthy': False})
    assert asked == ['deploy.recent', 'service.canary_healthy'] and max_why >= 1
    assert 'MIT_ROLLBACK' in sess.explain_how('service.action')

# backward chaining

def test_backward_cf_conflicts_and_mid_session_correction():
    assert combine_cf(0.7, 0.6) == pytest.approx(0.88)
    assert combine_cf(-0.5, -0.4) == pytest.approx(-0.7)
    assert combine_cf(0.8, -0.6) == pytest.approx(0.5)
    assert combine_cf(1., -1.) == pytest.approx(0.)

    conflict_kb = dict(
        name = 'cf_conflict',
        contexts = [dict(name = 'org', goals = ['id']), dict(name = 'tx', goals = ['drug'])],
        parameters = [
            param('org', 'rapid_ag', 'bool'),
            param('org', 'pcr_neg', 'bool'),
            param('org', 'culture_neg', 'bool'),
            param('org', 'id', ask_first = False),
            param('tx', 'drug', ask_first = False),
        ],
        rules = [
            backward_rule('C1', 0.80, [prem('org', 'rapid_ag', '==', True)], [concl('org', 'id', 'strep_pneumo')]),
            backward_rule('C2', -0.60, [prem('org', 'pcr_neg', '==', True)], [concl('org', 'id', 'strep_pneumo')]),
            backward_rule('C3', -0.85, [prem('org', 'culture_neg', '==', True)], [concl('org', 'id', 'strep_pneumo')]),
            backward_rule('C4', 1., [prem('org', 'id', '==', 'strep_pneumo')], [concl('tx', 'drug', 'ceftriaxone')]),
        ],
    )
    eng = BackwardEngine(conflict_kb)

    r_pos = eng.consult({'org.rapid_ag': True, 'org.pcr_neg': True, 'org.culture_neg': False}, goals = ['org.id', 'tx.drug'])
    assert r_pos['goal_findings']['org.id'][0]['cf'] == pytest.approx(0.5, abs = 1e-4)
    assert r_pos['goal_findings']['tx.drug'][0] == dict(value = 'ceftriaxone', cf = pytest.approx(0.5, abs = 1e-4))

    r_neg = eng.consult({'org.rapid_ag': True, 'org.pcr_neg': True, 'org.culture_neg': True}, goals = ['org.id', 'tx.drug'])
    assert r_neg['goal_findings']['org.id'][0]['cf'] == pytest.approx(-0.7, abs = 1e-4)
    assert r_neg['goal_findings']['tx.drug'] == []

    # mid-session correction
    abx = BackwardEngine(build_antimicrobial_kb())
    sess = abx.start_session(
        initial_facts = {
            'patient.age': 72, 'patient.immunosuppressed': True, 'patient.icu_stay': True,
            'culture.source': 'ventilator_pneumonia', 'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
        },
        goals = ['organism.identity', 'therapy.regimen'],
    )
    assert sess.next_question()['key'] == 'patient.penicillin_allergy'
    sess.answer('patient.penicillin_allergy', False)
    assert sess.findings()['therapy.regimen'][0]['value'] == 'piperacillin_tazobactam'

    sess.answer('patient.penicillin_allergy', True)
    assert sess.findings()['therapy.regimen'][0]['value'] == 'aztreonam'

def test_backward_backtracking_early_rejection_and_why_how():
    abx = BackwardEngine(build_antimicrobial_kb())

    # early rejection
    s_pos = abx.start_session(goals = ['organism.identity', 'therapy.regimen'])
    asked_pos, why_pos = run_session(s_pos, {
        'organism.gram': 'pos', 'organism.morphology': 'coccus', 'organism.growth_conformation': 'clumps',
        'culture.source': 'line_associated', 'patient.vancomycin_allergy': True,
    })
    assert why_pos >= 1 and {'organism.aerobicity', 'patient.penicillin_allergy', 'patient.metronidazole_contraindicated'}.isdisjoint(asked_pos)
    assert s_pos.findings()['organism.identity'][0] == dict(value = 'staphylococcus', cf = pytest.approx(0.88, abs = 1e-4))
    assert s_pos.findings()['therapy.regimen'][0]['value'] == 'daptomycin'

    # dead-end backtracking
    s_uro = abx.start_session(goals = ['organism.identity', 'therapy.regimen'])
    uro_ans = {
        'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
        'patient.age': 40, 'patient.immunosuppressed': False, 'patient.icu_stay': False,
        'culture.source': 'urinary', 'patient.penicillin_allergy': True,
    }
    asked_uro = []
    saw_why = False
    while not s_uro.is_concluded:
        q = s_uro.next_question()
        asked_uro.append(q['key'])
        if q['key'] == 'patient.age':
            txt = s_uro.explain_why()
            assert 'ABX-010_host_age' in txt and 'ABX-075_pseudo_host' in txt
            saw_why = True
        s_uro.answer(q['key'], uro_ans[q['key']])

    assert saw_why and 'patient.compromised_host' not in asked_uro and len(asked_uro) == len(set(asked_uro))
    assert s_uro.findings()['organism.identity'][0] == dict(value = 'enterobacteriaceae', cf = pytest.approx(0.86, abs = 1e-4))
    assert s_uro.findings()['therapy.regimen'][0]['value'] == 'aztreonam'
    assert 'ABX-110_tx_entero_aztreonam' in s_uro.explain_how('therapy.regimen')

    # unknown answer & pruned how
    s_unk = abx.start_session(goals = ['therapy.regimen'])
    asked_unk, _ = run_session(s_unk, {
        'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
        'patient.age': 'unknown', 'patient.immunosuppressed': 'unknown',
        'patient.icu_stay': True, 'culture.source': 'ventilator_pneumonia', 'patient.penicillin_allergy': False,
    })
    assert 'patient.compromised_host' not in asked_unk
    assert s_unk.findings()['therapy.regimen'][0] == dict(value = 'piperacillin_tazobactam', cf = pytest.approx(0.78, abs = 1e-4))

    s_prune = abx.start_session(initial_facts = {'patient.age': 72, 'patient.immunosuppressed': False}, goals = ['patient.compromised_host', 'therapy.regimen'])
    run_session(s_prune, {'organism.gram': 'pos', 'organism.morphology': 'coccus', 'organism.growth_conformation': 'chains', 'culture.source': 'community_pneumonia', 'patient.penicillin_allergy': False})
    assert 'ABX-010_host_age' in {h['rule_id'] for h in s_prune.how()}
    assert {h['rule_id'] for h in s_prune.how('therapy.regimen')} == {'ABX-080_strep_chains_pairs', 'ABX-081_strep_pulm_meningeal', 'ABX-107_tx_strep_ceftriaxone'}

def test_backward_multihop_multi_organ_icu_case():
    # 10+ hop icu vap scenario
    contexts = ('patient', 'labs', 'vitals', 'culture', 'organism', 'host', 'resistance', 'severity', 'toxicity', 'therapy', 'protocol')
    kb = dict(
        name = 'multi_organ_icu_10hop',
        contexts = [dict(name = c, goals = ['icu_order_set'] if c == 'protocol' else []) for c in contexts],
        parameters = [
            param('patient', 'age', 'int'), param('patient', 'neutropenic', 'bool'),
            param('patient', 'cirrhosis', 'bool'), param('patient', 'icu_stay', 'bool'),
            param('patient', 'prior_carbapenem', 'bool'), param('patient', 'severe_betalactam_allergy', 'bool'),
            param('labs', 'bilirubin', 'float'), param('labs', 'egfr', 'float'),
            param('labs', 'oliguria', 'bool'), param('labs', 'lactate', 'float'), param('labs', 'qtc_ms', 'int'),
            param('vitals', 'map', 'float'), param('culture', 'source'), param('culture', 'beta_lactamase_pos', 'bool'),
            param('organism', 'gram'), param('organism', 'morphology'), param('organism', 'aerobicity'),
            *(param(c, p, k, ask_first = False) for c, p, k in (
                ('host', 'compromised', 'bool'), ('host', 'hepatic_reserve', 'string'), ('host', 'renal_reserve', 'string'),
                ('host', 'multi_organ_risk', 'string'), ('organism', 'mdr_risk', 'bool'), ('organism', 'identity', 'string'),
                ('resistance', 'profile', 'string'), ('severity', 'syndrome', 'string'), ('toxicity', 'avoid_nephrotoxins', 'bool'),
                ('toxicity', 'avoid_fluoroquinolone', 'bool'), ('toxicity', 'drug_constraints', 'string'),
                ('therapy', 'primary_agent', 'string'), ('protocol', 'icu_order_set', 'string'),
            )),
        ],
        rules = [
            backward_rule('M01a', 0.65, [prem('patient', 'age', '>=', 65)], [concl('host', 'compromised', True)]),
            backward_rule('M01b', 0.85, [prem('patient', 'neutropenic', '==', True)], [concl('host', 'compromised', True)]),
            backward_rule('M02', 0.95, [prem('patient', 'cirrhosis', '==', True), prem('labs', 'bilirubin', '>=', 3.)], [concl('host', 'hepatic_reserve', 'decompensated')]),
            backward_rule('M03', 0.95, [prem('labs', 'egfr', '<', 30.), prem('labs', 'oliguria', '==', True)], [concl('host', 'renal_reserve', 'severe_aki_ckd')]),
            backward_rule('M04', 0.96, [prem('host', 'compromised', '==', True), prem('host', 'hepatic_reserve', '==', 'decompensated'), prem('host', 'renal_reserve', '==', 'severe_aki_ckd')], [concl('host', 'multi_organ_risk', 'critical')]),
            backward_rule('M05a', 0.80, [prem('patient', 'icu_stay', '==', True), prem('patient', 'prior_carbapenem', '==', True)], [concl('organism', 'mdr_risk', True)]),
            backward_rule('M05b', 0.70, [prem('culture', 'source', '==', 'ventilator_pneumonia'), prem('host', 'compromised', '==', True)], [concl('organism', 'mdr_risk', True)]),
            backward_rule('M06', 0.98, [prem('host', 'multi_organ_risk', '==', 'critical'), prem('labs', 'lactate', '>=', 4.), prem('vitals', 'map', '<', 65.)], [concl('severity', 'syndrome', 'refractory_septic_shock')]),
            backward_rule('M07a', 0.85, [prem('organism', 'gram', '==', 'neg'), prem('organism', 'morphology', '==', 'rod'), prem('organism', 'aerobicity', '==', 'aerobic'), prem('organism', 'mdr_risk', '==', True)], [concl('organism', 'identity', 'mdr_pseudomonas')]),
            backward_rule('M07b', 0.78, [prem('severity', 'syndrome', '==', 'refractory_septic_shock'), prem('culture', 'source', '==', 'ventilator_pneumonia'), prem('organism', 'gram', '==', 'neg')], [concl('organism', 'identity', 'mdr_pseudomonas')]),
            backward_rule('M08', 0.96, [prem('organism', 'identity', '==', 'mdr_pseudomonas'), prem('culture', 'beta_lactamase_pos', '==', True)], [concl('resistance', 'profile', 'carbapenem_resistant')]),
            backward_rule('M09', 0.98, [prem('host', 'renal_reserve', '==', 'severe_aki_ckd'), prem('resistance', 'profile', '==', 'carbapenem_resistant')], [concl('toxicity', 'avoid_nephrotoxins', True)]),
            backward_rule('M10', 0.98, [prem('toxicity', 'avoid_nephrotoxins', '==', True), prem('labs', 'qtc_ms', '>=', 500), prem('host', 'hepatic_reserve', '==', 'decompensated')], [concl('toxicity', 'avoid_fluoroquinolone', True)]),
            backward_rule('M11', 0.98, [prem('toxicity', 'avoid_nephrotoxins', '==', True), prem('toxicity', 'avoid_fluoroquinolone', '==', True)], [concl('toxicity', 'drug_constraints', 'narrow_salvage_only')]),
            backward_rule('M12a', 0.98, [prem('toxicity', 'drug_constraints', '==', 'narrow_salvage_only'), prem('resistance', 'profile', '==', 'carbapenem_resistant'), prem('patient', 'severe_betalactam_allergy', '==', True)], [concl('therapy', 'primary_agent', 'aztreonam_avibactam_salvage')]),
            backward_rule('M12b', 0.98, [prem('toxicity', 'drug_constraints', '==', 'narrow_salvage_only'), prem('resistance', 'profile', '==', 'carbapenem_resistant'), prem('patient', 'severe_betalactam_allergy', '==', False)], [concl('therapy', 'primary_agent', 'ceftolozane_tazobactam_extended')]),
            backward_rule('M13a', 0.99, [prem('therapy', 'primary_agent', '==', 'aztreonam_avibactam_salvage'), prem('severity', 'syndrome', '==', 'refractory_septic_shock')], [concl('protocol', 'icu_order_set', 'crrt_aztreonam_avibactam')]),
            backward_rule('M13b', 0.99, [prem('therapy', 'primary_agent', '==', 'ceftolozane_tazobactam_extended'), prem('severity', 'syndrome', '==', 'refractory_septic_shock')], [concl('protocol', 'icu_order_set', 'crrt_ceftolozane_tazo')]),
        ],
    )
    facts = {
        'patient.age': 71, 'patient.neutropenic': True, 'patient.cirrhosis': True,
        'patient.icu_stay': True, 'patient.prior_carbapenem': True, 'patient.severe_betalactam_allergy': True,
        'labs.bilirubin': 5.4, 'labs.egfr': 18., 'labs.oliguria': True, 'labs.lactate': 5.2, 'labs.qtc_ms': 528,
        'vitals.map': 56., 'culture.source': 'ventilator_pneumonia', 'culture.beta_lactamase_pos': True,
        'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
    }
    eng = BackwardEngine(kb)
    sess = eng.start_session(goals = ['protocol.icu_order_set'])
    asked, max_why = run_session(sess, facts)

    assert len(asked) == len(facts) and max_why >= 9
    assert sess.last_result['max_hop'] >= 10 and sess.last_result['rules_fired'] >= 15
    assert sess.findings()['protocol.icu_order_set'][0]['value'] == 'crrt_aztreonam_avibactam'
    assert sess.last_result['known_values']['host.compromised'][0]['cf'] == pytest.approx(combine_cf(0.65, 0.85), abs = 1e-4)

    flipped = eng.consult({**facts, 'patient.severe_betalactam_allergy': False}, goals = ['protocol.icu_order_set'])
    assert flipped['goal_findings']['protocol.icu_order_set'][0]['value'] == 'crrt_ceftolozane_tazo'

# hypothesis scoring

def test_hypothesis_bitset_partial_cf_pivot_and_backward_chain():
    eng = HypothesisEngine(build_acid_base_aki_kb())
    stats = eng.stats()
    assert stats['num_findings'] >= 19 and stats['num_hypotheses'] == 4 and stats['bitset_words'] >= 1

    # backward chain
    bc = eng.backward_chain('diabetic_ketoacidosis', present = ['polyuria_polydipsia', 'serum_ketones_positive'], measurements = dict(serum_glucose = 430.))
    assert {'serum_sodium', 'serum_chloride', 'serum_bicarbonate'} <= set(bc['missing_inputs'])

    # comorbid dka + aki
    res = eng.infer(
        present = ['polyuria_polydipsia', 'kussmaul_respirations', 'serum_ketones_positive', 'oliguria', 'orthostatic_hypotension'],
        absent = ['muddy_brown_casts'],
        measurements = dict(serum_sodium = 128., serum_chloride = 92., serum_bicarbonate = 10., serum_glucose = 460., serum_creatinine = 2.6, calc_fena_score = 0.11, heart_rate = 112., resp_rate = 26., systolic_bp = 105., diastolic_bp = 68.),
    )
    assert res['computed_metrics']['anion_gap'] == pytest.approx(26.)
    assert {'high_anion_gap_metabolic_acidosis', 'sirs_present', 'prerenal_fena'} <= {f['finding_id'] for f in res['derived_findings']}
    concluded = {h['hypothesis_id']: h for h in res['concluded_hypotheses']}
    assert concluded['diabetic_ketoacidosis']['round'] == 1 and concluded['prerenal_aki']['round'] == 2
    assert concluded['prerenal_aki']['causal_bonus'] == pytest.approx(15.)

    # partial cfs + unknown findings
    unc = eng.infer(
        present = ['polyuria_polydipsia', 'bogus_typo_finding'],
        present_cfs = dict(serum_ketones_positive = 0.55, kussmaul_respirations = 0.40),
        measurements = dict(serum_sodium = 132., serum_chloride = 94., serum_bicarbonate = 12., serum_glucose = 410.),
    )
    assert unc['unknown_findings'] == ['bogus_typo_finding']
    assert unc['concluded_hypotheses'][0]['rule_cf'] == pytest.approx(0.55 * 0.92, abs = 1e-3)

    # discriminate -> pivot
    abr = HypothesisEngine(build_acid_base_renal_kb())
    d1 = abr.infer(measurements = dict(calc_anion_gap_score = 24., bicarbonate = 12.))
    assert d1['questioning_mode'] == 'DISCRIMINATE' and d1['next_questions'][0]['finding_id'] == 'serum_ketones_positive'

    d2 = abr.infer(present = ['hypotension'], absent = ['serum_ketones_positive'], measurements = dict(calc_anion_gap_score = 24., bicarbonate = 12., glucose = 260., lactate = 5.8))
    assert [c['hypothesis_id'] for c in d2['concluded_hypotheses']] == ['lactic_acidosis']
    assert d2['active_hypotheses'][0]['total_score'] < 0.

    bc_la = abr.backward_chain('lactic_acidosis', measurements = dict(bicarbonate = 12.))
    assert len([sg['goal'] for sg in bc_la['subgoals']]) == len({sg['goal'] for sg in bc_la['subgoals']})
    assert any(sg['goal'] == 'serum_ketones_positive' and sg['goal_kind'] == 'exclusion' and sg['via_rule'] == 'ABR-021_lactic' for sg in bc_la['subgoals'])
    assert 'via ABR-021_lactic' in abr.explain_backward_chain(bc_la)

def test_hypothesis_rule_out_mimics_and_cost_tiers():
    kb = dict(
        name = 'chest_pain_mimics',
        findings = dict(
            chest_pain = finding(import_level = 4, cost = 1), dyspnea = finding(import_level = 3, cost = 1),
            tachycardia = finding(import_level = 2, cost = 1), tearing_back_pain = finding(import_level = 5, cost = 1),
            pleuritic_pain = finding(import_level = 3, cost = 1), positional_relief = finding(import_level = 4, cost = 1),
            fever_cough = finding(import_level = 4, cost = 1), arm_bp_diff = finding(import_level = 5, cost = 2),
            widened_mediastinum = finding(import_level = 5, cost = 3), st_elev_trop = finding(import_level = 5, cost = 3),
            ctpa_defect = finding(import_level = 5, cost = 4),
        ),
        hypotheses = dict(
            aortic_dissection = hypothesis('Aortic Dissection', [profile_entry('chest_pain', 3, 5), profile_entry('dyspnea', 1, 3), profile_entry('tachycardia', 1, 4), profile_entry('tearing_back_pain', 5, 5), profile_entry('arm_bp_diff', 5, 4), profile_entry('widened_mediastinum', 5, 4)], critical = True),
            acs = hypothesis('ACS', [profile_entry('chest_pain', 3, 5), profile_entry('dyspnea', 2, 4), profile_entry('tachycardia', 1, 3), profile_entry('st_elev_trop', 5, 5)], critical = True),
            pe = hypothesis('PE', [profile_entry('chest_pain', 2, 4), profile_entry('dyspnea', 3, 5), profile_entry('tachycardia', 2, 4), profile_entry('pleuritic_pain', 3, 4), profile_entry('ctpa_defect', 5, 5)], critical = True),
            pericarditis = hypothesis('Pericarditis', [profile_entry('chest_pain', 3, 5), profile_entry('dyspnea', 1, 3), profile_entry('tachycardia', 1, 3), profile_entry('pleuritic_pain', 3, 4), profile_entry('positional_relief', 5, 4)]),
            pneumonia = hypothesis('Pneumonia', [profile_entry('chest_pain', 1, 3), profile_entry('dyspnea', 3, 4), profile_entry('tachycardia', 2, 4), profile_entry('fever_cough', 5, 5)]),
        ),
        rules = [forward_rule('AD', [cond('tearing_back_pain'), cond('arm_bp_diff'), cond('widened_mediastinum')], target = 'aortic_dissection', cf = 0.95)],
    )
    eng = HypothesisEngine(kb)

    t1 = eng.infer(present = ['chest_pain', 'dyspnea', 'tachycardia'], max_cost = 1)
    assert t1['questioning_mode'] == 'RULE_OUT' and len(t1['active_hypotheses']) == 5
    assert all(q['cost'] <= 1 for q in t1['next_questions'])

    t2 = eng.infer(
        present = ['chest_pain', 'dyspnea', 'tachycardia', 'tearing_back_pain', 'arm_bp_diff', 'widened_mediastinum'],
        absent = ['positional_relief', 'fever_cough', 'pleuritic_pain', 'st_elev_trop'],
        max_cost = 3,
    )
    assert [c['hypothesis_id'] for c in t2['concluded_hypotheses']] == ['aortic_dissection']
    assert t2['concluded_hypotheses'][0]['rule_cf'] == pytest.approx(0.95)

def test_hypothesis_12hop_multiorgan_and_tms_cascade():
    # 12-hop metrics + rules + tms
    raw_f = {k: finding(import_level = imp, cost = c) for k, imp, c in (
        ('suspected_infection', 4, 1), ('serum_ketones_positive', 5, 3), ('polyuria_polydipsia', 3, 1),
        ('d_dimer_elevated', 4, 3), ('ascites', 5, 2), ('jaundice', 4, 2), ('asterixis', 5, 2), ('oliguria', 3, 1), ('orthostatic_hypotension', 4, 2),
    )}
    der_f = {k: finding(import_level = 5, cost = 3, derived_only = True) for k in (
        'fever', 'tachycardia', 'tachypnea', 'leukocytosis', 'hypotension', 'elevated_shock_index', 'hyperglycemia',
        'hyperlactatemia', 'thrombocytopenia', 'coagulopathy_inr', 'elevated_creatinine', 'prerenal_fena', 'high_anion_gap',
        'sirs_present', 'sepsis_syndrome', 'mixed_hagma_delta', 'septic_shock_state', 'tissue_hypoperfusion',
        'splanchnic_renal_ischemia', 'acute_nephropathy_cascade', 'endothelial_microangiopathy', 'overt_septic_dic', 'multi_organ_dysfunction',
    )}
    kb = dict(
        name = 'multi_organ_12hop',
        findings = {**raw_f, **der_f},
        computed_metrics = [
            dict(id = 'delta_ratio', kind = 'ratio', numerator = 'delta_gap', denominator = 'bicarb_deficit'),
            dict(id = 'delta_gap', kind = 'linear', offset = -12., terms = [dict(var = 'anion_gap', coef = 1.)]),
            dict(id = 'bicarb_deficit', kind = 'linear', offset = 24., terms = [dict(var = 'serum_bicarbonate', coef = -1.)]),
            dict(id = 'anion_gap', kind = 'linear', terms = [dict(var = 'serum_sodium', coef = 1.), dict(var = 'serum_chloride', coef = -1.), dict(var = 'serum_bicarbonate', coef = -1.)]),
            dict(id = 'map_mmhg', kind = 'linear', terms = [dict(var = 'systolic_bp', coef = 1. / 3.), dict(var = 'diastolic_bp', coef = 2. / 3.)]),
            dict(id = 'shock_index', kind = 'ratio', numerator = 'heart_rate', denominator = 'systolic_bp'),
        ],
        hypotheses = dict(
            sepsis_mods_dic = hypothesis('Sepsis MODS/DIC', [profile_entry(k, 4, 5) for k in ('multi_organ_dysfunction', 'overt_septic_dic', 'septic_shock_state', 'tissue_hypoperfusion', 'endothelial_microangiopathy', 'sepsis_syndrome', 'sirs_present', 'suspected_infection', 'd_dimer_elevated', 'thrombocytopenia', 'coagulopathy_inr', 'hyperlactatemia', 'hypotension', 'elevated_shock_index', 'fever', 'tachycardia', 'tachypnea', 'leukocytosis')], links = [causal_link('prerenal_aki', 'causes', 20.)]),
            dka = hypothesis('DKA', [profile_entry(k, 5, 5) for k in ('serum_ketones_positive', 'hyperglycemia', 'high_anion_gap', 'mixed_hagma_delta', 'polyuria_polydipsia')], links = [causal_link('prerenal_aki', 'predisposes', 15.)]),
            prerenal_aki = hypothesis('Prerenal AKI', [profile_entry(k, 4, 5) for k in ('acute_nephropathy_cascade', 'splanchnic_renal_ischemia', 'prerenal_fena', 'elevated_creatinine', 'oliguria', 'orthostatic_hypotension')]),
            cirrhosis = hypothesis('Decompensated Cirrhosis', [profile_entry(k, 5, 5) for k in ('ascites', 'jaundice', 'asterixis')], links = [causal_link('sepsis_mods_dic', 'predisposes', 12.)]),
        ),
        rules = [
            forward_rule('I12', [cond('multi_organ_dysfunction'), cond('septic_shock_state')], target = 'sepsis_mods_dic', cf = 0.95),
            forward_rule('I11', [cond('overt_septic_dic'), cond('acute_nephropathy_cascade')], derive = 'multi_organ_dysfunction', cf = 0.98),
            forward_rule('I10', [cond('endothelial_microangiopathy'), cond('d_dimer_elevated')], derive = 'overt_septic_dic', cf = 0.98),
            forward_rule('I09', [cond('acute_nephropathy_cascade'), cond('thrombocytopenia'), cond('coagulopathy_inr')], derive = 'endothelial_microangiopathy', cf = 0.98),
            forward_rule('I08', [cond('splanchnic_renal_ischemia'), cond('elevated_creatinine'), cond('prerenal_fena')], derive = 'acute_nephropathy_cascade', cf = 0.98),
            forward_rule('I07', [cond('tissue_hypoperfusion'), cond('elevated_shock_index')], derive = 'splanchnic_renal_ischemia', cf = 0.98),
            forward_rule('I06', [cond('septic_shock_state'), cond('mixed_hagma_delta')], derive = 'tissue_hypoperfusion', cf = 0.98),
            forward_rule('I05', [cond('sepsis_syndrome'), cond('hypotension'), cond('hyperlactatemia')], derive = 'septic_shock_state', cf = 0.98),
            forward_rule('I04', [cond('delta_ratio', 'gt', 0.8), cond('high_anion_gap')], derive = 'mixed_hagma_delta', cf = 0.98),
            forward_rule('I03', [cond('sirs_present'), cond('suspected_infection')], derive = 'sepsis_syndrome', cf = 0.98),
            forward_rule('I02_sirs', [cond('fever'), cond('tachycardia'), cond('tachypnea'), cond('leukocytosis')], min_match = 2, derive = 'sirs_present', cf = 0.95),
            forward_rule('I02_ag', [cond('anion_gap', 'gt', 12.)], derive = 'high_anion_gap'),
            forward_rule('I_dka', [cond('hyperglycemia'), cond('high_anion_gap'), cond('serum_ketones_positive')], target = 'dka', cf = 0.92),
            forward_rule('I_cirr', [cond('ascites'), cond('jaundice'), cond('asterixis')], target = 'cirrhosis', cf = 0.90),
            forward_rule('I01_f', [cond('temperature_c', 'gt', 38.)], derive = 'fever'),
            forward_rule('I01_hr', [cond('heart_rate', 'gt', 90.)], derive = 'tachycardia'),
            forward_rule('I01_rr', [cond('resp_rate', 'gt', 20.)], derive = 'tachypnea'),
            forward_rule('I01_wbc', [cond('wbc_k', 'gt', 12.)], derive = 'leukocytosis'),
            forward_rule('I01_map', [cond('map_mmhg', 'lt', 65.)], derive = 'hypotension'),
            forward_rule('I01_si', [cond('shock_index', 'gte', 1.)], derive = 'elevated_shock_index'),
            forward_rule('I01_glu', [cond('serum_glucose', 'gte', 250.)], derive = 'hyperglycemia'),
            forward_rule('I01_lac', [cond('lactate', 'gte', 2.)], derive = 'hyperlactatemia'),
            forward_rule('I01_plt', [cond('platelets_k', 'lt', 100.)], derive = 'thrombocytopenia'),
            forward_rule('I01_inr', [cond('inr', 'gte', 1.8)], derive = 'coagulopathy_inr'),
            forward_rule('I01_cr', [cond('serum_creatinine', 'gte', 1.5)], derive = 'elevated_creatinine'),
            forward_rule('I01_fe', [cond('calc_fena_score', 'lt', 1.)], derive = 'prerenal_fena'),
        ],
    )
    present = list(raw_f)
    meas = dict(
        serum_sodium = 132., serum_chloride = 90., serum_bicarbonate = 10., serum_glucose = 480.,
        lactate = 5.6, serum_creatinine = 2.9, calc_fena_score = 0.22, temperature_c = 39.1,
        heart_rate = 122., resp_rate = 28., wbc_k = 19.4, systolic_bp = 80., diastolic_bp = 48., platelets_k = 52., inr = 2.4,
    )
    eng = HypothesisEngine(kb)
    res = eng.infer(present = present, measurements = meas)
    assert res['computed_metrics']['delta_ratio'] == pytest.approx(20. / 14., abs = 1e-3)
    assert res['max_hop'] >= 11 and len(res['fired_rules']) >= 20
    concluded = {h['hypothesis_id']: h for h in res['concluded_hypotheses']}
    assert set(concluded) == {'sepsis_mods_dic', 'dka', 'prerenal_aki', 'cirrhosis'}
    assert concluded['prerenal_aki']['causal_bonus'] == pytest.approx(35.)

    bc = eng.backward_chain('sepsis_mods_dic', present = present, measurements = {k: v for k, v in meas.items() if k != 'serum_chloride'})
    assert bc['max_depth'] >= 10 and 'serum_chloride' in bc['missing_inputs']

    # 11-hop tms cascade
    reactive = ReactiveEngine(dict(
        binds = [
            dict(name = 'pp', op = 'sub', left = 'sbp', right = 'dbp'),
            dict(name = 'pp_ratio', op = 'div', left = 'pp', right = 'sbp'),
            dict(name = 'vaso_load', op = 'mul', left = 'hr', right = 'pp_ratio'),
        ],
        rules = [
            reactive_rule('E01', salience = 20, conditions = [reactive_cond('vaso_load', 'gte', 30.), reactive_cond('dx:mods'), reactive_cond('gi_bleed', 'not_present')], assert_facts = ['step:01']),
            reactive_rule('E_ALT', salience = 20, conditions = [reactive_cond('dx:mods'), reactive_cond('gi_bleed')], assert_facts = ['salvage:hold_anticoag'], alerts = ['gi_bleed_override']),
            *(reactive_rule(f'E{i:02d}', salience = 20 - i, conditions = [reactive_cond(f'step:{i - 1:02d}')], assert_facts = [f'step:{i:02d}']) for i in range(2, 12)),
        ],
    ))
    s1 = reactive.update(assert_facts = ['dx:mods'], measurements = dict(sbp = 80., dbp = 48., hr = 122.))
    assert s1['derived_measurements']['vaso_load'] == pytest.approx(122. * 0.4, abs = 1e-3)
    assert all(f'step:{i:02d}' in s1['derived_facts'] for i in range(1, 12))

    s2 = reactive.assert_fact('gi_bleed')
    assert all(f'step:{i:02d}' not in s2['derived_facts'] for i in range(1, 12))
    assert 'gi_bleed_override' in s2['alerts'] and s2['alpha_stats']['last_propagation_steps'] >= 11

    s3 = reactive.retract_fact('gi_bleed')
    assert all(f'step:{i:02d}' in s3['derived_facts'] for i in range(1, 12))
    assert s3['alpha_stats']['last_propagation_steps'] >= 11

# reactive, unified engine, yaml/json io & validation

def test_reactive_ncc_tms_and_unified_yaml_json_bundle(tmp_path):
    backward_yml = tmp_path / 'backward.yml'
    hyp_json = tmp_path / 'hypotheses.json'
    reactive_yml = tmp_path / 'reactive.yml'
    bundle_yml = tmp_path / 'bundle.yml'

    save_kb(build_antimicrobial_kb(), backward_yml)
    save_kb(build_acid_base_aki_kb(), hyp_json)
    save_kb(dict(
        binds = [dict(name = 'shock_index', op = 'div', left = 'heart_rate', right = 'systolic_bp')],
        rules = [
            reactive_rule('SI', salience = 20, conditions = [reactive_cond('shock_index', 'gte', 1.)], assert_facts = ['flag:shock_index_high']),
            reactive_rule('BUNDLE', salience = 15, conditions = [reactive_cond('hypothesis:sepsis'), ncc('blood_cultures_drawn', 'empiric_antibiotics_ordered')], alerts = ['sepsis_bundle_pending']),
            reactive_rule('TRIAD', salience = 10, conditions = [reactive_cond('hypothesis:diabetic_ketoacidosis'), reactive_cond('hypothesis:sepsis'), reactive_cond('hypothesis:prerenal_aki')], alerts = ['critical_triad']),
        ],
    ), reactive_yml)
    save_kb(dict(backward = 'backward.yml', hypotheses = 'hypotheses.json', reactive = 'reactive.yml'), bundle_yml)

    unified = ExpertEngine.from_file(bundle_yml, calculators = CLINICAL_CALCULATOR_FNS, label_attrs = CLINICAL_LABEL_ATTRS)
    out = unified.run(
        calculators = dict(fena = dict(serum_sodium = 130, serum_creatinine = 2.8, urine_sodium = 10, urine_creatinine = 190)),
        backward_facts = {'patient.age': 74, 'patient.immunosuppressed': True, 'patient.icu_stay': True, 'patient.penicillin_allergy': True, 'culture.source': 'ventilator_pneumonia', 'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic'},
        backward_goals = ['organism.identity', 'therapy.regimen'],
        present = ['polyuria_polydipsia', 'kussmaul_respirations', 'serum_ketones_positive', 'oliguria', 'orthostatic_hypotension', 'suspected_infection'],
        absent = ['muddy_brown_casts'],
        measurements = dict(serum_sodium = 130., serum_chloride = 92., serum_bicarbonate = 11., serum_glucose = 470., serum_creatinine = 2.8, temperature_c = 39.3, heart_rate = 124., resp_rate = 28., wbc_k = 18.6, systolic_bp = 78., diastolic_bp = 48., lactate = 4.4),
        reactive_facts = ['blood_cultures_drawn'],
    )
    assert out['backward']['goal_findings']['therapy.regimen'][0]['value'] == 'aztreonam'
    concluded = {c['hypothesis_id']: c for c in out['hypotheses']['concluded_hypotheses']}
    assert set(concluded) == {'diabetic_ketoacidosis', 'sepsis', 'prerenal_aki'}
    assert concluded['prerenal_aki']['causal_bonus'] == pytest.approx(27.)
    assert {'critical_triad', 'sepsis_bundle_pending'} == set(out['reactive']['alerts'])

    # clear ncc alert
    after = unified.reactive.assert_fact('empiric_antibiotics_ordered')
    assert after['alerts'] == ['critical_triad']

def test_schema_validation_and_reactive_invariants(tmp_path):
    bad = tmp_path / 'kb.txt'
    bad.write_text('name: bad', encoding = 'utf-8')
    with pytest.raises(ValueError, match = 'unsupported kb file extension'):
        load_kb(bad)
    with pytest.raises(ValueError, match = 'unknown premise op'):
        BackwardEngine(dict(rules = [dict(id = 'R1', cf = 0.8, premises = [dict(param = 'x', op = 'BOGUS', value = 1)], conclusions = [dict(param = 'y', value = 1)])]))
    with pytest.raises(ValueError, match = 'cf must be in'):
        BackwardEngine(dict(rules = [dict(id = 'R1', cf = 1.5, premises = [dict(param = 'x', op = '==', value = 1)], conclusions = [dict(param = 'y', value = 1)])]))
    with pytest.raises(ValueError, match = 'unknown condition op'):
        HypothesisEngine(dict(rules = [dict(id = 'I1', conditions = [dict(finding_id = 'x', op = 'invalid')])]))
    with pytest.raises(ValueError, match = 'unknown op'):
        ReactiveEngine(dict(binds = [dict(name = 'b', op = 'bogus_op', left = 'x', right = 'y')], rules = []))
    with pytest.raises(ValueError, match = 'finite'):
        combine_cf(float('nan'), 0.5)

    # zero-fire init & tms support
    reactive = ReactiveEngine(dict(rules = [reactive_rule('R1', conditions = [reactive_cond('trigger')], assert_facts = ['derived:x'])]))
    assert reactive.assert_fact('unrelated:a')['active_rules'] == []
    assert reactive.assert_fact('unrelated:b')['alpha_stats']['last_evaluated_rules'] == 0
    assert 'derived:x' in reactive.update(assert_facts = ['trigger', 'derived:x'])['derived_facts']
    s_ret = reactive.retract_fact('derived:x')
    assert 'derived:x' in s_ret['facts'] and 'derived:x' in s_ret['derived_facts']

def test_icu_hospital_roleplay_multiorgan_mimics_why_and_live_tms():
    icu = build_icu_multiorgan_engine()

    # triage & stat measurements
    triage = icu.hypotheses.infer(
        present = ['acute_dyspnea', 'altered_mental_status', 'oliguria'],
        measurements = dict(
            temperature_c = 38.9, heart_rate = 124., resp_rate = 28., systolic_bp = 82., diastolic_bp = 48.,
            wbc_k = 18.2, platelets_k = 64., serum_sodium = 132., serum_chloride = 90., serum_bicarbonate = 10.,
            serum_creatinine = 2.6, baseline_creatinine = 1.1,
        ),
        max_cost = 2,
    )
    assert triage['questioning_mode'] == 'DISCRIMINATE'
    assert all(q['finding_id'] not in ('ascites', 'jaundice') for q in triage['next_questions'])
    assert {'inr', 'lactate'} <= {r['measurement_id'] for r in triage['recommended_measurements']}

    # backward chain polarity & memo dag
    bc_ttp = icu.hypotheses.backward_chain('ttp_hus', present = ['altered_mental_status'], measurements = dict(platelets_k = 64.))
    assert any(sg['goal'] == 'coagulopathy_inr' and sg.get('rule_out') and sg.get('rule_cf') == pytest.approx(-0.6) for sg in bc_ttp['subgoals'])
    assert '[rule_out, cf=-0.6]' in icu.hypotheses.explain_backward_chain(bc_ttp)

    bc_dka = icu.hypotheses.backward_chain('diabetic_ketoacidosis', present = ['serum_ketones_positive', 'polyuria_polydipsia'], measurements = dict(serum_sodium = 132., serum_bicarbonate = 10., serum_glucose = 480.))
    assert bc_dka['missing_inputs'] == ['serum_chloride'] and '[ref]' in icu.hypotheses.explain_backward_chain(bc_dka)

    # multi-organ consult
    out = icu.run(
        calculators = dict(fena = dict(serum_sodium = 132, serum_creatinine = 2.6, urine_sodium = 12, urine_creatinine = 190)),
        present = ['acute_dyspnea', 'altered_mental_status', 'oliguria', 'suspected_infection', 'serum_ketones_positive', 'polyuria_polydipsia', 'd_dimer_elevated', 'ascites', 'jaundice', 'asterixis'],
        absent = ['schistocytes_smear', 'normal_coags_pt_ptt', 'rv_strain_echo', 'low_ef_echo', 'jvd_pulm_rales', 'unilateral_leg_swelling', 'toxic_ingestion_hx', 'muddy_brown_casts'],
        measurements = dict(
            temperature_c = 38.9, heart_rate = 124., resp_rate = 28., systolic_bp = 82., diastolic_bp = 48., wbc_k = 18.2,
            platelets_k = 64., inr = 2.3, serum_sodium = 132., serum_chloride = 90., serum_bicarbonate = 10.,
            serum_glucose = 470., bun = 42., measured_osm = 307., pco2 = 29., lactate = 5.2,
            serum_creatinine = 2.6, baseline_creatinine = 1.1, weight_kg = 78., potassium = 2.9,
        ),
        reactive_facts = ['blood_cultures_drawn'],
    )
    assert out['hypotheses']['computed_metrics']['delta_ratio'] == pytest.approx(20. / 14., abs = 1e-3)
    assert out['hypotheses']['computed_metrics']['creatinine_delta_48h'] == pytest.approx(1.5, abs = 1e-3)
    derived_ids = {f['finding_id'] for f in out['hypotheses']['derived_findings']}
    assert {'pure_hagma', 'concomitant_respiratory_acidosis', 'kdigo_cr_delta', 'kdigo_cr_ratio', 'overt_septic_dic'} <= derived_ids

    concluded = {c['hypothesis_id']: c for c in out['hypotheses']['concluded_hypotheses']}
    assert set(concluded) == {'septic_shock_dic', 'decompensated_cirrhosis', 'diabetic_ketoacidosis', 'prerenal_aki'}
    assert all(c['total_score'] > 0. for c in concluded.values()) and concluded['prerenal_aki']['causal_bonus'] == pytest.approx(45.)

    # correlation group max
    fired = {r['rule_id']: r['effective_cf'] for r in out['hypotheses']['fired_rules']}
    shock_cf = next(f['cf'] for f in out['hypotheses']['derived_findings'] if f['finding_id'] == 'septic_shock_state')
    assert shock_cf == pytest.approx(fired['R_SHOCK_MAP'], abs = 1e-4)

    # live night-float tms
    assert set(out['reactive']['alerts']) == {'hypokalemia_hold_dka_insulin', 'impending_respiratory_fatigue_prepare_airway', 'sepsis_1hr_bundle_incomplete'}
    assert 'dka_insulin_infusion' not in out['reactive']['outputs']
    assert out['reactive']['outputs']['sepsis_crystalloid_bolus']['value'] == pytest.approx(2340.)

    s1 = icu.reactive.update(assert_facts = ['broad_abx_ordered'], measurements = dict(potassium = 3.6, pco2 = 23.))
    assert s1['alerts'] == [] and s1['outputs']['dka_insulin_infusion']['value'] == pytest.approx(7.8)

    s2 = icu.reactive.update(assert_facts = ['pulmonary_edema'], measurements = dict(platelets_k = 44.))
    assert set(s2['alerts']) == {'anticoagulation_contraindicated', 'fluid_overload_switch_to_vasopressors'}
    assert s2['outputs']['vte_prophylaxis']['value'] == 'mechanical_ipc_only'
    assert 'vasopressor_first_line' in s2['outputs'] and 'sepsis_crystalloid_bolus' not in s2['outputs']

    s3 = icu.reactive.update(measurements = dict(potassium = 3.1))
    assert 'hypokalemia_hold_dka_insulin' in s3['alerts'] and 'dka_insulin_infusion' not in s3['outputs']

    s4 = icu.reactive.update(retract_facts = ['pulmonary_edema'], measurements = dict(potassium = 3.5, platelets_k = 58.))
    assert s4['alerts'] == [] and s4['outputs']['dka_insulin_infusion']['value'] == pytest.approx(7.8)
    assert s4['outputs']['vte_prophylaxis']['value'] == 'enoxaparin_or_ufh'

    # ed mimic trap
    mimic = icu.hypotheses.infer(
        present = ['altered_mental_status', 'oliguria', 'schistocytes_smear', 'normal_coags_pt_ptt', 'urine_oxalate_crystals', 'visual_blurring_snowfield'],
        absent = ['serum_ketones_positive', 'suspected_infection'],
        measurements = dict(
            temperature_c = 38.3, heart_rate = 114., resp_rate = 26., systolic_bp = 96., diastolic_bp = 62.,
            platelets_k = 28., inr = 1.0, ldh = 1420., haptoglobin = 4., serum_sodium = 138., serum_chloride = 98.,
            serum_bicarbonate = 11., serum_glucose = 108., bun = 28., measured_osm = 338.,
            serum_creatinine = 2.4, baseline_creatinine = 0.9, calc_fena_score = 3.1,
        ),
    )
    assert mimic['computed_metrics']['osmolar_gap'] == pytest.approx(46., abs = 0.1)
    assert {c['hypothesis_id'] for c in mimic['concluded_hypotheses']} == {'toxic_alcohol', 'ttp_hus', 'intrinsic_atn'}

    # backward mrsa pruning & why pivot
    mrsa_chart = {
        'patient.severe_betalactam_allergy': False, 'patient.icu_stay': True, 'patient.prior_carbapenem': False,
        'patient.indwelling_cvc': True, 'culture.source': 'line_bacteremia', 'organism.gram': 'pos',
        'organism.morphology': 'coccus', 'organism.clusters': True, 'labs.egfr': 24., 'labs.ck_elevated': True,
        'culture.meca_pos': True,
    }
    s_mrsa = icu.backward.start_session(goals = ['therapy.regimen'])
    asked, why_by_key = [], {}
    while not s_mrsa.is_concluded:
        q = s_mrsa.next_question()
        asked.append(q['key'])
        why_by_key[q['key']] = [w['rule_id'] for w in s_mrsa.why()]
        s_mrsa.answer(q['key'], mrsa_chart[q['key']])
    assert 'culture.kpc_or_mbl_pos' not in asked
    assert asked.index('organism.gram') < asked.index('culture.meca_pos')
    assert 'M_TX_MRSA_VANC' in why_by_key['patient.indwelling_cvc'] and 'M_TX_MBL_AZT_AVI' not in why_by_key['patient.indwelling_cvc']
    assert s_mrsa.findings()['therapy.regimen'][0]['value'] == 'linezolid_iv'

    # mid-session mbl -> kpc reversal
    gnr_chart = {
        'patient.severe_betalactam_allergy': True, 'patient.age': 68, 'patient.neutropenic': True,
        'patient.icu_stay': True, 'patient.prior_carbapenem': True, 'culture.source': 'ventilator_pneumonia',
        'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
        'labs.egfr': 19., 'labs.qtc_ms': 524, 'culture.kpc_or_mbl_pos': 'mbl',
    }
    s_rev = icu.backward.start_session(goals = ['therapy.regimen'])
    flipped = False
    while not s_rev.is_concluded:
        k = s_rev.next_question()['key']
        s_rev.answer(k, gnr_chart[k])
        if k == 'culture.kpc_or_mbl_pos' and not flipped:
            flipped = True
            s_rev.answer('culture.kpc_or_mbl_pos', 'kpc')
            s_rev.answer('patient.severe_betalactam_allergy', False)
    assert s_rev.findings()['therapy.regimen'][0]['value'] == 'meropenem_vaborbactam_crrt'

    # pending pcr blocked_goals
    s_unk = icu.backward.start_session(
        initial_facts = {**gnr_chart, 'patient.severe_betalactam_allergy': False, 'culture.kpc_or_mbl_pos': 'unknown'},
        goals = ['organism.identity', 'therapy.regimen'],
    )
    assert s_unk.is_concluded and s_unk.findings()['therapy.regimen'] == []
    blocked = s_unk.blocked_goals()['therapy.regimen']
    assert {b['rule_id'] for b in blocked} == {'M_TX_MBL_AZT_AVI', 'M_TX_KPC_NO_ALLERGY'}
    assert 'waiting on culture.kpc_or_mbl_pos' in s_unk.explain_how('therapy.regimen')

    # preserved renal function -> standard dosing
    std = icu.backward.consult({**gnr_chart, 'patient.severe_betalactam_allergy': False, 'labs.egfr': 75., 'labs.qtc_ms': 440, 'culture.kpc_or_mbl_pos': 'kpc'}, goals = ['therapy.regimen'])
    assert std['goal_findings']['therapy.regimen'][0]['value'] == 'meropenem_vaborbactam_standard'

    # massive pe + severe thrombocytopenia holds anticoagulation; cardiogenic shock holds fluid bolus
    pe = icu.run(
        present = ['acute_dyspnea', 'pleuritic_chest_pain', 'unilateral_leg_swelling', 'd_dimer_elevated', 'rv_strain_echo', 'ctpa_filling_defect'],
        absent = ['suspected_infection', 'serum_ketones_positive', 'jvd_pulm_rales', 'low_ef_echo'],
        measurements = dict(heart_rate = 128., resp_rate = 30., systolic_bp = 78., diastolic_bp = 46., platelets_k = 42., inr = 1.1, lactate = 4.8, serum_sodium = 138., serum_chloride = 100., serum_bicarbonate = 15., pco2 = 28.),
    )
    assert {'massive_pe', 'lactic_acidosis'} <= {c['hypothesis_id'] for c in pe['hypotheses']['concluded_hypotheses']}
    assert 'massive_pe_anticoagulation_contraindicated' in pe['reactive']['alerts']
    assert pe['reactive']['outputs']['pe_therapy']['value'] == 'hold_anticoag_urgent_ir_thrombectomy'

    cardio = icu.run(
        calculators = dict(fena = dict(serum_sodium = 134, serum_creatinine = 2.5, urine_sodium = 10, urine_creatinine = 180)),
        present = ['acute_dyspnea', 'jvd_pulm_rales', 'cold_extremities', 'oliguria', 'low_ef_echo'],
        absent = ['suspected_infection', 'rv_strain_echo', 'muddy_brown_casts', 'serum_ketones_positive'],
        measurements = dict(heart_rate = 112., resp_rate = 28., systolic_bp = 82., diastolic_bp = 52., lactate = 3.9, serum_sodium = 134., serum_chloride = 98., serum_bicarbonate = 17., pco2 = 32., serum_creatinine = 2.5, baseline_creatinine = 1.2, weight_kg = 82.),
    )
    assert {c['hypothesis_id'] for c in cardio['hypotheses']['concluded_hypotheses']} == {'cardiogenic_shock', 'prerenal_aki'}
    assert 'cardiogenic_shock_avoid_fluid_bolus' in cardio['reactive']['alerts'] and 'sepsis_crystalloid_bolus' not in cardio['reactive']['outputs']

    # septic shock without dic + mixed hagma/nagma + intrinsic atn + reverse causal link
    sepsis_nodic = icu.run(
        calculators = dict(fena = dict(serum_sodium = 134, serum_creatinine = 3.1, urine_sodium = 62, urine_creatinine = 42)),
        present = ['suspected_infection', 'oliguria', 'muddy_brown_casts', 'nephrotoxin_exposure'],
        absent = ['serum_ketones_positive', 'd_dimer_elevated', 'ascites', 'jaundice'],
        measurements = dict(temperature_c = 39.4, heart_rate = 126., resp_rate = 28., systolic_bp = 76., diastolic_bp = 44., wbc_k = 22.1, lactate = 4.6, platelets_k = 140., inr = 1.2, serum_sodium = 134., serum_chloride = 104., serum_bicarbonate = 10., pco2 = 22., serum_creatinine = 3.1, baseline_creatinine = 1.0, weight_kg = 75.),
        reactive_facts = ['blood_cultures_drawn'],
    )
    concl_nodic = {c['hypothesis_id']: c for c in sepsis_nodic['hypotheses']['concluded_hypotheses']}
    assert {'septic_shock_dic', 'intrinsic_atn'} <= set(concl_nodic)
    assert 'mixed_hagma_nagma' in {f['finding_id'] for f in sepsis_nodic['hypotheses']['derived_findings']}
    assert 'sepsis_1hr_bundle_incomplete' in sepsis_nodic['reactive']['alerts']
    assert sepsis_nodic['reactive']['outputs']['sepsis_crystalloid_bolus']['value'] == pytest.approx(2250.)
    assert concl_nodic['intrinsic_atn']['round'] == 1 and concl_nodic['septic_shock_dic']['causal_bonus'] == pytest.approx(6.)

    # implies / excludes / requires & predisposing scoring
    rel = icu.hypotheses.infer(
        present = ['asterixis', 'jaundice', 'ascites', 'nephrotoxin_exposure'],
        measurements = dict(inr = 2.4, platelets_k = 180.),
    )
    assert 'altered_mental_status' in {f['finding_id'] for f in rel['derived_findings']}
    cirr = next(c for c in rel['concluded_hypotheses'] if c['hypothesis_id'] == 'decompensated_cirrhosis')
    assert 'nephrotoxin_exposure' not in cirr['explained_findings'] and cirr['total_score'] > 150.
    asked_rel = {q['finding_id'] for q in rel['next_questions']}
    assert {'normal_coags_pt_ptt', 'schistocytes_smear', 'muddy_brown_casts', 'ctpa_filling_defect'}.isdisjoint(asked_rel)

    # contrapositive: absent altered_mental_status suppresses asterixis
    contra = icu.hypotheses.infer(present = ['jaundice', 'ascites'], absent = ['altered_mental_status'])
    assert 'asterixis' not in {q['finding_id'] for q in contra['next_questions']}

# prepopulated expert calculators & grpo

def test_prepopulated_expert_calculators_and_overrides():
    assert (len(CLINICAL_TOOL_REGISTRY), len(EXPERT_CALCULATOR_REGISTRY), len(EXPERT_SYSTEM_TOOL_REGISTRY)) == (66, 4, 70)

    # antimicrobial + allergy overrides
    pseudo = dict(age = 72, temperature_c = 39.2, heart_rate = 118, resp_rate = 26, systolic_bp = 82, wbc_k = 17.5, lactate = 3.8, sodium = 138, chloride = 100, bicarbonate = 16, culture_source = 'ventilator_pneumonia', gram = 'neg', morphology = 'rod', aerobicity = 'aerobic', immunosuppressed = True, icu_stay = True)
    assert antimicrobial_expert(**pseudo, penicillin_allergy = False)['recommended_therapy'] == 'piperacillin_tazobactam'
    assert antimicrobial_expert(**pseudo, penicillin_allergy = True)['recommended_therapy'] == 'aztreonam'
    assert antimicrobial_expert(culture_source = 'line_associated', gram = 'pos', morphology = 'coccus', growth_conformation = 'clumps', vancomycin_allergy = True)['recommended_therapy'] == 'daptomycin'
    assert antimicrobial_expert(culture_source = 'intra_abdominal', gram = 'neg', morphology = 'rod', aerobicity = 'anaerobic', metronidazole_contraindicated = True)['recommended_therapy'] == 'meropenem'

    # acid-base & renal (prerenal / atn / postrenal)
    assert acid_base_renal_expert(sodium = 128, chloride = 92, bicarbonate = 10, glucose = 470, serum_creatinine = 2.6, urine_sodium = 10, urine_creatinine = 180, serum_ketones_positive = True, polyuria_polydipsia = True, kussmaul_respirations = True, oliguria = True, orthostatic_hypotension = True)['aki_etiology'] == 'Prerenal AKI'
    assert acid_base_renal_expert(sodium = 138, chloride = 104, bicarbonate = 22, glucose = 110, serum_creatinine = 3.2, urine_sodium = 58, urine_creatinine = 45, muddy_brown_casts = True, nephrotoxin_exposure = True, oliguria = True)['aki_etiology'] == 'Intrinsic Renal AKI (ATN)'
    assert acid_base_renal_expert(sodium = 139, chloride = 105, bicarbonate = 22, glucose = 105, serum_creatinine = 3.5, hydronephrosis_or_retention = True, oliguria = True)['aki_etiology'] == 'Postrenal Obstructive AKI'

    # cardiopulmonary & vte bleeding safety
    pe = dict(age = 68, heart_rate = 116, acute_dyspnea = True, pleuritic_chest_pain = True, hypoxia = True, clinical_signs_dvt = True, alt_diagnosis_less_likely = True, immobilization_or_surgery = True, unilateral_leg_swelling = True, calf_tenderness = True)
    assert cardiopulm_vte_expert(**pe, active_bleeding = False, platelets_k = 210)['anticoagulation_decision'] == 'initiate_anticoagulation'
    assert cardiopulm_vte_expert(**pe, active_bleeding = True, platelets_k = 210)['anticoagulation_decision'] == 'hold_anticoagulation_bleeding_risk'
    assert cardiopulm_vte_expert(**pe, active_bleeding = False, platelets_k = 32)['anticoagulation_decision'] == 'hold_anticoagulation_bleeding_risk'

    # 3-comorbidity hepato-onco-rheum through string-coerced <tool_call>
    call = parse_tool_call(json.dumps(dict(
        name = 'hepato_onco_rheum_expert',
        arguments = dict(age = '66', ast = '135', alt = '58', platelets_k = '74', calcium = '10.1', albumin = '2.0', active_malignancy = 'true', pth_elevated = 'false', altered_mental_status = 'yes', constipation = '1', ascites = 'true', jaundice = 'true', spider_angiomata = 'true', symmetric_polyarthritis = 'true', morning_stiffness = 'true', tender_joints = '14', swollen_joints = '9', esr = '64', global_health = '75', active_infection = 'true'),
    )))
    res = execute_tool_call(call, registry = EXPERT_CALCULATOR_REGISTRY)
    assert set(res['concluded_diagnoses']) == {'advanced_liver_fibrosis_cirrhosis', 'active_rheumatoid_arthritis_flare', 'hypercalcemia_of_malignancy'}
    assert res['corrected_calcium'] == pytest.approx(11.7, abs = 0.05)
    assert 'hold_biologics_treat_infection' in res['management'] and 'biologic_contraindicated_infection' in res['alerts']

def test_expert_dataset_and_cpu_grpo(tmp_path):
    train_ex, val_ex, test_ex = build_expert_dataset(train_per_tool = 8, val_per_tool = 4, test_per_tool = 2, seed = 42)
    assert (len(train_ex), len(val_ex), len(test_ex)) == (32, 16, 8)
    assert {e.patient_note for e in train_ex}.isdisjoint({e.patient_note for e in val_ex} | {e.patient_note for e in test_ex})

    path = tmp_path / 'val.jsonl'
    save_expert_dataset(val_ex, path)
    assert [e.to_dict() for e in load_expert_dataset(path)] == [e.to_dict() for e in val_ex]

    registry, expert_kbs = build_expert_registry()
    _, _, multi_test = build_multi_expert_dataset(registry, expert_kbs, train_per_archetype = 1, val_per_archetype = 1, test_per_archetype = 1, seed = 42)
    sys_prompt = make_system_prompt(len(registry))
    tok = ByteTokenizer()
    scripted = ScriptedExpertModel(tok, multi_test, registry)
    eval_res = evaluate_expert(scripted, tok, multi_test[:8], registry, sys_prompt, device = 'cpu', batch_size = 4, max_new_tokens_call = 1024, max_new_tokens_answer = 512)
    assert all(eval_res[k] == 1. for k in ('valid', 'route', 'arg_acc', 'tool_exact', 'final_exact', 'reward'))
    assert evaluate_expert_counterfactual(scripted, tok, multi_test[:8], registry, expert_kbs, sys_prompt, device = 'cpu', batch_size = 4, max_new_tokens_call = 1024, max_new_tokens_answer = 512)['counterfactual_exact'] == 1.

    ex0 = multi_test[0]
    bad = ToolRunTrace(prompt_user = ex0.prompt(), turn1_raw = format_tool_call(ex0.tool_name, ex0.arguments, registry = registry), parsed_call = ToolCall(name = ex0.tool_name, arguments = ex0.arguments), tool_result = ex0.expected_result, turn2_raw = 'normal')
    assert compute_expert_reward(ex0, bad)[0] < 1.

    tiny = TinyLM(vocab = 260, dim = 16)
    loss_fn = GRPOLoss(beta = 0.015, epsilon = 0.2)
    traces = [ToolRunTrace(prompt_user = ex.prompt(), prompt_ids = tok.encode(ex.prompt())[:96], turn1_ids = tok.encode(format_tool_call(ex.tool_name, ex.arguments, registry = EXPERT_CALCULATOR_REGISTRY))[:64], resp_ids = tok.encode('<tool_response>{"ok": true}</tool_response>'), turn2_ids = tok.encode('ok' if ok else 'bad')) for ex, ok in zip(test_ex[:4], (True, False, True, False))]
    adv = compute_grpo_advantages([1., 0.2, 0.9, 0.1])
    input_ids, attn_mask, action_mask, advs = right_pad_trajectories(traces, adv.tolist(), pad_id = tok.pad_token_id, device = 'cpu')
    policy_lp, batch_idx = compute_active_logprobs(tiny, input_ids, attn_mask, action_mask, use_bf16 = False)
    loss, metrics = loss_fn(policy_lp, policy_lp.detach() - 0.1, advs[batch_idx], old_logprobs = policy_lp.detach(), return_metrics = True)
    assert loss.ndim == 0 and torch.isfinite(loss) and metrics['kl'] > 0
    loss.backward()
    assert sum(p.grad.abs().sum().item() for p in tiny.parameters() if exists(p.grad)) > 0.

# strict refs, salience, bridging, expressivity (units/nonlinear/temporal), calibration, epistemic audit & golden gate

def test_strict_referential_integrity():
    # hypothesis typos that used to silently drop to -1 / no-op now raise ValueError
    with pytest.raises(ValueError, match = 'unknown finding'):
        HypothesisEngine(dict(
            findings = dict(a = finding(implies = ['typo_b'])),
            hypotheses = {},
            rules = [],
        ))
    with pytest.raises(ValueError, match = 'unknown finding'):
        HypothesisEngine(dict(
            findings = dict(a = finding()),
            hypotheses = dict(h1 = hypothesis('H1', [profile_entry('typo_a', 5, 5)])),
            rules = [],
        ))
    with pytest.raises(ValueError, match = 'unknown hypothesis'):
        HypothesisEngine(dict(
            findings = dict(a = finding()),
            hypotheses = dict(h1 = hypothesis('H1', [profile_entry('a', 5, 5)], links = [causal_link('typo_h2')])),
            rules = [],
        ))
    with pytest.raises(ValueError, match = 'unknown finding'):
        HypothesisEngine(dict(
            findings = dict(a = finding()),
            hypotheses = dict(h1 = hypothesis('H1', [profile_entry('a', 5, 5)])),
            rules = [forward_rule('R1', [cond('a')], derive = 'typo_derived')],
        ))
    with pytest.raises(ValueError, match = 'unknown hypothesis'):
        HypothesisEngine(dict(
            findings = dict(a = finding()),
            hypotheses = dict(h1 = hypothesis('H1', [profile_entry('a', 5, 5)])),
            rules = [forward_rule('R1', [cond('a')], target = 'typo_hyp', cf = 0.9)],
        ))
    with pytest.raises(ValueError, match = 'unknown finding'):
        HypothesisEngine(dict(
            findings = dict(a = finding()),
            hypotheses = dict(h1 = hypothesis('H1', [profile_entry('a', 5, 5)])),
            rules = [forward_rule('R1', [cond('typo_cond')], target = 'h1', cf = 0.9)],
        ))

    # backward undeclared parameter & enum literal typo
    with pytest.raises(ValueError, match = 'undeclared parameter'):
        BackwardEngine(dict(
            contexts = [dict(name = 'pt', goals = ['tx'])],
            parameters = [param('pt', 'allergy', 'bool'), param('pt', 'tx', ask_first = False)],
            rules = [backward_rule('R1', 0.9, [prem('pt', 'typo_allergy', '==', True)], [concl('pt', 'tx', 'alt')])],
        ))
    with pytest.raises(ValueError, match = 'not in valid values'):
        BackwardEngine(dict(
            contexts = [dict(name = 'org', goals = ['id'])],
            parameters = [param('org', 'gram', 'string', valid = ['pos', 'neg']), param('org', 'id', ask_first = False)],
            rules = [backward_rule('R1', 0.9, [prem('org', 'gram', '==', 'negative')], [concl('org', 'id', 'ecoli')])],
        ))

    # reactive empty conditions & duplicate ids
    with pytest.raises(ValueError, match = 'at least one condition'):
        ReactiveEngine(dict(rules = [dict(id = 'EMPTY', alerts = ['always'])]))
    with pytest.raises(ValueError, match = 'duplicate reactive rule id'):
        ReactiveEngine(dict(rules = [
            reactive_rule('DUP', conditions = [reactive_cond('a')], alerts = ['x']),
            reactive_rule('DUP', conditions = [reactive_cond('b')], alerts = ['y']),
        ]))

def test_reactive_salience_outputs_tms_and_conflicts():
    # high-salience rule appears BEFORE low-salience rule in YAML -> high salience MUST still win
    eng = ReactiveEngine(dict(rules = [
        reactive_rule(
            'HIGH_HOLD',
            salience = 40,
            conditions = [reactive_cond('bleeding')],
            assert_facts = [dict(key = 'anticoag_status', value = 'held')],
            outputs = [dict(name = 'therapy', value = 'hold_anticoag')],
            citation = 'ESC VTE 2019 §6.2',
            quote = 'Active major bleeding is an absolute contraindication to anticoagulation.',
        ),
        reactive_rule(
            'LOW_START',
            salience = 10,
            conditions = [reactive_cond('pe_dx')],
            assert_facts = [dict(key = 'anticoag_status', value = 'active')],
            outputs = [dict(name = 'therapy', value = 'start_heparin')],
        ),
        reactive_rule(
            'TIE_ALT',
            salience = 10,
            conditions = [reactive_cond('pe_dx'), reactive_cond('tie_trigger')],
            outputs = [dict(name = 'therapy', value = 'start_doac')],
        ),
    ]))

    s1 = eng.update(assert_facts = ['pe_dx', 'bleeding'])
    assert s1['outputs']['therapy']['value'] == 'hold_anticoag'
    assert s1['outputs']['therapy']['salience'] == 40
    assert s1['derived_facts']['anticoag_status'] == 'held'
    assert len(s1['output_conflicts']) == 1 and not s1['output_conflicts'][0]['same_salience']
    assert len(s1['fact_conflicts']) == 1 and s1['fact_conflicts'][0]['winner_rule_id'] == 'HIGH_HOLD'
    assert 'HIGH_HOLD' in s1['active_rule_provenance']

    # retract high-salience override -> cleanly restores lower-salience output & fact
    s2 = eng.retract_fact('bleeding')
    assert s2['outputs']['therapy']['value'] == 'start_heparin'
    assert s2['derived_facts']['anticoag_status'] == 'active'
    assert s2['output_conflicts'] == []

    # same-salience collision flagged explicitly
    s3 = eng.assert_fact('tie_trigger')
    assert len(s3['output_conflicts']) == 1 and s3['output_conflicts'][0]['same_salience'] is True

def test_complete_cross_engine_bridging():
    eng = ExpertEngine(
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
        backward_kb = dict(
            contexts = [dict(name = 'calc', goals = []), dict(name = 'workup', goals = ['imaging'])],
            parameters = [
                param('calc', 'wells_criteria_pe_two_tier_risk', 'string', askable = False),
                param('workup', 'imaging', 'string', ask_first = False),
            ],
            rules = [
                backward_rule('B_PE_CTPA', 0.95, [prem('calc', 'wells_criteria_pe_two_tier_risk', '==', 'PE Likely')], [concl('workup', 'imaging', 'ctpa_stat')]),
                backward_rule('B_PE_ECHO', 0.65, [prem('calc', 'wells_criteria_pe_two_tier_risk', '==', 'PE Likely')], [concl('workup', 'imaging', 'bedside_echo')]),
            ],
        ),
        hypothesis_kb = dict(
            findings = dict(
                calc_wells_criteria_pe_pe_likely = finding('Wells PE Likely', import_level = 5),
                acute_dyspnea = finding('Acute dyspnea', import_level = 3),
                ctpa_stat = finding('CTPA ordered via backward', import_level = 4),
            ),
            computed_metrics = [
                dict(id = 'shock_index', kind = 'ratio', numerator = 'heart_rate', denominator = 'systolic_bp'),
            ],
            hypotheses = dict(
                massive_pe = hypothesis(
                    'Massive PE',
                    [profile_entry('calc_wells_criteria_pe_pe_likely', 4, 5), profile_entry('acute_dyspnea', 2, 5)],
                    critical = True,
                ),
            ),
            rules = [
                forward_rule('H_WARN', [cond('calc_wells_criteria_pe_pe_likely')], alert_level = 'warning', recommendation = 'Consider urgent PE workup'),
            ],
        ),
        reactive_spec = dict(
            binds = [dict(name = 'shock_index', op = 'div', left = 'heart_rate', right = 'systolic_bp')],
            rules = [
                reactive_rule('R_CALC_LABEL', salience = 20, conditions = [reactive_cond('calc:wells_criteria_pe:two_tier_risk:pe_likely')], assert_facts = ['bridge:calc_label_ok']),
                reactive_rule('R_BACK_RUNNERUP', salience = 20, conditions = [reactive_cond('workup.imaging:ctpa_stat'), reactive_cond('workup.imaging:bedside_echo')], assert_facts = ['bridge:multi_backward_ok']),
                reactive_rule('R_CRIT_DIFF', salience = 20, conditions = [reactive_cond('critical_differential:massive_pe'), reactive_cond('hyp_alert:H_WARN')], alerts = ['critical_unconcluded_pe_watch']),
                reactive_rule('R_SI_LIVE', salience = 15, conditions = [reactive_cond('shock_index', 'gte', 1.2)], alerts = ['high_shock_index']),
            ],
        ),
    )

    out = eng.run(
        calculators = dict(wells_criteria_pe = dict(clinical_signs_dvt = True, alt_diagnosis_less_likely = True)),
        present = ['acute_dyspnea'],
        measurements = dict(heart_rate = 110., systolic_bp = 110.),
    )
    # calculator label bridged into backward, hypothesis (with zero unknown findings), and reactive
    assert [x['value'] for x in out['backward']['goal_findings']['workup.imaging']] == ['ctpa_stat', 'bedside_echo']
    assert out['hypotheses']['unknown_findings'] == []
    # backward finding 'ctpa_stat' bridged into hypotheses without error (present as unexplained to massive_pe)
    assert 'ctpa_stat' in out['hypotheses']['active_hypotheses'][0]['unexplained_findings']
    assert {'bridge:calc_label_ok', 'bridge:multi_backward_ok'} <= set(out['reactive']['derived_facts'])
    # massive_pe was not concluded (even penalized by comorbid ctpa_stat), yet still bridged as critical_differential
    assert out['hypotheses']['concluded_hypotheses'] == []
    assert 'critical_unconcluded_pe_watch' in out['reactive']['alerts']
    assert 'high_shock_index' not in out['reactive']['alerts']

    # verify hypotheses.computed_metrics did NOT shadow live reactive bind 'shock_index'
    s_live = eng.reactive.update(measurements = dict(heart_rate = 140., systolic_bp = 100.))
    assert 'high_shock_index' in s_live['alerts']

def test_units_nonlinear_ckdepi_meld_and_temporal_kdigo():
    # unit conversions check
    assert convert_clinical_unit(176.8, 'umol/L', 'mg/dL', analyte = 'creatinine') == pytest.approx(2.0, abs = 1e-3)
    assert convert_clinical_unit(101.3, 'F', 'C', analyte = 'temperature') == pytest.approx(38.5, abs = 1e-3)
    assert convert_clinical_unit(154.324, 'lb', 'kg', analyte = 'weight') == pytest.approx(70.0, abs = 1e-2)

    # pure declarative CKD-EPI 2021 eGFR (male, kappa=0.9, alpha=-0.302) + KDIGO 48h/7d temporal AKI + Sepsis 1h bundle + QTc Bazett + weight-capped dose
    eng = ExpertEngine(
        units = dict(
            serum_creatinine = dict(canonical = 'mg/dL', analyte = 'creatinine'),
            temperature_c = dict(canonical = 'C', analyte = 'temperature'),
            weight_kg = dict(canonical = 'kg', analyte = 'weight'),
        ),
        temporal = [
            temporal_feature('scr_delta_48h', 'delta', series = 'serum_creatinine', window_hours = 48., baseline = 'min'),
            temporal_feature('scr_ratio_7d', 'ratio', series = 'serum_creatinine', window_hours = 168., baseline = 'min'),
            temporal_feature('map_low_hours', 'sustained_duration', series = 'map_mmhg', window_hours = 6., cmp_op = 'lt', threshold = 65.),
            temporal_feature('na_rate_24h', 'rate', series = 'serum_sodium', window_hours = 24., per_hours = 24.),
            temporal_feature('prior_carbapenem_90d', 'event_within', event = 'carbapenem', window_hours = 90. * 24., derive_finding = 'recent_carbapenem'),
            temporal_feature('abx_delay_hours', 'time_since', from_event = 'sepsis_onset', to_event = 'abx_given'),
        ],
        hypothesis_kb = dict(
            name = 'CKD-EPI 2021 + KDIGO AKI Temporal KB',
            findings = dict(
                kdigo_aki_stage = finding('KDIGO AKI criterion met', derived_only = True),
                ckd_stage_4_5 = finding('eGFR < 30 (CKD G4/G5)', derived_only = True),
                recent_carbapenem = finding('Carbapenem within 90d'),
                sustained_shock = finding('Sustained hypotension >= 1h', derived_only = True),
            ),
            computed_metrics = [
                # CKD-EPI 2021 (male): 142 * min(Scr/0.9, 1)^(-0.302) * max(Scr/0.9, 1)^(-1.200) * 0.9938^age
                dict(id = 'scr_over_k', kind = 'div', left = 'serum_creatinine', right = 0.9),
                dict(id = 'scr_min', kind = 'min', vars = ['scr_over_k', 1.0]),
                dict(id = 'scr_max', kind = 'max', vars = ['scr_over_k', 1.0]),
                dict(id = 'term_min', kind = 'pow', base = 'scr_min', exponent = -0.302),
                dict(id = 'term_max', kind = 'pow', base = 'scr_max', exponent = -1.2),
                dict(id = 'term_age', kind = 'pow', base = 0.9938, exponent = 'age'),
                dict(id = 'egfr_ckdepi_2021', kind = 'mul', scale = 142.0, vars = ['term_min', 'term_max', 'term_age']),
                # piecewise KDIGO stage from 7d ratio
                dict(
                    id = 'kdigo_stage_num',
                    kind = 'piecewise',
                    var = 'scr_ratio_7d',
                    cases = [
                        dict(op = 'gte', value = 3.0, result = 3.0),
                        dict(op = 'gte', value = 2.0, result = 2.0),
                        dict(op = 'gte', value = 1.5, result = 1.0),
                    ],
                    default = 0.0,
                ),
                # MELD-like ln + clamp
                dict(id = 'bili_clamped', kind = 'clamp', var = 'bilirubin', lo = 1.0),
                dict(id = 'ln_bili', kind = 'ln', var = 'bili_clamped', scale = 3.78),
            ],
            hypotheses = dict(
                acute_kidney_injury = hypothesis('KDIGO Acute Kidney Injury', [profile_entry('kdigo_aki_stage', 5, 5)], critical = True),
            ),
            rules = [
                forward_rule('KDIGO_48H', [cond('scr_delta_48h', 'gte', 0.3)], derive = 'kdigo_aki_stage', citation = 'KDIGO 2012 §2.1.1', quote = 'Increase in SCr by >=0.3 mg/dL within 48 hours'),
                forward_rule('KDIGO_7D', [cond('scr_ratio_7d', 'gte', 1.5)], derive = 'kdigo_aki_stage', citation = 'KDIGO 2012 §2.1.1', quote = 'Increase in SCr to >=1.5 times baseline within 7 days'),
                forward_rule('EGFR_LOW', [cond('egfr_ckdepi_2021', 'lt', 30.0)], derive = 'ckd_stage_4_5'),
                forward_rule('SHOCK_SUST', [cond('map_low_hours', 'gte', 1.0)], derive = 'sustained_shock'),
                forward_rule('DX_AKI', [cond('kdigo_aki_stage')], target = 'acute_kidney_injury', cf = 0.95, conclude = True, citation = 'KDIGO 2012', quote = 'AKI confirmed'),
            ],
        ),
        reactive_spec = dict(
            binds = [
                dict(name = 'raw_vanc_mg', op = 'linear', terms = [dict(var = 'weight_kg', coef = 15.0)]),
                dict(name = 'vanc_capped_mg', op = 'min', vars = ['raw_vanc_mg', 1500.0]),
                dict(name = 'sqrt_rr', op = 'sqrt', var = 'rr_sec'),
                dict(name = 'qtc_bazett', op = 'div', left = 'qt_ms', right = 'sqrt_rr'),
            ],
            rules = [
                reactive_rule('R_VANC_DOSE', salience = 20, conditions = [reactive_cond('hypothesis:acute_kidney_injury')], outputs = [dict(name = 'vanc_load', from_bind = 'vanc_capped_mg', unit = 'mg')]),
                reactive_rule('R_ABX_LATE', salience = 25, conditions = [reactive_cond('abx_delay_hours', 'gt', 1.0)], alerts = ['sepsis_1hr_bundle_breach']),
                reactive_rule('R_ODS_RISK', salience = 30, conditions = [reactive_cond('na_rate_24h', 'gt', 8.0)], alerts = ['osmotic_demyelination_risk']),
                reactive_rule('R_QTC_HIGH', salience = 25, conditions = [reactive_cond('qtc_bazett', 'gte', 500.0)], alerts = ['prolonged_qtc']),
            ],
        ),
    )

    # pass si creatinine in umol/l (88.4 -> 1.0 mg/dl, 221.0 -> 2.5 mg/dl over 36h) & weight in lb (264.55 lb = 120 kg)
    out = eng.run(
        measurements = dict(age = 60., bilirubin = 0.6, weight_kg = dict(value = 264.555, unit = 'lb'), qt_ms = 420., rr_sec = 0.64),
        series = dict(
            serum_creatinine = [
                dict(t = '2026-12-23T08:00:00Z', value = 88.4, unit = 'umol/L'),
                dict(t = '2026-12-24T20:00:00Z', value = 221.0, unit = 'umol/L'),
            ],
            map_mmhg = [
                dict(t = '2026-12-24T18:00:00Z', value = 60.),
                dict(t = '2026-12-24T19:00:00Z', value = 58.),
                dict(t = '2026-12-24T20:00:00Z', value = 59.),
            ],
            serum_sodium = [
                dict(t = '2026-12-24T08:00:00Z', value = 118.),
                dict(t = '2026-12-24T20:00:00Z', value = 124.),  # +6 mEq/L in 12h -> 12 mEq/L per 24h
            ],
        ),
        events = dict(
            carbapenem = ['2026-11-15T12:00:00Z'],
            sepsis_onset = ['2026-12-24T18:00:00Z'],
            abx_given = ['2026-12-24T19:45:00Z'],  # 1.75h > 1h
        ),
    )

    # verify exact CKD-EPI 2021 math (Scr=2.5, age=60, male -> 142 * 1^(-0.302) * (2.5/0.9)^(-1.2) * 0.9938^60)
    expected_egfr = 142.0 * ((2.5 / 0.9) ** -1.2) * (0.9938 ** 60)
    assert out['hypotheses']['computed_metrics']['egfr_ckdepi_2021'] == pytest.approx(expected_egfr, abs = 0.05)
    assert out['hypotheses']['computed_metrics']['kdigo_stage_num'] == pytest.approx(2.0)
    assert out['hypotheses']['computed_metrics']['ln_bili'] == pytest.approx(0.0, abs = 1e-4)  # clamp(0.6, lo=1.0) -> ln(1) = 0
    assert out['temporal']['features']['scr_delta_48h'] == pytest.approx(1.5, abs = 1e-3)
    assert out['temporal']['features']['scr_ratio_7d'] == pytest.approx(2.5, abs = 1e-3)
    assert out['temporal']['features']['map_low_hours'] == pytest.approx(2.0, abs = 1e-3)
    assert out['temporal']['features']['na_rate_24h'] == pytest.approx(12.0, abs = 1e-3)
    assert out['temporal']['features']['abx_delay_hours'] == pytest.approx(1.75, abs = 1e-3)
    assert [c['hypothesis_id'] for c in out['hypotheses']['concluded_hypotheses']] == ['acute_kidney_injury']
    assert out['hypotheses']['concluded_hypotheses'][0]['concluded_by'] in ('rule', 'score_and_rule')
    assert {'ckd_stage_4_5', 'sustained_shock'} <= {f['finding_id'] for f in out['hypotheses']['derived_findings']}
    assert out['reactive']['outputs']['vanc_load']['value'] == pytest.approx(1500.0)  # 120kg * 15 = 1800 -> capped at 1500
    assert {'sepsis_1hr_bundle_breach', 'osmotic_demyelination_risk', 'prolonged_qtc'} == set(out['reactive']['alerts'])
    assert len(out['unit_conversions']) >= 3

    # backward_chain traces missing raw inputs through nonlinear pow/min/max/mul dag
    bc = eng.hypotheses.backward_chain('ckd_stage_4_5', measurements = dict(age = 60.))
    assert bc['missing_inputs'] == ['serum_creatinine']

def test_calibration_audit_and_golden_verification_gate(tmp_path):
    # 1. Under-calibrated KB caught by calibration analyzer & conclusion_diagnostics
    undercal_kb = dict(
        name = 'undercalibrated',
        findings = dict(
            f_weak = finding('Weak finding', import_level = 3),
            f_distractor = finding('Distractor', import_level = 5),
        ),
        hypotheses = dict(
            h_weak = hypothesis('Weak Hyp', [profile_entry('f_weak', 2, 3)]),
        ),
        rules = [
            forward_rule('R_WEAK', [cond('f_weak')], target = 'h_weak', cf = 0.5),
        ],
    )
    cal = analyze_hypothesis_calibration(undercal_kb)
    assert not cal['h_weak']['profile_full_concludes'] and not cal['h_weak']['any_confirming_rule_concludes']
    audit_bad = audit_expert_kb(undercal_kb)
    assert any(e.code == 'unconcludable_hypothesis' for e in audit_bad.errors)
    res_diag = HypothesisEngine(undercal_kb).infer(present = ['f_weak'])
    assert res_diag['conclusion_diagnostics'][0]['blocking_reason'] == 'margin_shortfall'
    assert res_diag['conclusion_diagnostics'][0]['margin_shortfall'] > 0.

    # 2. Fixing calibration with KB-level config + rule conclude=True resolves it cleanly
    cal_fixed_kb = dict(
        name = 'calibrated_with_rule_conclude',
        config = dict(unexplained_penalty_scale = 0.0),
        findings = undercal_kb['findings'],
        hypotheses = undercal_kb['hypotheses'],
        rules = [
            forward_rule('R_WEAK', [cond('f_weak')], target = 'h_weak', cf = 0.5, conclude = True, citation = 'Guideline §1', quote = 'f_weak confirms h_weak'),
        ],
    )
    res_ok = HypothesisEngine(cal_fixed_kb).infer(present = ['f_weak', 'f_distractor'])
    assert [c['hypothesis_id'] for c in res_ok['concluded_hypotheses']] == ['h_weak']
    assert res_ok['concluded_hypotheses'][0]['concluded_by'] == 'rule'
    assert res_ok['fired_rules'][0]['citation'] == 'Guideline §1'
    assert audit_expert_kb(cal_fixed_kb, require_provenance = True).ok

    # 3. Static auditor catches cycles, dead CF, boundary hole, broken cross-engine bridge, same-salience conflict
    buggy_bundle = dict(
        hypotheses = dict(
            findings = dict(a = finding(), orphan = finding(), dead_der = finding(derived_only = True)),
            computed_metrics = [
                dict(id = 'm1', kind = 'linear', terms = [dict(var = 'm2', coef = 1.)]),
                dict(id = 'm2', kind = 'linear', terms = [dict(var = 'm1', coef = 1.)]),
            ],
            hypotheses = dict(h1 = hypothesis('H1', [profile_entry('a', 5, 5)])),
            rules = [
                forward_rule('R_DEAD', [cond('a')], target = 'h1', cf = 0.1),
                forward_rule('R_LO', [cond('x', 'lt', 10.)], derive = 'a'),
                forward_rule('R_HI', [cond('x', 'gt', 10.)], derive = 'a'),
            ],
        ),
        reactive = dict(
            rules = [
                reactive_rule('RX_BROKEN', salience = 10, conditions = [reactive_cond('hypothesis:typo_h1')], outputs = [dict(name = 'plan', value = 'A')]),
                reactive_rule('RX_COLLIDE', salience = 10, conditions = [reactive_cond('other_flag')], outputs = [dict(name = 'plan', value = 'B')]),
            ],
        ),
    )
    bug_audit = audit_expert_kb(buggy_bundle, require_provenance = True)
    err_codes = {e.code for e in bug_audit.errors}
    warn_codes = {w.code for w in bug_audit.warnings}
    assert {'metric_cycle', 'dead_rule_cf', 'underivable_finding', 'broken_bridge_hypothesis', 'missing_provenance'} <= err_codes
    assert {'orphan_finding', 'boundary_point_uncovered', 'same_salience_output_collision'} <= warn_codes

    # 4. Epistemic verification gate distinguishes self_consistent_only vs golden_verified vs failed
    clean_eng = ExpertEngine(
        hypothesis_kb = cal_fixed_kb,
        reactive_spec = dict(rules = [
            reactive_rule('RX_TX', salience = 20, conditions = [reactive_cond('hypothesis:h_weak'), reactive_cond('allergy', 'not_present')], outputs = [dict(name = 'tx', value = 'drug_a')], citation = 'Guideline §2', quote = 'Give drug_a unless allergic'),
            reactive_rule('RX_ALT', salience = 20, conditions = [reactive_cond('hypothesis:h_weak'), reactive_cond('allergy')], alerts = ['allergy_override'], outputs = [dict(name = 'tx', value = 'drug_b')], citation = 'Guideline §2', quote = 'Use drug_b if allergic'),
        ]),
    )
    rep_no_gold = verify_expert_kb(clean_eng, require_provenance = True)
    assert rep_no_gold.epistemic_status == 'self_consistent_only'
    assert rep_no_gold.passed and not rep_no_gold.is_clinically_verified

    golden = [
        VerificationCase(
            case_id = 'gold_no_allergy',
            tier = 'golden',
            guideline_quote = 'f_weak confirms h_weak; give drug_a unless allergic',
            present = ['f_weak'],
            exact_concluded = ['h_weak'],
            expected_outputs = dict(tx = 'drug_a'),
            must_fire_rules = ['R_WEAK', 'RX_TX'],
        ),
        VerificationCase(
            case_id = 'gold_allergy_flip',
            tier = 'golden',
            guideline_quote = 'Use drug_b if allergic',
            present = ['f_weak'],
            reactive_facts = ['allergy'],
            exact_concluded = ['h_weak'],
            must_alert = ['allergy_override'],
            expected_outputs = dict(tx = 'drug_b'),
            must_fire_rules = ['R_WEAK', 'RX_ALT'],
        ),
    ]
    suite_path = tmp_path / 'golden.yml'
    save_verification_suite(golden, suite_path)
    loaded = load_verification_suite(suite_path)
    rep_gold = verify_expert_kb(clean_eng, golden_cases = loaded, require_provenance = True)
    assert rep_gold.epistemic_status == 'golden_verified'
    assert rep_gold.is_clinically_verified
    assert rep_gold.rule_coverage['coverage_pct'] == 100.
    assert rep_gold.provenance_coverage['quote_pct'] == 100.

    # failing golden case flips status to failed
    bad_gold = [VerificationCase(case_id = 'wrong_expectation', tier = 'golden', present = ['f_weak'], expected_outputs = dict(tx = 'wrong_drug'))]
    rep_fail = verify_expert_kb(clean_eng, golden_cases = bad_gold)
    assert rep_fail.epistemic_status == 'failed' and not rep_fail.passed
