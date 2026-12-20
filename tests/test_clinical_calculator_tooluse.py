import json
import math
import re
import pytest

import torch
from torch import nn
from torch.nn import Module

from x_transformers import TransformerWrapper, Decoder, AutoregressiveWrapper

from clinical_calculator_tooluse.calculators import (
    wells_criteria_pe, wells_criteria_dvt,
    PETwoTierRisk, PEThreeTierRisk,
    DVTTwoTierRisk, DVTThreeTierRisk,
    das28_esr, das28_crp, DAS28DiseaseActivity, cdai,
    chads2_vasc, CHADSVASCRecommendation,
    fena, FENaInterpretation,
    anion_gap, AnionGapInterpretation,
    calcium_correction, CalciumInterpretation,
    sodium_correction, SodiumInterpretation,
    fib4, FIB4Risk
)
from clinical_calculator_tooluse.sgrpo import (
    GRPOLoss,
    SGRPOLoss,
    compute_grpo_advantages,
    compute_sgrpo_advantages,
    generate_sgrpo_rollouts
)
from clinical_calculator_tooluse.tools import (
    CLINICAL_TOOL_REGISTRY,
    EARLY_EXIT_TOOL_BRIDGE,
    TOOL_RESP_OPEN,
    ToolCall,
    ToolRunTrace,
    compare_arguments,
    execute_tool_call,
    extract_score_from_answer,
    format_final_answer,
    format_tool_call,
    parse_tool_call,
    run_tool_loop_batch
)
from clinical_calculator_tooluse.transformer import Attention
from train_grpo import (
    BalancedSampler,
    Example,
    MEDCALC_MAP,
    compute_active_logprobs,
    compute_reward,
    evaluate,
    evaluate_counterfactual,
    right_pad_trajectories
)

# helpers

def exists(val):
    return val is not None

# mocks

class MockTokenizer:
    eos_token_id = 0

    def encode(self, text, return_tensors = 'pt'):
        return torch.tensor([[1, 2, 3]])

class HFCompatibleModel(Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def generate(
        self,
        input_ids,
        max_new_tokens,
        do_sample = True,
        pad_token_id = None,
        return_dict_in_generate = False
    ):
        out = self.model.generate(
            input_ids,
            seq_len = max_new_tokens,
            eos_token = pad_token_id
        )

        if not return_dict_in_generate:
            return out

        class Output: pass
        ret = Output()
        ret.sequences = out
        return ret

class ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens = False):
        return [b + 2 for b in text.encode('utf-8')]

    def decode(self, ids, skip_special_tokens = True):
        return bytes(i - 2 for i in ids if i >= 2).decode('utf-8', errors = 'ignore')

class TinyLM(Module):
    def __init__(self, vocab = 32, dim = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask = None, use_cache = False):
        class Out: pass
        out = Out()
        out.logits = self.head(self.emb(input_ids))
        return out

class ScriptedToolModel(Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer

    def generate(self, input_ids, attention_mask = None, max_new_tokens = 64, **kwargs):
        outs = []

        for row in input_ids:
            text = self.tokenizer.decode(row.tolist())

            if TOOL_RESP_OPEN in text:
                match = re.search(r'<tool_response>\s*(\{.*?\})\s*</tool_response>', text, re.DOTALL)
                res = json.loads(match.group(1))
                reply = f"Anion Gap: {res['score']} mEq/L ({res.get('interpretation', '')})."
            elif EARLY_EXIT_TOOL_BRIDGE.strip() in text:
                reply = format_tool_call('anion_gap', dict(sodium = 140, chloride = 100, bicarbonate = 18))
            else:
                reply = '<think>checking electrolytes...'

            gen = (self.tokenizer.encode(reply) + [self.tokenizer.eos_token_id])[:max_new_tokens]
            outs.append(row.tolist() + gen)

        max_len = max(len(o) for o in outs)
        return torch.tensor([o + [0] * (max_len - len(o)) for o in outs], dtype = torch.long)

# calculators

def test_wells_criteria_pe():
    low = wells_criteria_pe()
    assert low.score == 0.0
    assert low.two_tier_risk == PETwoTierRisk.UNLIKELY
    assert low.three_tier_risk == PEThreeTierRisk.LOW

    mod = wells_criteria_pe(heart_rate_over_100 = True, hemoptysis = True)
    assert mod.score == 2.5
    assert mod.two_tier_risk == PETwoTierRisk.UNLIKELY
    assert mod.three_tier_risk == PEThreeTierRisk.MODERATE

    high = wells_criteria_pe(
        clinical_signs_dvt = True,
        alt_diagnosis_less_likely = True,
        active_malignancy = True
    )
    assert high.score == 7.0
    assert high.two_tier_risk == PETwoTierRisk.LIKELY
    assert high.three_tier_risk == PEThreeTierRisk.HIGH

def test_wells_criteria_dvt():
    low = wells_criteria_dvt(active_cancer = True, alt_diagnosis_as_likely = True)
    assert low.score == -1
    assert low.two_tier_risk == DVTTwoTierRisk.UNLIKELY
    assert low.three_tier_risk == DVTThreeTierRisk.LOW

    mod = wells_criteria_dvt(active_cancer = True)
    assert mod.score == 1
    assert mod.two_tier_risk == DVTTwoTierRisk.UNLIKELY
    assert mod.three_tier_risk == DVTThreeTierRisk.MODERATE

    high = wells_criteria_dvt(
        active_cancer = True,
        entire_leg_swollen = True,
        previous_dvt = True
    )
    assert high.score == 3
    assert high.two_tier_risk == DVTTwoTierRisk.LIKELY
    assert high.three_tier_risk == DVTThreeTierRisk.HIGH

def test_chads2_vasc():
    assert chads2_vasc() == (0, CHADSVASCRecommendation.NONE)
    assert chads2_vasc(female_sex = True) == (1, CHADSVASCRecommendation.NONE)
    assert chads2_vasc(hypertension = True) == (1, CHADSVASCRecommendation.CONSIDER)
    assert chads2_vasc(female_sex = True, hypertension = True) == (2, CHADSVASCRecommendation.CONSIDER)

    high = chads2_vasc(stroke_or_tia = True, age_75_or_older = True, diabetes = True)
    assert high == (5, CHADSVASCRecommendation.RECOMMENDED)

def test_rheumatology_calculators():
    esr = das28_esr(tender_count = 8, swollen_count = 4, esr = 30, global_health = 50)
    assert math.isclose(esr.score, 5.22, abs_tol = 0.01)
    assert esr.disease_activity == DAS28DiseaseActivity.HIGH

    crp = das28_crp(tender_count = 8, swollen_count = 4, crp = 10, global_health = 50)
    assert math.isclose(crp.score, 4.67, abs_tol = 0.01)
    assert crp.disease_activity == DAS28DiseaseActivity.MODERATE

    cdai_res = cdai(tender_count = 4, swollen_count = 2, patient_global = 3.5, provider_global = 2.5)
    assert cdai_res.score == 12.0
    assert cdai_res.disease_activity == DAS28DiseaseActivity.MODERATE

def test_lab_calculators_and_units():
    fe = fena(
        serum_sodium = 142,
        serum_creatinine = 3.2,
        urine_sodium = 8,
        urine_creatinine = 200
    )
    assert math.isclose(fe.score, 0.09014, abs_tol = 1e-4)
    assert fe.interpretation == FENaInterpretation.PRERENAL

    fe_si = fena(
        serum_sodium = 142,
        serum_creatinine = 3.2 * 88.4,
        urine_sodium = 8,
        urine_creatinine = 200 * 88.4,
        serum_creatinine_unit = 'umol/L',
        urine_creatinine_unit = 'umol/L'
    )
    assert math.isclose(fe_si.score, fe.score, rel_tol = 1e-5)

    ag = anion_gap(sodium = 140, chloride = 100, bicarbonate = 18)
    assert math.isclose(ag.score, 22.0, abs_tol = 1e-6)
    assert ag.interpretation == AnionGapInterpretation.HIGH

    ca = calcium_correction(calcium = 8.6, albumin = 4.2)
    assert math.isclose(ca.score, 8.44, abs_tol = 1e-4)
    assert ca.interpretation == CalciumInterpretation.HYPOCALCEMIA

    ca_si = calcium_correction(
        calcium = 2.15,
        albumin = 32,
        calcium_unit = 'mmol/L',
        albumin_unit = 'g/L'
    )
    assert math.isclose(ca_si.score, 2.15 * 4.008 + 0.8 * (4.0 - 3.2), abs_tol = 1e-4)

    na = sodium_correction(sodium = 139.0, glucose = 599.0)
    assert math.isclose(na.score, 150.976, abs_tol = 1e-3)
    assert na.interpretation == SodiumInterpretation.HYPERNATREMIA

    f4 = fib4(age = 43, ast = 1111, alt = 1020, platelets = 217000, platelets_unit = '/uL')
    assert math.isclose(f4.score, 6.89323, abs_tol = 1e-3)
    assert f4.risk == FIB4Risk.HIGH

    for val, unit in ((217, '10^9/L'), (21.7, '10^4/uL')):
        f4_alt = fib4(age = 43, ast = 1111, alt = 1020, platelets = val, platelets_unit = unit)
        assert math.isclose(f4_alt.score, f4.score, rel_tol = 1e-5)

# sgrpo and transformer

def test_sgrpo():
    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(dim = 256, depth = 2, heads = 4)
    )
    hf_model = HFCompatibleModel(AutoregressiveWrapper(model))
    prompt = torch.randint(0, 20000, (1, 10))

    rollouts = generate_sgrpo_rollouts(
        hf_model,
        MockTokenizer(),
        prompt,
        m = 2,
        max_new_tokens = 20
    )
    assert len(rollouts) == 3
    assert rollouts[-1]['is_full']
    assert all('position' in r and 'sequence' in r for r in rollouts)

    advantages = compute_sgrpo_advantages([True, False, True])
    assert advantages.shape == (3,)
    assert torch.allclose(advantages.sum(), torch.tensor(0.))

    loss_fn = SGRPOLoss(beta = 0.04, epsilon = 0.2)
    policy_logprobs = torch.randn(3, requires_grad = True)
    loss = loss_fn(policy_logprobs, torch.randn(3), advantages)
    assert loss.ndim == 0

    loss.backward()
    assert exists(policy_logprobs.grad)

def test_sgrpo_loss_with_mask():
    loss_fn = SGRPOLoss(beta = 0.04, epsilon = 0.2)
    policy_logprobs = torch.randn(2, 5, requires_grad = True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype = torch.bool)

    loss = loss_fn(policy_logprobs, torch.randn(2, 5), torch.randn(2, 5), mask = mask)
    assert loss.ndim == 0

    loss.backward()
    assert exists(policy_logprobs.grad)

def test_attention_transformer():
    attn = Attention(dim = 256, heads = 4, causal = True, num_null_kv = 2)
    out = attn(torch.randn(2, 16, 256))
    assert out.shape == (2, 16, 256)

# tools

@pytest.mark.parametrize('name, args', [
    ('wells_criteria_pe', dict(clinical_signs_dvt = True, heart_rate_over_100 = True)),
    ('wells_criteria_dvt', dict(active_cancer = True, alt_diagnosis_as_likely = True)),
    ('chads2_vasc', dict(hypertension = True, age_75_or_older = True, female_sex = True)),
    ('fena', dict(serum_sodium = 140, serum_creatinine = 2.0, urine_sodium = 15, urine_creatinine = 120)),
    ('anion_gap', dict(sodium = 140, chloride = 100, bicarbonate = 20)),
    ('calcium_correction', dict(calcium = 7.8, albumin = 2.5)),
    ('sodium_correction', dict(sodium = 130, glucose = 500)),
    ('fib4', dict(age = 55, ast = 80, alt = 64, platelets = 150, platelets_unit = '10^9/L')),
    ('das28_esr', dict(tender_count = 8, swollen_count = 4, esr = 30, global_health = 50)),
    ('das28_crp', dict(tender_count = 8, swollen_count = 4, crp = 10, global_health = 50)),
    ('cdai', dict(tender_count = 4, swollen_count = 2, patient_global = 3.5, provider_global = 2.5))
])
def test_tool_roundtrip(name, args):
    schema = CLINICAL_TOOL_REGISTRY[name].to_openai_schema()
    assert schema['function']['name'] == name

    parsed = parse_tool_call('<think>extract</think>\n' + format_tool_call(name, args))
    assert exists(parsed) and parsed.name == name

    res = execute_tool_call(parsed)
    assert 'error' not in res

    extracted = extract_score_from_answer(format_final_answer(name, res))
    assert math.isclose(extracted, float(res['score']), rel_tol = 1e-3, abs_tol = 1e-3)

def test_unit_normalization_and_answer_parsing():
    exact, frac, _, _ = compare_arguments(
        'calcium_correction',
        dict(calcium = 2.15, calcium_unit = 'mmol/L', albumin = 32, albumin_unit = 'g/L'),
        dict(calcium = 2.15 * 4.008, albumin = 3.2)
    )
    assert exact and frac == 1.0

    exact_plt, _, _, _ = compare_arguments(
        'fib4',
        dict(age = 43, ast = 1111, alt = 1020, platelets = 217, platelets_unit = '10^9/L'),
        dict(age = 43, ast = 1111, alt = 1020, platelets = 217000, platelets_unit = '/uL')
    )
    assert exact_plt

    assert 'error' in execute_tool_call(ToolCall('unknown_tool', {}))

    ref_range_txt = 'Corrected sodium is **108.66 mEq/L** (normal range 135-145 mEq/L).'
    assert math.isclose(extract_score_from_answer(ref_range_txt), 108.66, abs_tol = 1e-6)
    assert extract_score_from_answer("Wells' Criteria for DVT: **-2** (DVT Unlikely; Low Risk).") == -2.0

# grpo

def test_reward_gates_on_tool_execution():
    example = Example(
        example_id = 'fena_1',
        tool_name = 'fena',
        patient_note = 'Na 142, Cr 3.2, UNa 8, UCr 200.',
        question = 'What is the FENa?',
        arguments = dict(
            serum_sodium = 142,
            serum_creatinine = 3.2,
            urine_sodium = 8,
            urine_creatinine = 200
        ),
        expected_score = 0.09014,
        expected_labels = ('Prerenal',),
        lower_limit = 0.08563,
        upper_limit = 0.09465
    )

    no_tool = ToolRunTrace(
        prompt_user = example.prompt(),
        turn1_raw = 'FENa is 0.09014%.',
        extracted_score = 0.09014
    )
    assert compute_reward(example, no_tool)[0] == 0.0

    call = ToolCall('fena', example.arguments)
    res = execute_tool_call(call)
    turn2 = format_final_answer('fena', res)

    good = ToolRunTrace(
        prompt_user = example.prompt(),
        turn1_raw = format_tool_call('fena', example.arguments),
        parsed_call = call,
        tool_result = res,
        turn2_raw = turn2,
        extracted_score = extract_score_from_answer(turn2)
    )
    assert math.isclose(compute_reward(example, good)[0], 1.0, abs_tol = 1e-6)

def test_active_logprobs_and_grpo_backward():
    adv = compute_grpo_advantages([0.0, 0.4, 1.0, 1.0])
    assert torch.allclose(adv.sum(), torch.tensor(0.0), atol = 1e-5)
    assert torch.allclose(compute_grpo_advantages([1.0, 1.0]), torch.zeros(2))

    model = TinyLM()
    t1 = ToolRunTrace('p', prompt_ids = [1, 2, 3], turn1_ids = [4, 5], resp_ids = [6, 7], turn2_ids = [8, 9])
    t2 = ToolRunTrace('p', prompt_ids = [1, 2], turn1_ids = [10, 11, 12])

    input_ids, attn_mask, action_mask, advs = right_pad_trajectories(
        [t1, t2],
        [1.0, -1.0],
        pad_id = 0,
        device = 'cpu'
    )
    policy_logprobs, batch_idx = compute_active_logprobs(
        model,
        input_ids,
        attn_mask,
        action_mask,
        use_bf16 = False
    )
    assert policy_logprobs.shape == (7,)

    loss_fn = GRPOLoss(beta = 0.02)
    loss, metrics = loss_fn(
        policy_logprobs,
        policy_logprobs.detach() - 0.1,
        advs[batch_idx],
        old_logprobs = policy_logprobs.detach(),
        return_metrics = True
    )
    assert loss.ndim == 0 and metrics['kl'] > 0

    loss.backward()
    assert exists(model.head.weight.grad)

def test_medcalc_mapper_and_balanced_sampler():
    _, mapper, fn = MEDCALC_MAP['Fractional Excretion of Sodium (FENa)']
    args = mapper({
        'Sodium': (142, 'mEq/L'),
        'creatinine': (3.2, 'mg/dL'),
        'Urine sodium': (8, 'mEq/L'),
        'Urine creatinine': (200, 'mg/dL')
    })
    assert math.isclose(fn(**args).score, 0.09014, abs_tol = 1e-4)

    tools = ('fena', 'anion_gap', 'calcium_correction')
    examples = [Example(f'{t}_{i}', t, 'n', 'q', {}, 1.0) for t in tools for i in range(4)]

    batch = BalancedSampler(examples, seed = 1).sample(9)
    counts = {t: sum(ex.tool_name == t for ex in batch) for t in tools}
    assert counts == dict(fena = 3, anion_gap = 3, calcium_correction = 3)

def test_end_to_end_early_exit_eval_and_counterfactual():
    tokenizer = ByteTokenizer()
    model = ScriptedToolModel(tokenizer)

    example = Example(
        example_id = 'ag_1',
        tool_name = 'anion_gap',
        patient_note = 'Na 140, Cl 100, HCO3 18.',
        question = 'What is the anion gap?',
        arguments = dict(sodium = 140, chloride = 100, bicarbonate = 18),
        expected_score = 22.0,
        expected_labels = ('High Anion Gap',)
    )

    traces = run_tool_loop_batch(
        model,
        tokenizer,
        [example.prompt()],
        device = 'cpu',
        enable_thinking = True,
        early_exit_think_budget = 64
    )
    trace = traces[0]

    assert trace.used_early_exit and trace.valid_exec
    assert trace.tool_result['score'] == 22 and trace.extracted_score == 22.0
    assert len(trace.full_ids) == len(trace.action_mask)

    ee_start = len(trace.prompt_ids) + len(trace.turn1_ids)
    ee_end = ee_start + len(trace.early_exit_ids)
    assert trace.action_mask[ee_start:ee_end] == [0] * len(trace.early_exit_ids)

    metrics = evaluate(
        model,
        tokenizer,
        [example],
        device = 'cpu',
        enable_thinking = True,
        early_exit_think_budget = 64
    )
    assert metrics['valid'] == 1.0 and metrics['final'] == 1.0 and metrics['risk'] == 1.0

    cf = evaluate_counterfactual(
        model,
        tokenizer,
        [example],
        device = 'cpu',
        enable_thinking = True,
        early_exit_think_budget = 64
    )
    assert cf['score_faithfulness'] == 1.0
