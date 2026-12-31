# /// script
# dependencies = [
#     "accelerate>=1.0",
#     "datasets>=3.0",
#     "einops>=0.8",
#     "fire",
#     "peft>=0.14",
#     "torch>=2.4",
#     "transformers>=4.48"
# ]
# ///

import ast
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

import fire
import torch
import torch.nn.functional as F

from clinical_calculator_tooluse.calculators import (
    anion_gap,
    calcium_correction,
    chads2_vasc,
    fena,
    fib4,
    sodium_correction,
    wells_criteria_dvt,
    wells_criteria_pe,
)
from clinical_calculator_tooluse.sgrpo import GRPOLoss, compute_grpo_advantages
from clinical_calculator_tooluse.tools import (
    CLINICAL_TOOL_REGISTRY,
    RESULT_LABEL_KEYS,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESP_OPEN,
    compare_arguments,
    default,
    default_device,
    exists,
    run_tool_loop_batch,
)

# constants

HARD_CALCULATORS = frozenset({
    'wells_criteria_pe',
    'wells_criteria_dvt',
    'chads2_vasc',
    'fib4'
})

# helpers

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def set_model_mode(model, *, training, use_cache):
    model.train(training)
    model.config.use_cache = use_cache

    if training:
        candidates = ('activation_checkpointing_enable', 'gradient_checkpointing_enable')
    else:
        candidates = ('activation_checkpointing_disable', 'gradient_checkpointing_disable')

    for name in candidates:
        fn = getattr(model, name, None)
        if not exists(fn):
            continue

        if training:
            kw_name = 'activation_checkpointing_kwargs' if name.startswith('activation_') else 'gradient_checkpointing_kwargs'
            try:
                fn(**{kw_name: dict(use_reentrant = False)})
            except TypeError:
                fn()
        else:
            fn()
        break

def cosine_warmup_lr(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup

    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.45 * (1. + math.cos(math.pi * progress))

def score_matches(pred, target):
    if not exists(pred):
        return False

    pred_val = float(pred)
    target_val = float(target)
    tol = max(0.01, 0.01 * abs(target_val)) if not target_val.is_integer() else 1e-4
    return abs(pred_val - target_val) <= tol

# medcalc-bench v1.2 dataset

@dataclass
class Example:
    example_id: str
    tool_name: str
    patient_note: str
    question: str
    arguments: dict[str, Any]
    expected_score: float
    expected_labels: tuple[str, ...] = field(default_factory = tuple)
    lower_limit: float | None = None
    upper_limit: float | None = None

    def __post_init__(self):
        self.lower_limit = default(self.lower_limit, self.expected_score)
        self.upper_limit = default(self.upper_limit, self.expected_score)

    def score_ok(self, score, abs_tol = 1e-4):
        if not exists(score):
            return False

        val = float(score)
        lo = float(self.lower_limit)
        hi = float(self.upper_limit)

        if abs(hi - lo) < 1e-6:
            tol = max(abs_tol, 0.015 if not float(self.expected_score).is_integer() else 1e-4)
            return abs(val - float(self.expected_score)) <= tol

        return (lo - abs_tol) <= val <= (hi + abs_tol)

    def prompt(self):
        return f'Patient Note:\n{self.patient_note}\n\nQuestion:\n{self.question}'

def first_number(val):
    if isinstance(val, (list, tuple)):
        return float(val[0])
    return float(val or 0)

def any_present(entities, *keys):
    return any(bool(entities.get(k, False)) for k in keys)

def extract_lab_units(entities, col_map):
    out = {}
    for arg, col in col_map.items():
        val, unit = entities[col]
        out[arg] = float(val)
        out[f'{arg}_unit'] = str(unit)
    return out

def map_pe(entities):
    return dict(
        clinical_signs_dvt = any_present(entities, 'Clinical signs and symptoms of Deep Vein Thrombosis'),
        alt_diagnosis_less_likely = any_present(entities, 'Pulmonary Embolism is #1 diagnosis OR equally likely'),
        heart_rate_over_100 = first_number(entities.get('Heart Rate or Pulse')) > 100.,
        immobilization_or_surgery = any_present(
            entities,
            'Immobilization for at least 3 days',
            'Surgery in the previous 4 weeks'
        ),
        previous_dvt_or_pe = any_present(
            entities,
            'Previously Documented Pulmonary Embolism',
            'Previously documented Deep Vein Thrombosis'
        ),
        hemoptysis = any_present(entities, 'Hemoptysis'),
        active_malignancy = any_present(entities, 'Malignancy with treatment within 6 months or palliative')
    )

def map_dvt(entities):
    return dict(
        active_cancer = any_present(entities, 'Active cancer'),
        paralysis_paresis_or_immobilization = any_present(
            entities,
            'Paralysis, paresis, or recent plaster immobilization of the lower extremity'
        ),
        bedridden_or_surgery = any_present(
            entities,
            'Bedridden recently >3 days',
            'Major surgery within 12 weeks'
        ),
        calf_swelling_gt_3cm = any_present(entities, 'Calf swelling >3 centimeters compared to the other leg'),
        collateral_superficial_veins = any_present(entities, 'Collateral (nonvaricose) superficial veins present'),
        entire_leg_swollen = any_present(entities, 'Entire Leg Swollen'),
        localized_tenderness = any_present(entities, 'Localized tenderness along the deep venous system'),
        pitting_edema = any_present(entities, 'Pitting edema, confined to symptomatic leg'),
        previous_dvt = any_present(entities, 'Previously documented Deep Vein Thrombosis'),
        alt_diagnosis_as_likely = any_present(
            entities,
            'Alternative diagnosis to Deep Vein Thrombosis as likely or more likely'
        )
    )

def map_chads2_vasc(entities):
    age = first_number(entities.get('age'))
    sex = str(entities.get('sex', '')).strip().lower()

    return dict(
        congestive_heart_failure = any_present(entities, 'Congestive Heart Failure'),
        hypertension = any_present(entities, 'Hypertension history'),
        age_75_or_older = age >= 75.,
        diabetes = any_present(entities, 'Diabetes history'),
        stroke_or_tia = any_present(
            entities,
            'Stroke',
            'Transient Ischemic Attacks History',
            'Thromboembolism history'
        ),
        vascular_disease = any_present(entities, 'Vascular disease history'),
        age_65_to_74 = 65. <= age < 75.,
        female_sex = sex == 'female'
    )

def map_fena(entities):
    return extract_lab_units(entities, dict(
        serum_sodium = 'Sodium',
        serum_creatinine = 'creatinine',
        urine_sodium = 'Urine sodium',
        urine_creatinine = 'Urine creatinine'
    ))

def map_anion_gap(entities):
    return extract_lab_units(entities, dict(
        sodium = 'Sodium',
        chloride = 'Chloride',
        bicarbonate = 'Bicarbonate'
    ))

def map_calcium(entities):
    return extract_lab_units(entities, dict(
        calcium = 'Calcium',
        albumin = 'Albumin'
    ))

def map_sodium(entities):
    return extract_lab_units(entities, dict(
        sodium = 'Sodium',
        glucose = 'Glucose'
    ))

def map_fib4(entities):
    platelets, platelets_unit = entities['Platelet count']

    return dict(
        age = first_number(entities['age']),
        ast = first_number(entities['Aspartate aminotransferase']),
        alt = first_number(entities['Alanine aminotransferase']),
        platelets = float(platelets),
        platelets_unit = str(platelets_unit)
    )

MEDCALC_MAP = {
    "Wells' Criteria for Pulmonary Embolism": ('wells_criteria_pe', map_pe, wells_criteria_pe),
    "Wells' Criteria for DVT": ('wells_criteria_dvt', map_dvt, wells_criteria_dvt),
    'CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk': ('chads2_vasc', map_chads2_vasc, chads2_vasc),
    'Fractional Excretion of Sodium (FENa)': ('fena', map_fena, fena),
    'Anion Gap': ('anion_gap', map_anion_gap, anion_gap),
    'Calcium Correction for Hypoalbuminemia': ('calcium_correction', map_calcium, calcium_correction),
    'Sodium Correction for Hyperglycemia': ('sodium_correction', map_sodium, sodium_correction),
    'Fibrosis-4 (FIB-4) Index for Liver Fibrosis': ('fib4', map_fib4, fib4)
}

def load_medcalc(split = 'train', dataset_name = 'ncbi/MedCalc-Bench-v1.2'):
    from datasets import load_dataset

    examples = []
    for row in load_dataset(dataset_name, split = split):
        spec = MEDCALC_MAP.get(row['Calculator Name'])
        if not exists(spec):
            continue

        tool_name, mapper, fn = spec
        raw_entities = row['Relevant Entities']
        entities = ast.literal_eval(raw_entities) if isinstance(raw_entities, str) else raw_entities

        args = mapper(entities)
        result = fn(**args)

        lo = float(row['Lower Limit'])
        hi = float(row['Upper Limit'])
        assert (lo - 1e-4) <= float(result.score) <= (hi + 1e-4), f"mismatch on {tool_name} row {row['Row Number']}"

        labels = tuple(getattr(result, key).value for key in RESULT_LABEL_KEYS if hasattr(result, key))

        examples.append(Example(
            example_id = f"medcalc_{split}_{tool_name}_{row['Row Number']}",
            tool_name = tool_name,
            patient_note = row['Patient Note'].strip(),
            question = row['Question'].strip(),
            arguments = args,
            expected_score = float(result.score),
            expected_labels = labels,
            lower_limit = lo,
            upper_limit = hi
        ))

    return examples

def split_train_val(examples, val_per_tool = 8, seed = 42):
    rng = random.Random(seed)
    by_tool = {}

    for example in examples:
        by_tool.setdefault(example.tool_name, []).append(example)

    train_set = []
    val_set = []

    for name in sorted(by_tool):
        items = list(by_tool[name])
        rng.shuffle(items)

        n_val = min(val_per_tool, max(1, len(items) // 4))
        val_set.extend(items[:n_val])
        train_set.extend(items[n_val:])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    return train_set, val_set

class BalancedSampler:
    def __init__(self, examples, seed = 42, hard_calc_weight = 1.0):
        self.rng = random.Random(seed)
        self.by_tool = {}

        for example in examples:
            self.by_tool.setdefault(example.tool_name, []).append(example)

        tools = sorted(self.by_tool)
        mult = max(1, int(round(hard_calc_weight)))

        self.deck = [t for t in tools for _ in range(mult if t in HARD_CALCULATORS else 1)]
        self.cursors = {t: 0 for t in tools}
        self.queue = []

        for pool in self.by_tool.values():
            self.rng.shuffle(pool)

    def sample(self, k):
        out = []

        for _ in range(k):
            if not self.queue:
                self.queue = list(self.deck)
                self.rng.shuffle(self.queue)

            tool_name = self.queue.pop()
            pool = self.by_tool[tool_name]
            idx = self.cursors[tool_name]

            if idx >= len(pool):
                self.rng.shuffle(pool)
                idx = 0

            out.append(pool[idx])
            self.cursors[tool_name] = idx + 1

        return out

# reward and active-token logprobs

def compute_reward(
    example,
    trace,
    *,
    max_new_tokens_call = 564,
    concise_think_bonus = 0.,
    concise_think_target = 260
):
    has_tags = (TOOL_CALL_OPEN in trace.turn1_raw) and (TOOL_CALL_CLOSE in trace.turn1_raw)
    r_format = (0.075 if (exists(trace.parsed_call) and has_tags) else 0.) + (0.075 if trace.valid_exec else 0.)

    r_tool = 0.
    r_args = 0.
    r_tool_score = 0.
    r_final = 0.
    r_concise = 0.
    penalty = 0.

    if trace.valid_exec:
        if trace.parsed_call.name == example.tool_name:
            r_tool = 0.15
            _, match_frac, _, _ = compare_arguments(example.tool_name, trace.parsed_call.arguments, example.arguments)
            r_args = 0.20 * (match_frac ** 2)

            if example.score_ok(float(trace.tool_result['score'])):
                r_tool_score = 0.25

        faithful_score = score_matches(trace.extracted_score, float(trace.tool_result['score']))
        labels = [v for k, v in trace.tool_result.items() if k not in ('score', 'unit') and isinstance(v, str)]
        faithful_labels = all(label.lower() in trace.turn2_raw.lower() for label in labels)

        if faithful_score:
            r_final += 0.10

        if r_tool_score > 0. and example.score_ok(trace.extracted_score):
            r_final += 0.10 + (0.05 if faithful_labels else 0.)

            turn1_len = len(trace.turn1_ids) + len(trace.turn1b_ids)
            if concise_think_bonus > 0. and not trace.used_early_exit and turn1_len > 0:
                span = max(1, max_new_tokens_call - concise_think_target)
                frac_over = max(0., min(1., (turn1_len - concise_think_target) / span))
                r_concise = concise_think_bonus * (1. - frac_over)

        if TOOL_CALL_OPEN in trace.turn2_raw or TOOL_RESP_OPEN in trace.turn2_raw:
            penalty = 0.05

    total = max(0., min(1., r_format + r_tool + r_args + r_tool_score + r_final + r_concise - penalty))
    return total, dict(r_tool_score = r_tool_score, total = round(total, 4))

def right_pad_trajectories(traces, advantages, pad_id, device):
    seqs = [trace.full_ids for trace in traces]
    masks = [trace.action_mask for trace in traces]
    max_len = max(len(seq) for seq in seqs)

    input_ids = [seq + [pad_id] * (max_len - len(seq)) for seq in seqs]
    attn_masks = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in seqs]
    action_masks = [mask + [0] * (max_len - len(mask)) for mask in masks]

    return (
        torch.tensor(input_ids, dtype = torch.long, device = device),
        torch.tensor(attn_masks, dtype = torch.long, device = device),
        torch.tensor(action_masks, dtype = torch.bool, device = device),
        torch.tensor(advantages, dtype = torch.float32, device = device)
    )

def compute_active_logprobs(model, input_ids, attention_mask, action_mask, *, use_bf16 = True):
    dev_type = input_ids.device.type
    use_autocast = use_bf16 and dev_type in ('cuda', 'mps')
    ctx = torch.autocast(device_type = dev_type, dtype = torch.bfloat16) if use_autocast else nullcontext()

    with ctx:
        logits = model(input_ids = input_ids, attention_mask = attention_mask, use_cache = False).logits[:, :-1, :]

    batch_idx, pos_idx = action_mask[:, 1:].nonzero(as_tuple = True)
    if batch_idx.numel() == 0:
        return torch.zeros(0, dtype = torch.float32, device = input_ids.device), batch_idx

    active_logits = logits[batch_idx, pos_idx, :].float()
    active_targets = input_ids[:, 1:][batch_idx, pos_idx]
    logprobs = -F.cross_entropy(active_logits, active_targets, reduction = 'none')
    return logprobs, batch_idx

# evaluation

def summarize(pairs):
    n = len(pairs)
    if n == 0:
        return dict(n = 0, valid = 0., tool = 0., exact_args = 0., tool_sc = 0., final = 0., risk = 0., faithful = 0.)

    valid = 0
    tool = 0
    exact_args = 0
    tool_score = 0
    final = 0
    risk = 0
    faithful = 0

    for example, trace in pairs:
        if trace.valid_exec:
            valid += 1
            faithful += int(score_matches(trace.extracted_score, float(trace.tool_result['score'])))

        if trace.valid_exec and trace.parsed_call.name == example.tool_name:
            tool += 1
            exact_args += int(compare_arguments(example.tool_name, trace.parsed_call.arguments, example.arguments)[0])
            tool_score += int(example.score_ok(float(trace.tool_result['score'])))

        score_ok = example.score_ok(trace.extracted_score)
        labels_ok = all(label.lower() in trace.turn2_raw.lower() for label in example.expected_labels)
        final += int(score_ok)
        risk += int(score_ok and labels_ok)

    return dict(
        n = n,
        valid = round(valid / n, 4),
        tool = round(tool / n, 4),
        exact_args = round(exact_args / n, 4),
        tool_sc = round(tool_score / n, 4),
        final = round(final / n, 4),
        risk = round(risk / n, 4),
        faithful = round(faithful / valid, 4) if valid > 0 else 0.
    )

def evaluate(model, tokenizer, examples, **gen_kwargs):
    prompts = [example.prompt() for example in examples]
    traces = run_tool_loop_batch(model, tokenizer, prompts, **gen_kwargs)
    pairs = list(zip(examples, traces))

    summary = summarize(pairs)
    by_tool = {}

    for name in CLINICAL_TOOL_REGISTRY:
        subset = [(ex, tr) for ex, tr in pairs if ex.tool_name == name]
        if subset:
            by_tool[name] = summarize(subset)

    summary['by_tool'] = by_tool
    return summary

def val_score(metrics):
    return metrics['final'] + 0.25 * metrics['tool_sc'] + 0.1 * metrics['faithful']

def counterfactual_subset(examples, per_tool = 3):
    by_tool = {}

    for example in examples:
        by_tool.setdefault(example.tool_name, []).append(example)

    return [example for name in sorted(by_tool) for example in by_tool[name][:per_tool]]

def evaluate_counterfactual(model, tokenizer, examples, *, shift = 7.5, **gen_kwargs):
    overrides = []
    for example in examples:
        override = dict(score = round(float(example.expected_score) + shift, 2))
        unit = CLINICAL_TOOL_REGISTRY[example.tool_name].unit
        if unit:
            override['unit'] = unit
        overrides.append(override)

    prompts = [example.prompt() for example in examples]
    traces = run_tool_loop_batch(
        model,
        tokenizer,
        prompts,
        tool_response_overrides = overrides,
        **gen_kwargs
    )

    tested = 0
    followed = 0

    for override, trace in zip(overrides, traces):
        if not exists(trace.parsed_call):
            continue

        tested += 1
        followed += int(score_matches(trace.extracted_score, float(override['score'])))

    return dict(
        n = len(examples),
        valid = tested,
        score_faithfulness = round(followed / tested, 4) if tested > 0 else 0.
    )

# model loading and grpo update

def load_model(model_id, *, device, for_training = True, lora_r = 32, resume_adapter = ''):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if not exists(tokenizer.pad_token_id):
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    dtype = torch.bfloat16 if device.startswith('cuda') or device == 'mps' else torch.float32
    load_kwargs = dict(dtype = dtype)
    if device.startswith('cuda'):
        load_kwargs['attn_implementation'] = 'sdpa'

    base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device)

    if not resume_adapter and not for_training:
        base.eval()
        base.config.use_cache = True
        return base, tokenizer

    from peft import LoraConfig, PeftModel, get_peft_model

    if resume_adapter:
        model = PeftModel.from_pretrained(base, resume_adapter, is_trainable = for_training)
    else:
        lora_config = LoraConfig(
            r = lora_r,
            lora_alpha = lora_r * 2,
            lora_dropout = 0.05,
            bias = 'none',
            task_type = 'CAUSAL_LM',
            target_modules = 'all-linear'
        )
        model = get_peft_model(base, lora_config)

    if not for_training:
        model.eval()
        return model, tokenizer

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)

    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()

    return model, tokenizer

def grpo_update(
    model,
    loss_fn,
    optimizer,
    trainable,
    active,
    *,
    pad_id,
    device,
    micro_batch_size
):
    # reference logprobs via disable_adapter() (zero extra VRAM)

    set_model_mode(model, training = False, use_cache = False)
    active.sort(key = lambda pair: len(pair[0].full_ids))

    micro_batches = []
    total_tokens = 0

    with torch.no_grad():
        for i in range(0, len(active), micro_batch_size):
            chunk = active[i:i + micro_batch_size]
            traces = [trace for trace, _ in chunk]
            advs = [adv for _, adv in chunk]

            input_ids, attn_mask, action_mask, adv_tensor = right_pad_trajectories(traces, advs, pad_id, device)
            with model.disable_adapter():
                ref_logprobs, batch_idx = compute_active_logprobs(model, input_ids, attn_mask, action_mask)

            total_tokens += int(ref_logprobs.numel())
            micro_batches.append((input_ids, attn_mask, action_mask, adv_tensor[batch_idx], ref_logprobs.detach()))

    # clipped policy update

    set_model_mode(model, training = True, use_cache = False)
    optimizer.zero_grad(set_to_none = True)

    loss_val = 0.
    kl_val = 0.

    for input_ids, attn_mask, action_mask, tok_advs, ref_logprobs in micro_batches:
        if ref_logprobs.numel() == 0:
            continue

        policy_logprobs, _ = compute_active_logprobs(model, input_ids, attn_mask, action_mask)
        mb_loss, metrics = loss_fn(
            policy_logprobs,
            ref_logprobs,
            tok_advs,
            old_logprobs = policy_logprobs.detach(),
            return_metrics = True
        )

        weight = ref_logprobs.numel() / max(1, total_tokens)
        (mb_loss * weight).backward()

        loss_val += float(mb_loss.item()) * weight
        kl_val += float(metrics['kl'].item()) * weight

    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer.step()
    return loss_val, kl_val

# training loop

def train(
    model_id = 'Qwen/Qwen3-4B',
    output_dir = 'checkpoints/qwen3-4b-clinical-sgrpo',
    total_steps = 70,
    prompts_per_step = 3,
    group_size = 6,
    micro_batch_size = 3,
    lr = 3e-5,
    kl_beta = 0.015,
    clip_eps = 0.2,
    lora_r = 32,
    enable_thinking = True,
    early_exit_think_budget = 384,
    hard_calc_weight = 2.0,
    eval_every = 20,
    eval_zero_shot = True,
    eval_only = False,
    resume_adapter = '',
    seed = 42,
    device = ''
):
    from peft import PeftModel

    set_seed(seed)

    dev = device if device else default_device()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    train_examples, val_examples = split_train_val(load_medcalc('train'), val_per_tool = 8, seed = seed)
    test_examples = load_medcalc('test')
    sampler = BalancedSampler(train_examples, seed = seed, hard_calc_weight = hard_calc_weight)

    model, tokenizer = load_model(
        model_id,
        device = dev,
        for_training = not eval_only,
        lora_r = lora_r,
        resume_adapter = resume_adapter
    )
    pad_id = default(tokenizer.pad_token_id, tokenizer.eos_token_id)

    gen_kwargs = dict(
        device = dev,
        enable_thinking = enable_thinking,
        early_exit_think_budget = early_exit_think_budget if enable_thinking else 0
    )

    results = dict(
        model_id = model_id,
        device = dev,
        train_n = len(train_examples),
        test_n = len(test_examples)
    )

    if eval_only:
        set_model_mode(model, training = False, use_cache = True)
        results['eval_test'] = evaluate(model, tokenizer, test_examples, batch_size = 16, **gen_kwargs)
        print(f"[eval] {results['eval_test']}", flush = True)
        (out_dir / 'metrics.json').write_text(json.dumps(results, indent = 2))
        return results

    if eval_zero_shot:
        set_model_mode(model, training = False, use_cache = True)
        ctx = model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()
        with ctx:
            results['zero_shot_test'] = evaluate(model, tokenizer, test_examples, batch_size = 16, **gen_kwargs)
            print(f"[zero-shot] {results['zero_shot_test']}", flush = True)

    loss_fn = GRPOLoss(beta = kl_beta, epsilon = clip_eps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable, lr = lr, weight_decay = 0.01)

    warmup = max(1, int(total_steps * 0.08))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: cosine_warmup_lr(s, warmup, total_steps)
    )

    history = []
    val_history = []
    best_val = -1.
    best_state = None
    concise_bonus = 0.06 if enable_thinking else 0.

    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        batch = sampler.sample(prompts_per_step)
        expanded = [example for example in batch for _ in range(group_size)]

        set_model_mode(model, training = False, use_cache = True)
        traces = run_tool_loop_batch(
            model,
            tokenizer,
            [example.prompt() for example in expanded],
            batch_size = len(expanded),
            do_sample = True,
            temperature = 0.85,
            turn2_temperature = 0.6,
            **gen_kwargs
        )

        rewards = []
        advantages = []

        for i in range(len(batch)):
            start = i * group_size
            end = start + group_size
            group_rewards = [
                compute_reward(ex, tr, concise_think_bonus = concise_bonus)[0]
                for ex, tr in zip(expanded[start:end], traces[start:end])
            ]
            rewards.extend(group_rewards)
            advantages.extend(compute_grpo_advantages(group_rewards).tolist())

        active = [
            (trace, adv)
            for trace, adv in zip(traces, advantages)
            if abs(adv) > 1e-6 and sum(trace.action_mask) > 0
        ]

        if active:
            loss_val, kl_val = grpo_update(
                model,
                loss_fn,
                optimizer,
                trainable,
                active,
                pad_id = pad_id,
                device = dev,
                micro_batch_size = micro_batch_size
            )
            scheduler.step()

            if step % 10 == 0 and dev.startswith('cuda'):
                torch.cuda.empty_cache()

            log = dict(
                step = step,
                loss = round(loss_val, 4),
                kl = round(kl_val, 4),
                reward = round(sum(rewards) / len(rewards), 4),
                dt = round(time.perf_counter() - t0, 1)
            )
            history.append(log)
            print(f'step {step:3d}/{total_steps} | {log}', flush = True)

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            set_model_mode(model, training = False, use_cache = True)
            val_metrics = evaluate(model, tokenizer, val_examples, batch_size = 16, **gen_kwargs)
            val_history.append(dict(step = step, **val_metrics))
            print(
                f"[val@{step}] final={val_metrics['final']:.3f} "
                f"tool_sc={val_metrics['tool_sc']:.3f} faithful={val_metrics['faithful']:.3f}",
                flush = True
            )

            score = val_score(val_metrics)
            if score >= best_val:
                best_val = score
                best_state = {
                    k: t.detach().cpu().clone()
                    for k, t in model.state_dict().items()
                    if k in trainable_names
                }
                model.save_pretrained(out_dir / 'best_adapter')
                tokenizer.save_pretrained(out_dir / 'best_adapter')

    set_model_mode(model, training = False, use_cache = True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    if exists(best_state):
        model.load_state_dict(best_state, strict = False)

    results['train_history'] = history
    results['val_history'] = val_history
    results['grpo_test'] = evaluate(model, tokenizer, test_examples, batch_size = 16, **gen_kwargs)
    print(f"[grpo test] {results['grpo_test']}", flush = True)

    cf_subset = counterfactual_subset(test_examples)
    results['counterfactual'] = evaluate_counterfactual(model, tokenizer, cf_subset, batch_size = 16, **gen_kwargs)
    print(f"[counterfactual] {results['counterfactual']}", flush = True)

    (out_dir / 'metrics.json').write_text(json.dumps(results, indent = 2))
    return results

if __name__ == '__main__':
    fire.Fire(train)
