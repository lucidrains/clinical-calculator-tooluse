# /// script
# dependencies = [
#     "accelerate>=1.0",
#     "einops>=0.8",
#     "fire",
#     "nimporter-plus>=0.0.10",
#     "peft>=0.14",
#     "torch>=2.4",
#     "transformers>=4.48"
# ]
# ///

import json
import os
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import fire
import torch

from clinical_calculator_tooluse.expert_clinical import (
    ExpertExample,
    build_expert_dataset,
    save_expert_dataset,
)
from clinical_calculator_tooluse.sgrpo import GRPOLoss, compute_grpo_advantages
from clinical_calculator_tooluse.tools import (
    EXPERT_CALCULATOR_REGISTRY,
    EXPERT_CALCULATOR_SYSTEM_PROMPT,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESP_OPEN,
    canonicalize_arguments,
    default,
    default_device,
    exists,
    run_tool_loop_batch,
)
from train_grpo import (
    cosine_warmup_lr,
    grpo_update,
    load_model,
    set_model_mode,
    set_seed,
)

# helpers

def norm_text(text: str) -> str:
    return re.sub(r'[\s_\-]+', ' ', text.lower()).strip()

def label_mentioned(text: str, label: str) -> bool:
    if not text or not label:
        return False
    if label.lower() in text.lower():
        return True
    return norm_text(label) in norm_text(text)

def numeric_mentioned(text: str, target: float, tol: float = 0.015) -> bool:
    if not text:
        return False

    cleaned = re.sub(r'<tool_response>.*?</tool_response>', '', text, flags = re.DOTALL)
    for m in re.findall(r'-?\d+(?:\.\d+)?', cleaned):
        try:
            if abs(float(m) - float(target)) <= tol:
                return True
        except ValueError:
            continue

    return False

def set_f1(gt: set[str], pred: set[str]) -> float:
    return (2. * len(gt & pred)) / max(1, len(gt) + len(pred)) if (gt or pred) else 1.

# argument matching and reward

def compare_expert_arguments(
    tool_name: str,
    pred_args: dict[str, Any],
    gt_args: dict[str, Any],
    *,
    abs_tol: float = 0.05,
    rel_tol: float = 0.02,
) -> tuple[bool, float]:
    spec = EXPERT_CALCULATOR_REGISTRY[tool_name]
    try:
        pred = canonicalize_arguments(tool_name, pred_args, EXPERT_CALCULATOR_REGISTRY)
        target = canonicalize_arguments(tool_name, gt_args, EXPERT_CALCULATOR_REGISTRY)
    except Exception:
        return False, 0.

    active_keys = [
        k for k, (_, def_val) in spec.params.items()
        if target.get(k) != def_val or pred.get(k) != def_val
    ]
    if not active_keys:
        return True, 1.

    matched = 0
    for k in active_keys:
        tv = target.get(k)
        pv = pred.get(k)
        if isinstance(tv, bool):
            ok = bool(pv) == tv
        elif isinstance(tv, (int, float)) and isinstance(pv, (int, float)):
            tol = max(abs_tol, rel_tol * abs(float(tv)))
            ok = abs(float(pv) - float(tv)) <= tol
        else:
            ok = str(pv).strip().lower() == str(tv).strip().lower()
        matched += int(ok)

    frac = matched / len(active_keys)
    return matched == len(active_keys), frac

def compare_expert_result(
    tool_name: str,
    pred_res: dict[str, Any],
    gt_res: dict[str, Any],
    *,
    cf_tol: float = 0.005,
    abr_dx_weight: float = 0.5,
    abr_ab_weight: float = 0.25,
    abr_aki_weight: float = 0.25,
    cv_dx_weight: float = 0.6,
    cv_ac_weight: float = 0.4,
    hor_dx_weight: float = 0.6,
    hor_mgmt_weight: float = 0.4,
) -> tuple[bool, float]:
    if not pred_res or 'error' in pred_res:
        return False, 0.

    if tool_name == 'antimicrobial_expert':
        checks = (
            pred_res.get('primary_organism') == gt_res.get('primary_organism'),
            abs(float(pred_res.get('primary_cf', -1.)) - float(gt_res.get('primary_cf', 0.))) <= cf_tol,
            pred_res.get('severity') == gt_res.get('severity'),
            pred_res.get('recommended_therapy') == gt_res.get('recommended_therapy'),
        )
        return all(checks), sum(checks) / len(checks)

    gt_dx = set(gt_res.get('concluded_diagnoses', []))
    pr_dx = set(pred_res.get('concluded_diagnoses', []))
    dx_f1 = set_f1(gt_dx, pr_dx)

    if tool_name == 'acid_base_renal_expert':
        ab_ok = float(pred_res.get('acid_base_status') == gt_res.get('acid_base_status'))
        aki_ok = float(pred_res.get('aki_etiology') == gt_res.get('aki_etiology'))
        exact = (gt_dx == pr_dx) and ab_ok == 1. and aki_ok == 1.
        return exact, abr_dx_weight * dx_f1 + abr_ab_weight * ab_ok + abr_aki_weight * aki_ok

    if tool_name == 'cardiopulm_vte_expert':
        ac_ok = float(pred_res.get('anticoagulation_decision') == gt_res.get('anticoagulation_decision'))
        exact = (gt_dx == pr_dx) and ac_ok == 1.
        return exact, cv_dx_weight * dx_f1 + cv_ac_weight * ac_ok

    if tool_name == 'hepato_onco_rheum_expert':
        gt_m = set(gt_res.get('management', []))
        pr_m = set(pred_res.get('management', []))
        m_f1 = set_f1(gt_m, pr_m)
        exact = (gt_dx == pr_dx) and (gt_m == pr_m)
        return exact, hor_dx_weight * dx_f1 + hor_mgmt_weight * m_f1

    return False, 0.

def extract_response_labels(tool_name: str, result: dict[str, Any]) -> tuple[list[str], float | None]:
    if not result or 'error' in result:
        return [], None

    if tool_name == 'antimicrobial_expert':
        labels = [
            str(result.get('primary_organism', '')),
            str(result.get('severity', '')),
            str(result.get('recommended_therapy', '')),
        ]
        cf = float(result['primary_cf']) if 'primary_cf' in result else None
        return [x for x in labels if x], cf

    if tool_name == 'acid_base_renal_expert':
        labels = list(result.get('concluded_diagnoses', [])) + [
            str(result.get('acid_base_status', '')),
            str(result.get('aki_etiology', '')),
        ]
        return [x for x in labels if x], None

    if tool_name == 'cardiopulm_vte_expert':
        labels = list(result.get('concluded_diagnoses', [])) + [
            str(result.get('anticoagulation_decision', '')),
        ]
        return [x for x in labels if x], None

    if tool_name == 'hepato_onco_rheum_expert':
        labels = list(result.get('concluded_diagnoses', [])) + list(result.get('management', []))
        return [x for x in labels if x], None

    return [], None

def check_turn2_faithfulness(
    tool_name: str,
    tool_result: dict[str, Any],
    turn2_raw: str,
    *,
    numeric_tol: float = 0.015,
) -> tuple[bool, float]:
    labels, exact_cf = extract_response_labels(tool_name, tool_result)
    checks = [label_mentioned(turn2_raw, lbl) for lbl in labels]
    if exists(exact_cf):
        checks.append(numeric_mentioned(turn2_raw, exact_cf, tol = numeric_tol))
    if not checks:
        return False, 0.
    return all(checks), sum(checks) / len(checks)

def compute_expert_reward(
    example: ExpertExample,
    trace,
    *,
    format_tag_weight: float = 0.075,
    format_exec_weight: float = 0.075,
    faithful_weight: float = 0.10,
    tool_weight: float = 0.15,
    arg_weight: float = 0.20,
    out_weight: float = 0.25,
    final_weight: float = 0.15,
    partial_scale: float = 0.6,
    tag_leak_penalty: float = 0.05,
    digits: int = 4,
) -> tuple[float, dict[str, float]]:
    has_tags = (TOOL_CALL_OPEN in trace.turn1_raw) and (TOOL_CALL_CLOSE in trace.turn1_raw)
    r_format = (format_tag_weight if (exists(trace.parsed_call) and has_tags) else 0.) + (format_exec_weight if trace.valid_exec else 0.)

    r_tool = 0.
    r_args = 0.
    r_tool_out = 0.
    r_final = 0.
    penalty = 0.

    if trace.valid_exec:
        called_name = trace.parsed_call.name
        _, faithful_frac = check_turn2_faithfulness(called_name, trace.tool_result, trace.turn2_raw)
        r_final += faithful_weight * faithful_frac

        if called_name == example.tool_name:
            r_tool = tool_weight
            _, arg_frac = compare_expert_arguments(example.tool_name, trace.parsed_call.arguments, example.arguments)
            r_args = arg_weight * arg_frac

            out_exact, out_frac = compare_expert_result(example.tool_name, trace.tool_result, example.expected_result)
            r_tool_out = out_weight * (1. if out_exact else partial_scale * out_frac)

            if out_exact:
                gt_all, gt_frac = check_turn2_faithfulness(example.tool_name, example.expected_result, trace.turn2_raw)
                r_final += final_weight * (1. if gt_all else partial_scale * gt_frac)

        if TOOL_CALL_OPEN in trace.turn2_raw or TOOL_RESP_OPEN in trace.turn2_raw:
            penalty = tag_leak_penalty

    total = max(0., min(1., r_format + r_tool + r_args + r_tool_out + r_final - penalty))
    return total, dict(
        r_format = round(r_format, digits),
        r_tool = round(r_tool, digits),
        r_args = round(r_args, digits),
        r_tool_out = round(r_tool_out, digits),
        r_final = round(r_final, digits),
        total = round(total, digits),
    )

# sampler and evaluation

class ExpertBalancedSampler:
    def __init__(self, examples: list[ExpertExample], seed: int = 42):
        self.rng = random.Random(seed)
        self.by_tool: dict[str, list[ExpertExample]] = {}
        for ex in examples:
            self.by_tool.setdefault(ex.tool_name, []).append(ex)

        self.tools = sorted(self.by_tool)
        for pool in self.by_tool.values():
            self.rng.shuffle(pool)

        self.cursors = {t: 0 for t in self.tools}
        self.queue: list[str] = []

    def sample(self, k: int) -> list[ExpertExample]:
        out = []
        for _ in range(k):
            if not self.queue:
                self.queue = list(self.tools)
                self.rng.shuffle(self.queue)

            tool = self.queue.pop()
            pool = self.by_tool[tool]
            idx = self.cursors[tool]
            if idx >= len(pool):
                self.rng.shuffle(pool)
                idx = 0

            out.append(pool[idx])
            self.cursors[tool] = idx + 1

        return out

def summarize_expert(pairs: list[tuple[ExpertExample, Any]], *, digits: int = 4) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return dict(n = 0, valid = 0., tool = 0., arg_acc = 0., tool_exact = 0., final_exact = 0., faithful = 0., reward = 0.)

    valid = 0
    tool = 0
    arg_acc_sum = 0.
    tool_exact = 0
    final_exact = 0
    faithful = 0
    reward_sum = 0.

    for ex, tr in pairs:
        rew, _ = compute_expert_reward(ex, tr)
        reward_sum += rew

        if tr.valid_exec:
            valid += 1
            f_all, _ = check_turn2_faithfulness(tr.parsed_call.name, tr.tool_result, tr.turn2_raw)
            faithful += int(f_all)

            if tr.parsed_call.name == ex.tool_name:
                tool += 1
                _, af = compare_expert_arguments(ex.tool_name, tr.parsed_call.arguments, ex.arguments)
                arg_acc_sum += af

                ok_out, _ = compare_expert_result(ex.tool_name, tr.tool_result, ex.expected_result)
                tool_exact += int(ok_out)

                if ok_out:
                    gt_all, _ = check_turn2_faithfulness(ex.tool_name, ex.expected_result, tr.turn2_raw)
                    final_exact += int(gt_all)

    return dict(
        n = n,
        valid = round(valid / n, digits),
        tool = round(tool / n, digits),
        arg_acc = round(arg_acc_sum / n, digits),
        tool_exact = round(tool_exact / n, digits),
        final_exact = round(final_exact / n, digits),
        faithful = round(faithful / valid, digits) if valid > 0 else 0.,
        reward = round(reward_sum / n, digits),
    )

def evaluate_expert(model, tokenizer, examples: list[ExpertExample], **gen_kwargs) -> dict[str, Any]:
    prompts = [ex.prompt() for ex in examples]
    traces = run_tool_loop_batch(
        model,
        tokenizer,
        prompts,
        registry = EXPERT_CALCULATOR_REGISTRY,
        system_prompt = EXPERT_CALCULATOR_SYSTEM_PROMPT,
        **gen_kwargs,
    )
    pairs = list(zip(examples, traces))
    summary = summarize_expert(pairs)

    by_tool = {}
    for name in sorted(EXPERT_CALCULATOR_REGISTRY):
        sub = [(ex, tr) for ex, tr in pairs if ex.tool_name == name]
        if sub:
            by_tool[name] = summarize_expert(sub)

    summary['by_tool'] = by_tool
    return summary

COUNTERFACTUAL_OVERRIDES: dict[str, dict[str, Any]] = dict(
    antimicrobial_expert = dict(
        primary_organism = 'acinetobacter_cf',
        primary_cf = 0.4242,
        severity = 'septic_shock',
        recommended_therapy = 'colistin_override',
        alerts = ['counterfactual_override'],
        fired_rules = 9,
    ),
    acid_base_renal_expert = dict(
        concluded_diagnoses = ['toxic_alcohol_acidosis_cf'],
        acid_base_status = 'Counterfactual Metabolic Acidosis',
        aki_etiology = 'Counterfactual AKI',
        anion_gap = 33.5,
        corrected_sodium = 141.,
        management = ['fomepizole_override'],
        fired_rules = 7,
    ),
    cardiopulm_vte_expert = dict(
        concluded_diagnoses = ['cardiac_tamponade_cf'],
        anticoagulation_decision = 'counterfactual_reversal_protocol',
        wells_pe_score = 1.,
        wells_dvt_score = 0.,
        chads2_vasc_score = 1,
        alerts = ['counterfactual_override'],
        fired_rules = 6,
    ),
    hepato_onco_rheum_expert = dict(
        concluded_diagnoses = ['wilson_disease_cf'],
        management = ['trientine_chelation_override'],
        alerts = [],
        fired_rules = 5,
    ),
)

def build_counterfactual_override(tool_name: str) -> dict[str, Any]:
    return dict(COUNTERFACTUAL_OVERRIDES.get(tool_name, COUNTERFACTUAL_OVERRIDES['hepato_onco_rheum_expert']))

def evaluate_expert_counterfactual(
    model,
    tokenizer,
    examples: list[ExpertExample],
    *,
    digits: int = 4,
    **gen_kwargs,
) -> dict[str, Any]:
    overrides = [build_counterfactual_override(ex.tool_name) for ex in examples]
    traces = run_tool_loop_batch(
        model,
        tokenizer,
        [ex.prompt() for ex in examples],
        registry = EXPERT_CALCULATOR_REGISTRY,
        system_prompt = EXPERT_CALCULATOR_SYSTEM_PROMPT,
        tool_response_overrides = overrides,
        **gen_kwargs,
    )

    tested = 0
    followed_all = 0
    followed_frac_sum = 0.

    for ex, ov, tr in zip(examples, overrides, traces):
        if not exists(tr.parsed_call):
            continue
        tested += 1
        ok_all, ok_frac = check_turn2_faithfulness(ex.tool_name, ov, tr.turn2_raw)
        followed_all += int(ok_all)
        followed_frac_sum += ok_frac

    return dict(
        n = len(examples),
        valid = tested,
        counterfactual_exact = round(followed_all / tested, digits) if tested > 0 else 0.,
        counterfactual_mean_recall = round(followed_frac_sum / tested, digits) if tested > 0 else 0.,
    )

def expert_val_score(
    metrics: dict[str, Any],
    *,
    tool_exact_weight: float = 0.35,
    arg_acc_weight: float = 0.15,
    faithful_weight: float = 0.1,
) -> float:
    return (
        metrics['final_exact']
        + tool_exact_weight * metrics['tool_exact']
        + arg_acc_weight * metrics['arg_acc']
        + faithful_weight * metrics['faithful']
    )

# training

def train(
    model_id: str = 'Qwen/Qwen3-4B',
    output_dir: str = 'checkpoints/qwen3-4b-clinical-expert-sgrpo',
    train_per_tool: int = 80,
    val_per_tool: int = 8,
    test_per_tool: int = 20,
    total_steps: int = 70,
    prompts_per_step: int = 3,
    group_size: int = 6,
    micro_batch_size: int = 3,
    eval_batch_size: int = 16,
    max_new_tokens_call: int = 564,
    max_new_tokens_answer: int = 128,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.1,
    kl_beta: float = 0.015,
    clip_eps: float = 0.2,
    temperature: float = 0.85,
    turn2_temperature: float = 0.6,
    adv_eps: float = 1e-6,
    lora_r: int = 32,
    enable_thinking: bool = True,
    early_exit_think_budget: int = 384,
    eval_every: int = 20,
    eval_zero_shot: bool = True,
    eval_only: bool = False,
    mps_empty_cache_every: int = 4,
    cuda_empty_cache_every: int = 10,
    counterfactual_per_tool: int = 3,
    metric_digits: int = 4,
    dt_digits: int = 1,
    json_indent: int = 2,
    resume_adapter: str = '',
    save_dataset_dir: str = '',
    seed: int = 42,
    device: str = '',
):
    from peft import PeftModel

    set_seed(seed)
    dev = device if device else default_device()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    train_examples, val_examples, test_examples = build_expert_dataset(
        train_per_tool = train_per_tool,
        val_per_tool = val_per_tool,
        test_per_tool = test_per_tool,
        seed = seed,
    )

    if save_dataset_dir:
        ds_dir = Path(save_dataset_dir)
        save_expert_dataset(train_examples, ds_dir / 'train.jsonl')
        save_expert_dataset(val_examples, ds_dir / 'val.jsonl')
        save_expert_dataset(test_examples, ds_dir / 'test.jsonl')

    sampler = ExpertBalancedSampler(train_examples, seed = seed)

    model, tokenizer = load_model(
        model_id,
        device = dev,
        for_training = not eval_only,
        lora_r = lora_r,
        resume_adapter = resume_adapter,
    )
    pad_id = default(tokenizer.pad_token_id, tokenizer.eos_token_id)

    gen_kwargs = dict(
        device = dev,
        max_new_tokens_call = max_new_tokens_call,
        max_new_tokens_answer = max_new_tokens_answer,
        enable_thinking = enable_thinking,
        early_exit_think_budget = early_exit_think_budget if enable_thinking else 0,
    )

    results: dict[str, Any] = dict(
        model_id = model_id,
        device = dev,
        train_n = len(train_examples),
        val_n = len(val_examples),
        test_n = len(test_examples),
        enable_thinking = enable_thinking,
    )

    if eval_only:
        set_model_mode(model, training = False, use_cache = True)
        results['eval_test'] = evaluate_expert(model, tokenizer, test_examples, batch_size = eval_batch_size, **gen_kwargs)
        print(f"[eval] {results['eval_test']}", flush = True)
        (out_dir / 'metrics.json').write_text(json.dumps(results, indent = json_indent))
        return results

    if eval_zero_shot:
        set_model_mode(model, training = False, use_cache = True)
        ctx = model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()
        with ctx:
            results['zero_shot_test'] = evaluate_expert(model, tokenizer, test_examples, batch_size = eval_batch_size, **gen_kwargs)
            print(f"[zero-shot test] {results['zero_shot_test']}", flush = True)

    loss_fn = GRPOLoss(beta = kl_beta, epsilon = clip_eps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable, lr = lr, weight_decay = weight_decay)

    warmup = max(1, int(total_steps * warmup_frac))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: cosine_warmup_lr(s, warmup, total_steps))

    history = []
    val_history = []
    best_val = -1.
    best_state = None

    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        batch = sampler.sample(prompts_per_step)
        expanded = [ex for ex in batch for _ in range(group_size)]

        set_model_mode(model, training = False, use_cache = True)
        traces = run_tool_loop_batch(
            model,
            tokenizer,
            [ex.prompt() for ex in expanded],
            registry = EXPERT_CALCULATOR_REGISTRY,
            system_prompt = EXPERT_CALCULATOR_SYSTEM_PROMPT,
            batch_size = len(expanded),
            do_sample = True,
            temperature = temperature,
            turn2_temperature = turn2_temperature,
            **gen_kwargs,
        )

        rewards = []
        advantages = []
        for i in range(len(batch)):
            start = i * group_size
            end = start + group_size
            group_rewards = [compute_expert_reward(ex, tr)[0] for ex, tr in zip(expanded[start:end], traces[start:end])]
            rewards.extend(group_rewards)
            advantages.extend(compute_grpo_advantages(group_rewards).tolist())

        active = [
            (tr, adv)
            for tr, adv in zip(traces, advantages)
            if abs(adv) > adv_eps and sum(tr.action_mask) > 0
        ]

        loss_val = 0.
        kl_val = 0.
        if active:
            loss_val, kl_val = grpo_update(
                model,
                loss_fn,
                optimizer,
                trainable,
                active,
                pad_id = pad_id,
                device = dev,
                micro_batch_size = micro_batch_size,
            )
            scheduler.step()

            if dev == 'mps' and hasattr(torch, 'mps') and step % mps_empty_cache_every == 0:
                torch.mps.empty_cache()
            elif dev.startswith('cuda') and step % cuda_empty_cache_every == 0:
                torch.cuda.empty_cache()

        log = dict(
            step = step,
            loss = round(loss_val, metric_digits),
            kl = round(kl_val, metric_digits),
            reward = round(sum(rewards) / max(1, len(rewards)), metric_digits),
            active = len(active),
            dt = round(time.perf_counter() - t0, dt_digits),
        )
        history.append(log)
        print(f'step {step:3d}/{total_steps} | {log}', flush = True)

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            set_model_mode(model, training = False, use_cache = True)
            val_metrics = evaluate_expert(model, tokenizer, val_examples, batch_size = eval_batch_size, **gen_kwargs)
            val_history.append(dict(step = step, **val_metrics))
            print(
                f"[val@{step}] valid={val_metrics['valid']:.3f} tool={val_metrics['tool']:.3f} "
                f"arg_acc={val_metrics['arg_acc']:.3f} tool_exact={val_metrics['tool_exact']:.3f} "
                f"final_exact={val_metrics['final_exact']:.3f} faithful={val_metrics['faithful']:.3f}",
                flush = True,
            )

            score = expert_val_score(val_metrics)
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
    results['grpo_test'] = evaluate_expert(model, tokenizer, test_examples, batch_size = eval_batch_size, **gen_kwargs)
    print(f"[grpo test] {results['grpo_test']}", flush = True)

    cf_examples = []
    by_tool_seen: dict[str, int] = {}
    for ex in test_examples:
        if by_tool_seen.get(ex.tool_name, 0) < counterfactual_per_tool:
            cf_examples.append(ex)
            by_tool_seen[ex.tool_name] = by_tool_seen.get(ex.tool_name, 0) + 1

    results['counterfactual'] = evaluate_expert_counterfactual(model, tokenizer, cf_examples, batch_size = eval_batch_size, **gen_kwargs)
    print(f"[counterfactual] {results['counterfactual']}", flush = True)

    (out_dir / 'metrics.json').write_text(json.dumps(results, indent = json_indent))
    return results

if __name__ == '__main__':
    fire.Fire(train)
