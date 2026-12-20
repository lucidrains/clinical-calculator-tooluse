# /// script
# dependencies = [
#     "accelerate>=1.0",
#     "datasets>=3.0",
#     "einops>=0.8",
#     "fire",
#     "torch>=2.4",
#     "transformers>=4.48",
#     "x-evolution>=0.2.7"
# ]
# ///

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Literal

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import fire
import torch
import torch.distributed as dist
from accelerate import Accelerator
from x_evolution import CMAEvoStrategy, EvoStrategy

from clinical_calculator_tooluse.tools import (
    apply_template,
    exists,
    generate_chunk,
    run_tool_loop_batch,
)
from train_grpo import (
    BalancedSampler,
    compute_reward,
    counterfactual_subset,
    evaluate,
    evaluate_counterfactual,
    load_medcalc,
    load_model,
    set_seed,
    split_train_val,
    val_score,
)

# helpers

def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

def select_param_names(model, scope):
    if scope == 'all':
        return None

    num_layers = model.config.num_hidden_layers
    predicates = dict(
        no_embed = lambda name: 'embed' not in name and 'lm_head' not in name,
        norms = lambda name: 'norm' in name,
        last8 = lambda name: any(f'.layers.{i}.' in name for i in range(max(0, num_layers - 8), num_layers))
    )
    assert scope in predicates, f'unknown param_scope {scope!r}'

    return [name for name, _ in model.named_parameters() if predicates[scope](name)]

def calls_per_generation(pop_size, *, rank, world_size, mirrored):
    padded = math.ceil(pop_size / world_size) * world_size
    indices = torch.arange(padded).chunk(world_size)[rank]
    return int((indices < pop_size).sum().item()) * (2 if mirrored else 1)

@torch.no_grad()
def evo_l2_drift(evo, model, *, use_master = True):
    anchor_params = evo.anchor_params if isinstance(evo, EvoStrategy) else evo.default_state.anchor_params
    if not exists(anchor_params):
        return 0.

    master = getattr(evo, 'master_params', None) if use_master else None
    current = master if exists(master) else dict(model.named_parameters())

    sq_sum = 0.

    for name, anchor in anchor_params.items():
        cur = current[name].detach().float()
        diff = cur - anchor.to(device = cur.device, dtype = torch.float32)
        sq_sum += float(diff.square().sum().item())

    return math.sqrt(sq_sum)

# prior-task retention (gsm8k)

def extract_gsm8k_number(text):
    cleaned = text.replace(',', '').replace('$', '').strip()

    for pattern in (r'####\s*(-?\d+(?:\.\d+)?)', r'\\boxed\{\s*(-?\d+(?:\.\d+)?)'):
        match = re.search(pattern, cleaned)
        if exists(match):
            return float(match.group(1))

    nums = re.findall(r'-?\d+(?:\.\d+)?', cleaned)
    return float(nums[-1]) if nums else None

@torch.no_grad()
def evaluate_gsm8k(model, tokenizer, *, n = 64, batch_size = 32, device = 'cuda'):
    from datasets import load_dataset

    rows = list(load_dataset('openai/gsm8k', 'main', split = f'test[:{n}]'))
    seqs = []

    for row in rows:
        messages = [
            dict(role = 'system', content = 'Solve the math problem step by step and end with #### <number>.'),
            dict(role = 'user', content = row['question'])
        ]
        prompt = apply_template(tokenizer, messages, enable_thinking = False)
        prompt = prompt if exists(prompt) else f"Question:\n{row['question']}\n\nAnswer:\n"
        seqs.append(tokenizer.encode(prompt, add_special_tokens = False))

    gen_kwargs = dict(do_sample = False, temperature = None, top_p = None, top_k = None)
    correct = 0

    for start in range(0, len(seqs), batch_size):
        outputs = generate_chunk(model, tokenizer, seqs[start:start + batch_size], 256, device, gen_kwargs)

        for row, out_ids in zip(rows[start:start + batch_size], outputs):
            pred = extract_gsm8k_number(tokenizer.decode(out_ids, skip_special_tokens = True))
            target = extract_gsm8k_number(row['answer'])

            if exists(pred) and exists(target) and abs(pred - target) <= 1e-3:
                correct += 1

    return dict(n = len(rows), acc = round(correct / max(1, len(rows)), 4))

# both algorithms share the same model, environment, population, noise scale,
# anchored weight decay, and multi-gpu sharding via torchrun:
#
#   uv run train_es.py --algorithm cma
#   uv run train_es.py --algorithm es
#   uv run torchrun --nproc_per_node=4 train_es.py --algorithm es

def train(
    algorithm: Literal['cma', 'es'] = 'cma',  # cma | es
    model_id = 'Qwen/Qwen3-4B',
    output_dir = '',
    num_generations = 10,
    population_size = 4,                      # es mirror pairs (2x candidates for cma)
    prompts_per_gen = 8,
    noise_scale = 5e-4,
    alpha = 3e-4,                             # es effective step size
    awd_decay = 0.025,                        # anchored weight decay pull per step
    lora_rank: int | None = 4,                # low-rank noise / cma adapter rank
    covariance: Literal['full', 'sep', 'lm'] = 'lm',
    param_scope: Literal['all', 'no_embed', 'last8', 'norms'] = 'last8',
    enable_thinking = True,
    early_exit_think_budget = 384,
    hard_calc_weight = 2.0,
    eval_every = 2,
    eval_batch_size = 8,
    eval_zero_shot = True,
    eval_gsm8k_n = 64,
    cpu = False,
    seed = 42
):
    assert algorithm in ('cma', 'es'), 'algorithm must be cma or es'

    accelerator = Accelerator(cpu = cpu)
    is_main = accelerator.is_main_process
    dev = str(accelerator.device)

    if dev.startswith('cuda'):
        torch.cuda.set_device(accelerator.device)

    set_seed(seed)

    out_dir = Path(output_dir or f'checkpoints/qwen3-4b-clinical-{algorithm}')

    # fetch dataset once on main rank first so torchrun workers do not race on cache writes

    if is_main:
        out_dir.mkdir(parents = True, exist_ok = True)
        train_raw = load_medcalc('train')
        test_examples = load_medcalc('test')

    barrier()

    if not is_main:
        train_raw = load_medcalc('train')

    train_examples, val_examples = split_train_val(train_raw, val_per_tool = 8, seed = seed)
    sampler = BalancedSampler(train_examples, seed = seed, hard_calc_weight = hard_calc_weight)

    # pre-sample identical minibatches on every rank so distributed workers evaluate the same prompts

    batches = [sampler.sample(prompts_per_gen) for _ in range(num_generations)]
    rank_calls_per_gen = calls_per_generation(
        population_size if algorithm == 'es' else population_size * 2,
        rank = accelerator.process_index,
        world_size = accelerator.num_processes,
        mirrored = algorithm == 'es'
    )

    model, tokenizer = load_model(model_id, device = dev, for_training = False)
    opt_names = select_param_names(model, param_scope)
    opt_name_set = set(opt_names) if exists(opt_names) else None

    gen_kwargs = dict(
        device = dev,
        enable_thinking = enable_thinking,
        early_exit_think_budget = early_exit_think_budget if enable_thinking else 0
    )
    concise_bonus = 0.06 if enable_thinking else 0.

    def run_eval(tag):
        medcalc = evaluate(model, tokenizer, test_examples, batch_size = eval_batch_size, **gen_kwargs)
        print(f'[{tag} medcalc] {medcalc}', flush = True)
        out = dict(medcalc = medcalc)

        if eval_gsm8k_n > 0:
            gsm8k = evaluate_gsm8k(model, tokenizer, n = eval_gsm8k_n, batch_size = eval_batch_size, device = dev)
            print(f'[{tag} gsm8k]   {gsm8k}', flush = True)
            out['gsm8k'] = gsm8k

        return out

    results = dict(
        algorithm = algorithm,
        model_id = model_id,
        world_size = accelerator.num_processes
    )
    val0 = None

    if is_main:
        if eval_zero_shot:
            results['zero_shot'] = run_eval('zero-shot')

        val0 = evaluate(model, tokenizer, val_examples, batch_size = eval_batch_size, **gen_kwargs)
        print(f"[val@0] final={val0['final']:.3f} tool_sc={val0['tool_sc']:.3f} risk={val0['risk']:.3f} faithful={val0['faithful']:.3f}", flush = True)

    barrier()

    eval_calls = 0
    t_gen = time.perf_counter()
    best_val = val_score(val0) if exists(val0) else -1.
    best_weights = None
    history = []
    val_history = [dict(gen = 0, l2_drift = 0., **val0)] if exists(val0) else []

    def environment(eval_model):
        nonlocal eval_calls

        batch = batches[min(eval_calls // max(1, rank_calls_per_gen), num_generations - 1)]
        eval_calls += 1

        traces = run_tool_loop_batch(
            eval_model,
            tokenizer,
            [example.prompt() for example in batch],
            batch_size = len(batch),
            do_sample = False,
            **gen_kwargs
        )
        rewards = [
            compute_reward(example, trace, concise_think_bonus = concise_bonus)[0]
            for example, trace in zip(batch, traces)
        ]
        return sum(rewards) / len(rewards)

    def on_generation(generation, fitnesses, evolved_model):
        nonlocal t_gen, best_val, best_weights

        l2 = evo_l2_drift(evo, evolved_model)
        log = dict(
            gen = generation,
            mean = round(float(fitnesses.mean().item()), 4),
            std = round(float(fitnesses.std().item()), 4),
            max = round(float(fitnesses.max().item()), 4),
            l2_drift = round(l2, 3),
            dt = round(time.perf_counter() - t_gen, 1)
        )
        history.append(log)
        print(f'gen {generation:3d}/{num_generations} | {log}', flush = True)

        if eval_every > 0 and (generation % eval_every == 0 or generation == num_generations):
            val_metrics = evaluate(evolved_model, tokenizer, val_examples, batch_size = eval_batch_size, **gen_kwargs)
            val_history.append(dict(gen = generation, l2_drift = round(l2, 3), **val_metrics))
            print(
                f"[val@{generation}] final={val_metrics['final']:.3f} "
                f"tool_sc={val_metrics['tool_sc']:.3f} risk={val_metrics['risk']:.3f} "
                f"faithful={val_metrics['faithful']:.3f} l2_drift={l2:.2f}",
                flush = True
            )

            score = val_score(val_metrics)
            if score >= best_val:
                best_val = score
                best_weights = {
                    k: v.detach().cpu().clone()
                    for k, v in evolved_model.state_dict().items()
                    if not exists(opt_name_set) or k in opt_name_set
                }
                evolved_model.save_pretrained(out_dir / 'best_model')
                tokenizer.save_pretrained(out_dir / 'best_model')

        t_gen = time.perf_counter()

    if dev.startswith('cuda'):
        torch.cuda.empty_cache()

    common_kwargs = dict(
        environment = environment,
        accelerator = accelerator,
        num_generations = num_generations,
        noise_scale = noise_scale,
        params_to_optimize = opt_names,
        rollout_fixed_seed = False,
        on_generation = on_generation,
        verbose = False
    )

    if algorithm == 'es':
        learning_rate = alpha * noise_scale
        awd_rate = (awd_decay / learning_rate) if awd_decay > 0. else 0.

        evo = EvoStrategy(
            model,
            noise_population_size = population_size,
            learning_rate = learning_rate,
            mirror_sampling = True,
            noise_low_rank = lora_rank,
            use_optimizer = False,
            master_weights_fp32 = True,
            anchored_weight_decay_rate = awd_rate,
            offload_anchor_to_cpu = param_scope == 'all',
            checkpoint_path = None,
            **common_kwargs
        )
    else:
        evo = CMAEvoStrategy(
            model,
            population_size = population_size * 2,
            lora_rank = lora_rank,
            covariance = covariance,
            freeze_base = False,
            mirror_sampling = False,
            anchored_weight_decay_rate = awd_decay,
            checkpoint_path = str(out_dir / 'cma_ckpts'),
            cma_device = dev,
            **common_kwargs
        )

    evo()
    barrier()

    if is_main:
        if exists(best_weights):
            model.load_state_dict(best_weights, strict = not exists(opt_name_set))

        results['final_l2_drift'] = round(evo_l2_drift(evo, model, use_master = False), 3)
        results['train_history'] = history
        results['val_history'] = val_history
        results['evolved'] = run_eval(f'{algorithm}+awd')

        cf_subset = counterfactual_subset(test_examples)
        results['counterfactual'] = evaluate_counterfactual(model, tokenizer, cf_subset, batch_size = eval_batch_size, **gen_kwargs)
        print(f"[counterfactual] {results['counterfactual']}", flush = True)

        (out_dir / 'metrics.json').write_text(json.dumps(results, indent = 2))

    barrier()

    if dist.is_initialized():
        dist.destroy_process_group()

    return results if is_main else None

if __name__ == '__main__':
    fire.Fire(train)
