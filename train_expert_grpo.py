# /// script
# dependencies = ["accelerate>=1.0", "einops>=0.8", "fire", "nimporter-plus>=0.0.10", "peft>=0.14", "torch>=2.4", "transformers>=4.48"]
# ///

import json, os, random, re, time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import fire
import torch

from clinical_calculator_tooluse.expert_engine import ExpertEngine
from clinical_calculator_tooluse.kb_registry import get_kb, resolve_kb_slugs
from clinical_calculator_tooluse.sgrpo import GRPOLoss, compute_grpo_advantages
from clinical_calculator_tooluse.tools import (
    TOOL_CALL_CLOSE, TOOL_CALL_OPEN, TOOL_RESP_OPEN, ToolCall,
    default, default_device, execute_tool_call, exists, run_tool_loop_batch
)
from train_grpo import cosine_warmup_lr, grpo_update, load_model, set_model_mode, set_seed

# constants

DEFAULT_EXPERTS = 'renal_pulm_id_expert=nephro,pulm,id;gi_derm_sensory_expert=gastro,derm,ophthy,head_and_neck'

KB_THERAPY_QUERIES = dict(
    nephro = ('ckd_albuminuria_tx',), id = ('mrsa_pneumonia_tx', 'uncomplicated_cystitis_tx'),
    gastro = ('variceal_prophylaxis',), derm = ('psoriasis_systemic',), head_and_neck = ('otitis_externa_drops',)
)

KB_DISTRACTORS = dict(
    nephro = 'Stable baseline kidney function; normal urinalysis.',
    pulm = 'Mild remote childhood bronchitis; room-air SpO2 98%.',
    id = 'Annual flu vaccine current; remote resolved UTI 6y ago.',
    gastro = 'Mild seasonal reflux on lifestyle measures; normal LFTs.',
    derm = 'History of dry skin and remote mild childhood eczema.',
    ophthy = 'Wears reading glasses; cataract surgery 5y ago.',
    head_and_neck = 'Remote tonsillectomy 10y ago; no hearing complaints.'
)

FINDING_KEYS = (('veto', 'vetoed_drugs'), ('caution', 'cautions'), ('alert', 'emergent_alerts'), ('gap', 'care_gaps'), ('culprit', 'primary_culprits'))

SPLIT_STYLES = dict(
    train = (('ED Consult Note:', 'Inpatient Medicine HPI:', 'Clinic Safety Review:'), ('Use the matching clinical expert-system calculator to evaluate safety or therapy and report all returned findings.', 'Select the right expert-system calculator and concisely report its symbolic conclusions.')),
    val = (('Hospitalist Cross-Cover Summary:', 'Transfer Assessment:'), ('Consult the right clinical expert-system calculator and state all returned vetoes, alerts, gaps, or regimens.',)),
    test = (('Subspecialty Triage Handoff:', 'Rapid Safety Consult:'), ('Call the single expert-system calculator covering this clinical issue and report every returned symbolic finding.',))
)

# helpers

def norm(text):
    return re.sub(r'[\s_\-:]+', ' ', str(text).lower()).strip()

def set_f1(gt, pred):
    return (2. * len(gt & pred)) / max(1, len(gt) + len(pred)) if (gt or pred) else 1.

def close_num(pred, target, abs_tol = 0.05):
    try:
        return abs(float(pred) - float(target)) <= max(abs_tol, 0.02 * abs(float(target)))
    except (TypeError, ValueError):
        return False

def target_findings(res):
    items = {f'{pfx}:{x}' for pfx, key in FINDING_KEYS for x in (res.get(key) or ())}
    return items | ({f"regimen:{res['selected_regimen']}"} if exists(res.get('selected_regimen')) else set())

def required_tokens(res):
    tokens = [str(x) for k in ('vetoed_drugs', 'cautions', 'primary_culprits') for x in (res.get(k) or ())]
    if exists(res.get('selected_regimen')):
        tokens.append(str(res['selected_regimen']))
    for key, idx in (('care_gaps', 1), ('emergent_alerts', 2)):
        tokens.extend(p[idx] if len(p := str(x).split(':')) > idx else str(x) for x in (res.get(key) or ()))
    return list(dict.fromkeys(filter(None, tokens)))

def make_system_prompt(n_experts):
    return (
        f'You are a clinical decision-support assistant with {n_experts} symbolic expert-system calculators, '
        'each with its own collection of clinical knowledge bases (KBs) enabled. '
        'Call the SINGLE calculator whose enabled KBs cover the acute issue using <tool_call> '
        'with ONLY the relevant arguments from the note (omit unused fields); pass therapy_query with '
        'include_trace=true when you need succinct backward-chaining proof traces. '
        'Concisely report every returned vetoed drug, caution, emergent alert, care gap, or selected therapy regimen verbatim.'
    )

# experts

def parse_expert_specs(experts = DEFAULT_EXPERTS):
    specs = []
    if isinstance(experts, str):
        for chunk in filter(None, (c.strip() for c in experts.split(';'))):
            body, _, desc = chunk.partition('|')
            name, sep, raw_kbs = body.partition('=')
            assert sep and name.strip() and raw_kbs.strip(), f'invalid expert spec {chunk!r}; expected name=kb1,kb2[|desc]'
            specs.append((name.strip(), tuple(resolve_kb_slugs(raw_kbs)), desc.strip()))
    elif isinstance(experts, dict):
        for name, cfg in experts.items():
            kbs, desc = (cfg['kbs'], str(cfg.get('description', '')).strip()) if isinstance(cfg, dict) else (cfg, '')
            specs.append((str(name).strip(), tuple(resolve_kb_slugs(kbs)), desc))
    else:
        raise ValueError(f'unsupported experts spec: {experts!r}')

    assert len(specs) >= 2, 'configure at least 2 experts'
    return specs

def build_expert_registry(experts = DEFAULT_EXPERTS, backend = 'nim'):
    specs = parse_expert_specs(experts)
    pool_kbs = tuple(dict.fromkeys(kb for _, kbs, _ in specs for kb in kbs))
    registry, expert_kbs = {}, {}

    for name, kbs, desc in specs:
        engine = ExpertEngine.from_kbs(pool_kbs, enable_kbs = kbs, name = name, backend = backend)
        kb_summary = '; '.join(f'{s}: {get_kb(s).name}' for s in kbs)
        queries = tuple(dict.fromkeys(q for s in kbs for q in KB_THERAPY_QUERIES.get(s, ())))
        registry[name] = engine.as_tool(name, description = desc or f'Clinical expert calculator with KBs [{", ".join(kbs)}] enabled ({kb_summary}).', therapy_queries = queries)
        expert_kbs[name] = kbs

    return registry, expert_kbs

# dataset

@dataclass
class ExpertRouteExample:
    archetype: str
    tool_name: str
    patient_note: str
    question: str
    arguments: dict[str, Any]
    expected_result: dict[str, Any]

    def prompt(self):
        return f'Patient Note:\n{self.patient_note}\n\nQuestion:\n{self.question}'

def case_specs(rng):
    age, sex = rng.randint(46, 76), rng.choice(('male', 'female'))
    egfr_lo, egfr_mid = round(rng.uniform(18., 27.), 1), round(rng.uniform(31., 42.), 1)
    k_hi, cr_hi = round(rng.uniform(5.6, 6.1), 1), round(rng.uniform(3.1, 3.8), 1)
    pao2, fio2, cd4 = round(rng.uniform(58., 72.), 1), rng.choice((0.7, 0.75, 0.8)), rng.randint(25, 45)
    bili, inr, na_lo = round(rng.uniform(4.2, 6.2), 1), round(rng.uniform(1.8, 2.2), 1), round(rng.uniform(124., 128.), 1)

    return (
        ('nephro', 'ckd_metformin', dict(drugs = ['metformin'], measurements = dict(egfr = egfr_lo)), f'{age}yo {sex} with chronic kidney disease and eGFR {egfr_lo} mL/min. Team plans to start metformin.'),
        ('nephro', 'aki_vanc_piptazo', dict(drugs = ['vancomycin', 'piperacillin_tazobactam'], measurements = dict(serum_creatinine = cr_hi), baseline_creatinine = 1.0), f'{age}yo {sex} with baseline creatinine 1.0 mg/dL now presenting with serum_creatinine {cr_hi} mg/dL. Team ordered vancomycin and piperacillin_tazobactam.'),
        ('nephro', 'ckd_hyperk_tx', dict(measurements = dict(egfr = egfr_mid, potassium = k_hi), therapy_query = 'ckd_albuminuria_tx'), f'{age}yo {sex} with albuminuric CKD (egfr {egfr_mid}, potassium {k_hi} mEq/L). Determine safe therapy for ckd_albuminuria_tx.'),
        ('pulm', 'asthma_propranolol', dict(drugs = ['propranolol'], conditions = ['asthma']), f'{age}yo {sex} with active asthma evaluated for systemic oral propranolol for essential tremor.'),
        ('pulm', 'ards_bleomycin', dict(drugs = ['bleomycin'], measurements = dict(pao2 = pao2, fio2 = fio2)), f'{age}yo {sex} in respiratory failure on high oxygen (pao2 {pao2} mmHg, fio2 {fio2}) scheduled to receive bleomycin.'),
        ('id', 'pna_daptomycin', dict(drugs = ['daptomycin'], conditions = ['pneumonia']), f'{age}yo {sex} admitted with severe bacterial pneumonia; inpatient team considers starting daptomycin.'),
        ('id', 'hiv_cd4_gaps', dict(conditions = ['hiv'], measurements = dict(cd4_count = float(cd4))), f'{age}yo {sex} with untreated HIV and CD4 count {cd4} cells/uL not yet on opportunistic infection prophylaxis.'),
        ('id', 'mrsa_pna_tx', dict(conditions = ['pneumonia'], organisms = ['staphylococcus_aureus'], home_medications = ['sertraline'], measurements = dict(mic_vancomycin = 4.0), therapy_query = 'mrsa_pneumonia_tx'), f'{age}yo {sex} taking home sertraline with Staphylococcus aureus pneumonia (mic_vancomycin 4.0 mg/L). Select safe regimen for mrsa_pneumonia_tx.'),
        ('gastro', 'ugib_apixaban_nsaid', dict(drugs = ['apixaban', 'diclofenac'], conditions = ['upper_gi_bleed']), f'{age}yo {sex} admitted with active upper_gi_bleed; medication review lists planned apixaban and diclofenac.'),
        ('gastro', 'cirrhosis_variceal_tx', dict(conditions = ['cirrhosis'], measurements = dict(bilirubin = bili, inr = inr, serum_creatinine = 1.6, sodium = na_lo, albumin = 2.7), age_years = float(age), sex = sex, therapy_query = 'variceal_prophylaxis'), f'{age}yo {sex} with decompensated cirrhosis (bilirubin {bili}, inr {inr}, serum_creatinine 1.6, sodium {na_lo}, albumin 2.7). Choose safe strategy for variceal_prophylaxis.'),
        ('derm', 'crohns_secukinumab', dict(drugs = ['secukinumab'], conditions = ['crohns_disease']), f'{age}yo {sex} with active Crohns disease being considered for secukinumab therapy.'),
        ('derm', 'psoriasis_biologic_tx', dict(conditions = ['chronic_plaque_psoriasis', 'crohns_disease', 'untreated_latent_tb', 'cirrhosis'], therapy_query = 'psoriasis_systemic'), f'{age}yo {sex} with chronic_plaque_psoriasis, Crohns disease, untreated_latent_tb, and cirrhosis. Select therapy for psoriasis_systemic.'),
        ('ophthy', 'asthma_timolol_eye', dict(drugs = ['timolol_ophthalmic'], conditions = ['asthma']), f'{age}yo {sex} with asthma and elevated intraocular pressure; ophthalmology considers timolol_ophthalmic eye drops.'),
        ('ophthy', 'hsv_keratitis_steroid', dict(drugs = ['prednisolone_acetate_ophthalmic'], conditions = ['hsv_epithelial_keratitis']), f'{age}yo {sex} with dendritic hsv_epithelial_keratitis evaluated for prednisolone_acetate_ophthalmic drops.'),
        ('head_and_neck', 'mtrnr1_gentamicin', dict(drugs = ['gentamicin'], genes = ['mt_rnr1']), f'{age}yo {sex} carrying pathogenic MT-RNR1 gene variant; ENT/inpatient team evaluates ordering gentamicin.'),
        ('head_and_neck', 'otitis_tm_perf_tx', dict(conditions = ['tm_perforation'], therapy_query = 'otitis_externa_drops'), f'{age}yo {sex} with acute otitis externa and confirmed tm_perforation. Recommend safe otitis_externa_drops.'),
    )

def build_expert_dataset(registry, expert_kbs, *, train_per_archetype = 8, val_per_archetype = 1, test_per_archetype = 2, seed = 42):
    rng, kb_owner = random.Random(seed), {}
    for name, kbs in expert_kbs.items():
        for kb in kbs:
            kb_owner.setdefault(kb, []).append(name)

    splits = dict(train = [], val = [], test = [])
    for split, reps in (('train', train_per_archetype), ('val', val_per_archetype), ('test', test_per_archetype)):
        headers, questions = SPLIT_STYLES[split]
        for _ in range(reps):
            for kb, arch, args, body in case_specs(rng):
                if len(owners := kb_owner.get(kb, ())) != 1:
                    continue
                tool_name = owners[0]
                expected = execute_tool_call(ToolCall(tool_name, args), registry)
                gt_f = target_findings(expected)
                assert 'error' not in expected and gt_f and all(target_findings(execute_tool_call(ToolCall(o, args), registry)) != gt_f for o in registry if o != tool_name), f'bad archetype: {arch}'

                other_kbs = [k for k in KB_DISTRACTORS if k not in expert_kbs[tool_name]] or list(KB_DISTRACTORS)
                note = f'{rng.choice(headers)} {body} Background: {KB_DISTRACTORS[rng.choice(other_kbs)]}'
                splits[split].append(ExpertRouteExample(arch, tool_name, note, rng.choice(questions), args, expected))
        rng.shuffle(splits[split])

    assert splits['train'], 'no built-in archetypes matched the configured expert KBs'
    return splits['train'], splits['val'], splits['test']

# reward & eval

def compare_args(pred_args, gt_args):
    if not gt_args:
        return 1.
    scores = []
    for key, target in gt_args.items():
        pred = pred_args.get(key)
        if isinstance(target, list):
            scores.append(set_f1({norm(x) for x in target}, {norm(x) for x in (pred if isinstance(pred, list) else ())}))
        elif isinstance(target, dict):
            pr = {norm(k): v for k, v in pred.items()} if isinstance(pred, dict) else {}
            scores.append(sum(close_num(pr.get(norm(k)), v) for k, v in target.items()) / max(1, len(target)))
        elif isinstance(target, (int, float)):
            scores.append(float(close_num(pred, target, abs_tol = 0.5)))
        else:
            scores.append(float(exists(pred) and norm(pred) == norm(target)))
    return sum(scores) / len(scores)

def turn2_faithful(result, turn2_raw):
    tokens = required_tokens(result)
    if not tokens or not turn2_raw:
        return False, 0.
    hay = norm(turn2_raw)
    hits = [norm(tok) in hay for tok in tokens]
    return all(hits), sum(hits) / len(hits)

def compute_reward(example, trace):
    has_tags = TOOL_CALL_OPEN in trace.turn1_raw and TOOL_CALL_CLOSE in trace.turn1_raw
    r_format = (0.075 if exists(trace.parsed_call) and has_tags else 0.) + (0.075 if trace.valid_exec else 0.)
    r_route = r_args = r_out = r_final = penalty = arg_acc = 0.
    out_exact = final_exact = False

    if trace.valid_exec:
        if trace.parsed_call.name == example.tool_name:
            r_route, arg_acc = 0.25, compare_args(trace.parsed_call.arguments, example.arguments)
            r_args = 0.20 * arg_acc
            gt_f, pr_f = target_findings(example.expected_result), target_findings(trace.tool_result)
            out_exact, out_f1 = gt_f == pr_f, set_f1(gt_f, pr_f)
            r_out = 0.25 * (1. if out_exact else 0.6 * out_f1)
            if out_exact:
                final_exact, frac = turn2_faithful(example.expected_result, trace.turn2_raw)
                r_final = 0.15 * (1. if final_exact else 0.5 * frac)
            elif out_f1 >= 0.5:
                r_final = 0.05 * turn2_faithful(trace.tool_result, trace.turn2_raw)[1]
        if TOOL_CALL_OPEN in trace.turn2_raw or TOOL_RESP_OPEN in trace.turn2_raw:
            penalty = 0.05

    total = max(0., min(1., r_format + r_route + r_args + r_out + r_final - penalty))
    return total, dict(valid = int(trace.valid_exec), route = int(r_route > 0), arg_acc = arg_acc, tool_exact = int(out_exact), final_exact = int(final_exact), reward = total)

def summarize(pairs):
    n, keys = len(pairs), ('valid', 'route', 'arg_acc', 'tool_exact', 'final_exact', 'reward')
    rows = [compute_reward(ex, tr)[1] for ex, tr in pairs]
    return dict(n = n, **{k: round(sum(r[k] for r in rows) / max(1, n), 4) for k in keys})

def evaluate(model, tokenizer, examples, registry, system_prompt, **gen_kwargs):
    traces = run_tool_loop_batch(model, tokenizer, [ex.prompt() for ex in examples], registry = registry, system_prompt = system_prompt, **gen_kwargs)
    pairs = list(zip(examples, traces))
    return dict(**summarize(pairs), by_tool = {t: summarize([(ex, tr) for ex, tr in pairs if ex.tool_name == t]) for t in registry})

def evaluate_counterfactual(model, tokenizer, examples, registry, expert_kbs, system_prompt, **gen_kwargs):
    overrides = [dict(expert_system = ex.tool_name, active_kbs = list(expert_kbs[ex.tool_name]), overall_status = 'CRITICAL', scores = {}, vetoed_drugs = ['override_drug_alpha'], cautions = [], emergent_alerts = [], care_gaps = [], primary_culprits = [], selected_regimen = 'override_regimen_beta') for ex in examples]
    traces = run_tool_loop_batch(model, tokenizer, [ex.prompt() for ex in examples], registry = registry, system_prompt = system_prompt, tool_response_overrides = overrides, **gen_kwargs)
    tested = sum(exists(tr.parsed_call) for tr in traces)
    followed = sum(turn2_faithful(ov, tr.turn2_raw)[0] for ov, tr in zip(overrides, traces) if exists(tr.parsed_call))
    return dict(n = len(examples), valid = tested, counterfactual_exact = round(followed / max(1, tested), 4))

# training

def train(
    model_id = 'Qwen/Qwen2.5-3B-Instruct', experts = DEFAULT_EXPERTS, output_dir = 'checkpoints/qwen-expert-grpo',
    backend = 'nim', train_per_archetype = 8, val_per_archetype = 1, test_per_archetype = 2,
    total_steps = 50, prompts_per_step = 4, group_size = 6, micro_batch_size = 4, eval_batch_size = 16,
    max_new_tokens_call = 192, max_new_tokens_answer = 128, lr = 4e-5, kl_beta = 0.015, clip_eps = 0.2,
    temperature = 0.9, turn2_temperature = 0.6, lora_r = 16, enable_thinking = False,
    eval_every = 10, eval_zero_shot = True, eval_only = False, resume_adapter = '', seed = 42, device = ''
):
    from peft import PeftModel

    set_seed(seed)
    dev, out_dir = device or default_device(), Path(output_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    registry, expert_kbs = build_expert_registry(experts = experts, backend = backend)
    system_prompt = make_system_prompt(len(registry))
    train_ex, val_ex, test_ex = build_expert_dataset(registry, expert_kbs, train_per_archetype = train_per_archetype, val_per_archetype = val_per_archetype, test_per_archetype = test_per_archetype, seed = seed)
    by_tool = {t: [e for e in train_ex if e.tool_name == t] for t in registry if any(e.tool_name == t for e in train_ex)}
    tools, rng = list(by_tool), random.Random(seed)
    model, tokenizer = load_model(model_id, device = dev, for_training = not eval_only, lora_r = lora_r, resume_adapter = resume_adapter)
    pad_id = default(tokenizer.pad_token_id, tokenizer.eos_token_id)
    gen_kwargs = dict(device = dev, max_new_tokens_call = max_new_tokens_call, max_new_tokens_answer = max_new_tokens_answer, enable_thinking = enable_thinking)
    results = dict(model_id = model_id, device = dev, experts = {k: list(v) for k, v in expert_kbs.items()}, train_n = len(train_ex), val_n = len(val_ex), test_n = len(test_ex))

    def run_eval(examples):
        set_model_mode(model, training = False, use_cache = True)
        return evaluate(model, tokenizer, examples, registry, system_prompt, batch_size = eval_batch_size, **gen_kwargs)

    if eval_only:
        results['eval_test'] = run_eval(test_ex)
        (out_dir / 'metrics.json').write_text(json.dumps(results, indent = 2))
        print(f"[eval] {results['eval_test']}", flush = True)
        return results

    if eval_zero_shot:
        with (model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()):
            results['zero_shot_test'] = run_eval(test_ex)
            print(f"[zero-shot test] {results['zero_shot_test']}", flush = True)

    loss_fn = GRPOLoss(beta = kl_beta, epsilon = clip_eps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable, lr = lr, weight_decay = 0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: cosine_warmup_lr(s, max(1, int(total_steps * 0.1)), total_steps))
    history, val_history, best_val, best_state = [], [], -1., None

    for step in range(1, total_steps + 1):
        t0, order = time.perf_counter(), rng.sample(tools, len(tools))
        batch = [rng.choice(by_tool[order[i % len(order)]]) for i in range(prompts_per_step)]
        expanded = [ex for ex in batch for _ in range(group_size)]

        set_model_mode(model, training = False, use_cache = True)
        traces = run_tool_loop_batch(model, tokenizer, [ex.prompt() for ex in expanded], registry = registry, system_prompt = system_prompt, batch_size = len(expanded), do_sample = True, temperature = temperature, turn2_temperature = turn2_temperature, **gen_kwargs)

        rewards, advantages = [], []
        for i in range(len(batch)):
            gr = [compute_reward(ex, tr)[0] for ex, tr in zip(expanded[i * group_size:(i + 1) * group_size], traces[i * group_size:(i + 1) * group_size])]
            rewards.extend(gr)
            advantages.extend(compute_grpo_advantages(gr).tolist())

        active = [(tr, adv) for tr, adv in zip(traces, advantages) if abs(adv) > 1e-6 and sum(tr.action_mask) > 0]
        loss_val = kl_val = 0.
        if active:
            loss_val, kl_val = grpo_update(model, loss_fn, optimizer, trainable, active, pad_id = pad_id, device = dev, micro_batch_size = micro_batch_size)
            scheduler.step()
            if dev.startswith('cuda') and step % 10 == 0:
                torch.cuda.empty_cache()

        log = dict(step = step, loss = round(loss_val, 4), kl = round(kl_val, 4), reward = round(sum(rewards) / max(1, len(rewards)), 4), active = len(active), dt = round(time.perf_counter() - t0, 1))
        history.append(log)
        print(f'step {step:3d}/{total_steps} | {log}', flush = True)

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            vm = run_eval(val_ex)
            val_history.append(dict(step = step, **vm))
            print(f"[val@{step}] valid={vm['valid']:.3f} route={vm['route']:.3f} arg={vm['arg_acc']:.3f} exact={vm['tool_exact']:.3f} final={vm['final_exact']:.3f} rew={vm['reward']:.3f}", flush = True)
            if (score := vm['reward'] + 0.5 * vm['final_exact'] + 0.25 * vm['route']) >= best_val:
                best_val, best_state = score, {k: t.detach().cpu().clone() for k, t in model.state_dict().items() if k in trainable_names}
                model.save_pretrained(out_dir / 'best_adapter')
                tokenizer.save_pretrained(out_dir / 'best_adapter')

    set_model_mode(model, training = False, use_cache = True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    if exists(best_state):
        model.load_state_dict(best_state, strict = False)

    results.update(train_history = history, val_history = val_history, grpo_test = run_eval(test_ex), counterfactual = evaluate_counterfactual(model, tokenizer, test_ex[:8], registry, expert_kbs, system_prompt, batch_size = eval_batch_size, **gen_kwargs))
    print(f"[grpo test] {results['grpo_test']}\n[counterfactual] {results['counterfactual']}", flush = True)
    (out_dir / 'metrics.json').write_text(json.dumps(results, indent = 2))
    return results

if __name__ == '__main__':
    fire.Fire(train)
