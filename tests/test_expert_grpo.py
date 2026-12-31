import json, re
import torch
from torch import nn

from clinical_calculator_tooluse import (
    ExpertEngine, ToolCall, execute_tool_call, format_tool_call, make_expert_system_tool
)
from clinical_calculator_tooluse.tools import TOOL_RESP_OPEN, ToolRunTrace, run_tool_loop_batch

ALL_KBS = ('nephro', 'pulm', 'id', 'gastro', 'derm', 'ophthy', 'head_and_neck')

def test_two_expert_systems_as_distinct_calculators_in_same_system():
    eng_a = ExpertEngine.from_kbs(ALL_KBS, enable_kbs = ('nephro', 'pulm', 'id'), name = 'Renal-Pulm-ID Expert')
    eng_b = ExpertEngine.from_kbs(ALL_KBS, enable_kbs = ('gastro', 'derm', 'ophthy', 'head_and_neck'), name = 'GI-Derm-Sensory Expert')
    tool_a = eng_a.as_tool('renal_pulm_id_expert', therapy_queries = ('uncomplicated_cystitis_tx', 'mrsa_pneumonia_tx'))
    tool_b = eng_b.as_tool('gi_derm_sensory_expert', therapy_queries = ('variceal_prophylaxis', 'otitis_externa_drops'))
    reg = {tool_a.name: tool_a, tool_b.name: tool_b}

    sa, sb = tool_a.to_openai_schema()['function'], tool_b.to_openai_schema()['function']
    assert sa['name'] == 'renal_pulm_id_expert' and 'nephro, pulm, id' in sa['description']
    assert sb['name'] == 'gi_derm_sensory_expert' and 'gastro, derm, ophthy, head_and_neck' in sb['description']
    assert sa['parameters']['properties']['drugs']['items'] == {'type': 'string'}
    assert 'mrsa_pneumonia_tx' in sa['parameters']['properties']['therapy_query']['enum']

    args_a = dict(drugs = ['metformin', 'propranolol', 'daptomycin'], conditions = ['asthma', 'pneumonia'], measurements = dict(egfr = 22.))
    out_a = execute_tool_call(ToolCall('renal_pulm_id_expert', args_a), reg)
    assert out_a['active_kbs'] == ['nephro', 'pulm', 'id'] and set(out_a['vetoed_drugs']) == {'metformin', 'propranolol', 'daptomycin'}
    assert execute_tool_call(ToolCall('gi_derm_sensory_expert', args_a), reg)['vetoed_drugs'] == []

    args_b = dict(drugs = ['apixaban', 'secukinumab', 'gentamicin'], conditions = ['Upper GI Bleed', "Crohn's disease"], genes = ['MT-RNR1'])
    out_b = execute_tool_call(ToolCall('gi_derm_sensory_expert', args_b), reg)
    assert out_b['active_kbs'] == ['gastro', 'derm', 'ophthy', 'head_and_neck'] and set(out_b['vetoed_drugs']) == {'apixaban', 'secukinumab', 'gentamicin'}
    assert execute_tool_call(ToolCall('renal_pulm_id_expert', args_b), reg)['vetoed_drugs'] == []

    # backward trace
    tr_args = dict(measurements = dict(egfr = 34., potassium = 5.8), therapy_query = 'ckd_albuminuria_tx')
    assert 'backward_trace' not in execute_tool_call(ToolCall('renal_pulm_id_expert', tr_args), reg)
    out_tr = execute_tool_call(ToolCall('renal_pulm_id_expert', {**tr_args, 'include_trace': True}), reg)
    assert out_tr['selected_regimen'] == 'dapagliflozin' and out_tr['backward_trace'] and {'rule_id', 'target', 'value', 'cf', 'premises'} <= set(out_tr['backward_trace'][0])

def test_shared_engine_sliced_into_two_calculators_without_mutating_parent():
    unified = ExpertEngine.from_kbs(ALL_KBS)
    reg = dict(
        pulm_id_calc = make_expert_system_tool(unified, 'pulm_id_calc', enable_kbs = ('pulm', 'id')),
        ophthy_hnc_calc = unified.as_tool('ophthy_hnc_calc', enable_kbs = ('ophthy', 'head_and_neck'))
    )
    assert execute_tool_call(ToolCall('pulm_id_calc', dict(drugs = ['propranolol'], conditions = ['asthma'])), reg)['vetoed_drugs'] == ['propranolol']
    assert execute_tool_call(ToolCall('ophthy_hnc_calc', dict(drugs = ['timolol_ophthalmic'], conditions = ['asthma'])), reg)['vetoed_drugs'] == ['timolol_ophthalmic']
    assert execute_tool_call(ToolCall('pulm_id_calc', dict(drugs = ['timolol_ophthalmic'], conditions = ['asthma'])), reg)['vetoed_drugs'] == []
    assert unified.active_kbs == ALL_KBS

def test_expert_calculators_in_tool_loop_batch():
    reg = dict(
        renal_pulm_id_expert = ExpertEngine.from_kbs(('nephro', 'pulm', 'id')).as_tool('renal_pulm_id_expert'),
        gi_derm_sensory_expert = ExpertEngine.from_kbs(('gastro', 'derm', 'ophthy', 'head_and_neck')).as_tool('gi_derm_sensory_expert')
    )

    class ByteTok:
        pad_token_id, eos_token_id = 0, 1
        encode = lambda self, text, add_special_tokens = False: [b + 2 for b in text.encode('utf-8')]
        decode = lambda self, ids, skip_special_tokens = True: bytes(i - 2 for i in ids if i >= 2).decode('utf-8', errors = 'ignore')

    class ExpertRouterMock(nn.Module):
        def __init__(self, tok):
            super().__init__()
            self.tok = tok

        def generate(self, input_ids, attention_mask = None, max_new_tokens = 128, **kwargs):
            outs = []
            for row in input_ids:
                text = self.tok.decode(row.tolist())
                if TOOL_RESP_OPEN in text:
                    res = json.loads(re.search(r'<tool_response>\s*(\{.*?\})\s*</tool_response>', text, re.DOTALL).group(1))
                    reply = f"Vetoed: {', '.join(res.get('vetoed_drugs', []))}. Status: {res.get('overall_status')}."
                elif 'metformin' in text.lower():
                    reply = format_tool_call('renal_pulm_id_expert', dict(drugs = ['metformin'], measurements = dict(egfr = 22.)), reg)
                else:
                    reply = format_tool_call('gi_derm_sensory_expert', dict(drugs = ['apixaban'], conditions = ['upper_gi_bleed']), reg)
                outs.append(row.tolist() + (self.tok.encode(reply) + [self.tok.eos_token_id])[:max_new_tokens])
            ml = max(len(o) for o in outs)
            return torch.tensor([o + [0] * (ml - len(o)) for o in outs], dtype = torch.long)

    tok = ByteTok()
    traces = run_tool_loop_batch(
        ExpertRouterMock(tok), tok,
        ['Patient with eGFR 22 considered for metformin.', 'Patient with upper GI bleed considered for apixaban.'],
        registry = reg, device = 'cpu', batch_size = 2
    )
    assert traces[0].valid_exec and traces[0].parsed_call.name == 'renal_pulm_id_expert' and traces[0].tool_result['vetoed_drugs'] == ['metformin'] and 'metformin' in traces[0].turn2_raw
    assert traces[1].valid_exec and traces[1].parsed_call.name == 'gi_derm_sensory_expert' and traces[1].tool_result['vetoed_drugs'] == ['apixaban'] and 'apixaban' in traces[1].turn2_raw

def test_train_expert_grpo_default_and_custom_n_experts():
    import train_expert_grpo as grpo

    # default dual
    reg, expert_kbs = grpo.build_expert_registry()
    assert list(reg) == ['renal_pulm_id_expert', 'gi_derm_sensory_expert']
    train_ex, val_ex, test_ex = grpo.build_expert_dataset(reg, expert_kbs, train_per_archetype = 1, val_per_archetype = 1, test_per_archetype = 1, seed = 7)
    assert len(train_ex) == len(val_ex) == len(test_ex) == 16

    for ex in val_ex:
        res_ok = execute_tool_call(ToolCall(ex.tool_name, ex.arguments), reg)
        tr_ok = ToolRunTrace(ex.prompt(), format_tool_call(ex.tool_name, ex.arguments, reg), ToolCall(ex.tool_name, ex.arguments), res_ok, 'Findings: ' + ', '.join(grpo.required_tokens(res_ok)))
        assert grpo.compute_reward(ex, tr_ok)[0] == 1.0
        other = next(t for t in reg if t != ex.tool_name)
        tr_bad = ToolRunTrace(ex.prompt(), format_tool_call(other, ex.arguments, reg), ToolCall(other, ex.arguments), execute_tool_call(ToolCall(other, ex.arguments), reg), 'CLEAR.')
        assert grpo.compute_reward(ex, tr_bad)[0] <= 0.15

    # custom cli experts
    reg3, kbs3 = grpo.build_expert_registry('renal_calc=nephro|Renal expert;pulm_id_calc=pulm,id;gi_sensory_calc=gi,eye,hnc')
    assert list(reg3) == ['renal_calc', 'pulm_id_calc', 'gi_sensory_calc']
    assert 'Renal expert' in reg3['renal_calc'].to_openai_schema()['function']['description']
    tr3, _, _ = grpo.build_expert_dataset(reg3, kbs3, train_per_archetype = 1, val_per_archetype = 1, test_per_archetype = 1, seed = 3)
    assert {e.tool_name for e in tr3} == {'renal_calc', 'pulm_id_calc', 'gi_sensory_calc'}

    specs4 = grpo.parse_expert_specs(dict(renal = ['nephro'], pulm = ['pulm'], gi = 'gastro,derm', ent_eye = dict(kbs = ['eye', 'hnc'], description = 'Sensory')))
    assert len(specs4) == 4 and specs4[3] == ('ent_eye', ('ophthy', 'head_and_neck'), 'Sensory')
