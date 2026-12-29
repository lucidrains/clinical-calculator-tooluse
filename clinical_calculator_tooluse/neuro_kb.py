import copy
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import xml.etree.ElementTree as ET
import zipfile

import yaml

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, default, engine_backend_cache_key, exists, load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR, _download_file, _merge_reactive_rules, _resolve_base_bundle,
)

# constants

DEFAULT_NEURO_KB_PATH = KB_DIR / 'neuro_semio2brain.json.gz'

SEMIO2BRAIN_XLSX_URL = 'https://raw.githubusercontent.com/thenineteen/Semio2Brain-Database/main/Semio2Brain%20Database.xlsx'
SEMIO2BRAIN_DICT_URL = 'https://raw.githubusercontent.com/fepegar/Semiology-Visualisation-Tool/stable/resources/semiology_dictionary.yaml'
SEMIO2BRAIN_CITATION = 'Alim-Marvasti et al., Brain Communications 2022;4(3):fcac130 (Semio2Brain, Zenodo 10.5281/zenodo.4606589)'

DEFAULT_HTTP_TIMEOUT = 60.

# top-level cortical/subcortical localizing columns in Semio2Brain sheet1 (0-based)
SEMIO2BRAIN_LOBE_COLS: dict[int, tuple[str, str]] = {
    17: ('temporal_lobe', 'Temporal Lobe'),
    37: ('frontal_lobe', 'Frontal Lobe'),
    71: ('cingulate', 'Cingulate Cortex'),
    79: ('parietal_lobe', 'Parietal Lobe'),
    88: ('occipital_lobe', 'Occipital Lobe'),
    98: ('insula', 'Insular Cortex'),
    107: ('hypothalamus', 'Hypothalamus'),
}

_LAT_COLS: tuple[tuple[int, str], ...] = (
    (10, 'CL'), (11, 'IL'), (12, 'BL'), (13, 'DomH'), (14, 'NonDomH'),
)

# upstream semiology_dictionary.yaml has an unparenthesized alternation in Olfactory-Gustatory:
# `burn(ing)? (aura)|(sens[a-z]*)` which otherwise matches every `Somatosensory` row
_UPSTREAM_REGEX_FIXES: dict[str, str] = {
    'burn(ing)? (aura)|(sens[a-z]*)': 'burn(ing)? (?:aura|sens[a-z]*)',
}

_XLSX_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

# helpers

def _fnum(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0

def _col_idx(ref: str) -> int:
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return n - 1

def _flatten_semiology_dict(raw_yaml: dict[str, Any]) -> dict[str, tuple[str, list[str]]]:
    root = raw_yaml.get('semiology', raw_yaml)
    leaves: dict[str, tuple[str, list[str]]] = {}

    def _walk(node: Any, path: tuple[str, ...] = ()):
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, (*path, str(k)))
        elif isinstance(node, list) and path:
            cname = path[-1]
            if not cname.startswith('No Semiology'):
                pats = [_UPSTREAM_REGEX_FIXES.get(str(p), str(p)) for p in node]
                leaves[cname] = (path[0], pats)

    _walk(root)
    return leaves

def _compile_regex_map(leaves: dict[str, tuple[str, list[str]]]) -> dict[str, tuple[str, list[re.Pattern[str]]]]:
    out: dict[str, tuple[str, list[re.Pattern[str]]]] = {}
    for cname, (domain, pats) in leaves.items():
        compiled: list[re.Pattern[str]] = []
        for p in pats:
            try:
                compiled.append(re.compile(p, re.I))
            except re.error:
                compiled.append(re.compile(re.escape(p), re.I))
        out[cname] = (domain, compiled)
    return out

def _match_canonical_semiology(
    raw_cat: str,
    raw_rep: str,
    canon_res: dict[str, tuple[str, list[re.Pattern[str]]]],
) -> str | None:
    for text in (raw_cat, raw_rep):
        if not text:
            continue
        for cname, (_, pats) in canon_res.items():
            if any(rx.search(text) for rx in pats):
                return cname
    return None

def _read_xlsx_sheet1_rows(xlsx_path: str | Path) -> list[dict[int, str]]:
    with zipfile.ZipFile(xlsx_path) as zf:
        ss_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
        strings = [
            ''.join(t.text or '' for t in si.findall('.//m:t', _XLSX_NS))
            for si in ss_root.findall('m:si', _XLSX_NS)
        ]
        sheet_root = ET.fromstring(zf.read('xl/worksheets/sheet1.xml'))
        rows: list[dict[int, str]] = []
        for row_el in sheet_root.findall('.//m:sheetData/m:row', _XLSX_NS):
            rd: dict[int, str] = {}
            for cell in row_el.findall('m:c', _XLSX_NS):
                ci = _col_idx(cell.attrib['r'])
                t = cell.attrib.get('t')
                v = cell.find('m:v', _XLSX_NS)
                if not exists(v):
                    is_el = cell.find('m:is', _XLSX_NS)
                    val = ''.join(x.text or '' for x in is_el.findall('.//m:t', _XLSX_NS)) if exists(is_el) else None
                elif t == 's':
                    val = strings[int(v.text)]
                else:
                    val = v.text
                if exists(val) and val != '':
                    rd[ci] = val
            if rd:
                rows.append(rd)
        return rows

# data container & parser

@dataclass
class Semio2BrainData:
    version: str = 'semio2brain-v1.2.3'
    spontaneous_rows: int = 0
    skipped_cs_rows: int = 0
    unmapped_rows: int = 0
    lobe_totals: dict[str, float] = field(default_factory = dict)
    semiology_domain: dict[str, str] = field(default_factory = dict)
    semiology_patterns: dict[str, list[str]] = field(default_factory = dict)
    semiology_lobe_counts: dict[str, dict[str, float]] = field(default_factory = dict)
    semiology_lat_counts: dict[str, dict[str, float]] = field(default_factory = dict)
    semiology_refs: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            spontaneous_rows = self.spontaneous_rows,
            skipped_cs_rows = self.skipped_cs_rows,
            unmapped_rows = self.unmapped_rows,
            canonical_semiologies = len(self.semiology_lobe_counts),
            lobes = len(self.lobe_totals),
            localizing_datapoints = int(round(sum(self.lobe_totals.values()))),
            lateralizing_datapoints = int(round(
                sum(v for d in self.semiology_lat_counts.values() for v in d.values())
            )),
            unique_citations = len({r for refs in self.semiology_refs.values() for r in refs}),
        )

def parse_semio2brain(
    xlsx_path: str | Path,
    dict_yaml_path: str | Path,
    *,
    exclude_cortical_stimulation: bool = True,
    version: str = 'semio2brain-v1.2.3',
) -> Semio2BrainData:
    raw_dict = yaml.safe_load(Path(dict_yaml_path).read_text(encoding = 'utf-8'))
    leaves = _flatten_semiology_dict(raw_dict)
    canon_res = _compile_regex_map(leaves)
    rows = _read_xlsx_sheet1_rows(xlsx_path)

    lobe_totals: Counter[str] = Counter()
    sem_lobe: dict[str, Counter[str]] = defaultdict(Counter)
    sem_lat: dict[str, Counter[str]] = defaultdict(Counter)
    sem_refs: dict[str, set[str]] = defaultdict(set)

    cur_ref = ''
    spontaneous_rows = skipped_cs = unmapped = 0

    for row in rows[2:]:
        if row.get(0):
            cur_ref = row[0].strip()

        is_cs = str(row.get(125, '')).strip().lower() == 'y'
        is_ss = str(row.get(126, '')).strip().lower() == 'y'
        gt_es = str(row.get(8, '')).strip().lower() == 'es'
        if exclude_cortical_stimulation and ((is_cs and not is_ss) or (gt_es and not is_ss)):
            skipped_cs += 1
            continue

        raw_cat = (row.get(4) or '').strip()
        raw_rep = (row.get(3) or '').strip()
        if not raw_cat and not raw_rep:
            continue

        matched = _match_canonical_semiology(raw_cat, raw_rep, canon_res)
        if not exists(matched):
            unmapped += 1
            continue

        spontaneous_rows += 1
        if cur_ref:
            sem_refs[matched].add(cur_ref)

        for ci, (lobe_id, _) in SEMIO2BRAIN_LOBE_COLS.items():
            v = _fnum(row.get(ci))
            if v > 0.0:
                sem_lobe[matched][lobe_id] += v
                lobe_totals[lobe_id] += v

        for ci, lbl in _LAT_COLS:
            v = _fnum(row.get(ci))
            if v > 0.0:
                sem_lat[matched][lbl] += v

    return Semio2BrainData(
        version = version,
        spontaneous_rows = spontaneous_rows,
        skipped_cs_rows = skipped_cs,
        unmapped_rows = unmapped,
        lobe_totals = dict(lobe_totals),
        semiology_domain = {k: dom for k, (dom, _) in leaves.items()},
        semiology_patterns = {k: pats for k, (_, pats) in leaves.items()},
        semiology_lobe_counts = {k: dict(v) for k, v in sem_lobe.items() if v},
        semiology_lat_counts = {k: dict(v) for k, v in sem_lat.items() if v},
        semiology_refs = {k: sorted(v) for k, v in sem_refs.items() if v},
    )

# compiler -> ExpertEngine bundle (INTERNIST-1 lobar + polymorphic {var} laterality & cross-specialty bridge + MYCIN focal ASM ladder)

def _prule(
    rid: str, salience: int, conds: Sequence[str | dict[str, Any]],
    asserts: Sequence[str], alerts: Sequence[str] = (),
    *, citation: str = SEMIO2BRAIN_CITATION, quote: str = '',
) -> dict[str, Any]:
    return dict(
        id = rid,
        salience = salience,
        conditions = [dict(key = c) if isinstance(c, str) else c for c in conds],
        assert_facts = list(asserts),
        alerts = list(alerts),
        citation = citation,
        quote = quote,
    )

def compile_semio2brain_kb(
    data: Semio2BrainData,
    *,
    min_semiology_n: float = 5.0,
    min_profile_count: float = 2.0,
    min_lr_pos: float = 1.15,
    min_lat_n: float = 10.0,
    min_lat_ratio: float = 0.75,
    include_neuro_safety_supplement: bool = True,
) -> dict[str, Any]:
    lobe_totals = {l: float(v) for l, v in data.lobe_totals.items() if v > 0.0}
    grand_tot = sum(lobe_totals.values())
    if grand_tot <= 0.0:
        raise ValueError('Semio2BrainData contains no localizing datapoints')

    findings: list[dict[str, Any]] = []
    sem_slugs: dict[str, str] = {}
    sem_meta: dict[str, dict[str, Any]] = {}

    for cname in sorted(data.semiology_lobe_counts):
        lcounts = data.semiology_lobe_counts[cname]
        tot = sum(lcounts.values())
        if tot < min_semiology_n:
            continue
        fid = slugify_label(cname)
        sem_slugs[cname] = fid

        # Laplace-smoothed positive likelihood ratio LR+ = P(s|l) / P(s|~l)
        max_lr = 0.0
        lobe_lr: dict[str, float] = {}
        for lid, lt in lobe_totals.items():
            c = lcounts.get(lid, 0.0)
            p_s_l = (c + 0.5) / (lt + 1.0)
            p_s_notl = (tot - c + 0.5) / (grand_tot - lt + 1.0)
            lr = p_s_l / p_s_notl
            lobe_lr[lid] = round(lr, 3)
            if lr > max_lr:
                max_lr = lr

        imp = 4 if max_lr >= 10.0 else (3 if max_lr >= 4.0 else (2 if max_lr >= 1.8 else 1))
        findings.append(dict(
            id = fid,
            name = cname,
            category = data.semiology_domain.get(cname, 'semiology'),
            import_level = imp,
            cost = 1,
        ))
        refs = data.semiology_refs.get(cname, ())
        sem_meta[fid] = dict(
            canonical_name = cname,
            domain = data.semiology_domain.get(cname, 'semiology'),
            total_localizing_n = int(round(tot)),
            lobe_counts = {k: int(round(v)) for k, v in lcounts.items()},
            lobe_lr_pos = lobe_lr,
            lat_counts = {k: int(round(v)) for k, v in (data.semiology_lat_counts.get(cname) or {}).items()},
            n_articles = len(refs),
            sample_citation = refs[0] if refs else SEMIO2BRAIN_CITATION,
            patterns = list(data.semiology_patterns.get(cname, ())),
        )

    hypotheses: list[dict[str, Any]] = []
    lobe_names = {lid: label for lid, label in SEMIO2BRAIN_LOBE_COLS.values()}
    for lid, lt in lobe_totals.items():
        profile: list[dict[str, Any]] = []
        for cname, fid in sem_slugs.items():
            lcounts = data.semiology_lobe_counts[cname]
            c = lcounts.get(lid, 0.0)
            tot = sum(lcounts.values())
            if c < min_profile_count:
                continue
            lr_pos = ((c + 0.5) / (lt + 1.0)) / ((tot - c + 0.5) / (grand_tot - lt + 1.0))
            if lr_pos < min_lr_pos:
                continue
            evok = 5 if lr_pos >= 15.0 else (4 if lr_pos >= 5.0 else (3 if lr_pos >= 2.5 else (2 if lr_pos >= 1.5 else 1)))
            recall = c / lt
            freq = 4 if recall >= 0.08 else (3 if recall >= 0.04 else (2 if recall >= 0.015 else 1))
            profile.append(dict(finding_id = fid, evoking = evok, frequency = freq))

        hypotheses.append(dict(
            id = lid,
            name = lobe_names.get(lid, lid.replace('_', ' ').title()),
            category = 'epileptogenic_zone',
            profile = profile,
        ))

    # Polymorphic static facts for laterality algebra + empirical Semio2Brain lateralization table
    kb_facts: list[dict[str, Any]] = [
        dict(key = 'opposite_side:left:right', citation = 'Neuroanatomy Crossing Axiom', quote = 'Contralateral to left-sided semiology is right hemisphere.'),
        dict(key = 'opposite_side:right:left', citation = 'Neuroanatomy Crossing Axiom', quote = 'Contralateral to right-sided semiology is left hemisphere.'),
        dict(key = 'same_side:left:left', citation = 'Neuroanatomy Laterality Axiom', quote = 'Ipsilateral to left-sided semiology is left hemisphere.'),
        dict(key = 'same_side:right:right', citation = 'Neuroanatomy Laterality Axiom', quote = 'Ipsilateral to right-sided semiology is right hemisphere.'),
    ]

    lat_summary: dict[str, dict[str, Any]] = {}
    for cname, fid in sem_slugs.items():
        lat = data.semiology_lat_counts.get(cname) or {}
        refs = data.semiology_refs.get(cname, ())
        sample_cite = f'{SEMIO2BRAIN_CITATION} (e.g., {refs[0][:100]})' if refs else SEMIO2BRAIN_CITATION

        cl, il = lat.get('CL', 0.0), lat.get('IL', 0.0)
        if cl + il >= min_lat_n:
            ratio = max(cl, il) / (cl + il)
            direction = 'contralateral' if cl >= il else 'ipsilateral'
            pos, neg = (cl, il) if cl >= il else (il, cl)
            log_odds = round(math.log((pos + 0.5) / (neg + 0.5)), 4)
            kb_facts.append(dict(
                key = f'semio_lat_logodds:{fid}:{direction}',
                value = str(log_odds),
                citation = sample_cite,
                quote = f'{cname} lateralizes {direction} in {int(pos)}/{int(cl + il)} ({100.0 * ratio:.1f}%) spontaneous cases (log-odds={log_odds}).',
            ))
            if ratio >= min_lat_ratio:
                kb_facts.append(dict(
                    key = f'semio_lat:{fid}:{direction}',
                    value = f'{round(ratio, 3)}',
                    citation = sample_cite,
                    quote = f'{cname} is {100.0 * ratio:.1f}% {direction} ({int(pos)} vs {int(neg)}) across {len(refs)} Semio2Brain studies.',
                ))
                lat_summary[fid] = dict(kind = direction, pos = int(pos), neg = int(neg), ratio = round(ratio, 3), log_odds = log_odds)

        dom, nondom = lat.get('DomH', 0.0), lat.get('NonDomH', 0.0)
        if dom + nondom >= min_lat_n:
            ratio = max(dom, nondom) / (dom + nondom)
            direction = 'dominant' if dom >= nondom else 'non_dominant'
            pos, neg = (dom, nondom) if dom >= nondom else (nondom, dom)
            log_odds = round(math.log((pos + 0.5) / (neg + 0.5)), 4)
            kb_facts.append(dict(
                key = f'semio_lat_logodds:{fid}:{direction}',
                value = str(log_odds),
                citation = sample_cite,
                quote = f'{cname} lateralizes to {direction} hemisphere in {int(pos)}/{int(dom + nondom)} ({100.0 * ratio:.1f}%) spontaneous cases (log-odds={log_odds}).',
            ))
            if ratio >= min_lat_ratio:
                kb_facts.append(dict(
                    key = f'semio_lat:{fid}:{direction}',
                    value = f'{round(ratio, 3)}',
                    citation = sample_cite,
                    quote = f'{cname} is {100.0 * ratio:.1f}% {direction} hemisphere ({int(pos)} vs {int(neg)}) across {len(refs)} Semio2Brain studies.',
                ))
                lat_summary[fid] = dict(kind = direction, pos = int(pos), neg = int(neg), ratio = round(ratio, 3), log_odds = log_odds)

    reactive_rules: list[dict[str, Any]] = [
        _prule(
            'NEURO_FINDING_TO_SEMIO', 98,
            ['finding:{s}'], ['semio:{s}', 'neuro:focal_seizure_present'],
            quote = 'Bridge confirmed HypothesisEngine semiology finding into reactive laterality & cross-specialty safety.',
        ),
        _prule(
            'NEURO_SEMIO_SIDE_PRESENT', 97,
            ['semio_side:{s}:{side}'], ['semio:{s}', 'neuro:focal_seizure_present'],
            quote = 'Lateralized seizure semiology implies focal seizure activity.',
        ),
        _prule(
            'NEURO_LAT_CONTRALATERAL', 90,
            ['semio_side:{s}:{side}', 'semio_lat:{s}:contralateral', 'opposite_side:{side}:{hemi}'],
            ['hemi_support:{hemi}:{s}', 'hemi_candidate:{hemi}'],
            quote = 'Contralateral-lateralizing semiology supports epileptogenic zone in the opposite hemisphere.',
        ),
        _prule(
            'NEURO_LAT_IPSILATERAL', 90,
            ['semio_side:{s}:{side}', 'semio_lat:{s}:ipsilateral', 'same_side:{side}:{hemi}'],
            ['hemi_support:{hemi}:{s}', 'hemi_candidate:{hemi}'],
            quote = 'Ipsilateral-lateralizing semiology supports epileptogenic zone in the same hemisphere.',
        ),
        _prule(
            'NEURO_LAT_DOMINANT', 90,
            ['semio:{s}', 'semio_lat:{s}:dominant', 'dominant_hemisphere:{hemi}'],
            ['hemi_support:{hemi}:{s}', 'hemi_candidate:{hemi}'],
            quote = 'Dominant-hemisphere semiology localizes to the language-dominant hemisphere.',
        ),
        _prule(
            'NEURO_LAT_NONDOMINANT', 90,
            ['semio:{s}', 'semio_lat:{s}:non_dominant', 'dominant_hemisphere:{dom}', 'opposite_side:{dom}:{hemi}'],
            ['hemi_support:{hemi}:{s}', 'hemi_candidate:{hemi}'],
            quote = 'Non-dominant-hemisphere semiology localizes opposite the language-dominant hemisphere.',
        ),
        _prule(
            'NEURO_LAT_DISCORDANCE', 80,
            ['hemi_candidate:left', 'hemi_candidate:right'],
            ['neuro_flag:lateralization_discordant'],
            ['neuro:lateralization_discordant:left_vs_right'],
            quote = 'Contradictory left and right lateralizing signs detected; verify handedness/dominance or rapid bihemispheric propagation.',
        ),
        _prule(
            'NEURO_LOCALIZE_EZ', 70,
            ['hypothesis:{lobe}', 'hemi_candidate:{hemi}', dict(key = 'neuro_flag:lateralization_discordant', op = 'not_present')],
            ['epileptogenic_zone:{hemi}:{lobe}'],
            ['neuro_ez:{hemi}:{lobe}'],
            quote = 'Concluded lobar localization combined with concordant hemisphere lateralization identifies candidate epileptogenic zone.',
        ),
        _prule(
            'NEURO_BRIDGE_SEIZURE_SAFETY', 85,
            ['neuro:focal_seizure_present'],
            ['medrt_cond:seizures', 'medrt_cond:epilepsy', 'ade_syndrome:seizure'],
            citation = f'{SEMIO2BRAIN_CITATION} -> MED-RT / OnSIDES Cross-Specialty Bridge',
            quote = 'Confirmed focal seizure semiology bridges into MED-RT seizure/epilepsy contraindications and OnSIDES seizure ADE screening.',
        ),
    ]

    neuro_safety_supplement: list[dict[str, str]] = []
    if include_neuro_safety_supplement:
        for asm, label in (
            ('carbamazepine', 'Carbamazepine'),
            ('phenytoin', 'Phenytoin'),
            ('oxcarbazepine', 'Oxcarbazepine'),
        ):
            kb_facts.append(dict(
                key = f'na_channel_asm:{asm}',
                citation = 'ILAE / Glauser et al., Epilepsia 2013; Perucca et al., Epilepsia 1998',
                quote = f'{label} is a voltage-gated sodium-channel-blocking ASM that can aggravate myoclonic, absence, and SCN1A/Dravet seizures.',
            ))
        reactive_rules.extend([
            _prule('NEURO_MED_DRUG', 96, ['drug:{d}'], ['neuro_med:{d}'], quote = 'Normalize ordered drug for neuro-safety checks.'),
            _prule('NEURO_MED_ACTIVE', 96, ['active_intervention:{d}'], ['neuro_med:{d}'], quote = 'Normalize active intervention for neuro-safety checks.'),
            _prule('NEURO_MED_REGIMEN', 96, ['therapy.regimen:{d}'], ['neuro_med:{d}'], quote = 'Normalize candidate regimen for neuro-safety checks.'),
            _prule('NEURO_MED_HOME', 96, ['home_med:{d}'], ['neuro_med:{d}'], quote = 'Normalize home medication for neuro-safety checks.'),
            _prule('NEURO_MED_COMED', 96, ['co_med:{d}'], ['neuro_med:{d}'], quote = 'Normalize co-medication for neuro-safety checks.'),
            dict(
                id = 'NEURO_SAFETY_CEFEPIME_CKD_NCSE',
                salience = 65,
                conditions = [dict(key = 'neuro_med:cefepime', op = 'present')],
                any_conditions = [
                    dict(key = 'egfr', op = 'lt', value = 30.0),
                    dict(key = 'cockcroft_gault_crcl', op = 'lt', value = 30.0),
                ],
                assert_facts = ['neuro_avoid_hit:cefepime:ckd_neurotoxicity_ncse'],
                alerts = ['neuro_avoid:cefepime:ckd_neurotoxicity_ncse:egfr_lt_30'],
                citation = 'FDA Cefepime SPL (Warnings & Precautions: Neurotoxicity)',
                quote = 'Serious neurotoxicity including encephalopathy, myoclonus, and non-convulsive status epilepticus occurs with cefepime, especially in severe renal impairment (CrCl/eGFR < 30 mL/min).',
            ),
            dict(
                id = 'NEURO_SAFETY_IMIPENEM_SEIZURE',
                salience = 65,
                conditions = [
                    dict(key = 'neuro_med:imipenem', op = 'present'),
                    dict(key = 'medrt_cond:seizures', op = 'present'),
                ],
                assert_facts = ['neuro_avoid_hit:imipenem:seizure_threshold'],
                alerts = ['neuro_avoid:imipenem:seizure_threshold:seizures'],
                citation = 'FDA Imipenem/Cilastatin SPL (Warnings & Precautions: Seizures)',
                quote = 'CNS adverse reactions including seizures have been reported with imipenem/cilastatin, most commonly in patients with CNS disorders or history of seizures.',
            ),
            _prule(
                'NEURO_SAFETY_MYOCLONIC_NA_BLOCKER', 65,
                ['semio:myoclonic', 'neuro_med:{d}', 'na_channel_asm:{d}'],
                ['neuro_avoid_hit:{d}:myoclonic_aggravation'],
                ['neuro_avoid:{d}:myoclonic_aggravation:na_channel_blocker'],
                citation = 'ILAE / Glauser et al., Epilepsia 2013; Perucca et al., Epilepsia 1998',
                quote = 'Sodium-channel-blocking ASMs (carbamazepine, phenytoin, oxcarbazepine) are contraindicated / aggravate myoclonic and SCN1A/Dravet seizures.',
            ),
        ])
        neuro_safety_supplement = [
            dict(rule_id = 'NEURO_SAFETY_CEFEPIME_CKD_NCSE', source = 'FDA Cefepime SPL (Warnings & Precautions: Neurotoxicity)'),
            dict(rule_id = 'NEURO_SAFETY_IMIPENEM_SEIZURE', source = 'FDA Imipenem/Cilastatin SPL (Warnings & Precautions: Seizures)'),
            dict(rule_id = 'NEURO_SAFETY_MYOCLONIC_NA_BLOCKER', source = 'ILAE / Glauser et al., Epilepsia 2013; Perucca et al., Epilepsia 1998'),
        ]

    # MYCIN backward focal-epilepsy ASM preference ladder (for closed-loop cross-specialty safety backtracking)
    focal_asms = (
        ('carbamazepine', 0.94, 'ILAE/AAN Focal Epilepsy Guideline (Glauser et al., Epilepsia 2013)', 'Level A first-line monotherapy for focal-onset seizures (watch HLA-B*15:02 / HLA-A*31:01 & CYP3A4 induction).'),
        ('phenytoin', 0.88, 'ILAE/AAN Focal Epilepsy Guideline (Glauser et al., Epilepsia 2013)', 'Level A focal-onset ASM (watch CYP2C9 phenoconversion & enzyme induction).'),
        ('valproic_acid', 0.82, 'ILAE/AAN Focal Epilepsy Guideline (Glauser et al., Epilepsia 2013)', 'Level B focal-onset ASM (watch carbapenem clearance crash, hepatotoxicity, and teratogenicity).'),
        ('levetiracetam', 0.78, 'ILAE/AAN Focal Epilepsy Guideline (Glauser et al., Epilepsia 2013)', 'Level A focal-onset ASM with minimal CYP DDIs (requires renal dose adjustment when CrCl < 80 mL/min).'),
        ('lacosamide', 0.72, 'AAN/AES New-Onset Epilepsy Update (Kanner et al., Neurology 2018)', 'Sodium-channel focal-onset ASM with low CYP DDI profile.'),
    )
    backward_kb = dict(
        name = 'Focal Epilepsy Anti-Seizure Medication Selection',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'focal_epilepsy', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            dict(
                id = f'NEURO_ASM_{reg.upper()}',
                cf = cf,
                premises = [dict(context = 'patient', param = 'focal_epilepsy', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = reg)],
                citation = cite,
                quote = quote,
            )
            for reg, cf, cite, quote in focal_asms
        ],
    )

    return dict(
        name = 'Semio2Brain Clinical Epilepsy Localization & Cross-Specialty Bridge',
        version = data.version,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Semio2Brain Lobar Epileptogenic-Zone Localization',
            version = data.version,
            findings = findings,
            hypotheses = hypotheses,
            rules = [],
        ),
        reactive = dict(
            binds = [],
            facts = kb_facts,
            rules = reactive_rules,
        ),
        provenance = dict(
            source = SEMIO2BRAIN_CITATION,
            xlsx_url = SEMIO2BRAIN_XLSX_URL,
            dict_url = SEMIO2BRAIN_DICT_URL,
            upstream_regex_fixes = dict(_UPSTREAM_REGEX_FIXES),
            stats = data.stats(),
            lobe_priors = {k: round(v / grand_tot, 4) for k, v in lobe_totals.items()},
            lateralization_rules = lat_summary,
            neuro_safety_supplement = neuro_safety_supplement,
            semiologies = sem_meta,
        ),
    )

# build / load / consult API

_NEURO_KB_CACHE: dict[Path, dict[str, Any]] = {}
_NEURO_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_neuro_kb(
    out_path: str | Path = DEFAULT_NEURO_KB_PATH,
    *,
    xlsx_path: str | Path | None = None,
    dict_yaml_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/neuro',
    force_download: bool = False,
) -> dict[str, Any]:
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents = True, exist_ok = True)
    x_path = Path(xlsx_path) if exists(xlsx_path) else cache_p / 'Semio2Brain_Database.xlsx'
    if not exists(xlsx_path) and (force_download or not x_path.exists()):
        _download_file(x_path, SEMIO2BRAIN_XLSX_URL, DEFAULT_HTTP_TIMEOUT)
    d_path = Path(dict_yaml_path) if exists(dict_yaml_path) else cache_p / 'semiology_dictionary.yaml'
    if not exists(dict_yaml_path) and (force_download or not d_path.exists()):
        _download_file(d_path, SEMIO2BRAIN_DICT_URL, DEFAULT_HTTP_TIMEOUT)
    data = parse_semio2brain(x_path, d_path)
    kb = compile_semio2brain_kb(data)
    out = Path(out_path)
    save_kb(kb, out)
    _NEURO_KB_CACHE[out.resolve()] = kb
    return kb

def load_neuro_kb(kb_path: str | Path = DEFAULT_NEURO_KB_PATH) -> dict[str, Any]:
    p = Path(kb_path).resolve()
    cached = _NEURO_KB_CACHE.get(p)
    if exists(cached):
        return cached
    if not p.exists():
        raise FileNotFoundError(f'Neurology Semio2Brain KB not found at {p}. Run build_and_save_neuro_kb() first.')
    kb = load_kb(p)
    _NEURO_KB_CACHE[p] = kb
    return kb

def build_neuro_engine(
    kb_path: str | Path = DEFAULT_NEURO_KB_PATH,
    *,
    backend: Any = None,
) -> ExpertEngine:
    p = Path(kb_path).resolve()
    cache_key = (p, engine_backend_cache_key(backend))
    cached = _NEURO_ENGINE_CACHE.get(cache_key)
    if exists(cached):
        return cached
    kb = load_neuro_kb(p)
    eng = ExpertEngine(
        backward_kb = kb['backward'],
        hypothesis_kb = kb['hypotheses'],
        reactive_spec = kb['reactive'],
        metadata = dict(name = kb['name'], version = kb['version'], provenance = kb.get('provenance', {})),
        backend = backend,
    )
    _NEURO_ENGINE_CACHE[cache_key] = eng
    return eng

def compose_with_neuro(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    neuro_kb: dict[str, Any] | str | Path | None = None,
    include_hypotheses: bool = True,
    include_backward: bool = False,
) -> dict[str, Any]:
    bundle = _resolve_base_bundle(base_kb)
    if not exists(neuro_kb):
        nkb = load_neuro_kb()
    elif isinstance(neuro_kb, (str, Path)):
        nkb = load_kb(neuro_kb)
    else:
        nkb = copy.deepcopy(neuro_kb)

    if include_hypotheses and not bundle.get('hypotheses') and nkb.get('hypotheses'):
        bundle['hypotheses'] = copy.deepcopy(nkb['hypotheses'])
    if include_backward and not bundle.get('backward') and nkb.get('backward'):
        bundle['backward'] = copy.deepcopy(nkb['backward'])

    n_reac = nkb.get('reactive') or {}
    base_reac = copy.deepcopy(bundle.get('reactive') or dict(binds = [], rules = []))
    base_facts = list(base_reac.get('facts', ()))
    seen_fkeys = {f['key'] if isinstance(f, dict) else str(f) for f in base_facts}
    for f in n_reac.get('facts', ()):
        fk = f['key'] if isinstance(f, dict) else str(f)
        if fk not in seen_fkeys:
            seen_fkeys.add(fk)
            base_facts.append(copy.deepcopy(f))
    if base_facts:
        base_reac['facts'] = base_facts
    bundle['reactive'] = base_reac
    return _merge_reactive_rules(bundle, copy.deepcopy(n_reac.get('rules', ())))

def attach_neuro(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    neuro_kb: dict[str, Any] | str | Path | None = None,
    include_hypotheses: bool = True,
    include_backward: bool = False,
    calculators = None,
    label_attrs: tuple[str, ...] = (),
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_neuro(
        base_kb,
        neuro_kb = neuro_kb,
        include_hypotheses = include_hypotheses,
        include_backward = include_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        calculators = default(calculators, base_kb.calculators)
        label_attrs = label_attrs or base_kb.label_attrs
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, calculators = calculators, label_attrs = label_attrs, backend = backend)

def resolve_semiology_id(term: str, kb: dict[str, Any]) -> str:
    sem_meta = (kb.get('provenance') or {}).get('semiologies') or {}
    slug = slugify_label(term)
    if slug in sem_meta:
        return slug
    low = term.strip().lower()
    for fid, info in sem_meta.items():
        if info.get('canonical_name', '').lower() == low:
            return fid
    wants_post = 'post' in low
    matches: list[tuple[int, int, int, str]] = []
    for fid, info in sem_meta.items():
        is_post = fid.startswith('postictal_')
        for pat in info.get('patterns', ()):
            try:
                m = re.search(pat, term, re.I)
                if exists(m):
                    post_bonus = 1 if (wants_post == is_post) else 0
                    starts_zero = 1 if m.start() == 0 else 0
                    matches.append((post_bonus, starts_zero, m.end() - m.start(), fid))
                    break
            except re.error:
                continue
    if matches:
        matches.sort(key = lambda x: (-x[0], -x[1], -x[2], x[3]))
        return matches[0][3]
    raise ValueError(f'unknown Semio2Brain semiology term: {term!r}')

def localize_seizure(
    semiologies: Sequence[str | tuple[str, str] | dict[str, Any]],
    *,
    absent: Sequence[str] = (),
    dominant_hemisphere: str = 'left',
    engine: ExpertEngine | None = None,
    kb_path: str | Path = DEFAULT_NEURO_KB_PATH,
    backend: Any = None,
    top_k: int = 5,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_neuro_engine(kb_path = kb_path, backend = backend)
    kb = load_neuro_kb(kb_path)
    present_fids: list[str] = []
    present_cfs: dict[str, float] = {}
    reactive_facts: list[str] = [f'dominant_hemisphere:{dominant_hemisphere.strip().lower()}']
    resolved_inputs: list[dict[str, Any]] = []

    for item in semiologies:
        side = ''
        cf = 1.0
        if isinstance(item, str):
            raw_term = item
        elif isinstance(item, tuple):
            raw_term, side = str(item[0]), str(item[1]).strip().lower()
        elif isinstance(item, dict):
            raw_term = str(item.get('semiology') or item.get('term') or item.get('id'))
            side = str(item.get('side') or '').strip().lower()
            cf = float(item.get('cf', 1.0))
        else:
            raise ValueError(f'unsupported semiology entry: {item!r}')

        fid = resolve_semiology_id(raw_term, kb)
        present_fids.append(fid)
        if cf != 1.0:
            present_cfs[fid] = cf
        if side in ('left', 'right'):
            reactive_facts.append(f'semio_side:{fid}:{side}')
        else:
            reactive_facts.append(f'semio:{fid}')
        resolved_inputs.append(dict(input = raw_term, finding_id = fid, side = side or None, cf = cf))

    absent_fids = [resolve_semiology_id(a, kb) for a in absent]
    out = eng.run(
        present = present_fids,
        present_cfs = present_cfs or None,
        absent = absent_fids,
        reactive_facts = reactive_facts,
    )
    hyp = out['hypotheses']
    reac = out['reactive']

    hemi_support: dict[str, list[str]] = {'left': [], 'right': []}
    ez_zones: list[str] = []
    for fk in sorted(reac.get('facts') or ()):
        if fk.startswith('hemi_support:'):
            _, hemi, sem = fk.split(':', 2)
            hemi_support.setdefault(hemi, []).append(sem)
        elif fk.startswith('epileptogenic_zone:'):
            ez_zones.append(fk.removeprefix('epileptogenic_zone:'))

    return dict(
        resolved_semiologies = resolved_inputs,
        dominant_hemisphere = dominant_hemisphere.strip().lower(),
        concluded_lobes = hyp['concluded_hypotheses'],
        top_lobes = (hyp['concluded_hypotheses'] + hyp['active_hypotheses'])[:top_k],
        questioning_mode = hyp['questioning_mode'],
        next_questions = hyp['next_questions'][:top_k],
        hemisphere_support = hemi_support,
        lateralization_discordant = 'neuro_flag:lateralization_discordant' in (reac.get('facts') or ()),
        epileptogenic_zones = ez_zones,
        alerts = reac.get('alerts') or [],
        raw = out,
    )
