"""Clinical CDS UX: 4-tier alert triage, per-drug veto consolidation, evidence-ranked
culprit attribution (with exposure & latency gating), longitudinal TMS diffs,
ANSI terminal consult cards, and compact LLM tool-use briefs."""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Iterable, Mapping

from clinical_calculator_tooluse.expert_engine import exists, slugify_label

# ANSI palette (cleanly disabled when color=False or NO_COLOR is set)

_ANSI = dict(
    reset = '\033[0m',
    bold = '\033[1m',
    dim = '\033[2m',
    red = '\033[31m',
    bright_red = '\033[91m',
    green = '\033[32m',
    bright_green = '\033[92m',
    yellow = '\033[33m',
    bright_yellow = '\033[93m',
    blue = '\033[34m',
    bright_blue = '\033[94m',
    magenta = '\033[35m',
    cyan = '\033[36m',
    bright_cyan = '\033[96m',
    white = '\033[97m',
    bg_red = '\033[41m',
    bg_yellow = '\033[43m',
    bg_green = '\033[42m',
    bg_blue = '\033[44m',
)

_SPECIALTY_LABELS: dict[str, str] = {
    'nephro': 'NEPHRO',
    'pulm': 'PULM',
    'derm': 'DERM',
    'id': 'ID',
    'gastro': 'GASTRO',
    'ophthy': 'OPHTHY',
    'hnc': 'H&N',
    'peds': 'PEDS',
    'neuro': 'NEURO',
    'pgx': 'PGx',
    'pk': 'PK/DDI',
    'organ': 'ORGAN',
    'renal': 'RENAL',
    'hepatic': 'HEPATIC',
    'amr': 'AMR',
    'contraindication': 'MED-RT',
    'ddi': 'DDI',
    'pd': 'PK/PD',
    'ade': 'ADE',
}

# Clinical score metadata: (display_name, organ_group, unit, critical_fn, high_fn)
_SCORE_METADATA: tuple[tuple[str, str, str, str, Any, Any], ...] = (
    ('nephro_egfr', 'Cr-CysC / eGFR', 'Renal', 'mL/min', lambda v: v < 15.0, lambda v: v < 30.0),
    ('kdigo_aki_stage', 'KDIGO AKI Stage', 'Renal', 'stage', lambda v: v >= 3.0, lambda v: v >= 1.0),
    ('kfre_5yr_pct', 'KFRE 5-yr Failure', 'Renal', '%', lambda v: v >= 40.0, lambda v: v >= 5.0),
    ('ninja_nephrotoxin_count', 'NINJA Nephrotoxins', 'Renal', 'agents', lambda v: v >= 4.0, lambda v: v >= 3.0),
    ('meld3_score', 'MELD 3.0', 'Gastro/Hepato', 'pts', lambda v: v >= 30.0, lambda v: v >= 15.0),
    ('gbs_score', 'Glasgow-Blatchford', 'Gastro/Hepato', 'pts', lambda v: v >= 7.0, lambda v: v >= 2.0),
    ('bisap_score', 'BISAP Pancreatitis', 'Gastro/Hepato', 'pts', lambda v: v >= 3.0, lambda v: v >= 2.0),
    ('maddrey_df', 'Maddrey DF', 'Gastro/Hepato', 'pts', lambda v: v >= 32.0, lambda v: v >= 24.0),
    ('dili_r_factor', 'DILI R-Factor', 'Gastro/Hepato', 'ratio', lambda v: False, lambda v: v >= 5.0 or v <= 2.0),
    ('saag_g_dl', 'SAAG', 'Gastro/Hepato', 'g/dL', lambda v: False, lambda v: v >= 1.1),
    ('gli_fev1_z', 'GLI-2022 FEV1', 'Pulm', 'z', lambda v: v < -4.0, lambda v: v < -1.645),
    ('pf_ratio', 'Berlin ARDS P/F', 'Pulm', 'mmHg', lambda v: v <= 100.0, lambda v: v <= 300.0),
    ('curb65_score', 'CURB-65 CAP', 'Pulm', 'pts', lambda v: v >= 3.0, lambda v: v >= 2.0),
    ('scorten_score', 'SCORTEN (SJS/TEN)', 'Derm', 'pts', lambda v: v >= 4.0, lambda v: v >= 2.0),
    ('scorten_mortality_pct', 'SCORTEN Mortality', 'Derm', '%', lambda v: v >= 50.0, lambda v: v >= 12.0),
    ('regiscar_dress_score', 'RegiSCAR DRESS', 'Derm', 'pts', lambda v: v >= 6.0, lambda v: v >= 4.0),
    ('qsofa_score', 'Sepsis-3 qSOFA', 'ID', 'pts', lambda v: v >= 2.0, lambda v: v >= 2.0),
    ('lrinec_score', 'LRINEC NSTI', 'ID', 'pts', lambda v: v >= 8.0, lambda v: v >= 6.0),
    ('hcq_mg_kg_day', 'HCQ Daily Dose', 'Ophthy', 'mg/kg/d', lambda v: v > 5.0, lambda v: v > 4.5),
    ('ots_raw_score', 'Ocular Trauma Score', 'Ophthy', 'raw', lambda v: 0 < v <= 44.0, lambda v: 44.0 < v <= 65.0),
    ('areds_score', 'AREDS AMD Scale', 'Ophthy', 'pts', lambda v: v >= 4.0, lambda v: v >= 2.0),
    ('hnc_pta_db', 'WHO 2021 4-Freq PTA', 'Head & Neck', 'dB HL', lambda v: v >= 65.0, lambda v: v >= 35.0),
    ('hnc_abg_db', 'Air-Bone Gap', 'Head & Neck', 'dB', lambda v: False, lambda v: v >= 15.0),
    ('stop_bang_score', 'STOP-BANG OSA', 'Head & Neck', 'pts', lambda v: v >= 5.0, lambda v: v >= 3.0),
    ('tirads_points', 'ACR TI-RADS', 'Head & Neck', 'pts', lambda v: v >= 7.0, lambda v: v >= 4.0),
    ('westley_croup_score', 'Westley Croup', 'Head & Neck', 'pts', lambda v: v >= 8.0, lambda v: v >= 3.0),
)

# Optimal clinical latency windows (days from start to onset) for temporal culprit ranking
_SYNDROME_LATENCY_WINDOWS: dict[str, tuple[float, float, float]] = {
    # (min_typical_days, peak_max_days, chronic_unlikely_days)
    'SCAR / SJS-TEN': (4.0, 28.0, 90.0),
    'DRESS': (10.0, 56.0, 120.0),
    'AKI': (1.0, 21.0, 180.0),
    'DILI': (2.0, 90.0, 365.0),
    'GI Bleed': (1.0, 60.0, 365.0),
    'Pancreatitis': (1.0, 60.0, 365.0),
    'Ototoxicity': (1.0, 30.0, 180.0),
    'ILD / Pneumonitis': (7.0, 180.0, 730.0),
    'Ocular Toxicity': (1.0, 365.0, 3650.0),
    'Angioedema': (0.0, 30.0, 365.0),
}

_STAT_ALERT_SUBSTRINGS = (
    'hints:central_posterior_circulation_stroke',
    'ards:severe_berlin',
    'scorten_critical_risk',
    'iop:gte_40_mmhg',
    'ugib:gbs_gte_7',
    'meld3:critical_gte_30',
    'westley_croup:score_gte_8',
    'open_globe',
    'dili:hys_law_positive',
    'qsofa_high_risk',
    'kdigo_aki:stage_3',
    'bisap:score_gte_3',
    'curb65:severe_cap',
    'phoenix_septic_shock',
    'lrinec:high_risk',
    'ots:category_1',
)

_URGENT_ALERT_SUBSTRINGS = (
    'kdigo_aki:stage_2',
    'kdigo_aki:stage_1',
    'maddrey_df:gte_32',
    'ninja:high_nephrotoxin_burden',
    'who_hearing:severe_profound',
    'cpic:mt_rnr1',
    'hcq:dose_gt_5mg_kg',
    'stop_bang:score_gte_5',
    'ugib:gbs_2_6',
    'iop:gte_30_mmhg',
    'meld3:high_20_29',
    'eyeg2p:rb1_retinoblastoma',
    'kdigo_ckd:very_high_risk',
    'pft:airflow_obstruction',
)

_CARE_GAP_PREFIXES = (
    'id_oi_prophylaxis_gap',
    'id_stewardship',
)
_CARE_GAP_SUBSTRINGS = (
    'kfre:',
    'areds:',
    'tirads:',
    'eyeg2p:rpe65',
    'earg2p:slc26a4',
    'hcq:annual_retinal_screening',
    'meld3:moderate_15_19',
)

_VETO_SUFFIXES = ('_avoid', '_contraindicated', '_veto', '_contraindication')
_VETO_EXACT = frozenset({'contraindication', 'lab_contraindication', 'major_ddi', 'ddi_major', 'amr_resistant'})


def _humanize(slug: str) -> str:
    s = str(slug or '').strip()
    if not s:
        return ''
    # Restore decimal thresholds encoded with underscores (e.g., 5_5 -> 5.5, 1_5 -> 1.5, 0_5 -> 0.5)
    s = re.sub(r'(?<![0-9])(\d+)_(\d+)(?![0-9])', lambda m: f'{m.group(1)}.{m.group(2)}' if len(m.group(2)) == 1 else f'{m.group(1)}-{m.group(2)}', s)
    s = s.replace('_', ' ')
    # Specific clinical tokens before general uppercase pass
    replacements = (
        (r'\b5mg kg\b', '5 mg/kg'),
        (r'\b(\d+)pct\b', r'\1%'),
        (r'\b(\d+)db\b', r'\1 dB'),
        (r'\bfev1fvc\b', 'FEV1/FVC'),
        (r'\bsd oct 10\.2 vf\b', 'SD-OCT & 10-2 VF'),
        (r'\bsd oct 10 2 vf\b', 'SD-OCT & 10-2 VF'),
        (r'\bsd oct 10-2 vf\b', 'SD-OCT & 10-2 VF'),
        (r'\bstop bang\b', 'STOP-BANG'),
        (r'\bmaddrey df\b', 'Maddrey DF'),
        (r'\bmt rnr1\b', 'MT-RNR1'),
        (r'\beyeg2p\b', 'EyeG2P'),
        (r'\bearg2p\b', 'EarG2P'),
        (r'\btirads\b', 'TI-RADS'),
        (r'\bareds2\b', 'AREDS2'),
        (r'\bareds\b', 'AREDS'),
        (r'\bmmhg\b', 'mmHg'),
        (r'\bhbsag\b', 'HBsAg'),
        (r'\banti hbc\b', 'anti-HBc'),
        (r'\bmg dl\b', 'mg/dL'),
        (r'\bg dl\b', 'g/dL'),
        (r'\bmeq l\b', 'mEq/L'),
        (r'\bml min\b', 'mL/min'),
    )
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags = re.IGNORECASE)
    s = re.sub(
        r'\b(aki|ckd|egfr|kfre|snhl|osa|ibd|hiv|pjp|mac|hsv|cme|hbv|ugib|gbs|sbp|dili|alf|hrs|nsaid|nsbb|ppi|mrsa|ards|cap|ild|scar|sjs|ten|dress|onj|mronj|iop|hcq|amd|poag|ots|naion|ifis|fna|tr3|tr4|tr5|pta|abg|cd4|mic|mdr|id|icu|mri|ct|iv|po|tm|ebv|hae|acei|arb|maoi|ssri|doac|art|sglt2i|cni|mra|nsf|copd|aerd|saba|laba|ics|who|cpic|fda|spl|alden|ninja|curb65|qsofa|lrinec|meld3|bisap|saag|gi|gib|pud|egd|lln|eva|pft|vte|pe|dvt|cyp2d6|cyp2c19|cyp3a4|g6pd|hla|abca4|rpe65|slc26a4|rb1|tp53|brca|inr|ast|alt|alp|bun|wbc|crp|esr|ldh|bsa|fio2|pao2|atn|a2e|hints|kdigo)\b',
        lambda m: m.group(1).upper(), s, flags = re.IGNORECASE,
    )
    s = re.sub(r'\bgte\b', '>=', s, flags = re.IGNORECASE)
    s = re.sub(r'\blte\b', '<=', s, flags = re.IGNORECASE)
    s = re.sub(r'\bgt\b', '>', s, flags = re.IGNORECASE)
    s = re.sub(r'\blt\b', '<', s, flags = re.IGNORECASE)
    return s


def _specialty_from_prefix(pfx: str) -> str:
    low = pfx.lower()
    for key, label in _SPECIALTY_LABELS.items():
        if low == key or low.startswith(f'{key}_'):
            return label
    return pfx.split('_')[0].upper()


def _extract_reactive_and_provenance(result: Mapping[str, Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Normalize input from ExpertEngine.run(), ReactiveEngine.update(), check_*_safety(), or screen_clinical_medications()."""
    if 'reactive' in result and isinstance(result['reactive'], Mapping):
        r = dict(result['reactive'])
        alerts = list(r.get('alerts') or ())
        prov = dict(r.get('active_rule_provenance') or {})
        return r, alerts, prov

    # screen_clinical_medications() aggregate output
    if 'contraindications' in result and 'alerts' in result:
        alerts = list(result.get('alerts') or ())
        prov: dict[str, Any] = {}
        dm: dict[str, float] = {}
        outputs: dict[str, Any] = {}
        facts: list[str] = []
        for sub_key in (
            'contraindications', 'pharmacogenomics', 'drug_induced_ades',
            'organ_dosing', 'pk_ddi', 'antimicrobial_resistance', 'pediatric_safety',
            'nephrology_safety', 'pulmonology_safety', 'dermatology_safety',
            'infectious_diseases_safety', 'gastroenterology_safety',
            'ophthalmology_safety', 'head_and_neck_safety',
        ):
            sub = result.get(sub_key)
            if isinstance(sub, Mapping):
                prov.update(sub.get('active_rule_provenance') or {})
                outputs.update(sub.get('outputs') or {})
                if isinstance(sub.get('derived_measurements'), Mapping):
                    for dk, dv in sub['derived_measurements'].items():
                        if isinstance(dv, (int, float)) and not isinstance(dv, bool):
                            dm[dk] = float(dv)
                for dk, dv in sub.items():
                    if isinstance(dv, (int, float)) and not isinstance(dv, bool) and dk in {m[0] for m in _SCORE_METADATA}:
                        dm[dk] = float(dv)
        for m in result.get('home_medications') or ():
            facts.append(f'home_med:{slugify_label(m)}')
        for m in result.get('active_medications') or ():
            facts.append(f'active_intervention:{slugify_label(m)}')
        for m in result.get('queried_drugs') or ():
            facts.append(f'drug:{slugify_label(m)}')
        return dict(alerts = alerts, derived_measurements = dm, outputs = outputs, facts = facts), alerts, prov

    # Direct reactive output or check_*_safety() output
    r = dict(result)
    alerts = list(r.get('alerts') or ())
    prov = dict(r.get('active_rule_provenance') or {})
    return r, alerts, prov


def _detect_drug_exposure(
    facts: Iterable[str],
    *,
    home_medications: Iterable[str] = (),
    active_medications: Iterable[str] = (),
    candidate_drugs: Iterable[str] = (),
    reactive_spec: Mapping[str, Any] | None = None,
) -> tuple[set[str], set[str], dict[str, set[str]]]:
    """Determine (exposed_drugs, candidate_only_drugs, brand_map) with brand->generic expansion when available."""
    raw_exposed: set[str] = {slugify_label(m) for m in (*home_medications, *active_medications) if slugify_label(m)}
    raw_candidates: set[str] = {slugify_label(m) for m in candidate_drugs if slugify_label(m)}
    brand_map: dict[str, set[str]] = {}

    for raw in facts:
        f = str(raw)
        if f.startswith('home_med:'):
            raw_exposed.add(f.split(':', 1)[1])
        elif f.startswith('active_intervention:'):
            raw_exposed.add(f.split(':', 1)[1])
        elif f.startswith('drug:'):
            raw_candidates.add(f.split(':', 1)[1])
        elif '_brand:' in f:
            parts = f.split(':')
            if len(parts) == 3:
                brand_map.setdefault(parts[1], set()).add(parts[2])

    if exists(reactive_spec):
        for kf in reactive_spec.get('facts') or ():
            k = str(kf.get('key', '') if isinstance(kf, Mapping) else kf)
            if '_brand:' in k:
                parts = k.split(':')
                if len(parts) == 3:
                    brand_map.setdefault(parts[1], set()).add(parts[2])

    def _expand(seed: set[str]) -> set[str]:
        out = set(seed)
        for tok in list(seed):
            out.update(brand_map.get(tok, ()))
        return out

    exposed = _expand(raw_exposed)
    candidates = _expand(raw_candidates)
    candidate_only = candidates - exposed
    return exposed, candidate_only, brand_map


def _lookup_alert_provenance(alert: str, prov: Mapping[str, Any]) -> tuple[str, str, str]:
    """Deterministically find best-matching (rule_id, citation, quote) for an alert from active_rule_provenance."""
    if not prov:
        return '', '', ''
    parts = alert.split(':')
    pfx = parts[0].lower()
    pfx_tokens = [t for t in pfx.split('_') if len(t) >= 3]
    drug_tok = parts[1].lower() if len(parts) > 1 else ''
    haz_tok = parts[2].lower() if len(parts) > 2 else ''
    best: tuple[int, str, str, str] = (0, '', '', '')
    for rid, info in sorted(prov.items()):
        if not isinstance(info, Mapping):
            continue
        score = 0
        low_rid = str(rid).lower()
        if drug_tok and (f'd={drug_tok}' in low_rid or f'_{drug_tok}_' in low_rid or low_rid.endswith(f'_{drug_tok}') or drug_tok in low_rid):
            score += 4
        if haz_tok:
            score += sum(2 for w in haz_tok.split('_') if len(w) >= 4 and w in low_rid)
        if pfx_tokens:
            if low_rid.startswith(pfx_tokens[0]):
                score += 2
            score += sum(2 for t in pfx_tokens[1:] if t in low_rid)
        if 'class_active' in low_rid or 'brand' in low_rid:
            score -= 3
        if score > best[0]:
            best = (score, str(rid), str(info.get('citation') or ''), str(info.get('quote') or ''))
    return best[1], best[2], best[3]


def _classify_culprit_syndrome(pfx: str, tag: str) -> str:
    low = f'{pfx}:{tag}'.lower()
    if 'scar' in low or 'sjs' in low or 'ten' in low:
        return 'SCAR / SJS-TEN'
    if 'aki' in low or 'renal' in low:
        return 'AKI'
    if 'dili' in low or 'liver' in low:
        return 'DILI'
    if 'gib' in low or 'gi_bleed' in low:
        return 'GI Bleed'
    if 'pancreatitis' in low:
        return 'Pancreatitis'
    if 'ototox' in low or 'oto_' in low:
        return 'Ototoxicity'
    if 'ild' in low or 'pulm' in low:
        return 'ILD / Pneumonitis'
    if 'ocular' in low or 'vision' in low or 'retinop' in low:
        return 'Ocular Toxicity'
    if 'angioedema' in low:
        return 'Angioedema'
    return 'Iatrogenic ADE'


def _culprit_evidence_rank(tag: str) -> tuple[str, int, str]:
    """Classify culprit evidence strength: PRIMARY (3) > SECONDARY (2) > BACKGROUND (1)."""
    low = tag.lower()
    if 'alden_high_notoriety' in low:
        return 'PRIMARY', 3, 'ALDEN High-Notoriety'
    if 'fda_boxed_warning' in low or 'boxed_warning' in low:
        return 'PRIMARY', 3, 'FDA Boxed Warning'
    if 'dilirank2_vmost' in low:
        return 'PRIMARY', 3, 'FDA DILIrank 2.0 vMOST'
    if 'high_notoriety_ild' in low:
        return 'PRIMARY', 3, 'ATS/ERS High-Notoriety ILD'
    if 'fda_spl_' in low or low.endswith(':wp') or low == 'wp':
        return 'SECONDARY', 2, 'FDA SPL Warning'
    if 'unitox_' in low:
        return 'BACKGROUND', 1, 'UniTox SPL'
    return 'SECONDARY', 2, _humanize(tag)


def _format_alert_summary(pfx: str, parts: list[str]) -> str:
    """Format human-readable alert summary without stripping meaningful non-generic prefixes."""
    if len(parts) <= 1:
        return _humanize(pfx)
    rest = ': '.join(_humanize(p) for p in parts[1:] if p)
    if pfx.endswith('_alert') or pfx in ('id_oi_prophylaxis_gap', 'id_stewardship'):
        return rest
    # Strip leading specialty token (e.g. derm_scorten_critical_risk -> scorten_critical_risk)
    pfx_parts = pfx.split('_', 1)
    pfx_desc = pfx_parts[1] if (len(pfx_parts) == 2 and pfx_parts[0].lower() in _SPECIALTY_LABELS) else pfx
    return f'{_humanize(pfx_desc)}: {rest}' if rest else _humanize(pfx_desc)


def _latency_assessment(syndrome: str, days: float | None) -> tuple[str, int]:
    """Assess temporal plausibility of drug start latency for a syndrome -> (label, bonus_score)."""
    if not exists(days):
        return '', 0
    d = float(days)
    lo, hi, chron = _SYNDROME_LATENCY_WINDOWS.get(syndrome, (1.0, 30.0, 180.0))
    if d < 0:
        return f'started {-d:.0f}d AFTER onset (implausible)', -3
    if lo <= d <= hi:
        return f'day {d:.0f} (peak window {lo:.0f}-{hi:.0f}d)', 2
    if d <= chron:
        return f'day {d:.0f} (possible)', 1
    return f'day {d:.0f} (chronic, lower likelihood)', -1


def _extract_ontology_inferences(facts: Iterable[str]) -> list[dict[str, Any]]:
    """Summarize inferred ontology superclasses & precision genetics hits."""
    raw_conds = {f.split(':', 1)[1] for f in facts if str(f).startswith(('condition:', 'chronic:'))}
    inferred: list[dict[str, Any]] = []
    for pfx, label in (
        ('gastro_cond:', 'Gastro DOID'),
        ('derm_cond:', 'Derm DERMO'),
        ('ophthy_cond:', 'Ophthy DOID/OCDO'),
        ('hnc_cond:', 'H&N DOID'),
        ('id_cond:', 'ID DOID'),
    ):
        derived = sorted(
            f.split(':', 1)[1] for f in facts
            if str(f).startswith(pfx) and f.split(':', 1)[1] not in raw_conds
        )
        if derived:
            inferred.append(dict(domain = label, inferred_superclasses = derived))

    g2p_hits: dict[str, list[str]] = {}
    for pfx, label in (('ophthy_g2p_disease:', 'EyeG2P'), ('hnc_g2p_disease:', 'EarG2P')):
        ds = sorted(f.split(':', 1)[1] for f in facts if str(f).startswith(pfx))
        if ds:
            g2p_hits[label] = ds
    if g2p_hits:
        inferred.append(dict(domain = 'Gene2Phenotype', gene_diseases = g2p_hits))
    return inferred


def build_clinical_triage(
    result: Mapping[str, Any],
    *,
    home_medications: Iterable[str] = (),
    active_medications: Iterable[str] = (),
    candidate_drugs: Iterable[str] = (),
    drug_start_days: Mapping[str, float] | None = None,
    therapy_backtracks: Mapping[str, Mapping[str, Any]] | None = None,
    reactive_spec: Mapping[str, Any] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Transform raw ExpertEngine / screen_clinical_medications output into a 4-tier clinical triage brief."""
    r, alerts, prov = _extract_reactive_and_provenance(result)
    facts = [str(f) for f in (r.get('facts') or ())]
    dm = dict(r.get('derived_measurements') or {})
    outputs = dict(r.get('outputs') or {})

    exposed, candidate_only, brand_map = _detect_drug_exposure(
        facts,
        home_medications = home_medications,
        active_medications = active_medications,
        candidate_drugs = candidate_drugs,
        reactive_spec = reactive_spec,
    )
    has_exposure_split = bool(exposed and candidate_only)
    start_days: dict[str, float] = {}
    for k, v in (drug_start_days or {}).items():
        sk = slugify_label(k)
        if not sk:
            continue
        start_days[sk] = float(v)
        for gen in brand_map.get(sk, ()):
            start_days.setdefault(gen, float(v))

    # Partition every raw alert into Tier 1 (Vetoes), Tier 2 (Emergent), Tier 3 (Cautions/Care Gaps), Tier 4 (Culprits)
    veto_by_drug: dict[str, dict[str, Any]] = {}
    caution_by_drug: dict[str, dict[str, Any]] = {}
    emergent_alerts: list[dict[str, Any]] = []
    care_gaps: list[dict[str, Any]] = []
    culprit_groups: dict[tuple[str, str], dict[str, Any]] = {}
    unstarted_candidate_warnings: list[dict[str, Any]] = []

    for alert in sorted(set(alerts)):
        parts = alert.split(':')
        pfx = parts[0]
        low = alert.lower()
        spec = _specialty_from_prefix(pfx)
        rid, cite, quote = _lookup_alert_provenance(alert, prov)

        # Tier 1: Hard medication vetoes
        if pfx in _VETO_EXACT or pfx.endswith(_VETO_SUFFIXES):
            drug = parts[1] if len(parts) > 1 else 'unknown'
            hazard = parts[2] if len(parts) > 2 else pfx
            gate = ':'.join(parts[3:]) if len(parts) > 3 else ''
            action = 'STOP_IMMEDIATELY' if drug in exposed else ('DO_NOT_ORDER' if drug in candidate_only else 'AVOID')
            card = veto_by_drug.setdefault(drug, dict(
                drug = drug,
                drug_label = _humanize(drug),
                action = action,
                specialties = [],
                reasons = [],
                alerts = [],
            ))
            if spec not in card['specialties']:
                card['specialties'].append(spec)
            card['alerts'].append(alert)
            card['reasons'].append(dict(
                specialty = spec,
                hazard = _humanize(hazard),
                gate = _humanize(gate),
                alert = alert,
                rule_id = rid,
                citation = cite,
                quote = quote,
            ))
            continue

        # Tier 4: Iatrogenic culprit attribution (suspects)
        if '_suspect_' in pfx or pfx.startswith('ade_suspect'):
            drug = parts[1] if len(parts) > 1 else 'unknown'
            tag = ':'.join(parts[2:]) if len(parts) > 2 else ''
            syndrome = _classify_culprit_syndrome(pfx, tag)
            ev_tier, ev_rank, ev_src = _culprit_evidence_rank(tag)

            # Causal exposure guard: if we know both active home meds AND unstarted candidates,
            # do not falsely blame an unstarted candidate order for an already-present syndrome!
            if has_exposure_split and drug in candidate_only:
                unstarted_candidate_warnings.append(dict(
                    drug = drug,
                    drug_label = _humanize(drug),
                    syndrome = syndrome,
                    evidence_tier = ev_tier,
                    evidence_source = ev_src,
                    note = f'Unstarted candidate order carries {ev_src} risk for active {syndrome} (not causal for prior onset)',
                    alert = alert,
                ))
                continue

            gkey = (syndrome, drug)
            lat_lbl, lat_bonus = _latency_assessment(syndrome, start_days.get(drug))
            rec = culprit_groups.get(gkey)
            if not exists(rec):
                culprit_groups[gkey] = dict(
                    syndrome = syndrome,
                    drug = drug,
                    drug_label = _humanize(drug),
                    exposure = 'active_exposure' if drug in exposed else 'ordered_or_unspecified',
                    evidence_tier = ev_tier,
                    evidence_rank = ev_rank,
                    rank_score = ev_rank * 10 + lat_bonus + (2 if drug in exposed else 0),
                    evidence_sources = [ev_src],
                    latency_note = lat_lbl,
                    alerts = [alert],
                    citation = cite,
                )
            else:
                if ev_src not in rec['evidence_sources']:
                    rec['evidence_sources'].append(ev_src)
                if ev_rank > rec['evidence_rank']:
                    rec['evidence_rank'] = ev_rank
                    rec['evidence_tier'] = ev_tier
                    rec['rank_score'] = ev_rank * 10 + lat_bonus + (2 if drug in exposed else 0)
                    if cite:
                        rec['citation'] = cite
                rec['alerts'].append(alert)
            continue

        # Tier 3a: Drug cautions, hepatic DILI risk tags & dose adjustments
        if (
            pfx.endswith(('_caution', '_dose_adjust', '_warning', '_dili_risk'))
            or pfx in ('pgx_dose_adjust', 'organ_dose_adjust', 'pk_dose_adjust', 'hepatic_dili_risk', 'pk_phenoconversion')
        ):
            drug = parts[1] if len(parts) > 1 else 'unknown'
            hazard = parts[2] if len(parts) > 2 else pfx
            gate = ':'.join(parts[3:]) if len(parts) > 3 else ''
            card = caution_by_drug.setdefault(drug, dict(
                drug = drug,
                drug_label = _humanize(drug),
                specialties = [],
                reasons = [],
                alerts = [],
            ))
            if spec not in card['specialties']:
                card['specialties'].append(spec)
            card['alerts'].append(alert)
            card['reasons'].append(dict(
                specialty = spec,
                hazard = _humanize(hazard),
                gate = _humanize(gate),
                alert = alert,
                citation = cite,
            ))
            continue

        # Tier 3b: Care gaps, stewardship, genetics & screening referrals
        if pfx in _CARE_GAP_PREFIXES or any(sub in low for sub in _CARE_GAP_SUBSTRINGS):
            kind = (
                'PROPHYLAXIS_GAP' if pfx == 'id_oi_prophylaxis_gap' else
                'STEWARDSHIP' if pfx == 'id_stewardship' else
                'GENETICS' if ('eyeg2p' in low or 'earg2p' in low) else
                'REFERRAL_OR_SCREENING'
            )
            care_gaps.append(dict(
                specialty = spec,
                kind = kind,
                summary = _format_alert_summary(pfx, parts),
                alert = alert,
                citation = cite,
            ))
            continue

        # Tier 2: Emergent bedside clinical alerts (STAT vs URGENT)
        priority = (
            'STAT' if any(sub in low for sub in _STAT_ALERT_SUBSTRINGS) else
            'URGENT' if any(sub in low for sub in _URGENT_ALERT_SUBSTRINGS) else
            'URGENT'
        )
        emergent_alerts.append(dict(
            priority = priority,
            specialty = spec,
            summary = _format_alert_summary(pfx, parts),
            alert = alert,
            citation = cite,
            quote = quote,
        ))

    # Sort Tier 1 vetoes: STOP_IMMEDIATELY first, then converging specialty count desc, then drug
    action_order = {'STOP_IMMEDIATELY': 0, 'AVOID': 1, 'DO_NOT_ORDER': 2}
    hard_vetoes = sorted(
        veto_by_drug.values(),
        key = lambda c: (action_order.get(c['action'], 9), -len(c['specialties']), -len(c['reasons']), c['drug']),
    )
    for c in hard_vetoes:
        c['specialties'] = sorted(c['specialties'])

    # Sort Tier 2 emergent: STAT before URGENT
    emergent_alerts.sort(key = lambda e: (0 if e['priority'] == 'STAT' else 1, e['specialty'], e['alert']))

    # Sort Tier 3 cautions & care gaps
    drug_cautions = sorted(caution_by_drug.values(), key = lambda c: (-len(c['specialties']), c['drug']))
    for c in drug_cautions:
        c['specialties'] = sorted(c['specialties'])
    care_gaps.sort(key = lambda g: (g['kind'], g['specialty'], g['alert']))

    # Sort Tier 4 culprits: Primary -> Secondary -> Background, ranked by evidence + latency
    all_culprits = sorted(
        culprit_groups.values(),
        key = lambda c: (-c['rank_score'], c['syndrome'], c['drug']),
    )
    primary_culprits = [c for c in all_culprits if c['evidence_tier'] in ('PRIMARY', 'SECONDARY')]
    background_culprits = [c for c in all_culprits if c['evidence_tier'] == 'BACKGROUND']

    # Build Clinical Scores Dashboard
    scores: list[dict[str, Any]] = []
    for key, label, organ, unit, is_crit, is_high in _SCORE_METADATA:
        if key not in dm:
            continue
        val = float(dm[key])
        # Skip 0-valued score binders that weren't actively evaluated unless clinically meaningful
        if val == 0.0 and key in (
            'kdigo_aki_stage', 'gbs_score', 'bisap_score', 'ots_raw_score', 'areds_score',
            'stop_bang_score', 'tirads_points', 'westley_croup_score', 'curb65_score',
            'qsofa_score', 'lrinec_score', 'scorten_score', 'regiscar_dress_score', 'hcq_mg_kg_day',
        ):
            continue
        severity = 'CRIT' if is_crit(val) else ('HIGH' if is_high(val) else 'OK')
        scores.append(dict(
            key = key, label = label, organ = organ, value = round(val, 2), unit = unit, severity = severity,
        ))

    # Extract Hypotheses (INTERNIST-1)
    hyp_out = result.get('hypotheses') if isinstance(result.get('hypotheses'), Mapping) else None
    concluded_dx = [
        dict(
            id = h.get('hypothesis_id'),
            name = h.get('name'),
            critical = bool(h.get('critical')),
            score = h.get('total_score'),
        )
        for h in ((hyp_out or {}).get('concluded_hypotheses') or ())
    ]

    # Normalize Therapy Decisions (single safety_backtrack or multi-problem therapy_backtracks)
    decisions: list[dict[str, Any]] = []
    if isinstance(result.get('safety_backtrack'), Mapping):
        sb = result['safety_backtrack']
        decisions.append(_normalize_backtrack('Primary Therapy', sb))
    for name, sb in (therapy_backtracks or {}).items():
        if isinstance(sb, Mapping):
            decisions.append(_normalize_backtrack(name, sb))

    has_deadlock = any(d['deadlock'] for d in decisions)
    has_stat = any(e['priority'] == 'STAT' for e in emergent_alerts)
    overall_status = (
        'CRITICAL_DEADLOCK' if has_deadlock else
        'CRITICAL' if (has_stat or hard_vetoes) else
        'ACTION_REQUIRED' if (emergent_alerts or care_gaps or drug_cautions or primary_culprits) else
        'CLEAR'
    )

    visible_actionable = len(hard_vetoes) + len(emergent_alerts) + len(drug_cautions) + len(care_gaps) + len(primary_culprits)
    raw_count = len(set(alerts))
    compression_pct = round(100.0 * (1.0 - visible_actionable / raw_count), 1) if raw_count > 0 else 0.0

    active_kbs = list(result.get('active_kbs') or ())
    disabled_kbs = list(result.get('disabled_kbs') or ())

    return dict(
        title = title or 'Clinical Decision Support Triage Brief',
        overall_status = overall_status,
        has_deadlock = has_deadlock,
        active_kbs = active_kbs,
        disabled_kbs = disabled_kbs,
        scores = scores,
        concluded_diagnoses = concluded_dx,
        ontology_inferences = _extract_ontology_inferences(facts),
        hard_vetoes = hard_vetoes,
        emergent_alerts = emergent_alerts,
        drug_cautions = drug_cautions,
        care_gaps = care_gaps,
        primary_culprits = primary_culprits,
        background_culprits = background_culprits,
        unstarted_candidate_warnings = sorted(unstarted_candidate_warnings, key = lambda u: (u['syndrome'], u['drug'])),
        therapy_decisions = decisions,
        metrics = dict(
            raw_alerts = raw_count,
            vetoed_drugs = len(hard_vetoes),
            emergent_count = len(emergent_alerts),
            stat_count = sum(e['priority'] == 'STAT' for e in emergent_alerts),
            cautions_and_gaps = len(drug_cautions) + len(care_gaps),
            primary_culprits = len(primary_culprits),
            collapsed_background_culprits = len(background_culprits),
            filtered_unstarted_candidates = len(unstarted_candidate_warnings),
            visible_actionable_items = visible_actionable,
            alert_compression_pct = compression_pct,
        ),
    )


def _normalize_backtrack(label: str, sb: Mapping[str, Any]) -> dict[str, Any]:
    vetoed = [
        dict(
            regimen = v.get('regimen'),
            alerts = list(v.get('veto_alerts') or v.get('alerts') or ()),
        )
        for v in (sb.get('vetoed_candidates') or ())
    ]
    sel = sb.get('selected_regimen')
    return dict(
        problem = label,
        selected_regimen = sel,
        deadlock = (sel is None and bool(vetoed)),
        vetoed_candidates = vetoed,
    )


def _use_color(color: bool | None) -> bool:
    if color is not None:
        return bool(color)
    if os.environ.get('NO_COLOR'):
        return False
    return bool(getattr(sys.stdout, 'isatty', lambda: False)())


def _c(text: str, *styles: str, use_color: bool) -> str:
    if not use_color or not styles:
        return text
    prefix = ''.join(_ANSI.get(s, '') for s in styles)
    return f"{prefix}{text}{_ANSI['reset']}" if prefix else text


def render_clinical_report(
    triage_or_result: Mapping[str, Any],
    *,
    color: bool | None = None,
    width: int = 96,
    show_background_suspects: bool = False,
    show_citations: bool = False,
    **triage_kwargs: Any,
) -> str:
    """Render a scannable, tiered terminal clinical consult brief."""
    triage = (
        dict(triage_or_result)
        if 'hard_vetoes' in triage_or_result and 'metrics' in triage_or_result
        else build_clinical_triage(triage_or_result, **triage_kwargs)
    )
    uc = _use_color(color)
    w = max(72, int(width))
    bar = '=' * w
    thin = '-' * w
    m = triage['metrics']

    status = triage['overall_status']
    st_style = (
        ('bold', 'white', 'bg_red') if status.startswith('CRITICAL') else
        ('bold', 'yellow') if status == 'ACTION_REQUIRED' else
        ('bold', 'bright_green')
    )

    lines: list[str] = [
        _c(bar, 'cyan', use_color = uc),
        f" {_c(triage['title'], 'bold', 'bright_cyan', use_color = uc)}   {_c(f' {status} ', *st_style, use_color = uc)}",
        f" Raw alerts: {m['raw_alerts']} -> {m['vetoed_drugs']} drug STOP/AVOID cards | "
        f"{m['stat_count']} STAT / {m['emergent_count'] - m['stat_count']} URGENT | "
        f"{m['cautions_and_gaps']} cautions/gaps | {m['primary_culprits']} primary culprits "
        f"({m['collapsed_background_culprits']} UniTox collapsed, {m['filtered_unstarted_candidates']} unstarted filtered)",
    ]
    if triage.get('active_kbs') or triage.get('disabled_kbs'):
        act_s = ', '.join(triage.get('active_kbs') or ()) or 'none'
        dis_s = f"  |  Disabled: {', '.join(triage['disabled_kbs'])}" if triage.get('disabled_kbs') else ''
        lines.append(_c(f" Active KBs ({len(triage.get('active_kbs') or ())}): {act_s}{dis_s}", 'dim', use_color = uc))
    lines.append(_c(bar, 'cyan', use_color = uc))

    # 1. Concluded Diagnoses (INTERNIST-1)
    if triage['concluded_diagnoses']:
        lines.append(_c('\n[DIAGNOSES (INTERNIST-1)]', 'bold', 'bright_cyan', use_color = uc))
        for dx in triage['concluded_diagnoses']:
            tag = _c('[CRITICAL]', 'bold', 'bright_red', use_color = uc) if dx['critical'] else _c('[DX]', 'cyan', use_color = uc)
            lines.append(f"  {tag} {dx['name']} (score={dx['score']})")

    # 2. Clinical Scores 2-Column Dashboard
    if triage['scores']:
        lines.append(_c('\n[CLINICAL SCORES & PHYSIOLOGY]', 'bold', 'bright_cyan', use_color = uc))
        cells: list[str] = []
        for s in triage['scores']:
            sev = s['severity']
            badge_raw = f"[{sev:<4}]"
            badge = (
                _c(badge_raw, 'bold', 'bright_red', use_color = uc) if sev == 'CRIT' else
                _c(badge_raw, 'bold', 'bright_yellow', use_color = uc) if sev == 'HIGH' else
                _c(badge_raw, 'green', use_color = uc)
            )
            val_s = f"{s['value']:g} {s['unit']}".strip()
            cells.append(f"  {badge} {s['label']:<21} {val_s:<15}")
        half = (len(cells) + 1) // 2
        for i in range(half):
            left = cells[i]
            right = cells[i + half] if (i + half) < len(cells) else ''
            lines.append(f'{left}  {right}'.rstrip())

    # 3. Tier 1: Consolidated Per-Drug Medication Vetoes
    if triage['hard_vetoes']:
        lines.append(_c(f"\n[TIER 1: HARD MEDICATION VETOES — {len(triage['hard_vetoes'])} DRUGS]", 'bold', 'bright_red', use_color = uc))
        for card in triage['hard_vetoes']:
            act = card['action']
            act_c = _c(f"[{act}]", 'bold', 'white', 'bg_red', use_color = uc) if act == 'STOP_IMMEDIATELY' else _c(f"[{act}]", 'bold', 'bright_red', use_color = uc)
            specs_s = _c(f"[{' + '.join(card['specialties'])}]", 'magenta', use_color = uc)
            lines.append(f"  {act_c} {_c(card['drug_label'].upper(), 'bold', use_color = uc)} {specs_s}")
            for r in card['reasons']:
                gate_s = f" ({r['gate']})" if r['gate'] else ''
                lines.append(f"      * {r['specialty']}: {r['hazard']}{gate_s}")
                if show_citations and r.get('citation'):
                    lines.append(_c(f"        ref: {r['citation']}", 'dim', use_color = uc))

    # 4. Tier 2: Emergent Bedside Escalations
    if triage['emergent_alerts']:
        lines.append(_c(f"\n[TIER 2: EMERGENT BEDSIDE ESCALATIONS — {len(triage['emergent_alerts'])}]", 'bold', 'bright_yellow', use_color = uc))
        for e in triage['emergent_alerts']:
            p_badge = (
                _c('[STAT]  ', 'bold', 'bright_red', use_color = uc)
                if e['priority'] == 'STAT'
                else _c('[URGENT]', 'bold', 'bright_yellow', use_color = uc)
            )
            lines.append(f"  {p_badge} {e['specialty']:<7} {e['summary']}")

    # 5. Tier 3: Care Gaps, Stewardship, Precision Genetics & Cautions
    if triage['care_gaps'] or triage['drug_cautions']:
        lines.append(_c(f"\n[TIER 3: CARE GAPS, STEWARDSHIP & CAUTIONS — {m['cautions_and_gaps']}]", 'bold', 'cyan', use_color = uc))
        for g in triage['care_gaps']:
            kind_tag = f"[{g['kind']}]"
            lines.append(f"  {_c(kind_tag, 'cyan', use_color = uc)} {g['specialty']}: {g['summary']}")
        for c in triage['drug_cautions']:
            specs_s = '+'.join(c['specialties'])
            hazards = '; '.join(f"{r['hazard']} ({r['gate']})" if r['gate'] else r['hazard'] for r in c['reasons'])
            lines.append(f"  {_c('[CAUTION]', 'yellow', use_color = uc)} {c['drug_label']} [{specs_s}]: {hazards}")

    # 6. Tier 4: Ranked Iatrogenic Culprit Attribution (with alert-fatigue suppression!)
    if triage['primary_culprits'] or triage['background_culprits'] or triage['unstarted_candidate_warnings']:
        lines.append(_c('\n[TIER 4: IATROGENIC CULPRIT ATTRIBUTION (EVIDENCE-RANKED)]', 'bold', 'blue', use_color = uc))
        for c in triage['primary_culprits']:
            srcs = ', '.join(c['evidence_sources'])
            lat = f" | {c['latency_note']}" if c['latency_note'] else ''
            tier_c = _c(f"[{c['evidence_tier']}]", 'bold', 'bright_red' if c['evidence_tier'] == 'PRIMARY' else 'yellow', use_color = uc)
            lines.append(f"  {tier_c} {c['syndrome']:<15} -> {_c(c['drug_label'], 'bold', use_color = uc)} ({srcs}{lat})")
        if triage['background_culprits']:
            if show_background_suspects:
                for c in triage['background_culprits']:
                    lat = f" | {c['latency_note']}" if c['latency_note'] else ''
                    lines.append(_c(f"  [BG-SPL]  {c['syndrome']:<15} -> {c['drug_label']} ({', '.join(c['evidence_sources'])}{lat})", 'dim', use_color = uc))
            else:
                by_syn: dict[str, list[str]] = {}
                for c in triage['background_culprits']:
                    by_syn.setdefault(c['syndrome'], []).append(c['drug_label'])
                rollup = '; '.join(f"{syn}: {', '.join(ds)}" for syn, ds in sorted(by_syn.items()))
                lines.append(_c(f"  [COLLAPSED] +{len(triage['background_culprits'])} UniTox SPL background signal(s) ({rollup})", 'dim', use_color = uc))
        if triage['unstarted_candidate_warnings']:
            cand_drugs = sorted({u['drug_label'] for u in triage['unstarted_candidate_warnings']})
            lines.append(_c(f"  [FILTERED]  {len(triage['unstarted_candidate_warnings'])} unstarted candidate order(s) excluded from causal blame ({', '.join(cand_drugs)})", 'dim', use_color = uc))

    # 7. Ontology & Genetics Summary
    if triage['ontology_inferences']:
        lines.append(_c('\n[ONTOLOGY & GENETIC INFERENCES]', 'bold', 'dim', use_color = uc))
        for inf in triage['ontology_inferences']:
            if 'inferred_superclasses' in inf:
                sup = ', '.join(inf['inferred_superclasses'][:6])
                extra = f" (+{len(inf['inferred_superclasses']) - 6} more)" if len(inf['inferred_superclasses']) > 6 else ''
                lines.append(f"  * {inf['domain']}: -> {sup}{extra}")
            elif 'gene_diseases' in inf:
                for gsrc, ds in inf['gene_diseases'].items():
                    lines.append(f"  * {gsrc}: {', '.join(ds[:4])}" + (f' (+{len(ds) - 4} more)' if len(ds) > 4 else ''))

    # 8. Closed-Loop MYCIN Therapy Decisions
    if triage['therapy_decisions']:
        lines.append(_c(f"\n[THERAPY DECISIONS (MYCIN CLOSED-LOOP SAFETY BACKTRACKING) — {len(triage['therapy_decisions'])}]", 'bold', 'bright_green', use_color = uc))
        for d in triage['therapy_decisions']:
            vetoed_s = ', '.join(v['regimen'] for v in d['vetoed_candidates']) if d['vetoed_candidates'] else 'none'
            if d['deadlock']:
                sel_s = _c('DEADLOCK: ALL CANDIDATES VETOED — HUMAN ATTENDING ESCALATION', 'bold', 'white', 'bg_red', use_color = uc)
            elif d['selected_regimen']:
                sel_s = _c(d['selected_regimen'], 'bold', 'bright_green', use_color = uc)
            else:
                sel_s = _c('UNDETERMINED', 'yellow', use_color = uc)
            lines.append(f"  * {d['problem']:<36} vetoed=[{vetoed_s}]  =>  {sel_s}")

    lines.append(_c(thin, 'cyan', use_color = uc))
    return '\n'.join(lines)


def format_llm_clinical_brief(
    triage_or_result: Mapping[str, Any],
    *,
    max_background: int = 0,
    **triage_kwargs: Any,
) -> str:
    """Compact, high-signal markdown brief optimized for LLM clinical tool-use context windows."""
    triage = (
        dict(triage_or_result)
        if 'hard_vetoes' in triage_or_result and 'metrics' in triage_or_result
        else build_clinical_triage(triage_or_result, **triage_kwargs)
    )
    m = triage['metrics']
    out: list[str] = [
        f"## Clinical Safety Brief ({triage['overall_status']})",
        f"- Signal summary: {m['vetoed_drugs']} vetoed drug(s), {m['stat_count']} STAT / {m['emergent_count'] - m['stat_count']} URGENT alerts, {m['cautions_and_gaps']} cautions/gaps, {m['primary_culprits']} primary culprit(s) (compressed from {m['raw_alerts']} raw alerts).",
    ]
    if triage.get('active_kbs') or triage.get('disabled_kbs'):
        dis_s = f" (disabled: {', '.join(triage['disabled_kbs'])})" if triage.get('disabled_kbs') else ''
        out.append(f"- Active KBs: {', '.join(triage.get('active_kbs') or ()) or 'none'}{dis_s}")
    if triage['scores']:
        sc = ', '.join(f"{s['label']}={s['value']:g}{(' ' + s['unit']) if s['unit'] else ''}[{s['severity']}]" for s in triage['scores'])
        out.append(f"- Scores: {sc}")
    if triage['concluded_diagnoses']:
        dxs = ', '.join(f"{d['name']}{'*' if d['critical'] else ''}" for d in triage['concluded_diagnoses'])
        out.append(f"- Diagnoses: {dxs}")
    if triage['hard_vetoes']:
        out.append('### Hard Medication Vetoes (STOP / DO NOT ORDER)')
        for c in triage['hard_vetoes']:
            why = '; '.join(f"{r['specialty']}: {r['hazard']}" for r in c['reasons'])
            out.append(f"- **{c['drug']}** (`{c['action']}`): {why}")
    if triage['emergent_alerts']:
        out.append('### Emergent Escalations')
        for e in triage['emergent_alerts']:
            out.append(f"- `{e['priority']}` [{e['specialty']}] {e['summary']}")
    if triage['care_gaps'] or triage['drug_cautions']:
        out.append('### Care Gaps & Cautions')
        for g in triage['care_gaps']:
            out.append(f"- `{g['kind']}` [{g['specialty']}] {g['summary']}")
        for c in triage['drug_cautions']:
            why = '; '.join(r['hazard'] for r in c['reasons'])
            out.append(f"- `CAUTION` **{c['drug']}**: {why}")
    if triage['primary_culprits']:
        out.append('### Primary Iatrogenic Culprits')
        for c in triage['primary_culprits']:
            lat = f" ({c['latency_note']})" if c['latency_note'] else ''
            out.append(f"- **{c['drug']}** -> {c['syndrome']} [{', '.join(c['evidence_sources'])}]{lat}")
    if max_background > 0 and triage['background_culprits']:
        bg = ', '.join(f"{c['drug']}({c['syndrome']})" for c in triage['background_culprits'][:max_background])
        out.append(f"- Background SPL signals: {bg}")
    if triage['therapy_decisions']:
        out.append('### Therapy Decisions')
        for d in triage['therapy_decisions']:
            vet = ', '.join(v['regimen'] for v in d['vetoed_candidates']) or 'none'
            sel = 'DEADLOCK_ESCALATE' if d['deadlock'] else (d['selected_regimen'] or 'UNDETERMINED')
            out.append(f"- {d['problem']}: `{sel}` (vetoed: {vet})")
    return '\n'.join(out)


def diff_clinical_triage(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    color: bool | None = None,
) -> str:
    """Render a longitudinal TMS diff showing resolved vetoes/alerts, newly fired alerts, and score trajectories."""
    tb = dict(before) if 'hard_vetoes' in before and 'metrics' in before else build_clinical_triage(before)
    ta = dict(after) if 'hard_vetoes' in after and 'metrics' in after else build_clinical_triage(after)
    uc = _use_color(color)

    b_veto = {c['drug']: c for c in tb['hard_vetoes']}
    a_veto = {c['drug']: c for c in ta['hard_vetoes']}
    b_em = {e['alert']: e for e in tb['emergent_alerts']}
    a_em = {e['alert']: e for e in ta['emergent_alerts']}
    b_cg = {g['alert']: g for g in tb['care_gaps']}
    a_cg = {g['alert']: g for g in ta['care_gaps']}
    b_ca = {c['drug']: c for c in tb['drug_cautions']}
    a_ca = {c['drug']: c for c in ta['drug_cautions']}
    b_cu = {(c['syndrome'], c['drug']): c for c in tb['primary_culprits']}
    a_cu = {(c['syndrome'], c['drug']): c for c in ta['primary_culprits']}
    b_sc = {s['key']: s for s in tb['scores']}
    a_sc = {s['key']: s for s in ta['scores']}

    lines: list[str] = [
        _c('=== LONGITUDINAL TMS CLINICAL DIFF ===', 'bold', 'bright_cyan', use_color = uc),
        f"  Status: {tb['overall_status']} -> {ta['overall_status']}  |  "
        f"Raw alerts: {tb['metrics']['raw_alerts']} -> {ta['metrics']['raw_alerts']}  |  "
        f"Vetoed drugs: {len(b_veto)} -> {len(a_veto)}",
    ]

    # Score trajectories
    score_changes: list[str] = []
    for k in sorted(set(b_sc) | set(a_sc)):
        bv = b_sc[k]['value'] if k in b_sc else None
        av = a_sc[k]['value'] if k in a_sc else None
        if bv != av:
            lbl = (a_sc.get(k) or b_sc[k])['label']
            unit = (a_sc.get(k) or b_sc[k])['unit']
            bs = f'{bv:g}' if exists(bv) else 'cleared'
            as_ = f'{av:g}' if exists(av) else 'cleared'
            score_changes.append(f"    {lbl:<22} {bs} -> {as_} {unit}".rstrip())
    if score_changes:
        lines.append(_c('  [Score Changes]', 'cyan', use_color = uc))
        lines.extend(score_changes)

    # Resolved items (green)
    resolved_v = sorted(set(b_veto) - set(a_veto))
    resolved_e = sorted(set(b_em) - set(a_em))
    resolved_g = sorted(set(b_cg) - set(a_cg))
    resolved_ca = sorted(set(b_ca) - set(a_ca))
    resolved_cu = sorted(set(b_cu) - set(a_cu))
    if resolved_v or resolved_e or resolved_g or resolved_ca or resolved_cu:
        lines.append(_c('  [Resolved / Retracted]', 'bold', 'bright_green', use_color = uc))
        for d in resolved_v:
            lines.append(_c(f"    - VETO CLEARED: {_humanize(d)}", 'green', use_color = uc))
        for k in resolved_e:
            lines.append(_c(f"    - ALERT CLEARED: [{b_em[k]['specialty']}] {b_em[k]['summary']}", 'green', use_color = uc))
        for k in resolved_g:
            lines.append(_c(f"    - GAP CLOSED: [{b_cg[k]['specialty']}] {b_cg[k]['summary']}", 'green', use_color = uc))
        for d in resolved_ca:
            lines.append(_c(f"    - CAUTION CLEARED: {_humanize(d)}", 'green', use_color = uc))
        for syn, d in resolved_cu:
            lines.append(_c(f"    - CULPRIT RESOLVED: {_humanize(d)} ({syn})", 'green', use_color = uc))

    # Newly fired items (red)
    added_v = sorted(set(a_veto) - set(b_veto))
    added_e = sorted(set(a_em) - set(b_em))
    added_g = sorted(set(a_cg) - set(b_cg))
    added_ca = sorted(set(a_ca) - set(b_ca))
    added_cu = sorted(set(a_cu) - set(b_cu))
    if added_v or added_e or added_g or added_ca or added_cu:
        lines.append(_c('  [Newly Fired]', 'bold', 'bright_red', use_color = uc))
        for d in added_v:
            lines.append(_c(f"    + NEW VETO: {_humanize(d)} [{ '+'.join(a_veto[d]['specialties']) }]", 'bright_red', use_color = uc))
        for k in added_e:
            lines.append(_c(f"    + NEW ALERT: [{a_em[k]['priority']}] {a_em[k]['summary']}", 'bright_red', use_color = uc))
        for k in added_g:
            lines.append(_c(f"    + NEW GAP: [{a_cg[k]['specialty']}] {a_cg[k]['summary']}", 'yellow', use_color = uc))
        for d in added_ca:
            lines.append(_c(f"    + NEW CAUTION: {_humanize(d)}", 'yellow', use_color = uc))
        for syn, d in added_cu:
            lines.append(_c(f"    + NEW CULPRIT: {_humanize(d)} ({syn})", 'bright_red', use_color = uc))

    return '\n'.join(lines)
