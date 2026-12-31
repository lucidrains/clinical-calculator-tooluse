import copy
import csv
from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import Any, Iterable
import zipfile

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, compose_expert_kbs, default, engine_backend_cache_key, exists,
    load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.gastro_kb import (
    DOIDSubtreeData,
    OnSIDESSpecialtyRecord,
    parse_doid_subtrees_obo,
    parse_onsides_specialty_ades,
)
from clinical_calculator_tooluse.id_kb import (
    DOID_OBO_URL,
    download_doid_obo,
)
from clinical_calculator_tooluse.nephro_kb import (
    UniToxRecord,
    _cmp,
    _not_present,
    _present,
    _rule,
    download_unitox_csv,
    parse_unitox_csv,
)
from clinical_calculator_tooluse.ophthy_kb import (
    G2PRecord,
    parse_g2p_csv,
    parse_ndc_route_ingredients,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    ONSIDES_ZIP_URL,
    OpenFDANDCData,
    _download_file,
    download_onsides_zip,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_HEAD_AND_NECK_KB_PATH = KB_DIR / 'head_and_neck_clinical.json.gz'
HEAD_AND_NECK_SPECS_PATH = KB_DIR / 'head_and_neck_specs.yml'

UNITOX_OTO_CSV_URL = (
    'https://raw.githubusercontent.com/jsilbergDS/UniTox/main/Data/IndividualToxDatasets/Ototoxicity_Upload.csv'
)
EARG2P_CSV_URL = 'https://www.ebi.ac.uk/gene2phenotype/api/panel/Ear/download'
UCI_AUDIOLOGY_DATA_URL = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/audiology/audiology.standardized.data'
)
UCI_AUDIOLOGY_TEST_URL = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/audiology/audiology.standardized.test'
)
UCI_THYROID_RECURRENCE_ZIP_URL = (
    'https://archive.ics.uci.edu/static/public/915/differentiated+thyroid+cancer+recurrence.zip'
)

HNC_DOID_ROOTS: tuple[str, ...] = (
    'DOID:2742',     # auditory system disease
    'DOID:974',      # upper respiratory tract disease
    'DOID:403',      # mouth disease
    'DOID:10854',    # salivary gland disease
    'DOID:2825',     # nose disease
    'DOID:50',       # thyroid gland disease
    'DOID:11201',    # parathyroid gland disease
    'DOID:11934',    # head and neck cancer
    'DOID:2596',     # larynx cancer
    'DOID:0060119',  # pharynx cancer
    'DOID:8618',     # oral cavity cancer
    'DOID:10811',    # nasal cavity cancer
    'DOID:0050619',  # paranasal sinus cancer
)

UNITOX_OTO_CITATION = 'Silberg J et al., Stanford UniTox Ototoxicity Dataset (FDA DailyMed SPL-derived)'
EARG2P_CITATION = 'EMBL-EBI Gene2Phenotype Ear/Hearing Disorders Panel (EarG2P; Curated Genetic Hearing Loss Panel)'
UCI_AUDIOLOGY_CITATION = 'Bareiss ER & Porter BW (1987) / Quinlan R (1992), Baylor College of Medicine / UCI Standardized Audiology Database (n=226)'
UCI_THYROID_CITATION = 'Borzooei S et al., Eur Arch Otorhinolaryngol 2024 (UCI Differentiated Thyroid Cancer Recurrence, n=383)'
DOID_HNC_CITATION = 'Human Disease Ontology (Auditory, Upper Respiratory, Oral/Salivary, Thyroid & Head-and-Neck Cancer Subtrees — OBO Foundry)'
ONSIDES_HNC_CITATION = 'OnSIDES v3.1.1 US FDA SPL Boxed Warnings & Warnings/Precautions (Ototoxicity, Angioedema, Laryngeal Edema, ONJ)'
OPENFDA_HNC_CITATION = 'OpenFDA NDC Directory (FDA-Approved Otic & Nasal Route Formulations + Brand-to-Generic Mapping)'
WHO_HEARING_CITATION = 'WHO World Report on Hearing (2021) 4-Frequency Pure-Tone Average & Hearing Loss Grades'
STOP_BANG_CITATION = 'Chung F et al., Anesthesiology 2008 & Chest 2016 (STOP-BANG Obstructive Sleep Apnea Score)'
ACR_TIRADS_CITATION = 'Tessler FN et al., J Am Coll Radiol 2017;14(5):587-595 (ACR TI-RADS Thyroid Ultrasound Risk Stratification)'
WESTLEY_CROUP_CITATION = 'Westley CR et al., Am J Dis Child 1978;132(5):484-487 (Westley Clinical Croup Score)'
HINTS_CITATION = 'Kattah JC et al., Stroke 2009;40(11):3504-3510 (HINTS Exam for Acute Vestibular Syndrome)'
AAOHNS_CITATION = 'AAO-HNS Clinical Practice Guidelines (Acute Otitis Externa 2014, Sudden Hearing Loss 2019, Epistaxis 2020)'
CPIC_MTRNR1_CITATION = 'McDermott JH et al., Clin Pharmacol Ther 2022 (CPIC Guideline for Aminoglycosides and MT-RNR1)'
NCCN_HNC_CITATION = 'NCCN Head and Neck Cancers Guideline & AJCC 8th Edition Staging Manual'

DEFAULT_HTTP_TIMEOUT = 60.

# OnSIDES Head & Neck / ENT MedDRA PT patterns
_ONSIDES_HNC_PATTERNS: dict[str, re.Pattern[str]] = {
    'ototoxicity_hearing': re.compile(
        r'ototoxicity|deafness|neurosensory|sensorineural|hypoacusis|hearing (?:impaired|loss)|tinnitus|vestibular',
        re.IGNORECASE,
    ),
    'angioedema_airway': re.compile(
        r'angioedema|laryngeal (?:oedema|edema)|pharyngeal (?:oedema|edema)|tongue (?:oedema|edema)|stridor',
        re.IGNORECASE,
    ),
    'osteonecrosis_jaw': re.compile(
        r'osteonecrosis of jaw',
        re.IGNORECASE,
    ),
    'thyroid_toxicity': re.compile(
        r'thyroiditis|thyroid storm|thyrotoxicosis|hyperthyroidism|hypothyroidism',
        re.IGNORECASE,
    ),
}

# UCI Standardized Audiology 69-column clinical feature extractors (indices verified against audiology.standardized.names)
UCI_AUDIOLOGY_CLASSES: dict[str, tuple[str, str]] = {
    'cochlear_age': ('audiology_presbycusis_cochlear_age', 'Presbycusis / Age-Related Cochlear SNHL (UCI Audiology)'),
    'cochlear_poss_noise': ('audiology_noise_induced_snhl', 'Noise-Induced Cochlear SNHL (UCI Audiology)'),
    'otitis_media': ('audiology_otitis_media', 'Otitis Media / Middle-Ear Effusion Conductive Loss (UCI Audiology)'),
    'conductive_fixation': ('audiology_conductive_fixation_otosclerosis', 'Ossicular Fixation / Otosclerosis Conductive Loss (UCI Audiology)'),
    'possible_menieres': ('audiology_menieres_disease', "Meniere's Disease / Endolymphatic Hydrops (UCI Audiology)"),
    'possible_brainstem_disorder': ('audiology_retrocochlear_brainstem', 'Retrocochlear / Brainstem Auditory Pathway Disorder (UCI Audiology)'),
}

UCI_AUDIOLOGY_FINDING_LABELS: dict[str, str] = {
    'aud_age_gt_60': 'Age > 60 years (audiology)',
    'aud_air_bone_gap': 'Significant air-bone gap on pure-tone audiometry',
    'aud_acoustic_reflex_absent': 'Absent ipsilateral or contralateral acoustic stapedial reflex',
    'aud_bone_abnormal': 'Abnormal bone conduction threshold (sensorineural component)',
    'aud_bser_or_abr_abnormal': 'Degraded BSER / delayed Wave V or prolonged I-V ABR interpeak latency',
    'aud_history_dizziness': 'History of episodic vertigo or dizziness',
    'aud_history_fluctuating': 'Fluctuating hearing loss',
    'aud_history_fullness': 'Aural fullness / pressure',
    'aud_history_noise': 'Occupational or recreational loud noise exposure',
    'aud_history_tinnitus_roaring': 'Tinnitus (ringing, buzzing, or low-frequency roaring)',
    'aud_notch_4k': 'Audiometric 4 kHz noise notch',
    'aud_tymp_type_b': 'Flat Type B tympanogram (middle-ear effusion / TM perforation)',
    'aud_tymp_type_as': 'Shallow Type As tympanogram (ossicular stiffness / otosclerosis)',
    'aud_tymp_type_a': 'Normal Type A tympanogram',
    'aud_speech_poor': 'Poor speech discrimination score',
    'aud_high_freq_sn_loss': 'High-frequency (>2 kHz) sensorineural threshold drop',
    'aud_low_freq_sn_loss': 'Low-frequency (<2 kHz) rising sensorineural threshold drop',
}

# data containers

@dataclass
class UCIAudiologyData:
    n_cases: int = 0
    class_counts: dict[str, int] = field(default_factory = dict)
    # disease_slug -> list of (finding_id, evoking, frequency, p_pos, p_neg, lr_plus)
    empirical_profiles: dict[str, list[tuple[str, int, int, float, float, float]]] = field(default_factory = dict)

@dataclass
class UCIThyroidRecurrenceData:
    n_cases: int = 0
    recurred_cases: int = 0
    # (factor_slug, level_slug) -> (n_total, n_recurred, rate_pct)
    stratum_rates: dict[tuple[str, str], tuple[int, int, float]] = field(default_factory = dict)

@dataclass
class HeadAndNeckReferenceData:
    version: str = 'hnc-unitox-oto-uci-audiology-thyroid-earg2p-doid-onsides-2024'
    unitox_oto: dict[str, UniToxRecord] = field(default_factory = dict)
    uci_audiology: UCIAudiologyData = field(default_factory = UCIAudiologyData)
    uci_thyroid: UCIThyroidRecurrenceData = field(default_factory = UCIThyroidRecurrenceData)
    earg2p: list[G2PRecord] = field(default_factory = list)
    doid: DOIDSubtreeData = field(default_factory = DOIDSubtreeData)
    onsides_hnc: list[OnSIDESSpecialtyRecord] = field(default_factory = list)
    otic_ndc_ingredients: set[str] = field(default_factory = set)
    nasal_ndc_ingredients: set[str] = field(default_factory = set)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            unitox_oto_total = len(self.unitox_oto),
            unitox_oto_most = sum(r.tier == 'most' for r in self.unitox_oto.values()),
            unitox_oto_less = sum(r.tier == 'less' for r in self.unitox_oto.values()),
            uci_audiology_cases = self.uci_audiology.n_cases,
            uci_audiology_classes = len(self.uci_audiology.empirical_profiles),
            uci_thyroid_cases = self.uci_thyroid.n_cases,
            uci_thyroid_strata = len(self.uci_thyroid.stratum_rates),
            earg2p_records = len(self.earg2p),
            earg2p_genes = len({r.gene_slug for r in self.earg2p}),
            doid_terms = len(self.doid.terms),
            doid_isa_edges = len(self.doid.isa_edges),
            onsides_hnc_edges = len(self.onsides_hnc),
            onsides_hnc_bw = sum(r.section == 'BW' for r in self.onsides_hnc),
            otic_ndc_ingredients = len(self.otic_ndc_ingredients),
            nasal_ndc_ingredients = len(self.nasal_ndc_ingredients),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# upstream downloaders & parsers

def download_earg2p_csv(
    dest_path: str | Path, *, url: str = EARG2P_CSV_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def download_uci_audiology(
    data_dest: str | Path, test_dest: str | Path, *, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> tuple[Path, Path]:
    return (
        _download_file(data_dest, UCI_AUDIOLOGY_DATA_URL, timeout),
        _download_file(test_dest, UCI_AUDIOLOGY_TEST_URL, timeout),
    )

def download_uci_thyroid_recurrence(
    dest_path: str | Path, *, url: str = UCI_THYROID_RECURRENCE_ZIP_URL, timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Path:
    return _download_file(dest_path, url, timeout)

def _extract_uci_audiology_features(cols: list[str]) -> dict[str, bool]:
    """Map raw 69-feature UCI Standardized Audiology row into 16 clean clinical audiology findings."""
    def _t(i: int) -> bool:
        return i < len(cols) and cols[i] == 't'

    def _eq(i: int, *vals: str) -> bool:
        return i < len(cols) and cols[i] in vals

    return dict(
        aud_age_gt_60 = _t(0),
        aud_air_bone_gap = _t(2),
        aud_acoustic_reflex_absent = _eq(3, 'absent') or _eq(4, 'absent') or _eq(58, 'absent') or _eq(59, 'absent'),
        aud_bone_abnormal = _t(6),
        aud_bser_or_abr_abnormal = _eq(7, 'degraded') or _t(19) or _t(45) or _t(67) or _t(68),
        aud_history_dizziness = _t(9) or _t(13) or _t(18),
        aud_history_fluctuating = _t(10),
        aud_history_fullness = _t(11),
        aud_history_noise = _t(14),
        aud_history_tinnitus_roaring = _t(8) or _t(16) or _t(17),
        aud_notch_4k = _t(56) or _t(57),
        aud_tymp_type_b = _eq(65, 'b'),
        aud_tymp_type_as = _eq(65, 'as'),
        aud_tymp_type_a = _eq(65, 'a'),
        aud_speech_poor = _eq(63, 'poor', 'very_poor'),
        aud_high_freq_sn_loss = any(_t(i) for i in (23, 26, 28, 32, 33, 34, 37, 38, 39, 41, 52, 53, 54, 61, 62)),
        aud_low_freq_sn_loss = any(_t(i) for i in (42, 43, 44)),
    )

def parse_uci_audiology(
    data_source: str | Path | bytes,
    test_source: str | Path | bytes | None = None,
) -> UCIAudiologyData:
    """Parse Baylor/UCI Standardized Audiology Database (n=226) into Laplace-smoothed INTERNIST-1 profiles."""
    texts: list[str] = []
    for src in (data_source, test_source):
        if not exists(src):
            continue
        texts.append(src.decode('utf-8', errors = 'replace') if isinstance(src, bytes) else Path(src).read_text(encoding = 'utf-8', errors = 'replace'))

    rows: list[tuple[dict[str, bool], str]] = []
    for txt in texts:
        for raw in txt.splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = [p.strip().lower() for p in line.split(',')]
            if len(parts) < 71:
                continue
            feats = _extract_uci_audiology_features(parts[:69])
            cls_raw = parts[-1]
            rows.append((feats, cls_raw))

    if not rows:
        raise ValueError('UCI Audiology dataset contains no valid rows')

    # Group closely related subtypes (e.g. cochlear_age_and_noise into both presbycusis & noise evidence where clean)
    class_aliases: dict[str, set[str]] = {
        'cochlear_age': {'cochlear_age'},
        'cochlear_poss_noise': {'cochlear_poss_noise', 'cochlear_age_and_noise', 'cochlear_noise_and_heredity'},
        'otitis_media': {'otitis_media', 'mixed_cochlear_age_otitis_media', 'mixed_cochlear_unk_ser_om', 'mixed_poss_noise_om'},
        'conductive_fixation': {'conductive_fixation', 'mixed_cochlear_unk_fixation', 'mixed_cochlear_age_fixation'},
        'possible_menieres': {'possible_menieres'},
        'possible_brainstem_disorder': {'possible_brainstem_disorder', 'retrocochlear_unknown', 'poss_central'},
    }

    class_counts: dict[str, int] = {}
    empirical_profiles: dict[str, list[tuple[str, int, int, float, float, float]]] = {}
    all_fids = list(UCI_AUDIOLOGY_FINDING_LABELS)

    for raw_key, (cls_slug, _) in UCI_AUDIOLOGY_CLASSES.items():
        pos_labels = class_aliases[raw_key]
        pos = [r[0] for r in rows if r[1] in pos_labels]
        neg = [r[0] for r in rows if r[1] not in pos_labels]
        n_pos, n_neg = len(pos), len(neg)
        if n_pos == 0:
            continue
        class_counts[cls_slug] = n_pos

        prof: list[tuple[str, int, int, float, float, float]] = []
        for fid in all_fids:
            c_pos = sum(1 for f in pos if f[fid])
            c_neg = sum(1 for f in neg if f[fid])
            p_pos = (c_pos + 0.5) / (n_pos + 1.0)
            p_neg = (c_neg + 0.5) / (n_neg + 1.0)
            lr_plus = p_pos / p_neg

            if p_pos < 0.15 or lr_plus < 1.15:
                continue
            freq = 5 if p_pos >= 0.80 else (4 if p_pos >= 0.60 else (3 if p_pos >= 0.40 else (2 if p_pos >= 0.25 else 1)))
            evok = 5 if lr_plus >= 5.0 else (4 if lr_plus >= 2.8 else (3 if lr_plus >= 1.8 else (2 if lr_plus >= 1.35 else 1)))
            prof.append((fid, evok, freq, round(p_pos, 4), round(p_neg, 4), round(lr_plus, 3)))

        prof.sort(key = lambda x: (-x[1], -x[2], -x[5]))
        if prof:
            empirical_profiles[cls_slug] = prof[:6]

    return UCIAudiologyData(n_cases = len(rows), class_counts = class_counts, empirical_profiles = empirical_profiles)

def parse_uci_thyroid_recurrence_zip(source: str | Path | bytes) -> UCIThyroidRecurrenceData:
    """Parse Borzooei 2024 UCI Differentiated Thyroid Cancer Recurrence dataset (n=383) into risk-stratum rates."""
    zf_src = io.BytesIO(source) if isinstance(source, bytes) else Path(source)
    with zipfile.ZipFile(zf_src) as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith('.csv'))
        rows = list(csv.DictReader(io.StringIO(zf.read(csv_name).decode('utf-8-sig', errors = 'replace'))))

    if not rows:
        raise ValueError('UCI Thyroid Recurrence dataset contains no rows')

    counts: dict[tuple[str, str], list[int]] = {}
    recurred_total = 0
    for r in rows:
        rec = (r.get('Recurred') or '').strip().lower() == 'yes'
        if rec:
            recurred_total += 1
        for col, fslug in (
            ('Risk', 'ata_risk'),
            ('Response', 'therapy_response'),
            ('Stage', 'ajcc_stage'),
            ('Adenopathy', 'adenopathy'),
            ('Focality', 'focality'),
        ):
            val = slugify_label((r.get(col) or '').strip())
            if not val:
                continue
            bucket = counts.setdefault((fslug, val), [0, 0])
            bucket[0] += 1
            if rec:
                bucket[1] += 1

    strata = {
        k: (n_tot, n_rec, round(100.0 * n_rec / n_tot, 1))
        for k, (n_tot, n_rec) in sorted(counts.items())
        if n_tot >= 5
    }
    return UCIThyroidRecurrenceData(n_cases = len(rows), recurred_cases = recurred_total, stratum_rates = strata)

# kb compiler

def _compile_hnc_clinical_binds_and_rules() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile engine-native WHO 2021 PTA & Air-Bone Gap, STOP-BANG, ACR TI-RADS, Westley Croup & HINTS."""
    binds: list[dict[str, Any]] = [
        # 1. WHO 2021 4-Frequency Air Pure-Tone Average (500, 1k, 2k, 4k Hz)
        dict(
            name = 'hnc_pta_db',
            op = 'linear',
            terms = [
                dict(var = 'air_500_hz', coef = 0.25),
                dict(var = 'air_1000_hz', coef = 0.25),
                dict(var = 'air_2000_hz', coef = 0.25),
                dict(var = 'air_4000_hz', coef = 0.25),
            ],
            offset = 0.0,
        ),
        # 2. Bone PTA & Air-Bone Gap
        dict(
            name = 'hnc_bone_pta_db',
            op = 'linear',
            terms = [
                dict(var = 'bone_500_hz', coef = 0.25),
                dict(var = 'bone_1000_hz', coef = 0.25),
                dict(var = 'bone_2000_hz', coef = 0.25),
                dict(var = 'bone_4000_hz', coef = 0.25),
            ],
            offset = 0.0,
        ),
        dict(name = 'hnc_abg_db', op = 'sub', left = 'hnc_pta_db', right = 'hnc_bone_pta_db'),
        # 3. STOP-BANG OSA Score (fact_agg sum)
        dict(name = 'stop_bang_score', op = 'fact_agg', prefix = 'stop_bang_pt:', agg = 'sum', default = 0.0),
        # 4. ACR TI-RADS Points (fact_agg sum)
        dict(name = 'tirads_points', op = 'fact_agg', prefix = 'tirads_pt:', agg = 'sum', default = 0.0),
        # 5. Westley Croup Score (fact_agg sum)
        dict(name = 'westley_croup_score', op = 'fact_agg', prefix = 'westley_pt:', agg = 'sum', default = 0.0),
    ]

    rules: list[dict[str, Any]] = [
        # WHO 2021 Hearing Loss Grades (non-overlapping half-open intervals, distinct saliences)
        _rule('WHO_HEARING_NORMAL', 62, [_cmp('hnc_pta_db', 'lt', 20.0)], outputs = [dict(name = 'who_hearing_grade', value = 'normal_lt_20db')], citation = WHO_HEARING_CITATION, quote = 'WHO 2021: PTA < 20 dB HL represents normal hearing.'),
        _rule('WHO_HEARING_MILD', 64, [_cmp('hnc_pta_db', 'gte', 20.0), _cmp('hnc_pta_db', 'lt', 35.0)], assert_facts = ['hnc_state:hearing_loss_active'], outputs = [dict(name = 'who_hearing_grade', value = 'mild_20_34db')], citation = WHO_HEARING_CITATION, quote = 'WHO 2021: PTA 20-34 dB HL indicates mild hearing loss.'),
        _rule('WHO_HEARING_MODERATE', 66, [_cmp('hnc_pta_db', 'gte', 35.0), _cmp('hnc_pta_db', 'lt', 50.0)], assert_facts = ['hnc_state:hearing_loss_active'], outputs = [dict(name = 'who_hearing_grade', value = 'moderate_35_49db')], citation = WHO_HEARING_CITATION, quote = 'WHO 2021: PTA 35-49 dB HL indicates moderate hearing loss.'),
        _rule('WHO_HEARING_MOD_SEVERE', 68, [_cmp('hnc_pta_db', 'gte', 50.0), _cmp('hnc_pta_db', 'lt', 65.0)], assert_facts = ['hnc_state:hearing_loss_active'], outputs = [dict(name = 'who_hearing_grade', value = 'moderately_severe_50_64db')], citation = WHO_HEARING_CITATION, quote = 'WHO 2021: PTA 50-64 dB HL indicates moderately severe hearing loss.'),
        _rule('WHO_HEARING_SEVERE_PROFOUND', 72, [_cmp('hnc_pta_db', 'gte', 65.0)], assert_facts = ['hnc_state:hearing_loss_active', 'hnc_state:severe_hearing_loss'], outputs = [dict(name = 'hnc_pta_db', from_bind = 'hnc_pta_db', unit = 'dB HL'), dict(name = 'who_hearing_grade', value = 'severe_to_profound_gte_65db')], alerts = ['hnc_alert:who_hearing:severe_profound_gte_65db:avoid_ototoxins_eval_ci'], citation = WHO_HEARING_CITATION, quote = 'WHO 2021: PTA >= 65 dB HL indicates severe-to-profound hearing loss; avoid systemic ototoxins and evaluate cochlear implant/audiology.'),
        _rule('HNC_CONDUCTIVE_ABG', 66, [_cmp('hnc_pta_db', 'gte', 20.0), _cmp('hnc_abg_db', 'gte', 15.0)], assert_facts = ['hnc_state:conductive_or_mixed_loss'], outputs = [dict(name = 'hearing_loss_mechanism', value = 'conductive_or_mixed_abg_gte_15db')], citation = WHO_HEARING_CITATION, quote = 'Air-bone gap >= 15 dB indicates conductive or mixed hearing loss; evaluate middle ear effusion, TM perforation, or otosclerosis.'),
        _rule('HNC_SNHL_NO_ABG', 64, [_cmp('hnc_pta_db', 'gte', 20.0), _cmp('hnc_abg_db', 'lt', 15.0)], assert_facts = ['hnc_state:snhl_active'], outputs = [dict(name = 'hearing_loss_mechanism', value = 'sensorineural_hearing_loss')], citation = WHO_HEARING_CITATION, quote = 'Hearing loss >= 20 dB with air-bone gap < 15 dB indicates sensorineural hearing loss; screen for ototoxins and sudden SNHL.'),
        # STOP-BANG OSA criteria feeders
        _rule('SB_SNORING', 85, ['stop_bang_flag:snoring'], assert_facts = [dict(key = 'stop_bang_pt:s', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Loud snoring (+1).'),
        _rule('SB_TIRED', 85, ['stop_bang_flag:tired'], assert_facts = [dict(key = 'stop_bang_pt:t', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Daytime fatigue/tiredness (+1).'),
        _rule('SB_OBSERVED', 85, ['stop_bang_flag:observed_apnea'], assert_facts = [dict(key = 'stop_bang_pt:o', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Observed apnea/choking (+1).'),
        _rule('SB_PRESSURE', 85, ['stop_bang_flag:hypertension'], assert_facts = [dict(key = 'stop_bang_pt:p', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Treated hypertension (+1).'),
        _rule('SB_BMI', 85, [], any_conditions = ['stop_bang_flag:bmi_gt_35', _cmp('bmi', 'gt', 35.0)], assert_facts = [dict(key = 'stop_bang_pt:b', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG BMI > 35 kg/m2 (+1).'),
        _rule('SB_AGE', 85, [], any_conditions = ['stop_bang_flag:age_gt_50', _cmp('age_years', 'gt', 50.0)], assert_facts = [dict(key = 'stop_bang_pt:a', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Age > 50 years (+1).'),
        _rule('SB_NECK', 85, [], any_conditions = ['stop_bang_flag:neck_gt_40cm', _cmp('neck_cm', 'gt', 40.0)], assert_facts = [dict(key = 'stop_bang_pt:n', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Neck circumference > 40 cm (+1).'),
        _rule('SB_MALE', 85, [], any_conditions = ['stop_bang_flag:male', _cmp('sex_female', 'lt', 0.5)], assert_facts = [dict(key = 'stop_bang_pt:g', value = 1)], citation = STOP_BANG_CITATION, quote = 'STOP-BANG Male sex (+1).'),
        _rule(
            'STOP_BANG_HIGH_RISK', 74,
            [_cmp('stop_bang_score', 'gte', 5.0)],
            assert_facts = ['hnc_state:high_risk_osa'],
            outputs = [dict(name = 'stop_bang_score', from_bind = 'stop_bang_score', unit = 'pts'), dict(name = 'osa_risk_tier', value = 'high_risk_osa_sleep_study_and_airway_precautions')],
            alerts = ['hnc_alert:stop_bang:score_gte_5:high_risk_osa_avoid_sedatives_opioids'],
            citation = STOP_BANG_CITATION,
            quote = 'STOP-BANG >= 5 identifies high probability of moderate-to-severe OSA; refer for polysomnography and enforce opioid/sedative airway precautions.',
        ),
        # ACR TI-RADS 2017 Thyroid Nodule Ultrasound feeders & FNA decision rules
        _rule('TIRADS_COMP_MIXED', 85, ['tirads_flag:mixed_cystic_solid'], assert_facts = [dict(key = 'tirads_pt:comp', value = 1)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Mixed cystic/solid composition (+1).'),
        _rule('TIRADS_COMP_SOLID', 85, ['tirads_flag:solid'], assert_facts = [dict(key = 'tirads_pt:comp', value = 2)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Solid composition (+2).'),
        _rule('TIRADS_ECHO_ISO', 85, ['tirads_flag:hyperechoic_or_isoechoic'], assert_facts = [dict(key = 'tirads_pt:echo', value = 1)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Hyperechoic/isoechoic (+1).'),
        _rule('TIRADS_ECHO_HYPO', 85, ['tirads_flag:hypoechoic'], assert_facts = [dict(key = 'tirads_pt:echo', value = 2)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Hypoechoic (+2).'),
        _rule('TIRADS_ECHO_VERY_HYPO', 85, ['tirads_flag:very_hypoechoic'], assert_facts = [dict(key = 'tirads_pt:echo', value = 3)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Very hypoechoic (+3).'),
        _rule('TIRADS_SHAPE_TALLER', 85, ['tirads_flag:taller_than_wide'], assert_facts = [dict(key = 'tirads_pt:shape', value = 3)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Taller-than-wide shape (+3).'),
        _rule('TIRADS_MARGIN_IRREG', 85, ['tirads_flag:lobulated_or_irregular'], assert_facts = [dict(key = 'tirads_pt:margin', value = 2)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Lobulated/irregular margin (+2).'),
        _rule('TIRADS_MARGIN_ETE', 85, ['tirads_flag:extrathyroidal_extension'], assert_facts = [dict(key = 'tirads_pt:margin', value = 3)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Extrathyroidal extension (+3).'),
        _rule('TIRADS_FOCI_MACRO', 85, ['tirads_flag:macrocalcifications'], assert_facts = [dict(key = 'tirads_pt:foci', value = 1)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Macrocalcifications (+1).'),
        _rule('TIRADS_FOCI_RIM', 85, ['tirads_flag:peripheral_rim_calcifications'], assert_facts = [dict(key = 'tirads_pt:foci', value = 2)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Peripheral rim calcifications (+2).'),
        _rule('TIRADS_FOCI_PUNCTATE', 85, ['tirads_flag:punctate_echogenic_foci'], assert_facts = [dict(key = 'tirads_pt:foci', value = 3)], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS Punctate echogenic foci / microcalcifications (+3).'),
        _rule('TIRADS_TR3_FNA', 70, [_cmp('tirads_points', 'gte', 3.0), _cmp('tirads_points', 'lt', 4.0), _cmp('thyroid_nodule_cm', 'gte', 2.5)], outputs = [dict(name = 'tirads_action', value = 'TR3_fna_biopsy_indicated')], alerts = ['hnc_alert:tirads:tr3_gte_2_5cm:fna_biopsy_indicated'], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS TR3 (3 pts) nodule >= 2.5 cm: FNA biopsy indicated.'),
        _rule('TIRADS_TR4_FNA', 72, [_cmp('tirads_points', 'gte', 4.0), _cmp('tirads_points', 'lt', 7.0), _cmp('thyroid_nodule_cm', 'gte', 1.5)], outputs = [dict(name = 'tirads_action', value = 'TR4_fna_biopsy_indicated')], alerts = ['hnc_alert:tirads:tr4_gte_1_5cm:fna_biopsy_indicated'], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS TR4 (4-6 pts) nodule >= 1.5 cm: FNA biopsy indicated.'),
        _rule('TIRADS_TR5_FNA', 75, [_cmp('tirads_points', 'gte', 7.0), _cmp('thyroid_nodule_cm', 'gte', 1.0)], outputs = [dict(name = 'tirads_action', value = 'TR5_fna_biopsy_indicated')], alerts = ['hnc_alert:tirads:tr5_gte_1_0cm:fna_biopsy_indicated'], citation = ACR_TIRADS_CITATION, quote = 'ACR TI-RADS TR5 (>= 7 pts) nodule >= 1.0 cm: FNA biopsy indicated.'),
        # Westley Croup Score feeders
        _rule('WESTLEY_STRIDOR_AGIT', 85, ['westley_flag:stridor_agitation'], assert_facts = [dict(key = 'westley_pt:stridor', value = 1)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley stridor with agitation (+1).'),
        _rule('WESTLEY_STRIDOR_REST', 85, ['westley_flag:stridor_at_rest'], assert_facts = [dict(key = 'westley_pt:stridor', value = 2)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley stridor at rest (+2).'),
        _rule('WESTLEY_RETRACT_MILD', 85, ['westley_flag:retractions_mild'], assert_facts = [dict(key = 'westley_pt:retract', value = 1)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley mild retractions (+1).'),
        _rule('WESTLEY_RETRACT_MOD', 85, ['westley_flag:retractions_moderate'], assert_facts = [dict(key = 'westley_pt:retract', value = 2)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley moderate retractions (+2).'),
        _rule('WESTLEY_RETRACT_SEV', 85, ['westley_flag:retractions_severe'], assert_facts = [dict(key = 'westley_pt:retract', value = 3)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley severe retractions (+3).'),
        _rule('WESTLEY_AIR_DEC', 85, ['westley_flag:air_entry_decreased'], assert_facts = [dict(key = 'westley_pt:air', value = 1)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley decreased air entry (+1).'),
        _rule('WESTLEY_AIR_MARKED', 85, ['westley_flag:air_entry_markedly_decreased'], assert_facts = [dict(key = 'westley_pt:air', value = 2)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley markedly decreased air entry (+2).'),
        _rule('WESTLEY_CYANOSIS_REST', 85, ['westley_flag:cyanosis_at_rest'], assert_facts = [dict(key = 'westley_pt:cyan', value = 5)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley cyanosis at rest (+5).'),
        _rule('WESTLEY_DISORIENTED', 85, ['westley_flag:disoriented'], assert_facts = [dict(key = 'westley_pt:loc', value = 5)], citation = WESTLEY_CROUP_CITATION, quote = 'Westley altered level of consciousness (+5).'),
        _rule(
            'WESTLEY_SEVERE_CROUP', 78,
            [_cmp('westley_croup_score', 'gte', 8.0)],
            assert_facts = ['hnc_state:acute_stridor'],
            outputs = [dict(name = 'westley_croup_score', from_bind = 'westley_croup_score', unit = 'pts'), dict(name = 'croup_triage', value = 'severe_racemic_epi_dexamethasone_icu')],
            alerts = ['hnc_alert:westley_croup:score_gte_8:emergent_racemic_epi_dexamethasone_airway'],
            citation = WESTLEY_CROUP_CITATION,
            quote = 'Westley Croup Score >= 8 indicates severe upper airway obstruction requiring immediate nebulized racemic epinephrine, dexamethasone, and ICU/airway preparedness.',
        ),
        # HINTS Exam Central Posterior-Circulation Stroke Emergency Rule
        _rule(
            'HNC_HINTS_CENTRAL_STROKE_ALERT', 80,
            ['hnc_state:acute_vestibular_syndrome'],
            any_conditions = ['hints_flag:normal_head_impulse', 'hints_flag:direction_changing_nystagmus', 'hints_flag:skew_deviation'],
            outputs = [dict(name = 'hints_interpretation', value = 'INFARCT_central_stroke_suspected')],
            alerts = ['hnc_alert:hints:central_posterior_circulation_stroke:emergent_mri_stroke_protocol'],
            citation = HINTS_CITATION,
            quote = 'INFARCT mnemonic (Impulse Normal, Fast-phase Alternating, Refixation on Cover Test / Skew): any single central HINTS sign in acute vestibular syndrome has >96% sensitivity for posterior circulation stroke.',
        ),
        # Actionable EarG2P & CPIC MT-RNR1 precision otology rules
        _rule(
            'HNC_MTRNR1_OTOTOXICITY_ALERT', 82,
            ['gene:mt_rnr1'],
            assert_facts = ['pgx:mt_rnr1:high_risk'],
            outputs = [dict(name = 'mt_rnr1_status', value = 'cpic_level_a_avoid_all_aminoglycosides')],
            alerts = ['hnc_alert:cpic:mt_rnr1_high_risk:lifelong_aminoglycoside_contraindication'],
            citation = CPIC_MTRNR1_CITATION,
            quote = 'CPIC Level A: MT-RNR1 m.1555A>G / m.1494C>T carriers face near-100% risk of irreversible profound deafness from systemic aminoglycosides.',
        ),
        _rule(
            'HNC_SLC26A4_PENDRED_SYNDROME_ALERT', 74,
            ['gene:slc26a4'],
            alerts = ['hnc_alert:earg2p:slc26a4_pendred_eva_avoid_head_trauma_check_thyroid'],
            citation = EARG2P_CITATION,
            quote = 'SLC26A4 (Pendred syndrome / enlarged vestibular aqueduct): avoid contact sports/barotrauma causing stepwise SNHL drops and monitor thyroid function/goiter.',
        ),
    ]
    return binds, rules

def compile_head_and_neck_kb(
    data: HeadAndNeckReferenceData,
    *,
    specs_path: str | Path = HEAD_AND_NECK_SPECS_PATH,
) -> dict[str, Any]:
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    regimen_components: dict[str, list[str]] = specs.get('regimen_components') or {}
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    binds, reactive_rules = _compile_hnc_clinical_binds_and_rules()
    kb_facts: list[dict[str, Any]] = []
    seen_facts: set[str] = set()

    def _add_fact(key: str, value: str = 'true', citation: str = '', quote: str = ''):
        if key in seen_facts:
            return
        seen_facts.add(key)
        f: dict[str, Any] = dict(key = key, value = value)
        if citation:
            f['citation'] = citation
        if quote:
            f['quote'] = quote
        kb_facts.append(f)

    # 1. Stanford UniTox Ototoxicity (FDA DailyMed SPL)
    for slug, rec in sorted(data.unitox_oto.items()):
        cite = f'{UNITOX_OTO_CITATION} (FDA SPL:{rec.spl_id or "NA"})'
        qt = rec.reasoning or f'{rec.raw_name}: UniTox ototoxicity tier = {rec.tier}.'
        _add_fact(f'unitox_oto:{slug}:{rec.tier}', rec.tier, cite, qt)

    # 2. EMBL-EBI EarG2P Genetic Hearing Loss Panel (98 curated records)
    for rec in data.earg2p:
        cite = f'{EARG2P_CITATION} ({rec.g2p_id or "EarG2P"}; MONDO:{rec.mondo_id or "NA"})'
        qt = f'{rec.gene_symbol} ({rec.allelic_requirement or "NA"}, confidence={rec.confidence or "NA"}) -> {rec.disease_name}.'
        _add_fact(f'earg2p_gene:{rec.gene_slug}:{rec.disease_slug}', rec.confidence or 'curated', cite, qt)

    # 3. UCI Differentiated Thyroid Cancer Recurrence empirical risk-stratum rates (n=383)
    for (fslug, lslug), (n_tot, n_rec, pct) in sorted(data.uci_thyroid.stratum_rates.items()):
        qt = f'UCI Thyroid Cancer cohort (n={data.uci_thyroid.n_cases}): {fslug}={lslug} had {n_rec}/{n_tot} ({pct:.1f}%) recurrence rate.'
        _add_fact(f'thyroid_recur_rate:{fslug}:{lslug}', f'{pct:.1f}', UCI_THYROID_CITATION, qt)

    # 4. DOID Head & Neck / ENT ontology is_a hierarchy
    for ch_slug, par_slug, ch_id, par_id, ch_nm, par_nm, xrefs in data.doid.isa_edges:
        qt = f'{ch_nm} ({ch_id}) is_a {par_nm} ({par_id})' + (f' [{xrefs}]' if xrefs else '')
        _add_fact(f'hnc_doid_isa:{ch_slug}:{par_slug}', ch_id, DOID_HNC_CITATION, qt)

    # 5. OnSIDES v3.1.1 US FDA SPL Head & Neck / ENT BW & WP warnings
    for rec in data.onsides_hnc:
        sec_lbl = 'bw' if rec.section == 'BW' else 'wp'
        qt = f'{rec.drug_name}: US FDA SPL {rec.section} ENT/HNC toxicity ({rec.category}): {", ".join(rec.meddra_terms)}.'
        _add_fact(f'onsides_hnc:{rec.drug_slug}:{rec.category}:{sec_lbl}', rec.section, ONSIDES_HNC_CITATION, qt)

    # 6. OpenFDA NDC Otic & Nasal approved formulations
    for ing in sorted(data.otic_ndc_ingredients):
        _add_fact(f'hnc_fda_formulation:{ing}:otic', 'otic', OPENFDA_HNC_CITATION, f'{ing.replace("_", " ").title()} is an FDA NDC-listed otic route ingredient.')
    for ing in sorted(data.nasal_ndc_ingredients):
        _add_fact(f'hnc_fda_formulation:{ing}:nasal', 'nasal', OPENFDA_HNC_CITATION, f'{ing.replace("_", " ").title()} is an FDA NDC-listed nasal route ingredient.')

    # 7. Drug classes, aliases, OpenFDA NDC brand bridge, and regimens
    known_hnc_drugs: set[str] = (
        set(data.unitox_oto) | set(data.otic_ndc_ingredients) | set(data.nasal_ndc_ingredients)
        | {r.drug_slug for r in data.onsides_hnc}
    )
    for cls_name, members in sorted(drug_classes.items()):
        cslug = slugify_label(cls_name)
        for m in members:
            dslug = slugify_label(m)
            if dslug:
                known_hnc_drugs.add(dslug)
                _add_fact(f'hnc_class:{dslug}:{cslug}', 'true', AAOHNS_CITATION)

    for canon, aliases in sorted(drug_aliases.items()):
        cslug = slugify_label(canon)
        known_hnc_drugs.add(cslug)
        for al in aliases:
            aslug = slugify_label(al)
            if aslug and aslug != cslug:
                _add_fact(f'hnc_brand:{aslug}:{cslug}', 'true', 'Head & Neck / ENT Brand-Generic Alias Bridge')

    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bslug = slugify_label(brand)
        if not bslug:
            continue
        for g in generics:
            gslug = slugify_label(g)
            if gslug and gslug != bslug and gslug in known_hnc_drugs:
                _add_fact(f'hnc_brand:{bslug}:{gslug}', 'true', OPENFDA_HNC_CITATION)

    for reg, comps in sorted(regimen_components.items()):
        rslug = slugify_label(reg)
        for c in comps:
            cslug = slugify_label(c)
            if cslug:
                _add_fact(f'hnc_regimen_drug:{rslug}:{cslug}', 'true', AAOHNS_CITATION)

    # 8. Polymorphic pattern rules: normalization, DOID closure, EarG2P inference, syndrome-gated ototoxin/angioedema attribution
    reactive_rules.extend([
        _rule('HNC_NORM_DRUG', 96, ['drug:{d}'], assert_facts = ['hnc_drug:{d}'], citation = AAOHNS_CITATION, quote = 'Normalize ordered drug into Head & Neck / ENT safety namespace.'),
        _rule('HNC_NORM_HOME_MED', 96, ['home_med:{d}'], assert_facts = ['hnc_drug:{d}'], citation = AAOHNS_CITATION, quote = 'Normalize home medication into Head & Neck / ENT safety namespace.'),
        _rule('HNC_NORM_ACTIVE_IV', 96, ['active_intervention:{d}'], assert_facts = ['hnc_drug:{d}'], citation = AAOHNS_CITATION, quote = 'Normalize active intervention into Head & Neck / ENT safety namespace.'),
        _rule('HNC_NORM_COND', 96, ['condition:{c}'], assert_facts = ['hnc_cond:{c}'], citation = DOID_HNC_CITATION, quote = 'Normalize condition into DOID Head & Neck / ENT ontology namespace.'),
        _rule('HNC_NORM_CHRONIC', 96, ['chronic:{c}'], assert_facts = ['hnc_cond:{c}'], citation = DOID_HNC_CITATION, quote = 'Normalize chronic condition into DOID Head & Neck / ENT ontology namespace.'),
        _rule('HNC_DOID_CLOSURE', 95, ['hnc_cond:{c}', 'hnc_doid_isa:{c}:{p}'], assert_facts = ['hnc_cond:{p}'], citation = DOID_HNC_CITATION, quote = 'Transitive Human Disease Ontology (DOID) Auditory / ENT / Thyroid / HNC closure.'),
        _rule('HNC_BRAND_EXPAND', 95, ['hnc_drug:{b}', 'hnc_brand:{b}:{g}'], assert_facts = ['hnc_drug:{g}'], citation = OPENFDA_HNC_CITATION, quote = 'Expand ENT/HNC brand or synonym into canonical generic ingredient.'),
        _rule('HNC_CLASS_EXPAND', 94, ['hnc_drug:{d}', 'hnc_class:{d}:{cls}'], assert_facts = ['hnc_class_active:{cls}'], citation = AAOHNS_CITATION, quote = 'Derive active ENT/HNC pharmacologic class membership.'),
        _rule('HNC_REGIMEN_DECOMPOSE', 95, ['therapy.regimen:{r}', 'hnc_regimen_drug:{r}:{d}'], assert_facts = ['hnc_drug:{d}'], citation = AAOHNS_CITATION, quote = 'Decompose backward ENT/HNC therapy regimen into component drugs.'),
        _rule('HNC_EARG2P_GENE_TO_DISEASE', 90, ['gene:{g}', 'earg2p_gene:{g}:{d}'], assert_facts = ['hnc_g2p_disease:{d}'], outputs = [dict(name = 'earg2p_{g}_{d}', value = 'curated_ear_gene_disease')], citation = EARG2P_CITATION, quote = 'Infer genetic hearing loss syndrome from EMBL-EBI EarG2P panel.'),
        # Syndrome-gated ototoxin culprit attribution (UniTox Ototoxicity Most)
        _rule(
            'HNC_OTOTOXIN_CULPRIT_UNITOX_MOST', 64,
            ['hnc_drug:{d}', 'unitox_oto:{d}:most', 'hnc_state:hearing_loss_active'],
            assert_facts = ['hnc_ototoxin_culprit:{d}'],
            outputs = [dict(name = 'ototoxin_culprit_{d}', value = 'unitox_most_ototoxicity_review_stop')],
            alerts = ['hnc_suspect_ototoxin_culprit:{d}:unitox_oto_most:audiology_review'],
            citation = UNITOX_OTO_CITATION,
            quote = 'During active hearing loss (WHO PTA >= 20 dB) or sudden SNHL, flag concomitant Stanford UniTox Most-Ototoxicity medications for audiologic review/substitution.',
        ),
        _rule(
            'HNC_OTOTOXIN_CULPRIT_SSNHL', 66,
            ['hnc_drug:{d}', 'unitox_oto:{d}:most', 'condition:sudden_sensorineural_hearing_loss'],
            assert_facts = ['hnc_ototoxin_culprit:{d}'],
            alerts = ['hnc_suspect_ototoxin_culprit:{d}:unitox_oto_most:sudden_snhl'],
            citation = f'{UNITOX_OTO_CITATION} & {AAOHNS_CITATION}',
            quote = 'In sudden sensorineural hearing loss, review and hold concomitant FDA SPL Most-Ototoxicity drugs.',
        ),
        # Syndrome-gated OnSIDES angioedema & ONJ culprit attribution
        _rule(
            'HNC_ANGIOEDEMA_CULPRIT_ONSIDES', 64,
            ['hnc_drug:{d}', 'onsides_hnc:{d}:angioedema_airway:wp', 'condition:angioedema'],
            alerts = ['hnc_suspect_angioedema_culprit:{d}:fda_spl_angioedema'],
            citation = ONSIDES_HNC_CITATION,
            quote = 'During airway/oropharyngeal angioedema, flag concomitant drugs carrying US FDA SPL angioedema warnings.',
        ),
    ])

    # 9. Declarative safety rules from head_and_neck_specs.yml
    for rspec in safety_specs:
        rid = str(rspec['id'])
        sev = str(rspec.get('severity', 'avoid')).lower()
        apfx = 'hnc_avoid' if sev == 'avoid' else 'hnc_caution'
        hazard = slugify_label(rspec['hazard'])
        gate = slugify_label(rspec['gate'])
        sal = 72 if sev == 'avoid' else 62
        cite = str(rspec.get('citation') or AAOHNS_CITATION)
        qt = str(rspec.get('quote') or '')

        base_conds: list[str | dict[str, Any]] = []
        for f in rspec.get('require_facts') or ():
            base_conds.append(str(f))
        for nf in rspec.get('require_not_facts') or ():
            base_conds.append(_not_present(str(nf)))
        for mc in rspec.get('require_meas') or ():
            base_conds.append(dict(mc))
        any_c = list(rspec.get('any_conditions') or ())

        if 'class' in rspec:
            cslug = slugify_label(rspec['class'])
            if any_c:
                gate_fact = f'hnc_gate:{slugify_label(rid)}'
                reactive_rules.append(_rule(
                    f'{rid}_GATE', 84,
                    base_conds if base_conds else [],
                    any_conditions = any_c,
                    assert_facts = [gate_fact],
                    citation = cite, quote = qt,
                ))
                pat_conds: list[str | dict[str, Any]] = ['hnc_drug:{d}', f'hnc_class:{{d}}:{cslug}', gate_fact]
            else:
                pat_conds = ['hnc_drug:{d}', f'hnc_class:{{d}}:{cslug}', *base_conds]
            reactive_rules.append(_rule(
                rid, sal, pat_conds,
                assert_facts = [f'{apfx}_hit:{{d}}:{hazard}'],
                alerts = [f'{apfx}:{{d}}:{hazard}:{gate}'],
                citation = cite, quote = qt,
            ))
        else:
            for d in rspec.get('drugs') or ():
                dslug = slugify_label(d)
                d_rid = rid if len(rspec['drugs']) == 1 else f'{rid}_{dslug}'
                reactive_rules.append(_rule(
                    d_rid, sal, [f'hnc_drug:{dslug}', *base_conds],
                    any_conditions = any_c or None,
                    assert_facts = [f'{apfx}_hit:{dslug}:{hazard}'],
                    alerts = [f'{apfx}:{dslug}:{hazard}:{gate}'],
                    citation = cite, quote = qt,
                ))

    # 10. INTERNIST-1 Head & Neck / ENT Syndromic Differential:
    #     6 Empirically Derived UCI Audiology Profiles + 8 Critical Clinical ENT/HNC Emergencies = 14 Hypotheses
    hyp_findings: list[dict[str, Any]] = [
        dict(id = fid, name = lbl, category = 'audiology_uci', import_level = 4, cost = 2)
        for fid, lbl in UCI_AUDIOLOGY_FINDING_LABELS.items()
    ]
    hyp_findings.extend([
        dict(id = 'tripod_drooling_muffled_stridor', name = 'Tripod positioning, drooling, dysphagia, muffled voice, and inspiratory stridor', category = 'airway', import_level = 5, cost = 1),
        dict(id = 'thumbprint_sign_supraglottic_edema', name = 'Rapidly progressive sore throat/fever with thumbprint sign or supraglottic edema', category = 'airway', import_level = 5, cost = 2),
        dict(id = 'hot_potato_voice_trismus_uvula_dev', name = 'Hot-potato voice, severe trismus, and contralateral uvular deviation', category = 'oropharynx', import_level = 5, cost = 1),
        dict(id = 'unilateral_peritonsillar_bulge_fever', name = 'Unilateral fluctuating peritonsillar soft-palate bulge with fever and odynophagia', category = 'oropharynx', import_level = 5, cost = 1),
        dict(id = 'bilateral_submandibular_brawny_edema', name = 'Bilateral woody/brawny submandibular induration with elevated floor of mouth and tongue protrusion', category = 'deep_neck', import_level = 5, cost = 1),
        dict(id = 'recent_mandibular_molar_infection', name = 'Recent mandibular molar dental abscess or extraction with fever and muffled speech', category = 'deep_neck', import_level = 4, cost = 1),
        dict(id = 'acute_unilateral_snhl_72h', name = 'Abrupt unilateral hearing loss (>= 30 dB over 3 contiguous frequencies) within 72 hours', category = 'otology', import_level = 5, cost = 1),
        dict(id = 'weber_lateralizes_unaffected_rinne_pos', name = 'Weber lateralizes to unaffected ear with positive Rinne (AC > BC) and normal TM', category = 'otology', import_level = 4, cost = 1),
        dict(id = 'elderly_diabetic_severe_nocturnal_otalgia', name = 'Elderly diabetic or immunocompromised host with severe relentless nocturnal otalgia', category = 'otology', import_level = 5, cost = 1),
        dict(id = 'eac_granulation_tissue_cn7_palsy', name = 'External auditory canal granulation tissue at bony-cartilaginous junction, Pseudomonas, or CN VII palsy', category = 'otology', import_level = 5, cost = 2),
        dict(id = 'acute_continuous_vertigo_nystagmus', name = 'Acute continuous vertigo, nausea/vomiting, gait instability, and spontaneous nystagmus', category = 'vestibular', import_level = 4, cost = 1),
        dict(id = 'central_hints_infarct_sign', name = 'Central HINTS finding (normal head impulse, direction-changing nystagmus, or skew deviation)', category = 'vestibular', import_level = 5, cost = 2),
        dict(id = 'painless_cystic_level2_neck_mass', name = 'Painless firm/cystic level II cervical lymphadenopathy > 2 weeks in middle-aged adult', category = 'hnc_oncology', import_level = 5, cost = 1),
        dict(id = 'tonsil_bot_asymmetry_p16_positive', name = 'Asymmetric tonsillar/base-of-tongue mass with p16 immunohistochemistry positive on FNA/biopsy', category = 'hnc_oncology', import_level = 5, cost = 3),
        dict(id = 'rapid_lip_tongue_laryngeal_swelling_no_hives', name = 'Rapid non-pruritic lip, tongue, or laryngeal swelling without urticaria + ACEi use or HAE history', category = 'airway', import_level = 5, cost = 1),
    ])

    hyp_profiles: list[dict[str, Any]] = []
    # Empirical UCI Audiology profiles
    for raw_key, (cls_slug, cls_name) in UCI_AUDIOLOGY_CLASSES.items():
        emp = data.uci_audiology.empirical_profiles.get(cls_slug)
        if not emp:
            continue
        hyp_profiles.append(dict(
            id = cls_slug,
            name = cls_name,
            category = 'audiology_uci',
            critical = (cls_slug == 'audiology_retrocochlear_brainstem'),
            profile = [dict(finding_id = fid, evoking = evok, frequency = freq) for fid, evok, freq, _, _, _ in emp],
        ))

    # Clinical ENT / HNC critical emergencies
    hyp_profiles.extend([
        dict(
            id = 'acute_epiglottitis_supraglottitis', name = 'Acute Epiglottitis / Supraglottitis (Airway Emergency)', category = 'airway', critical = True,
            profile = [
                dict(finding_id = 'tripod_drooling_muffled_stridor', evoking = 5, frequency = 5),
                dict(finding_id = 'thumbprint_sign_supraglottic_edema', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'peritonsillar_abscess', name = 'Peritonsillar Abscess (Quinsy)', category = 'deep_neck', critical = True,
            profile = [
                dict(finding_id = 'hot_potato_voice_trismus_uvula_dev', evoking = 5, frequency = 5),
                dict(finding_id = 'unilateral_peritonsillar_bulge_fever', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'ludwigs_angina_deep_neck_infection', name = "Ludwig's Angina / Bilateral Submandibular Space Infection", category = 'deep_neck', critical = True,
            profile = [
                dict(finding_id = 'bilateral_submandibular_brawny_edema', evoking = 5, frequency = 5),
                dict(finding_id = 'recent_mandibular_molar_infection', evoking = 4, frequency = 5),
            ],
        ),
        dict(
            id = 'sudden_sensorineural_hearing_loss', name = 'Sudden Sensorineural Hearing Loss (SSNHL — Urgent Steroids)', category = 'otology', critical = True,
            profile = [
                dict(finding_id = 'acute_unilateral_snhl_72h', evoking = 5, frequency = 5),
                dict(finding_id = 'weber_lateralizes_unaffected_rinne_pos', evoking = 4, frequency = 5),
            ],
        ),
        dict(
            id = 'malignant_necrotizing_otitis_externa', name = 'Malignant (Necrotizing) Otitis Externa / Skull Base Osteomyelitis', category = 'otology', critical = True,
            profile = [
                dict(finding_id = 'elderly_diabetic_severe_nocturnal_otalgia', evoking = 5, frequency = 5),
                dict(finding_id = 'eac_granulation_tissue_cn7_palsy', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'central_posterior_circulation_vertigo', name = 'Central Posterior-Circulation Stroke Presenting as Acute Vestibular Syndrome', category = 'neurotology', critical = True,
            profile = [
                dict(finding_id = 'acute_continuous_vertigo_nystagmus', evoking = 3, frequency = 5),
                dict(finding_id = 'central_hints_infarct_sign', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'hpv_positive_oropharyngeal_scc', name = 'HPV/p16-Positive Oropharyngeal Squamous Cell Carcinoma', category = 'hnc_oncology',
            profile = [
                dict(finding_id = 'painless_cystic_level2_neck_mass', evoking = 4, frequency = 5),
                dict(finding_id = 'tonsil_bot_asymmetry_p16_positive', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'angioedema_upper_airway', name = 'Bradykinin-Mediated Upper Airway Angioedema (ACEi / HAE)', category = 'airway', critical = True,
            profile = [
                dict(finding_id = 'rapid_lip_tongue_laryngeal_swelling_no_hives', evoking = 5, frequency = 5),
                dict(finding_id = 'tripod_drooling_muffled_stridor', evoking = 3, frequency = 3),
            ],
        ),
    ])

    # 11. MYCIN Backward Head & Neck Pharmacotherapy Ladders (4 closed-loop ladders)
    backward_kb = dict(
        name = 'Head and Neck (ENT & HNC) Pharmacotherapy Ladders',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'otitis_externa_drops', kind = 'bool'),
            dict(context = 'patient', name = 'hnc_chemoradiation_radiosensitizer', kind = 'bool'),
            dict(context = 'patient', name = 'htn_airway_safe_tx', kind = 'bool'),
            dict(context = 'patient', name = 'pharyngitis_tx', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Ladder 1: Otitis externa drops: neomycin/polymyxin B/HC (vetoed with TM perf/tube!) -> ciprofloxacin/dexamethasone (cleared!)
            dict(
                id = 'HNC_OE_NEOMYCIN_OTIC', cf = 0.90,
                premises = [dict(context = 'patient', param = 'otitis_externa_drops', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'neomycin_polymyxin_b_hydrocortisone_otic')],
                citation = AAOHNS_CITATION,
                quote = 'Aminoglycoside otic drops are contraindicated when the tympanic membrane is perforated or tympanostomy tubes are present.',
            ),
            dict(
                id = 'HNC_OE_CIPRODEX_OTIC', cf = 0.84,
                premises = [dict(context = 'patient', param = 'otitis_externa_drops', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ciprofloxacin_dexamethasone_otic')],
                citation = AAOHNS_CITATION,
                quote = 'Non-ototoxic fluoroquinolone otic drops (ciprofloxacin/dexamethasone or ofloxacin) are safe and preferred with TM perforation or tubes.',
            ),
            # Ladder 2: Locally advanced HNC radiosensitizer: cisplatin (vetoed in severe SNHL/CKD) -> carboplatin (vetoed in platinum allergy/platelets<50k) -> cetuximab (cleared!)
            dict(
                id = 'HNC_CRT_CISPLATIN', cf = 0.94,
                premises = [dict(context = 'patient', param = 'hnc_chemoradiation_radiosensitizer', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'cisplatin')],
                citation = NCCN_HNC_CITATION,
                quote = 'High-dose cisplatin is standard-of-care radiosensitizer for locally advanced HNC unless severe SNHL (PTA >= 65 dB) or eGFR < 60 precludes platinum.',
            ),
            dict(
                id = 'HNC_CRT_CARBOPLATIN', cf = 0.86,
                premises = [dict(context = 'patient', param = 'hnc_chemoradiation_radiosensitizer', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'carboplatin')],
                citation = NCCN_HNC_CITATION,
                quote = 'Carboplatin is an alternative radiosensitizer for cisplatin-ineligible patients without severe thrombocytopenia or platinum allergy.',
            ),
            dict(
                id = 'HNC_CRT_CETUXIMAB', cf = 0.78,
                premises = [dict(context = 'patient', param = 'hnc_chemoradiation_radiosensitizer', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'cetuximab')],
                citation = NCCN_HNC_CITATION,
                quote = 'Cetuximab (anti-EGFR mAb) provides non-platinum radiosensitization when both cisplatin and carboplatin are contraindicated.',
            ),
            # Ladder 3: Antihypertensive after ACEi angioedema / HAE: lisinopril (vetoed) -> losartan (cleared!)
            dict(
                id = 'HNC_HTN_LISINOPRIL', cf = 0.90,
                premises = [dict(context = 'patient', param = 'htn_airway_safe_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'lisinopril')],
                citation = 'FDA ACE Inhibitor Contraindication (Prior Angioedema / HAE)',
                quote = 'ACE inhibitors are strictly contraindicated in prior ACEi-induced or hereditary angioedema.',
            ),
            dict(
                id = 'HNC_HTN_LOSARTAN', cf = 0.82,
                premises = [dict(context = 'patient', param = 'htn_airway_safe_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'losartan')],
                citation = 'ACC/AHA Hypertension Guideline (ARB After ACEi Angioedema)',
                quote = 'ARBs do not inhibit bradykinin breakdown and are an airway-safe alternative after ACEi-induced angioedema.',
            ),
            # Ladder 4: Acute pharyngitis: amoxicillin (vetoed in EBV mono!) -> cephalexin (vetoed in PCN anaphylaxis!) -> azithromycin (cleared!)
            dict(
                id = 'HNC_PHARYNGITIS_AMOXICILLIN', cf = 0.94,
                premises = [dict(context = 'patient', param = 'pharyngitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'amoxicillin')],
                citation = 'IDSA Group A Strep Pharyngitis Guideline',
                quote = 'Amoxicillin is first-line for GAS pharyngitis unless EBV infectious mononucleosis or penicillin allergy is present.',
            ),
            dict(
                id = 'HNC_PHARYNGITIS_CEPHALEXIN', cf = 0.86,
                premises = [dict(context = 'patient', param = 'pharyngitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'cephalexin')],
                citation = 'IDSA Group A Strep Pharyngitis Guideline',
                quote = 'First-generation cephalosporin is preferred for non-anaphylactic penicillin allergy, avoided in severe IgE anaphylaxis.',
            ),
            dict(
                id = 'HNC_PHARYNGITIS_AZITHROMYCIN', cf = 0.78,
                premises = [dict(context = 'patient', param = 'pharyngitis_tx', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'azithromycin')],
                citation = 'IDSA Group A Strep Pharyngitis Guideline',
                quote = 'Macrolide therapy (azithromycin) avoids aminopenicillin EBV rash and beta-lactam anaphylaxis.',
            ),
        ],
    )

    units = dict(
        neck_cm = dict(canonical = 'cm', analyte = 'height'),
        platelets = dict(canonical = '10^9/L', analyte = 'platelets'),
    )

    return dict(
        name = 'Head and Neck (Otolaryngology / ENT & HNC Oncology) Clinical Safety, UniTox Oto, UCI Audiology/Thyroid, EarG2P & DOID KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Head and Neck (Audiology + ENT/HNC Emergencies) Syndromic Differential',
            version = data.version,
            findings = hyp_findings,
            hypotheses = hyp_profiles,
            rules = [],
        ),
        reactive = dict(
            binds = binds,
            facts = kb_facts,
            rules = reactive_rules,
        ),
        provenance = dict(
            sources = dict(
                unitox_oto = UNITOX_OTO_CITATION,
                uci_audiology = UCI_AUDIOLOGY_CITATION,
                uci_thyroid = UCI_THYROID_CITATION,
                earg2p = EARG2P_CITATION,
                doid_hnc = DOID_HNC_CITATION,
                onsides_hnc = ONSIDES_HNC_CITATION,
                openfda_hnc = OPENFDA_HNC_CITATION,
                who_hearing = WHO_HEARING_CITATION,
                stop_bang = STOP_BANG_CITATION,
                acr_tirads = ACR_TIRADS_CITATION,
                hints = HINTS_CITATION,
                cpic_mtrnr1 = CPIC_MTRNR1_CITATION,
            ),
            urls = dict(
                unitox_oto = UNITOX_OTO_CSV_URL,
                uci_audiology_data = UCI_AUDIOLOGY_DATA_URL,
                uci_audiology_test = UCI_AUDIOLOGY_TEST_URL,
                uci_thyroid_zip = UCI_THYROID_RECURRENCE_ZIP_URL,
                earg2p_csv = EARG2P_CSV_URL,
                doid_obo = DOID_OBO_URL,
                onsides = ONSIDES_ZIP_URL,
            ),
            stats = dict(
                **data.stats(),
                reactive_binds = len(binds),
                reactive_facts = len(kb_facts),
                reactive_rules = len(reactive_rules),
                hypotheses = len(hyp_profiles),
                backward_rules = len(backward_kb['rules']),
            ),
        ),
    )

# build / load / cache / consultation helpers

_HNC_KB_CACHE: dict[str, dict[str, Any]] = {}
_HNC_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_head_and_neck_kb(
    output_path: str | Path = DEFAULT_HEAD_AND_NECK_KB_PATH,
    *,
    unitox_oto_path: str | Path | None = None,
    audiology_data_path: str | Path | None = None,
    audiology_test_path: str | Path | None = None,
    thyroid_zip_path: str | Path | None = None,
    earg2p_path: str | Path | None = None,
    doid_path: str | Path | None = None,
    onsides_path: str | Path | None = None,
    ndc_path: str | Path | None = None,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/head_and_neck',
    specs_path: str | Path = HEAD_AND_NECK_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)
    parent_cache = cdir.parent

    uo_path = Path(unitox_oto_path) if exists(unitox_oto_path) else cdir / 'unitox_oto.csv'
    if not uo_path.exists():
        download_unitox_csv(uo_path, url = UNITOX_OTO_CSV_URL)

    ad_path = Path(audiology_data_path) if exists(audiology_data_path) else cdir / 'audiology.standardized.data'
    at_path = Path(audiology_test_path) if exists(audiology_test_path) else cdir / 'audiology.standardized.test'
    if not ad_path.exists() or not at_path.exists():
        download_uci_audiology(ad_path, at_path)

    th_path = Path(thyroid_zip_path) if exists(thyroid_zip_path) else cdir / 'thyroid_recurrence.zip'
    if not th_path.exists():
        download_uci_thyroid_recurrence(th_path)

    g2p_path = Path(earg2p_path) if exists(earg2p_path) else cdir / 'earg2p.csv'
    if not g2p_path.exists():
        download_earg2p_csv(g2p_path)

    doid_cand = Path(doid_path) if exists(doid_path) else (
        parent_cache / 'id' / 'doid.obo' if (parent_cache / 'id' / 'doid.obo').exists() else cdir / 'doid.obo'
    )
    if not doid_cand.exists():
        download_doid_obo(doid_cand)

    ons_cand = Path(onsides_path) if exists(onsides_path) else (
        parent_cache / 'onsides-v3.1.1.zip' if (parent_cache / 'onsides-v3.1.1.zip').exists() else cdir / 'onsides-v3.1.1.zip'
    )
    if not ons_cand.exists():
        download_onsides_zip(ons_cand)

    ndc_map: dict[str, list[str]] = {}
    otic_ings: set[str] = set()
    nasal_ings: set[str] = set()
    cand_ndc = Path(ndc_path) if exists(ndc_path) else parent_cache / 'drug-ndc-0001-of-0001.json.zip'
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}
        otic_ings = parse_ndc_route_ingredients(cand_ndc, ('AURICULAR (OTIC)', 'OTIC'))
        nasal_ings = parse_ndc_route_ingredients(cand_ndc, ('NASAL',))

    ref = HeadAndNeckReferenceData(
        unitox_oto = parse_unitox_csv(uo_path),
        uci_audiology = parse_uci_audiology(ad_path, at_path),
        uci_thyroid = parse_uci_thyroid_recurrence_zip(th_path),
        earg2p = parse_g2p_csv(g2p_path),
        doid = parse_doid_subtrees_obo(doid_cand, HNC_DOID_ROOTS),
        onsides_hnc = parse_onsides_specialty_ades(ons_cand, _ONSIDES_HNC_PATTERNS),
        otic_ndc_ingredients = otic_ings,
        nasal_ndc_ingredients = nasal_ings,
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_head_and_neck_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _HNC_KB_CACHE.clear()
    _HNC_ENGINE_CACHE.clear()
    return kb

def load_head_and_neck_kb(path: str | Path = DEFAULT_HEAD_AND_NECK_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _HNC_KB_CACHE:
        _HNC_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_HNC_KB_CACHE[key])

def build_head_and_neck_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_HEAD_AND_NECK_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_head_and_neck_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _HNC_ENGINE_CACHE:
        _HNC_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_head_and_neck_kb(path), backend = backend)
    return _HNC_ENGINE_CACHE[ckey]

def compose_with_head_and_neck(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    head_and_neck_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    hkb = head_and_neck_kb if exists(head_and_neck_kb) else load_head_and_neck_kb()
    return compose_expert_kbs(
        base_kb, hkb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_head_and_neck(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    head_and_neck_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_head_and_neck(
        base_kb, head_and_neck_kb = head_and_neck_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def check_head_and_neck_safety(
    drugs: str | Iterable[str] = (),
    *,
    conditions: Iterable[str] = (),
    genes: Iterable[str] = (),
    allergies: Iterable[str] = (),
    home_medications: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    present: Iterable[str] = (),
    engine: ExpertEngine | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_head_and_neck_engine(backend = backend)
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    rf: list[str] = []
    for d in drug_list:
        sl = slugify_label(d)
        if sl:
            rf.append(f'drug:{sl}')
    for m in home_medications:
        sl = slugify_label(m)
        if sl:
            rf.append(f'home_med:{sl}')
    for c in conditions:
        sl = slugify_label(c)
        if sl:
            rf.append(f'condition:{sl}')
    for g in genes:
        sl = slugify_label(g)
        if sl:
            rf.append(f'gene:{sl}')
    for a in allergies:
        sl = slugify_label(a)
        if sl:
            rf.append(f'allergy:{sl}')

    out = eng.run(
        patient_profile = patient_profile,
        measurements = measurements,
        present = list(present),
        reactive_facts = rf,
    )
    r_out = out.get('reactive') or {}
    alerts = list(r_out.get('alerts') or ())
    prov = r_out.get('active_rule_provenance') or {}
    dm = r_out.get('derived_measurements') or {}
    outputs = r_out.get('outputs') or {}
    avoid = [a for a in alerts if a.startswith('hnc_avoid:')]
    caution = [a for a in alerts if a.startswith('hnc_caution:')]
    oto_suspects = [a for a in alerts if a.startswith('hnc_suspect_ototoxin_culprit:')]
    g2p_diseases = sorted(f.split(':', 1)[1] for f in (r_out.get('facts') or ()) if str(f).startswith('hnc_g2p_disease:'))
    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        ototoxin_suspect_alerts = oto_suspects,
        g2p_diseases = g2p_diseases,
        alerts = alerts,
        hnc_pta_db = dm.get('hnc_pta_db'),
        hnc_abg_db = dm.get('hnc_abg_db'),
        stop_bang_score = int(round(dm.get('stop_bang_score', 0.0))),
        tirads_points = int(round(dm.get('tirads_points', 0.0))),
        westley_croup_score = int(round(dm.get('westley_croup_score', 0.0))),
        outputs = outputs,
        active_rule_provenance = prov,
        hypotheses = out.get('hypotheses'),
    )
