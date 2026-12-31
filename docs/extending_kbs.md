# Standardized Clinical KB Architecture & Extension Guide

All clinical knowledge bases (16 compiled public KBs, 7 built-in YAML KBs, and custom researcher KBs) are managed through [kb_registry.py](../clinical_calculator_tooluse/kb_registry.py) by canonical **slug**.

## 1. Inspecting & Loading KBs by Slug

```bash
# List all registered slugs, categories, aliases, and compiled status
just kb-list
./build/kb_cli list

# Compile specific slugs/presets (with optional audit or exclusion)
python3 scripts/fetch_kbs.py --only=specialty --exclude=ophthy --audit

# Ingest selected KBs into PostgreSQL (`kb_registry` + `v_kb_catalog`)
just kb-load-db only="specialty" db="postgresql"

# Consult directly by slug or alias in pure Nim
./build/kb_cli consult gi --case='{"reactive_facts":["condition:upper_gi_bleed","drug:apixaban"]}' --summary
```

```python
from clinical_calculator_tooluse import ExpertEngine, list_kbs, load_kbs_into_db

# Inspect catalog
list_kbs(category='specialty')

# Load & compose by preset, slug, or alias (`hnc`, `gi`, `eye`, `pgx`, `ci`)
eng = ExpertEngine.from_kbs('specialty', exclude=['ophthy'], backend='postgresql')
eng.kb_slugs          # ('nephro', 'pulm', 'derm', 'id', 'gastro', 'head_and_neck')
eng.kb_info()         # per-KB enabled flag + R-rule / fact / hypothesis / B-rule counts
```

## 2. Turning KBs On & Off at Invocation Time

```python
# Non-mutating per-call toggle (uses cached subset engine; shares RDBMS connection)
res_all    = eng.run(measurements=meas, reactive_facts=rf)
res_no_hnc = eng.run(measurements=meas, reactive_facts=rf, disable_kbs=['head_and_neck'])
res_subset = eng.run(measurements=meas, reactive_facts=rf, enable_kbs=['gastro', 'nephro'])

# Scoped context view
with eng.without_kbs('head_and_neck', 'ophthy') as sub:
    res = sub.run(measurements=meas, reactive_facts=rf)

# Stateful toggle on an engine instance
eng.disable_kb('head_and_neck')
eng.enable_kb('head_and_neck')
eng.reset_kbs()

# Session pinned to a KB subset
sess = eng.start_session(disable_kbs=['ophthy'], patient_profile=profile)

# Medication screening by slug
from clinical_calculator_tooluse import screen_clinical_medications
scr = screen_clinical_medications(drugs=['gentamicin', 'omeprazole'], kbs='specialty', disable_kbs=['hnc'])
```

## 3. Adding a New Clinical KB (`BaseClinicalKB`)

Implement one self-contained `BaseClinicalKB` subclass with `parse()` + `compile()` and decorate it with `@register_kb`. Caching, downloading (`SourceAsset`), slug stamping, auditing, saving, DB catalog ingestion (`kb_registry`), CLI listing, and runtime `disable_kbs` toggling all work automatically.

```python
from pathlib import Path
from clinical_calculator_tooluse import (
    BaseClinicalKB, DEFAULT_KBS_DIR, SHARED_ASSETS, SourceAsset, register_kb,
)

@register_kb
class CardiologyKB(BaseClinicalKB):
    slug = 'cardio'
    name = 'Cardiology Clinical Safety & Diagnostics'
    category = 'specialty'
    version = '1.0.0'
    tags = ('cardiology', 'arrhythmia', 'heart_failure')
    aliases = ('cardiology', 'cards')
    default_path = DEFAULT_KBS_DIR / 'cardio_clinical.json.gz'
    assets = (
        SHARED_ASSETS['openfda_ndc'],
        SourceAsset(name='my_dataset', filename='cardio.csv', fetcher=download_my_csv, shared=False),
    )

    def parse(self, asset_paths: dict[str, Path], *, cache_dir: Path, force: bool = False):
        # Pure parsing of raw downloaded files into structured Python records
        return parse_cardio_csv(asset_paths['my_dataset'])

    def compile(self, parsed) -> dict:
        # Pure compilation into canonical ExpertEngine bundle (reactive / hypotheses / backward)
        return {'name': self.name, 'version': self.version, 'reactive': {'rules': build_rules(parsed)}}
```

## 4. Database Schema (`kb_registry` & `v_kb_catalog`)

Running `load_kbs_into_db(...)` or `ExpertEngine.from_kbs(..., backend='postgresql')` populates:
- `kb_registry`: canonical `slug` (PK), `name`, `version`, `category`, `tags_json`, `kb_fingerprint`, `source_path`, foreign layer IDs (`b_kb_id`, `h_kb_id`, `r_kb_id`), counts, and provenance.
- `kb_bundle_members`: ordered member slugs & fingerprints for composed bundles.
- `v_kb_catalog`: SQL view for direct inspection (`SELECT * FROM v_kb_catalog ORDER BY category, slug`).
