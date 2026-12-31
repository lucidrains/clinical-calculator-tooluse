"""Standardized Clinical KB Registry, Researcher Extension Base Class, and DB Loader.

Provides a single canonical place to:
1. Track every clinical KB (compiled public KBs, built-in YAML KBs, and custom researcher KBs)
   by a canonical slug, category, version, tags, aliases, and source assets.
2. Standardize the 3-stage KB lifecycle (`fetch -> parse -> compile -> save/audit -> load_into_db`)
   via `BaseClinicalKB` and `@register_kb` so adding a new KB requires one self-contained class
   rather than editing 6 files.
3. Resolve KB presets (`'specialty'`, `'safety'`, `'public'`, `'builtin'`, `'all'`), aliases,
   and `include`/`exclude` filters for `ExpertEngine.from_kbs(...)` and `load_kbs_into_db(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine,
    audit_expert_kb,
    exists,
    load_kb,
    resolve_engine_core,
    save_kb,
    slugify_label,
)
from clinical_calculator_tooluse.rdbms_engine import RDBMSAdapter, RDBMSCore


DEFAULT_KBS_DIR = Path(__file__).resolve().parent / 'kbs'
DEFAULT_CACHE_DIR = Path(os.environ.get('KB_CACHE_DIR', '/tmp/clinical-kb-cache'))


def _lazy_call(module_path: str, attr: str) -> Callable[..., Any]:
    """Return a lazy callable resolving `module_path:attr` on first invocation."""
    def _fn(*args: Any, **kwargs: Any) -> Any:
        mod = importlib.import_module(module_path)
        return getattr(mod, attr)(*args, **kwargs)
    _fn.__name__ = f'{module_path}.{attr}'
    return _fn


@dataclass(frozen = True)
class SourceAsset:
    """Declarative upstream dataset dependency with automatic caching and validation."""
    name: str
    filename: str
    fetcher: Callable[[Path], Any]
    shared: bool = True
    validator: Callable[[Path], bool] | None = None

    def target_path(self, cache_dir: Path, *, slug: str = '') -> Path:
        base = cache_dir if (self.shared or not slug) else (cache_dir / slug)
        return base / self.filename

    def is_ready(self, path: Path) -> bool:
        if not path.exists():
            return False
        if exists(self.validator):
            return bool(self.validator(path))
        if path.is_dir():
            return any(path.iterdir())
        return path.stat().st_size > 0

    def ensure(self, cache_dir: str | Path, *, slug: str = '', force: bool = False) -> Path:
        dest = self.target_path(Path(cache_dir), slug = slug)
        dest.parent.mkdir(parents = True, exist_ok = True)
        if force or not self.is_ready(dest):
            self.fetcher(dest)
        return dest


# Canonical shared upstream assets (deduplicated across KBs in cache_dir)
SHARED_ASSETS: dict[str, SourceAsset] = {
    'openfda_ndc': SourceAsset(
        name = 'openfda_ndc',
        filename = 'drug-ndc-0001-of-0001.json.zip',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_openfda_ndc'),
    ),
    'medrt': SourceAsset(
        name = 'medrt',
        filename = 'Core_MEDRT_XML.zip',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_medrt_xml'),
    ),
    'mesh_trees': SourceAsset(
        name = 'mesh_trees',
        filename = 'mtrees2025.bin',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_mesh_trees'),
    ),
    'ddinter': SourceAsset(
        name = 'ddinter',
        filename = 'ddinter',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_ddinter_csvs'),
        validator = lambda p: p.is_dir() and len(list(p.glob('*.csv'))) >= 14,
    ),
    'onsides': SourceAsset(
        name = 'onsides',
        filename = 'onsides-v3.1.1.zip',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_onsides_zip'),
    ),
    'cpic': SourceAsset(
        name = 'cpic',
        filename = 'cpic_db_dump-v1.62.0.sql.gz',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_cpic_sql_dump'),
    ),
    'fda_dilirank': SourceAsset(
        name = 'fda_dilirank',
        filename = 'fda_dilirank.bin',
        fetcher = _lazy_call('clinical_calculator_tooluse.public_kbs', 'download_fda_dilirank'),
    ),
    'fda_cyp': SourceAsset(
        name = 'fda_cyp',
        filename = 'fda_cyp_clinical.html',
        fetcher = _lazy_call('clinical_calculator_tooluse.pk_ddi_kb', 'download_fda_cyp_html'),
    ),
    'ncbi_amr': SourceAsset(
        name = 'ncbi_amr',
        filename = 'ReferenceGeneHierarchy.txt',
        fetcher = _lazy_call('clinical_calculator_tooluse.amr_kb', 'download_ncbi_amr_hierarchy'),
    ),
    'orphadata': SourceAsset(
        name = 'orphadata',
        filename = 'en_product4.xml',
        fetcher = _lazy_call('clinical_calculator_tooluse.rare_dx_kb', 'download_orphadata_product4'),
    ),
    'hpo': SourceAsset(
        name = 'hpo',
        filename = 'hp.json',
        fetcher = _lazy_call('clinical_calculator_tooluse.rare_dx_kb', 'download_hpo_json'),
    ),
    'loinc2hpo': SourceAsset(
        name = 'loinc2hpo',
        filename = 'loinc2hpo-annotations.tsv',
        fetcher = _lazy_call('clinical_calculator_tooluse.rare_dx_kb', 'download_loinc2hpo_tsv'),
    ),
}


def stamp_kb_bundle(
    kb: Mapping[str, Any],
    *,
    slug: str,
    name: str | None = None,
    category: str = 'custom',
    version: str | None = None,
    tags: Sequence[str] = (),
    description: str = '',
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Attach canonical `slug` and `kb_meta` metadata to a KB bundle without mutating the input."""
    clean_slug = slugify_label(slug)
    if not clean_slug:
        raise ValueError(f'Invalid KB slug: {slug!r}')
    out = dict(kb)
    out['slug'] = clean_slug
    if name and not out.get('name'):
        out['name'] = name
    if version and not out.get('version'):
        out['version'] = version
    prev_meta = dict(out.get('kb_meta') or {})
    prev_meta.update(
        slug = clean_slug,
        category = str(category or prev_meta.get('category') or 'custom'),
        tags = list(dict.fromkeys([*(prev_meta.get('tags') or ()), *(str(t) for t in tags)])),
    )
    if description:
        prev_meta['description'] = description
    if exists(source_path):
        prev_meta['source_path'] = str(source_path)
    out['kb_meta'] = prev_meta
    return out


class BaseClinicalKB:
    """Standardized extension base class for clinical knowledge bases.

    Researchers extending the system implement `parse(asset_paths, ...)` and `compile(parsed)`,
    declare metadata (`slug`, `name`, `category`, `tags`, `default_path`, `assets`), and register
    with `@register_kb`. Everything else (`fetch`, `build`, `build_and_save`, `load`,
    `build_engine`, `load_into_db`, CLI listing, and runtime toggling) works automatically.
    """

    slug: str = ''
    name: str = ''
    category: str = 'custom'
    version: str = '1.0.0'
    description: str = ''
    tags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    default_path: Path | None = None
    specs_path: Path | None = None
    assets: tuple[SourceAsset, ...] = ()
    can_build: bool = True

    def __init__(self) -> None:
        self.slug = slugify_label(self.slug)
        if not self.slug:
            raise ValueError(f'{type(self).__name__} must define a non-empty slug')
        if not self.name:
            self.name = self.slug

    # ---- Stage 1: Fetch ----
    def fetch(self, cache_dir: str | Path = DEFAULT_CACHE_DIR, *, force: bool = False) -> dict[str, Path]:
        cdir = Path(cache_dir)
        cdir.mkdir(parents = True, exist_ok = True)
        return {
            asset.name: asset.ensure(cdir, slug = self.slug, force = force)
            for asset in self.assets
        }

    # ---- Stage 2: Parse ----
    def parse(self, asset_paths: dict[str, Path], *, cache_dir: Path, force: bool = False) -> Any:
        return asset_paths

    # ---- Stage 3: Compile ----
    def compile(self, parsed: Any) -> dict[str, Any]:
        raise NotImplementedError(f'{type(self).__name__}.compile() must be implemented')

    # ---- Unified Lifecycle ----
    def stamp(self, kb: Mapping[str, Any], *, source_path: str | Path | None = None) -> dict[str, Any]:
        return stamp_kb_bundle(
            kb,
            slug = self.slug,
            name = self.name,
            category = self.category,
            version = self.version,
            tags = self.tags,
            description = self.description,
            source_path = source_path or self.default_path,
        )

    def build(
        self,
        *,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        force: bool = False,
        audit: bool = False,
        require_provenance: bool = False,
    ) -> dict[str, Any]:
        cdir = Path(cache_dir)
        asset_paths = self.fetch(cdir, force = force)
        parsed = self.parse(asset_paths, cache_dir = cdir, force = force)
        kb = self.stamp(self.compile(parsed))
        if audit:
            rep = audit_expert_kb(kb, require_provenance = require_provenance)
            if not rep.ok:
                errs = '; '.join(f'{i.code}@{i.location}: {i.message}' for i in rep.errors[:5])
                raise ValueError(f'KB audit failed for {self.slug!r} ({len(rep.errors)} errors): {errs}')
        return kb

    def build_and_save(
        self,
        out_path: str | Path | None = None,
        *,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        force: bool = False,
        audit: bool = False,
        require_provenance: bool = False,
    ) -> dict[str, Any]:
        target = Path(out_path) if exists(out_path) else self.default_path
        kb = self.build(cache_dir = cache_dir, force = force, audit = audit, require_provenance = require_provenance)
        if exists(target):
            target.parent.mkdir(parents = True, exist_ok = True)
            save_kb(kb, target)
            kb = self.stamp(kb, source_path = target)
        return kb

    def load(self, path: str | Path | None = None) -> dict[str, Any]:
        target = Path(path) if exists(path) else self.default_path
        if not exists(target):
            raise FileNotFoundError(
                f'KB {self.slug!r} has no default_path; override load() or build_and_save() first.'
            )
        if not target.exists():
            raise FileNotFoundError(
                f'Compiled KB for {self.slug!r} not found at {target}. '
                f'Build it with build_kbs({self.slug!r}) or `python3 scripts/fetch_kbs.py --only={self.slug}`.'
            )
        return self.stamp(load_kb(target), source_path = target)

    def build_engine(
        self,
        path: str | Path | None = None,
        *,
        backend: Any = None,
        calculators = None,
        label_attrs: tuple[str, ...] = (),
    ) -> ExpertEngine:
        kb = self.load(path = path)
        return ExpertEngine.from_dict(kb, calculators = calculators, label_attrs = label_attrs, backend = backend)

    def load_into_db(
        self,
        rdbms: RDBMSCore,
        *,
        path: str | Path | None = None,
        auto_build: bool = False,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        force_rebuild: bool = False,
    ) -> dict[str, Any]:
        target = Path(path) if exists(path) else self.default_path
        if force_rebuild or (auto_build and (not exists(target) or not target.exists())):
            if not self.can_build:
                raise FileNotFoundError(f'KB {self.slug!r} cannot be auto-built and was not found at {target}')
            kb = self.build_and_save(out_path = target, cache_dir = cache_dir, force = force_rebuild)
        else:
            kb = self.load(path = target)
        return rdbms.register_kb(
            self.slug,
            kb,
            category = self.category,
            tags = self.tags,
            source_path = str(target or ''),
            metadata = dict(description = self.description, aliases = list(self.aliases)),
        )

    def info(self, *, path: str | Path | None = None) -> dict[str, Any]:
        target = Path(path) if exists(path) else self.default_path
        is_ready = bool(exists(target) and target.exists() and target.stat().st_size > 0)
        return dict(
            slug = self.slug,
            name = self.name,
            category = self.category,
            version = self.version,
            description = self.description,
            tags = list(self.tags),
            aliases = list(self.aliases),
            default_path = str(target) if exists(target) else None,
            specs_path = str(self.specs_path) if exists(self.specs_path) else None,
            compiled_exists = is_ready,
            size_kb = (target.stat().st_size // 1024) if is_ready and exists(target) else 0,
            can_build = bool(self.can_build),
            assets = [a.name for a in self.assets],
        )


class FunctionClinicalKB(BaseClinicalKB):
    """Lightweight adapter wrapping existing `load_fn` / `build_fn` callables into `BaseClinicalKB`."""

    def __init__(
        self,
        *,
        slug: str,
        name: str,
        category: str = 'custom',
        version: str = '1.0.0',
        description: str = '',
        tags: Sequence[str] = (),
        aliases: Sequence[str] = (),
        default_path: str | Path | None = None,
        specs_path: str | Path | None = None,
        assets: Sequence[SourceAsset] = (),
        load_fn: Callable[[Path | None], dict[str, Any]] | None = None,
        build_fn: Callable[[Path | None, dict[str, Path], Path, bool], dict[str, Any]] | None = None,
    ) -> None:
        self.slug = slug
        self.name = name
        self.category = category
        self.version = version
        self.description = description
        self.tags = tuple(tags)
        self.aliases = tuple(aliases)
        self.default_path = Path(default_path) if exists(default_path) else None
        self.specs_path = Path(specs_path) if exists(specs_path) else None
        self.assets = tuple(assets)
        self._load_fn = load_fn
        self._build_fn = build_fn
        self.can_build = exists(build_fn)
        super().__init__()

    def build_and_save(
        self,
        out_path: str | Path | None = None,
        *,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        force: bool = False,
        audit: bool = False,
        require_provenance: bool = False,
    ) -> dict[str, Any]:
        if not exists(self._build_fn):
            raise NotImplementedError(f'KB {self.slug!r} is a static KB and has no build pipeline.')
        cdir = Path(cache_dir)
        asset_paths = self.fetch(cdir, force = force)
        target = Path(out_path) if exists(out_path) else self.default_path
        kb = self.stamp(self._build_fn(target, asset_paths, cdir, force), source_path = target)
        if audit:
            rep = audit_expert_kb(kb, require_provenance = require_provenance)
            if not rep.ok:
                errs = '; '.join(f'{i.code}@{i.location}: {i.message}' for i in rep.errors[:5])
                raise ValueError(f'KB audit failed for {self.slug!r} ({len(rep.errors)} errors): {errs}')
        return kb

    def build(
        self,
        *,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        force: bool = False,
        audit: bool = False,
        require_provenance: bool = False,
    ) -> dict[str, Any]:
        return self.build_and_save(
            out_path = self.default_path,
            cache_dir = cache_dir,
            force = force,
            audit = audit,
            require_provenance = require_provenance,
        )

    def load(self, path: str | Path | None = None) -> dict[str, Any]:
        target = Path(path) if exists(path) else self.default_path
        if exists(self._load_fn):
            kb = self._load_fn(target)
            return self.stamp(kb, source_path = target)
        return super().load(path = target)


class KBRegistry:
    """Central catalog of clinical knowledge bases keyed by canonical slug."""

    def __init__(self) -> None:
        self._entries: dict[str, BaseClinicalKB] = {}
        self._aliases: dict[str, str] = {}
        self._presets: dict[str, tuple[str, ...]] = {}

    def register(self, entry: BaseClinicalKB, *, replace: bool = True) -> BaseClinicalKB:
        if not isinstance(entry, BaseClinicalKB):
            raise TypeError(f'Expected BaseClinicalKB instance, got {type(entry).__name__}')
        slug = slugify_label(entry.slug)
        if not slug:
            raise ValueError('KB slug cannot be empty')
        if not replace and slug in self._entries:
            raise ValueError(f'KB slug already registered: {slug!r}')
        self._entries[slug] = entry
        for alias in entry.aliases:
            ak = slugify_label(alias)
            if ak and ak != slug:
                self._aliases[ak] = slug
        return entry

    def unregister(self, slug: str) -> bool:
        key = self._aliases.get(slugify_label(slug), slugify_label(slug))
        if key not in self._entries:
            return False
        del self._entries[key]
        for a, target in list(self._aliases.items()):
            if target == key:
                del self._aliases[a]
        return True

    def register_preset(self, name: str, slugs: Sequence[str]) -> None:
        self._presets[slugify_label(name)] = tuple(slugify_label(s) for s in slugs)

    def presets(self) -> dict[str, tuple[str, ...]]:
        out = dict(self._presets)
        out['public'] = tuple(s for s, e in self._entries.items() if e.can_build and e.category != 'builtin_yaml')
        out['builtin'] = tuple(s for s, e in self._entries.items() if e.category == 'builtin_yaml')
        out['all'] = tuple(self._entries.keys())
        return out

    def resolve_slug(self, name: str) -> str:
        tok = slugify_label(name)
        if tok in self._entries:
            return tok
        if tok in self._aliases:
            return self._aliases[tok]
        raise KeyError(
            f'Unknown KB slug {name!r}. Registered slugs: {", ".join(self._entries.keys())}'
        )

    def resolve_slugs(
        self,
        kbs: str | Iterable[str] | None = None,
        *,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
    ) -> list[str]:
        preset_map = self.presets()
        raw_items: list[str] = []
        if isinstance(kbs, str):
            raw_items.extend(x.strip() for x in kbs.split(',') if x.strip())
        elif exists(kbs):
            for item in kbs:
                if isinstance(item, str) and ',' in item:
                    raw_items.extend(x.strip() for x in item.split(',') if x.strip())
                elif item:
                    raw_items.append(str(item))
        for item in include:
            if item:
                raw_items.append(str(item))

        expanded: list[str] = []
        for item in raw_items:
            tok = slugify_label(item)
            if tok in preset_map:
                for ps in preset_map[tok]:
                    if ps in self._entries and ps not in expanded:
                        expanded.append(ps)
            else:
                resolved = self.resolve_slug(item)
                if resolved not in expanded:
                    expanded.append(resolved)

        excl_set: set[str] = set()
        for ex in exclude:
            if not ex:
                continue
            tok = slugify_label(ex)
            if tok in preset_map:
                excl_set.update(preset_map[tok])
            else:
                excl_set.add(self.resolve_slug(ex))

        return [s for s in expanded if s not in excl_set]

    def get(self, slug: str) -> BaseClinicalKB:
        return self._entries[self.resolve_slug(slug)]

    def __contains__(self, slug: str) -> bool:
        tok = slugify_label(slug)
        return tok in self._entries or tok in self._aliases

    def slugs(self, *, category: str | None = None) -> tuple[str, ...]:
        if not exists(category):
            return tuple(self._entries.keys())
        cat = slugify_label(category)
        return tuple(s for s, e in self._entries.items() if slugify_label(e.category) == cat)

    def list(
        self,
        *,
        category: str | None = None,
        tag: str | None = None,
        installed_only: bool = False,
    ) -> list[dict[str, Any]]:
        cat_f = slugify_label(category) if exists(category) else None
        tag_f = slugify_label(tag) if exists(tag) else None
        rows: list[dict[str, Any]] = []
        for entry in self._entries.values():
            if exists(cat_f) and slugify_label(entry.category) != cat_f:
                continue
            if exists(tag_f) and tag_f not in {slugify_label(t) for t in entry.tags}:
                continue
            info = entry.info()
            if installed_only and not info['compiled_exists']:
                continue
            rows.append(info)
        return rows


KB_REGISTRY = KBRegistry()


def _register_default_kbs() -> None:
    """Populate KB_REGISTRY with all 16 compiled public clinical KBs + 7 built-in YAML KBs."""

    def _p(fname: str) -> Path:
        return DEFAULT_KBS_DIR / fname

    # ---- 1. Core Safety KBs (6) ----
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'contraindications',
        name = 'MED-RT + DDInter Contraindications & Major DDIs',
        category = 'safety',
        description = 'VA/NLM MED-RT disease contraindications, MeSH ontology closure, lab thresholds, and DDInter major DDIs.',
        tags = ('safety', 'contraindications', 'ddi', 'medrt', 'ddinter'),
        aliases = ('ci', 'medrt', 'medrt_ci'),
        default_path = _p('contraindications_medrt.json.gz'),
        specs_path = _p('contraindications_mappings.yml'),
        assets = (SHARED_ASSETS['medrt'], SHARED_ASSETS['mesh_trees'], SHARED_ASSETS['ddinter'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.public_kbs', 'load_contraindications_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.public_kbs', 'build_and_save_medrt_kb')(
            out, source_path = a['medrt'], mesh_trees_path = a['mesh_trees'], ddinter_dir = a['ddinter'], ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'ades',
        name = 'OnSIDES FDA SPL Drug-Induced ADEs',
        category = 'safety',
        description = 'Reverse iatrogenic ADE attribution from FDA SPL Boxed Warnings and Warnings & Precautions (OnSIDES).',
        tags = ('safety', 'ade', 'pharmacovigilance', 'onsides'),
        aliases = ('onsides', 'ade'),
        default_path = _p('ades_onsides.json.gz'),
        assets = (SHARED_ASSETS['onsides'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.public_kbs', 'load_ades_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.public_kbs', 'build_and_save_onsides_kb')(
            out, onsides_path = a['onsides'], ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'pharmacogenomics',
        name = 'CPIC Clinical Pharmacogenomics',
        category = 'safety',
        description = 'CPIC Level A/B gene-drug avoid & dose-adjustment guidance across CYP/HLA/TPMT/NUDT15/SLCO1B1.',
        tags = ('safety', 'pgx', 'genetics', 'cpic'),
        aliases = ('pgx', 'cpic'),
        default_path = _p('pharmacogenomics_cpic.json.gz'),
        assets = (SHARED_ASSETS['cpic'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.public_kbs', 'load_pharmacogenomics_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.public_kbs', 'build_and_save_cpic_kb')(
            out, cpic_path = a['cpic'], ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'organ_dosing',
        name = 'FDA Renal & Hepatic Organ Dosing + DILIrank',
        category = 'safety',
        description = 'Renal (eGFR/CrCl/dialysis), hepatic (Child-Pugh), and FDA DILIrank dosing adjustments & vetoes.',
        tags = ('safety', 'renal', 'hepatic', 'dosing', 'dilirank'),
        aliases = ('organ', 'renal_hepatic'),
        default_path = _p('organ_dosing_fda.json.gz'),
        specs_path = _p('organ_dosing_fda_specs.yml'),
        assets = (SHARED_ASSETS['fda_dilirank'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.public_kbs', 'load_organ_dosing_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.public_kbs', 'build_and_save_organ_dosing_kb')(
            out, dilirank_path = a['fda_dilirank'], ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'pk_ddi',
        name = 'FDA CYP PK/PD DDI & Phenoconversion',
        category = 'safety',
        description = 'FDA CYP/transporter perpetrator-victim PK DDIs, PGx phenoconversion, and QTc/serotonin/ACB PD burdens.',
        tags = ('safety', 'pk', 'ddi', 'cyp', 'phenoconversion'),
        aliases = ('pk', 'ddi', 'cyp'),
        default_path = _p('pk_ddi_fda.json.gz'),
        specs_path = _p('pk_pd_burden_specs.yml'),
        assets = (SHARED_ASSETS['fda_cyp'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.pk_ddi_kb', 'load_pk_ddi_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.pk_ddi_kb', 'build_and_save_pk_ddi_kb')(
            out, fda_html_path = a['fda_cyp'], ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'amr',
        name = 'EUCAST Intrinsic Resistance & NCBI AMR Hierarchy',
        category = 'safety',
        description = 'Antimicrobial intrinsic resistance, ESBL/carbapenemase gene hierarchy, and tissue-site inactivation.',
        tags = ('safety', 'amr', 'microbiology', 'antibiotics', 'eucast'),
        aliases = ('antimicrobial_resistance', 'eucast'),
        default_path = _p('amr_eucast_ncbi.json.gz'),
        specs_path = _p('amr_eucast_specs.yml'),
        assets = (SHARED_ASSETS['ncbi_amr'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.amr_kb', 'load_amr_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.amr_kb', 'build_and_save_amr_kb')(
            out, ncbi_hierarchy_path = a['ncbi_amr'], ndc_path = a['openfda_ndc'],
        ),
    ))

    # ---- 2. Diagnostic Public KBs (2) ----
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'rare_dx',
        name = 'Orphadata + HPO + LOINC2HPO Rare Disease Diagnostics',
        category = 'diagnostic',
        description = 'INTERNIST-1 style rare disease diagnostic consultation over Orphadata, HPO, and LOINC2HPO.',
        tags = ('diagnostic', 'rare_disease', 'orphanet', 'hpo'),
        aliases = ('rare', 'orphanet', 'hpo'),
        default_path = _p('rare_dx_orphanet_hpo.json.gz'),
        specs_path = _p('loinc_lab_hpo_specs.yml'),
        assets = (SHARED_ASSETS['orphadata'], SHARED_ASSETS['hpo'], SHARED_ASSETS['loinc2hpo']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.rare_dx_kb', 'load_rare_dx_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.rare_dx_kb', 'build_and_save_rare_dx_kb')(
            out, orphadata_path = a['orphadata'], hpo_json_path = a['hpo'], loinc2hpo_path = a['loinc2hpo'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'neuro',
        name = 'Neurology Semio2Brain Localization & Safety',
        category = 'specialty',
        description = 'Seizure semiology brain localization (Semio2Brain), neuro-emergency diagnostics, and neuro-drug safety.',
        tags = ('specialty', 'neurology', 'epilepsy', 'semio2brain'),
        aliases = ('neurology', 'semio2brain'),
        default_path = _p('neuro_semio2brain.json.gz'),
        assets = (),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.neuro_kb', 'load_neuro_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.neuro_kb', 'build_and_save_neuro_kb')(
            out, cache_dir = cdir / 'neuro', force_download = force,
        ),
    ))

    # ---- 3. Full Specialty Clinical KBs (8) ----
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'peds',
        name = 'Pediatrics Clinical Safety & Phoenix Sepsis',
        category = 'specialty',
        description = 'NICHD/AAP age-band dosing & contraindications, Phoenix pediatric sepsis, and Kawasaki aspirin supersession.',
        tags = ('specialty', 'pediatrics', 'sepsis', 'nichd'),
        aliases = ('pediatrics', 'pediatric'),
        default_path = _p('peds_clinical.json.gz'),
        specs_path = _p('peds_safety_specs.yml'),
        assets = (SHARED_ASSETS['openfda_ndc'],),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.peds_kb', 'load_peds_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.peds_kb', 'build_and_save_peds_kb')(
            out, cache_dir = cdir / 'peds', ndc_zip_path = a['openfda_ndc'], force_download = force,
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'nephro',
        name = 'Nephrology KDIGO AKI/CKD, KFRE, DIRIL & NINJA',
        category = 'specialty',
        description = 'KDIGO 2024 Cr-CysC eGFR, AKI staging, KFRE, NINJA nephrotoxin burden, DIRIL/UniTox kidney culprits, and gout/HTN ladders.',
        tags = ('specialty', 'nephrology', 'aki', 'ckd', 'kdigo', 'diril'),
        aliases = ('nephrology', 'renal'),
        default_path = _p('nephro_clinical.json.gz'),
        specs_path = _p('nephro_specs.yml'),
        assets = (SHARED_ASSETS['openfda_ndc'],),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.nephro_kb', 'load_nephro_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.nephro_kb', 'build_and_save_nephro_kb')(
            out, cache_dir = cdir / 'nephro', ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'pulm',
        name = 'Pulmonology GLI-2022 PFT, Berlin ARDS, CURB-65 & Pneumotox',
        category = 'specialty',
        description = 'GLI-2022 spirometry z-scores, Berlin ARDS, CURB-65, Pneumotox/UniTox ILD culprits, and asthma/COPD therapy.',
        tags = ('specialty', 'pulmonology', 'ards', 'pft', 'ild'),
        aliases = ('pulmonology', 'pulmonary'),
        default_path = _p('pulm_clinical.json.gz'),
        specs_path = _p('pulm_specs.yml'),
        assets = (SHARED_ASSETS['openfda_ndc'],),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.pulm_kb', 'load_pulm_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.pulm_kb', 'build_and_save_pulm_kb')(
            out, cache_dir = cdir / 'pulm', ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'derm',
        name = 'Dermatology SCORTEN, RegiSCAR, ALDEN SCAR & DERMO',
        category = 'specialty',
        description = 'SCORTEN SJS/TEN, RegiSCAR DRESS, ALT-70 cellulitis, ALDEN high-notoriety SCAR culprits, and DERMO ontology.',
        tags = ('specialty', 'dermatology', 'scar', 'sjs_ten', 'dress', 'alden'),
        aliases = ('dermatology',),
        default_path = _p('derm_clinical.json.gz'),
        specs_path = _p('derm_specs.yml'),
        assets = (SHARED_ASSETS['openfda_ndc'],),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.derm_kb', 'load_derm_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.derm_kb', 'build_and_save_derm_kb')(
            out, cache_dir = cdir / 'derm', ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'id',
        name = 'Infectious Diseases Sepsis, HIV OI Prophylaxis & Stewardship',
        category = 'specialty',
        description = 'Sepsis-3 qSOFA, LRINEC NSTI, HIV CD4 OI prophylaxis gaps, IDSA empiric stewardship, and DOID infectious ontology.',
        tags = ('specialty', 'infectious_diseases', 'sepsis', 'hiv', 'stewardship'),
        aliases = ('infectious_diseases', 'idsa'),
        default_path = _p('id_clinical.json.gz'),
        specs_path = _p('id_specs.yml'),
        assets = (SHARED_ASSETS['openfda_ndc'],),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.id_kb', 'load_id_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.id_kb', 'build_and_save_id_kb')(
            out, cache_dir = cdir / 'id', ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'gastro',
        name = 'Gastroenterology & Hepatology MELD 3.0, UGIB, BISAP & DILIrank 2.0',
        category = 'specialty',
        description = 'MELD 3.0, Glasgow-Blatchford, BISAP, Maddrey DF, SAAG, FDA DILIrank 2.0/DILIst/UniTox Liver, Baveno VII, and DOID GI.',
        tags = ('specialty', 'gastroenterology', 'hepatology', 'meld3', 'dili', 'ugib'),
        aliases = ('gi', 'gastroenterology', 'hepatology'),
        default_path = _p('gastro_clinical.json.gz'),
        specs_path = _p('gastro_specs.yml'),
        assets = (SHARED_ASSETS['onsides'], SHARED_ASSETS['fda_dilirank'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.gastro_kb', 'load_gastro_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.gastro_kb', 'build_and_save_gastro_kb')(
            out, dilirank_path = a['fda_dilirank'], onsides_path = a['onsides'], cache_dir = cdir / 'gastro', ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'ophthy',
        name = 'Ophthalmology AAO Glaucoma/HCQ/Keratitis, OTS, AREDS, OCDO & EyeG2P',
        category = 'specialty',
        description = 'AAO HCQ retinal toxicity, OTS, AREDS2, glaucoma/keratitis therapy ladders, DOID/OCDO ontology, and EMBL-EBI EyeG2P.',
        tags = ('specialty', 'ophthalmology', 'glaucoma', 'retina', 'eyeg2p'),
        aliases = ('ophthalmology', 'eye'),
        default_path = _p('ophthy_clinical.json.gz'),
        specs_path = _p('ophthy_specs.yml'),
        assets = (SHARED_ASSETS['onsides'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.ophthy_kb', 'load_ophthy_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.ophthy_kb', 'build_and_save_ophthy_kb')(
            out, onsides_path = a['onsides'], cache_dir = cdir / 'ophthy', ndc_path = a['openfda_ndc'],
        ),
    ))
    KB_REGISTRY.register(FunctionClinicalKB(
        slug = 'head_and_neck',
        name = 'Head & Neck / ENT Audiology, HINTS, STOP-BANG, TI-RADS & UniTox Oto',
        category = 'specialty',
        description = 'WHO PTA, UCI Audiology/Thyroid empirical models, HINTS stroke, STOP-BANG, ACR TI-RADS, Westley Croup, CPIC MT-RNR1, EarG2P, UniTox Oto.',
        tags = ('specialty', 'ent', 'head_and_neck', 'otology', 'thyroid', 'airway'),
        aliases = ('hnc', 'ent', 'otolaryngology'),
        default_path = _p('head_and_neck_clinical.json.gz'),
        specs_path = _p('head_and_neck_specs.yml'),
        assets = (SHARED_ASSETS['onsides'], SHARED_ASSETS['openfda_ndc']),
        load_fn = lambda p: _lazy_call('clinical_calculator_tooluse.head_and_neck_kb', 'load_head_and_neck_kb')(p),
        build_fn = lambda out, a, cdir, force: _lazy_call('clinical_calculator_tooluse.head_and_neck_kb', 'build_and_save_head_and_neck_kb')(
            out, onsides_path = a['onsides'], cache_dir = cdir / 'head_and_neck', ndc_path = a['openfda_ndc'],
        ),
    ))

    # ---- 4. Built-in Curated YAML Clinical KBs (7) ----
    for yslug, yname, ydesc in (
        ('acid_base_aki', 'Acid-Base & AKI Clinical YAML KB', 'Curated acid-base disorders and acute kidney injury reasoning rules.'),
        ('acid_base_renal', 'Acid-Base & Renal Clinical YAML KB', 'Curated renal electrolyte and acid-base consultation bundle.'),
        ('antimicrobial', 'Antimicrobial Empiric Therapy YAML KB', 'MYCIN-inspired empiric antimicrobial consultation and safety rules.'),
        ('antimicrobial_sepsis', 'Antimicrobial & Sepsis YAML KB', 'Sepsis resuscitation and empiric antimicrobial consultation bundle.'),
        ('cardiopulm_vte', 'Cardiopulmonary & VTE YAML KB', 'Pulmonary embolism, DVT, and cardiopulmonary triage rules.'),
        ('hepato_onco_rheum', 'Hepatology, Oncology & Rheumatology YAML KB', 'Cross-discipline hepatology, oncology, and rheumatology consult rules.'),
        ('icu_multiorgan', 'ICU Multi-Organ Critical Care YAML KB', 'Comprehensive multi-organ ICU reactive, diagnostic, and therapy bundle.'),
    ):
        KB_REGISTRY.register(FunctionClinicalKB(
            slug = yslug,
            name = yname,
            category = 'builtin_yaml',
            description = ydesc,
            tags = ('builtin', 'yaml', yslug),
            default_path = _p(f'{yslug}.yml'),
        ))

    # ---- Named Presets ----
    KB_REGISTRY.register_preset('safety', ('contraindications', 'ades', 'pharmacogenomics', 'organ_dosing', 'pk_ddi', 'amr'))
    KB_REGISTRY.register_preset('specialty', ('nephro', 'pulm', 'derm', 'id', 'gastro', 'ophthy', 'head_and_neck'))
    KB_REGISTRY.register_preset('specialty_all', ('neuro', 'peds', 'nephro', 'pulm', 'derm', 'id', 'gastro', 'ophthy', 'head_and_neck'))


_register_default_kbs()


# ---- Public Convenience Functions ----

def register_kb(
    kb_or_cls: BaseClinicalKB | type[BaseClinicalKB] | None = None,
    *,
    slug: str | None = None,
    name: str | None = None,
    category: str = 'custom',
    version: str = '1.0.0',
    description: str = '',
    tags: Sequence[str] = (),
    aliases: Sequence[str] = (),
    default_path: str | Path | None = None,
    specs_path: str | Path | None = None,
    assets: Sequence[SourceAsset] = (),
    load_fn: Callable[[Path | None], dict[str, Any]] | None = None,
    build_fn: Callable[[Path | None, dict[str, Path], Path, bool], dict[str, Any]] | None = None,
    replace: bool = True,
) -> Any:
    """Register a custom KB via `@register_kb` class decorator, `register_kb(instance)`, or inline kwargs."""
    if exists(kb_or_cls):
        if isinstance(kb_or_cls, type) and issubclass(kb_or_cls, BaseClinicalKB):
            KB_REGISTRY.register(kb_or_cls(), replace = replace)
            return kb_or_cls
        if isinstance(kb_or_cls, BaseClinicalKB):
            return KB_REGISTRY.register(kb_or_cls, replace = replace)
        raise TypeError(f'register_kb expects a BaseClinicalKB subclass or instance, got {type(kb_or_cls).__name__}')

    if exists(slug):
        entry = FunctionClinicalKB(
            slug = slug,
            name = name or slug,
            category = category,
            version = version,
            description = description,
            tags = tags,
            aliases = aliases,
            default_path = default_path,
            specs_path = specs_path,
            assets = assets,
            load_fn = load_fn,
            build_fn = build_fn,
        )
        return KB_REGISTRY.register(entry, replace = replace)

    def _decorator(cls: type[BaseClinicalKB]) -> type[BaseClinicalKB]:
        KB_REGISTRY.register(cls(), replace = replace)
        return cls
    return _decorator


def unregister_kb(slug: str) -> bool:
    return KB_REGISTRY.unregister(slug)


def resolve_kb_slug(name: str) -> str:
    return KB_REGISTRY.resolve_slug(name)


def resolve_kb_slugs(
    kbs: str | Iterable[str] | None = 'specialty',
    *,
    include: Iterable[str] = (),
    exclude: Iterable[str] = (),
) -> list[str]:
    return KB_REGISTRY.resolve_slugs(kbs, include = include, exclude = exclude)


def get_kb(slug: str) -> BaseClinicalKB:
    return KB_REGISTRY.get(slug)


def list_kbs(
    *,
    category: str | None = None,
    tag: str | None = None,
    installed_only: bool = False,
) -> list[dict[str, Any]]:
    return KB_REGISTRY.list(category = category, tag = tag, installed_only = installed_only)


def load_kb_by_slug(slug: str, *, path: str | Path | None = None) -> dict[str, Any]:
    return KB_REGISTRY.get(slug).load(path = path)


def load_kbs(
    kbs: str | Iterable[str] = 'specialty',
    *,
    include: Iterable[str] = (),
    exclude: Iterable[str] = (),
    paths: Mapping[str, str | Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load an ordered `{slug: kb_bundle}` dict for any preset, slug list, or include/exclude selection."""
    slugs = resolve_kb_slugs(kbs, include = include, exclude = exclude)
    path_map = {resolve_kb_slug(k): Path(v) for k, v in (paths or {}).items()}
    return {s: load_kb_by_slug(s, path = path_map.get(s)) for s in slugs}


def _kb_summary_counts(kb: Mapping[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(kb.get('reactive'), Mapping):
        r = kb['reactive']
        parts.append(f"{len(r.get('rules') or ())} R-rules")
        if r.get('facts'):
            parts.append(f"{len(r['facts'])} facts")
    if isinstance(kb.get('hypotheses'), Mapping):
        parts.append(f"{len(kb['hypotheses'].get('hypotheses') or ())} hyps")
    if isinstance(kb.get('backward'), Mapping):
        parts.append(f"{len(kb['backward'].get('rules') or ())} B-rules")
    return ', '.join(parts)


def build_kbs(
    kbs: str | Iterable[str] = 'public',
    *,
    exclude: Iterable[str] = (),
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    out_dir: str | Path | None = None,
    force: bool = False,
    skip_existing: bool = False,
    audit: bool = False,
    require_provenance: bool = False,
    verbose: bool = True,
) -> dict[str, Path]:
    """Standardized fetch -> parse -> compile -> save pipeline across any subset of registered KBs."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)
    slugs = resolve_kb_slugs(kbs, exclude = exclude)
    built: dict[str, Path] = {}
    t_total = time.perf_counter()

    for slug in slugs:
        entry = KB_REGISTRY.get(slug)
        if not entry.can_build:
            if verbose:
                print(f'  skip     {slug:<18} (static {entry.category} KB)')
            continue
        default_p = entry.default_path
        if not exists(default_p):
            raise ValueError(f'KB {slug!r} has no default_path and out_dir is not set')
        out_path = (Path(out_dir) / default_p.name) if exists(out_dir) else default_p
        if skip_existing and not force and out_path.exists() and out_path.stat().st_size > 0:
            if verbose:
                print(f'  cached   {slug:<18} -> {out_path.name} ({out_path.stat().st_size // 1024} KB)')
            built[slug] = out_path
            continue

        t0 = time.perf_counter()
        kb = entry.build_and_save(
            out_path = out_path,
            cache_dir = cdir,
            force = force,
            audit = audit,
            require_provenance = require_provenance,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        size_kb = out_path.stat().st_size // 1024 if out_path.exists() else 0
        if verbose:
            print(f'  compiled {slug:<18} -> {out_path.name:<32} {size_kb:>5} KB  ({_kb_summary_counts(kb)})  [{dt_ms:.0f} ms]')
        built[slug] = out_path

    if verbose:
        print(f'Done: {len(built)} KB(s) ready in {(time.perf_counter() - t_total):.1f}s (cache={cdir})')
    return built


def load_kbs_into_db(
    kbs: str | Iterable[str] = 'specialty',
    *,
    backend: Any = 'postgresql',
    include: Iterable[str] = (),
    exclude: Iterable[str] = (),
    paths: Mapping[str, str | Path] | None = None,
    auto_build: bool = False,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_rebuild: bool = False,
) -> tuple[RDBMSCore, list[dict[str, Any]]]:
    """Standardized one-call loader ingesting selected KBs into PostgreSQL/SQLite and registering their slugs."""
    if isinstance(backend, RDBMSCore):
        rdbms = backend
    elif isinstance(backend, RDBMSAdapter):
        rdbms = RDBMSCore(backend)
    else:
        core, _ = resolve_engine_core(backend)
        if not isinstance(core, RDBMSCore):
            raise TypeError(f'load_kbs_into_db requires an RDBMS backend (postgresql/sqlite/RDBMSCore), got {backend!r}')
        rdbms = core

    slugs = resolve_kb_slugs(kbs, include = include, exclude = exclude)
    path_map = {resolve_kb_slug(k): Path(v) for k, v in (paths or {}).items()}
    records = [
        KB_REGISTRY.get(slug).load_into_db(
            rdbms,
            path = path_map.get(slug),
            auto_build = auto_build,
            cache_dir = cache_dir,
            force_rebuild = force_rebuild,
        )
        for slug in slugs
    ]
    return rdbms, records
