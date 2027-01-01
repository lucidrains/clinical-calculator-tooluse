from __future__ import annotations

import argparse
import io
import os
import shlex
import shutil
import sys
from functools import partial
from typing import Any, TextIO

from clinical_calculator_tooluse.clinical_ux import (
    build_clinical_triage,
    diff_clinical_triage,
    format_llm_clinical_brief,
    render_clinical_report,
)
from clinical_calculator_tooluse.expert_clinical import (
    CLINICAL_CALCULATOR_FNS,
    CLINICAL_LABEL_ATTRS,
)
from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine,
    default,
    exists,
    slugify_label,
)
from clinical_calculator_tooluse.kb_registry import list_kbs

try:
    import readline  # noqa: F401
except ImportError:
    pass

# constants

ANSI = {
    'reset': '\033[0m',
    'bold': '\033[1m',
    'dim': '\033[2m',
    'red': '\033[31m',
    'bright_red': '\033[91m',
    'green': '\033[32m',
    'bright_green': '\033[92m',
    'yellow': '\033[33m',
    'bright_yellow': '\033[93m',
    'cyan': '\033[36m',
    'bright_cyan': '\033[96m',
    'white': '\033[97m',
    'bg_red': '\033[41m',
}

BOOL_TRUE = frozenset({'y', 'yes', 'true', '1'})
BOOL_FALSE = frozenset({'n', 'no', 'false', '0'})
UNKNOWN_TOKENS = frozenset({'unknown', 'unk', 'u'})

MODE_LABELS = {
    'mycin': 'MYCIN',
    'internist': 'INTERNIST-1',
    'consult': 'CONSULT',
}

FACT_PREFIX = {
    'drug': 'drug:',
    'home': 'home_med:',
    'cond': 'condition:',
    'allergy': 'allergy:',
    'fact': '',
}

PROFILE_ALIASES = {
    'age': 'age_years',
    'weight': 'weight_kg',
    'height': 'height_cm',
}

USER_ERRORS = (ValueError, KeyError, TypeError, FileNotFoundError, RuntimeError)

HELP_TEXT = """\
  MYCIN         : <answer> [@cf] | unknown | why | how [target] | retract <key>
  INTERNIST-1   : +1 / -1 | +<finding> [@cf] | -<finding> | findings [q] | why [hyp]
  Clinical data : profile age=72 sex=male baseline.serum_creatinine=1.0
                  lab <k> <v> [unit] | lab k1=v1 k2=v2 | calc <name> k=v | calcs [q]
                  drug <x> | home <x> | cond <x> | allergy <x> | fact <k:v>
  Therapy & UX  : therapy [ladder|clear] | report [--bg] [--cite] | diff | brief | trace
  Session & KBs : facts | retract <item> | reset | kb <slug> | kbs | mode <m> | quit"""

# helpers

def style(text: str, *codes: str, color: bool = True) -> str:
    if not color or not codes:
        return text
    prefix = ''.join(ANSI.get(c, '') for c in codes)
    return f"{prefix}{text}{ANSI['reset']}" if prefix else text

def bar(value: float, max_value: float = 100., width: int = 10) -> str:
    frac = max(0., min(1., value / max(max_value, 1e-6)))
    filled = round(frac * width)
    return '█' * filled + '░' * (width - filled)

def parse_scalar(raw: str) -> Any:
    low = raw.strip().lower()
    if low in ('true', 'yes', 'y'):
        return True
    if low in ('false', 'no', 'n'):
        return False
    try:
        return int(raw) if raw.lstrip('+-').isdigit() else float(raw)
    except ValueError:
        return raw

def split_cf(raw: str) -> tuple[str, float]:
    if '@' in raw:
        head, tail = raw.rsplit('@', 1)
        try:
            cf = float(tail.strip())
            if -1. <= cf <= 1.:
                return head.strip(), cf
        except ValueError:
            pass
    return raw.strip(), 1.

def parse_kv(tokens: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for tok in tokens:
        if '=' not in tok:
            raise ValueError(f"Expected key=value, got '{tok}'.")
        k, v = tok.split('=', 1)
        pairs.append((k.strip(), v.strip()))
    return pairs

def clip_join(items: list[str], limit: int = 8) -> str:
    head = ', '.join(items[:limit])
    extra = len(items) - limit
    return f'{head} (+{extra} more)' if extra > 0 else head

def kb_findings(engine: ExpertEngine) -> list[dict[str, Any]]:
    if not exists(engine.hypotheses):
        return []
    raw = engine.hypotheses.kb.get('findings') or ()
    if isinstance(raw, dict):
        return [{**(v if isinstance(v, dict) else {}), 'id': str(k)} for k, v in raw.items()]
    return [dict(item) for item in raw if isinstance(item, dict) and item.get('id')]

def kb_therapy_triggers(engine: ExpertEngine) -> list[str]:
    if not exists(engine.backward):
        return []
    params = [p for p in (engine.backward.kb.get('parameters') or ()) if isinstance(p, dict)]
    if not any(p.get('context') == 'therapy' and p.get('name') == 'regimen' for p in params):
        return []
    return [
        f"patient.{p['name']}" for p in params
        if p.get('context') == 'patient' and p.get('kind') == 'bool' and not p.get('ask_first')
    ]

def parse_mycin_answer(raw: str, question: dict[str, Any]) -> tuple[Any, float, str | None]:
    val_str, cf = split_cf(raw)
    low = val_str.lower()
    key = question['key']
    kind = question.get('kind', 'string')
    valid = list(question.get('valid_values') or ())

    if low in UNKNOWN_TOKENS:
        return None, cf, None

    if kind == 'bool':
        if low in BOOL_TRUE:
            return True, cf, None
        if low in BOOL_FALSE:
            return False, cf, None
        raise ValueError(f"Expected yes/no/unknown for {key}, got '{val_str}'.")

    if kind == 'int':
        return int(float(val_str.split()[0])), cf, None

    if kind == 'float':
        parts = val_str.split()
        return float(parts[0]), cf, (parts[1] if len(parts) > 1 else None)

    if not valid:
        return val_str, cf, None

    if val_str.isdigit() and 1 <= int(val_str) <= len(valid):
        return valid[int(val_str) - 1], cf, None
    if val_str in valid:
        return val_str, cf, None

    matches = [v for v in valid if str(v).lower().startswith(low)]
    if len(matches) == 1:
        return matches[0], cf, None

    raise ValueError(f"Invalid choice '{val_str}'. Valid: {', '.join(map(str, valid))}")

# tui

class ExpertTUI:
    def __init__(
        self,
        kb: str = 'antimicrobial',
        *,
        mode: str = 'auto',
        backend: str = 'nim',
        color: bool | None = None,
        clear_screen: bool | None = None,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ):
        self.backend = backend
        self.in_stream = default(in_stream, sys.stdin)
        self.out_stream = default(out_stream, sys.stdout)

        in_tty = bool(getattr(self.in_stream, 'isatty', lambda: False)())
        out_tty = bool(getattr(self.out_stream, 'isatty', lambda: False)())
        is_tty = in_tty and out_tty

        self.color = default(color, is_tty and not os.environ.get('NO_COLOR'))
        self.clear_screen = default(clear_screen, is_tty)
        self.width = max(76, min(108, shutil.get_terminal_size((96, 24)).columns))

        self.notice = ''
        self.running = True
        self.prev_triage: dict[str, Any] | None = None
        self.curr_triage: dict[str, Any] | None = None
        self.active_therapy_key: str | None = None

        self._commands = {
            'kbs': self._cmd_kbs,
            'kb': self._cmd_kb,
            'mode': self._cmd_mode,
            'enable': partial(self._cmd_toggle_kb, True),
            'disable': partial(self._cmd_toggle_kb, False),
            'reset': self._cmd_reset,
            'why': self._cmd_why,
            'how': self._cmd_how,
            'trace': self._cmd_trace,
            'facts': self._cmd_facts,
            'findings': self._cmd_findings,
            'profile': self._cmd_profile,
            'lab': self._cmd_lab,
            'labs': self._cmd_lab,
            'calcs': self._cmd_calcs,
            'calc': self._cmd_calc,
            'therapy': self._cmd_therapy,
            'report': self._cmd_report,
            'diff': self._cmd_diff,
            'brief': self._cmd_brief,
            'retract': self._cmd_retract,
            **{k: partial(self._cmd_reactive_fact, k) for k in FACT_PREFIX},
        }
        self._reserved = frozenset(self._commands) | {'help', '?', 'quit', 'exit', 'q'}

        self.load_kb(kb, requested_mode = mode)

    def _c(self, text: str, *codes: str) -> str:
        return style(text, *codes, color = self.color)

    def _emit(self, text: str = ''):
        self.out_stream.write(text + '\n')
        self.out_stream.flush()

    # lifecycle

    def load_kb(self, kb_spec: str, *, requested_mode: str = 'auto'):
        slugs = [s.strip() for s in kb_spec.split(',') if s.strip()]
        target: str | list[str] = slugs[0] if len(slugs) == 1 else slugs

        self.engine = ExpertEngine.from_kbs(
            target,
            calculators = CLINICAL_CALCULATOR_FNS,
            label_attrs = CLINICAL_LABEL_ATTRS,
            backend = self.backend,
        )
        self.kb_spec = kb_spec

        if requested_mode != 'auto':
            self.mode = requested_mode
        elif exists(self.engine.backward) and not exists(self.engine.hypotheses):
            self.mode = 'mycin'
        elif exists(self.engine.hypotheses) and not exists(self.engine.backward):
            self.mode = 'internist'
        else:
            self.mode = 'consult'

        self.reset_session()
        self.notice = f'Loaded KB [{kb_spec}] in {self.mode.upper()} mode.'

    def reset_session(self):
        self.prev_triage = None
        self.curr_triage = None
        self.active_therapy_key = None

        self.backward_session = (
            self.engine.backward.start_session()
            if exists(self.engine.backward) else None
        )
        self.session = self.engine.start_session()
        self.last_result = self.session.update()

        if exists(self.engine.reactive):
            self.curr_triage = build_clinical_triage(
                self.last_result,
                title = f'{self.kb_spec.upper()} CONSULT',
            )

    def _sync_update(self, **kwargs: Any) -> dict[str, Any]:
        if exists(self.curr_triage):
            self.prev_triage = self.curr_triage

        self.last_result = self.session.update(**kwargs)

        if self.engine.active_kbs:
            self.last_result['active_kbs'] = list(self.engine.active_kbs)
            self.last_result['disabled_kbs'] = list(self.engine.disabled_kbs)

        if exists(self.engine.reactive):
            title = f'{self.kb_spec.upper()} CONSULT (step {self.session.step_count})'
            self.curr_triage = build_clinical_triage(self.last_result, title = title)

        return self.last_result

    # rendering

    def render_screen(self) -> str:
        w = self.width
        tag = MODE_LABELS.get(self.mode, self.mode.upper())
        header = f' Clinical Expert TUI | KB: {self.kb_spec} | {tag} | {self.backend} '

        lines = [
            self._c('╭' + '─' * (w - 2) + '╮', 'cyan'),
            self._c('│', 'cyan')
            + self._c(header[: w - 2].ljust(w - 2), 'bold', 'bright_cyan')
            + self._c('│', 'cyan'),
            self._c('╰' + '─' * (w - 2) + '╯', 'cyan'),
        ]

        if self.engine.disabled_kbs:
            active_s = ', '.join(self.engine.active_kbs)
            disabled_s = ', '.join(self.engine.disabled_kbs)
            lines.append(self._c(f' Active: {active_s} | Disabled: {disabled_s}', 'dim'))

        lines.extend(self._render_mycin() if self.mode == 'mycin' else self._render_session())

        if self.notice:
            lines.extend(['', self._c(f' >> {self.notice}', 'bright_yellow')])
            self.notice = ''

        return '\n'.join(lines)

    def _render_mycin(self) -> list[str]:
        bs = self.backward_session
        if not exists(bs):
            msg = '  No MYCIN backward rules here. Try `mode internist` or `mode consult`.'
            return [self._c(msg, 'yellow')]

        res = bs.last_result
        lines: list[str] = []

        if bs.facts:
            answered = [f'{k}={v}' for k, v in bs.facts.items()]
            lines.append(self._c(f' Answered ({len(answered)}): ', 'bold') + clip_join(answered))

        goal_findings = res.get('goal_findings') or {}
        if any(goal_findings.values()):
            lines.append(self._c('\n [MYCIN CONCLUSIONS]', 'bold', 'bright_green'))
            for goal, entries in goal_findings.items():
                for entry in entries:
                    cf = float(entry.get('cf', 0.))
                    val = self._c(str(entry.get('value')), 'bold', 'bright_green')
                    lines.append(f"  * {self._c(goal, 'cyan')} = {val} ({bar(cf, 1.)} CF={cf:.2f})")

        q = bs.next_question()
        if exists(q):
            valid = q.get('valid_values') or ()
            kind = q.get('kind', 'string')
            lines.append(self._c('\n [NEXT QUESTION]', 'bold', 'bright_cyan'))
            lines.append(f"  Key   : {self._c(q['key'], 'bold')} ({kind})")
            lines.append(f"  Prompt: {self._c(q.get('question') or q['key'], 'bold', 'white')}")

            if valid:
                opts = '  '.join(f'[{i}] {v}' for i, v in enumerate(valid, 1))
                lines.append('  Valid : ' + self._c(opts, 'cyan'))
            elif kind == 'bool':
                lines.append('  Valid : ' + self._c('yes / no / unknown', 'cyan'))

            hint = "  Hint  : answer (or index / 'unknown' / 'val @0.8'), 'why', 'how', 'retract'"
            lines.append(self._c(hint, 'dim'))
        else:
            status = res.get('status', 'concluded').upper()
            tone = 'bright_green' if status == 'CONCLUDED' else 'yellow'
            fired = res.get('rules_fired', 0)
            lines.append(self._c(f'\n [{status}] Consultation complete (rules fired: {fired}).', 'bold', tone))
            lines.append(self._c("  Hint  : 'how [target]' | 'retract <key>' | 'reset' | 'kb <slug>'", 'dim'))

        alerts = (self.last_result.get('reactive') or {}).get('alerts') or ()
        if alerts:
            lines.append(self._c(f"\n [REACTIVE ALERTS] {', '.join(alerts)}", 'bold', 'bright_red'))

        return lines

    def _render_patient_strip(self) -> list[str]:
        s = self.session
        bits: list[str] = []

        if s.patient_profile:
            parts = [f'{k}={v}' for k, v in s.patient_profile.items() if k != 'baselines']
            baselines = s.patient_profile.get('baselines') or {}
            parts.extend(f'base.{k}={v}' for k, v in baselines.items())
            bits.append('Profile: ' + ', '.join(parts))

        if s.measurements:
            bits.append('Labs: ' + clip_join([f'{k}={v:g}' for k, v in s.measurements.items()]))

        if s.present or s.absent:
            findings = [*(f'+{x}' for x in s.present[:6]), *(f'-{x}' for x in s.absent[:4])]
            bits.append('Findings: ' + ', '.join(findings))

        if s.reactive_facts:
            bits.append('Facts/Meds: ' + clip_join(list(s.reactive_facts.keys())))

        if s.calculators:
            calcs = self.last_result.get('calculators') or {}
            items = [
                f"{k}={calcs[k]['score']:g}" if (k in calcs and 'score' in calcs[k]) else k
                for k in s.calculators
            ]
            bits.append('Calcs: ' + ', '.join(items))

        return [self._c(f' {b}', 'dim') for b in bits] or [self._c(' Patient state empty.', 'dim')]

    def _render_session(self) -> list[str]:
        lines = self._render_patient_strip()
        is_consult = self.mode == 'consult'

        # triage summary (consult mode)
        triage = self.curr_triage if is_consult else None
        if exists(triage):
            m = triage['metrics']
            status = triage['overall_status']
            badge = (
                ('bold', 'white', 'bg_red') if status.startswith('CRITICAL') else
                ('bold', 'yellow') if status == 'ACTION_REQUIRED' else
                ('bold', 'bright_green')
            )
            urgent = m['emergent_count'] - m['stat_count']
            lines.append(
                f"\n {self._c('TRIAGE:', 'bold', 'bright_cyan')} {self._c(f' {status} ', *badge)}  "
                f"vetoes={m['vetoed_drugs']} | STAT={m['stat_count']} URGENT={urgent} | "
                f"cautions/gaps={m['cautions_and_gaps']} | raw_alerts={m['raw_alerts']}"
            )
            if triage['scores']:
                sc = [f"{s['label']}={s['value']:g} {s['unit']}[{s['severity']}]" for s in triage['scores'][:4]]
                lines.append('  Scores : ' + ' | '.join(sc))
            for card in triage['hard_vetoes'][:4]:
                why = '; '.join(r['hazard'] for r in card['reasons'])
                msg = f"  [{card['action']}] {card['drug_label'].upper()}: {why}"
                lines.append(self._c(msg, 'bold', 'bright_red'))
            for alert in triage['emergent_alerts'][:3]:
                msg = f"  [{alert['priority']}] [{alert['specialty']}] {alert['summary']}"
                lines.append(self._c(msg, 'bright_yellow'))

        # internist-1 differential
        hyp = self.last_result.get('hypotheses')
        if isinstance(hyp, dict):
            concluded = hyp.get('concluded_hypotheses') or ()
            active = hyp.get('active_hypotheses') or ()
            diag = {d['hypothesis_id']: d for d in (hyp.get('conclusion_diagnostics') or ())}

            if concluded:
                lines.append(self._c('\n [CONCLUDED DIAGNOSES]', 'bold', 'bright_green'))
                for h in concluded:
                    crit = self._c('[CRITICAL] ', 'bold', 'bright_red') if h.get('critical') else ''
                    name = self._c(h['name'], 'bold', 'bright_green')
                    lines.append(f"  * {crit}{name} ({h['hypothesis_id']})  score={h['total_score']:.1f}")

            if active and (not is_consult or not concluded):
                qmode = hyp.get('questioning_mode', 'NONE')
                lines.append(self._c(f'\n [DIFFERENTIAL — mode: {qmode}]', 'bold', 'bright_cyan'))
                limit = 3 if is_consult else 6
                top_sc = max(max(float(h['total_score']), 50.) for h in active[:limit])
                for h in active[:limit]:
                    sc = float(h['total_score'])
                    need = (diag.get(h['hypothesis_id']) or {}).get('margin_shortfall', 0)
                    gap = f'need +{need:.0f}' if need > 0 else 'ready'
                    crit = self._c('!', 'bold', 'bright_red') if h.get('critical') else ' '
                    lines.append(
                        f"  {crit} {h['name']:<38} {bar(max(sc, 0.), top_sc)} "
                        f"{sc:5.1f} (pos={h['positive_score']:.0f} neg={h['negative_score']:.0f}, {gap})"
                    )

            nqs = hyp.get('next_questions') or ()
            if nqs:
                q_limit = 3 if is_consult else 5
                lines.append(self._c('\n [NEXT BEST QUESTIONS — answer with +1 / -1]', 'bold', 'bright_yellow'))
                for i, q in enumerate(nqs[:q_limit], 1):
                    tgts = ', '.join((q.get('target_hypotheses') or ())[:2])
                    lines.append(
                        f"  [{i}] {q['name']} ({q['finding_id']})  "
                        f"cost={q['cost']} util={q['utility']:.1f} -> {tgts}"
                    )
            elif not is_consult and not concluded and not self.session.present:
                lines.append(self._c('\n [START CONSULT — enter a finding with +<id>]', 'bold', 'bright_yellow'))
                for f in [x for x in kb_findings(self.engine) if not x.get('derived_only')][:8]:
                    lines.append(f"  * {f['id']:<32} {f.get('name', '')}")

            recs = hyp.get('recommended_measurements') or ()
            if recs and not is_consult:
                rec_s = ', '.join(f"{r['measurement_id']} (u={r['utility']:.0f})" for r in recs[:4])
                lines.append(self._c('\n [RECOMMENDED LABS/CALCS] ', 'bold', 'cyan') + rec_s)
        elif not is_consult:
            msg = '  No INTERNIST-1 hypothesis model here. Try `mode mycin` or `mode consult`.'
            lines.append(self._c(msg, 'yellow'))

        # reactive management actions (internist mode)
        if not is_consult:
            reac = self.last_result.get('reactive') or {}
            alerts = reac.get('alerts') or ()
            mgmt = [f for f in (reac.get('facts') or ()) if f.startswith(('anticoag:', 'mgmt:'))]
            if alerts or mgmt:
                lines.append(self._c('\n [SAFETY & MANAGEMENT]', 'bold', 'bright_red' if alerts else 'green'))
                if alerts:
                    lines.append(f"  Alerts : {', '.join(alerts)}")
                if mgmt:
                    lines.append(f"  Actions: {', '.join(mgmt)}")

        # mycin closed-loop safety backtrack
        sb = self.last_result.get('safety_backtrack')
        triggers = kb_therapy_triggers(self.engine)
        if isinstance(sb, dict):
            vetoed = ', '.join(v['regimen'] for v in (sb.get('vetoed_candidates') or ())) or 'none'
            sel = sb.get('selected_regimen')
            sel_color = 'bright_green' if exists(sel) else 'bright_red'
            sel_s = self._c(sel or 'DEADLOCK (all candidates vetoed)', 'bold', sel_color)
            header = self._c('\n [MYCIN SAFETY BACKTRACK] ', 'bold', 'bright_green')
            lines.append(f'{header}vetoed=[{vetoed}] => {sel_s}')
        elif is_consult and triggers:
            ladders = ', '.join(k.split('.', 1)[1] for k in triggers[:5])
            lines.append(self._c('\n [MYCIN THERAPY LADDERS] ', 'dim') + f'run `therapy <name>`: {ladders}')

        hint = (
            '  Hint: profile | lab | drug | home | +1/-1 | therapy | report | diff | retract | help'
            if is_consult else
            '  Hint: +1 / -1 | +<finding> | lab k=v | calc <name> k=v | why [hyp] | retract | help'
        )
        lines.append(self._c(hint, 'dim'))
        return lines

    # commands

    def handle_line(self, raw_line: str) -> str | None:
        line = raw_line.strip()
        if not line or line.startswith('#'):
            return None

        try:
            tokens = shlex.split(line)
        except ValueError as err:
            self.notice = f'Parse error: {err}'
            return None

        cmd, args = tokens[0].lower(), tokens[1:]

        if cmd in ('quit', 'exit', 'q'):
            self.running = False
            return 'Exiting Clinical Expert TUI.'

        if cmd in ('help', '?'):
            return self._c('Commands:\n', 'bold', 'bright_cyan') + HELP_TEXT

        if self.mode == 'mycin' and cmd not in self._reserved and not cmd.startswith(('+', '-')):
            return self._cmd_mycin_answer(line)

        if cmd.startswith(('+', '-')) and len(cmd) > 1:
            return self._cmd_finding_toggle(cmd[0] == '+', [cmd[1:], *args])
        if cmd in ('+', '-'):
            return self._cmd_finding_toggle(cmd == '+', args)
        if cmd.isdigit() and args and args[0].lower() in ('y', 'yes', 'n', 'no', '+', '-'):
            return self._cmd_finding_toggle(args[0].lower() in ('y', 'yes', '+'), [cmd, *args[1:]])
        if cmd in ('y', 'yes', 'n', 'no') and args and args[0].isdigit():
            return self._cmd_finding_toggle(cmd in ('y', 'yes'), args)

        handler = self._commands.get(cmd)
        if not exists(handler):
            self.notice = f"Unknown command '{cmd}'. Type 'help' for commands."
            return None

        try:
            return handler(args)
        except USER_ERRORS as err:
            self.notice = f'Error: {err}'
            return None

    def _cmd_mycin_answer(self, raw: str) -> None:
        bs = self.backward_session
        if not exists(bs):
            self.notice = 'No active MYCIN backward session.'
            return

        q = bs.next_question()
        if not exists(q):
            self.notice = "Consultation finished. Type 'how', 'retract <key>', or 'reset'."
            return

        try:
            val, cf, unit = parse_mycin_answer(raw, q)
        except ValueError as err:
            self.notice = str(err)
            return

        key = q['key']
        bs.answer(key, val, cf = cf, unit = unit)
        if exists(self.engine.reactive) and exists(val):
            self._sync_update(backward_facts = {key: val})

        cf_s = f' (CF={cf:.2f})' if (exists(val) and cf != 1.) else ''
        self.notice = f"Answered {key} = {val if exists(val) else 'unknown'}{cf_s}"

    def _cmd_finding_toggle(self, is_present: bool, args: list[str]) -> None:
        if not args:
            self.notice = 'Usage: +<finding_id|number> [@cf]  or  -<finding_id|number>'
            return

        all_ids = [f['id'] for f in kb_findings(self.engine)]
        nqs = (self.last_result.get('hypotheses') or {}).get('next_questions') or []
        present, absent, cfs = [], [], {}

        for tok in args:
            base, cf = split_cf(tok)
            if base.isdigit():
                idx = int(base)
                fid = str(nqs[idx - 1]['finding_id']) if 1 <= idx <= len(nqs) else None
            elif base in all_ids:
                fid = base
            else:
                slug = slugify_label(base)
                hits = [x for x in all_ids if slug in x]
                fid = slug if slug in all_ids else (hits[0] if len(hits) == 1 else slug)

            if not exists(fid):
                self.notice = f"No matching question/finding for '{tok}'."
                return

            if is_present:
                present.append(fid)
                if cf != 1.:
                    cfs[fid] = cf
            else:
                absent.append(fid)

        self._sync_update(present = present, absent = absent, present_cfs = cfs or None)
        sign = '+' if is_present else '-'
        self.notice = 'Recorded ' + ', '.join(f'{sign}{x}' for x in (present or absent))

    def _cmd_kbs(self, args: list[str]) -> str:
        cat = args[0].lower() if args else None
        rows = [f"{'SLUG':<22} {'CATEGORY':<13} {'READY':<6} DESCRIPTION", '-' * min(self.width, 92)]
        for info in list_kbs(category = cat):
            ready = 'yes' if info['compiled_exists'] else 'no'
            desc = str(info.get('description') or info.get('name') or '')[:46]
            rows.append(f"{info['slug']:<22} {info['category']:<13} {ready:<6} {desc}")
        return '\n'.join(rows)

    def _cmd_kb(self, args: list[str]) -> None:
        if not args:
            self.notice = f'Current KB: {self.kb_spec} (usage: kb <slug[,slug2]>)'
            return
        self.load_kb(','.join(args))

    def _cmd_mode(self, args: list[str]) -> None:
        if args and args[0].lower() in MODE_LABELS:
            self.mode = args[0].lower()
            self.notice = f'Switched to {self.mode.upper()} mode.'
            return
        self.notice = f'Current mode: {self.mode} (valid: mycin | internist | consult)'

    def _cmd_reset(self, _args: list[str]) -> None:
        self.reset_session()
        self.notice = 'Session reset.'

    def _cmd_why(self, args: list[str]) -> str:
        if self.mode == 'mycin' and exists(self.backward_session):
            return self.backward_session.explain_why()
        if not exists(self.engine.hypotheses):
            return 'No hypothesis model loaded.'

        hyp = self.last_result.get('hypotheses') or {}
        if args:
            hid = args[0]
        else:
            cands = hyp.get('active_hypotheses') or hyp.get('concluded_hypotheses') or ()
            if not cands:
                return 'No active hypotheses yet. Add findings first.'
            hid = cands[0]['hypothesis_id']

        chain = self.engine.hypotheses.backward_chain(
            hid,
            present = self.session.present,
            absent = self.session.absent,
            present_cfs = self.session.present_cfs,
            measurements = self.session.measurements,
        )
        return self.engine.hypotheses.explain_backward_chain(chain)

    def _cmd_how(self, args: list[str]) -> str:
        if self.mode == 'mycin' and exists(self.backward_session):
            return self.backward_session.explain_how(args[0] if args else None)
        return str(self.session.explain_trace(self.last_result))

    def _cmd_trace(self, _args: list[str]) -> str:
        return str(self.session.explain_trace(self.last_result))

    def _cmd_report(self, args: list[str]) -> str:
        if not exists(self.curr_triage):
            return 'Full 4-tier triage report requires a KB with reactive rules.'
        return render_clinical_report(
            self.curr_triage,
            color = self.color,
            width = self.width,
            show_background_suspects = '--bg' in args,
            show_citations = '--cite' in args,
        )

    def _cmd_diff(self, _args: list[str]) -> str:
        if not exists(self.prev_triage) or not exists(self.curr_triage):
            return 'No previous triage snapshot to diff against yet.'
        return diff_clinical_triage(self.prev_triage, self.curr_triage, color = self.color)

    def _cmd_brief(self, _args: list[str]) -> str:
        if not exists(self.curr_triage):
            return 'LLM brief requires a KB with reactive rules.'
        return format_llm_clinical_brief(self.curr_triage)

    def _cmd_facts(self, _args: list[str]) -> str:
        if self.mode == 'mycin' and exists(self.backward_session):
            items = sorted(self.backward_session.facts.items())
            return '\n'.join(f'  {k} = {v}' for k, v in items) or 'No MYCIN facts yet.'
        s = self.session
        return '\n'.join((
            f'Profile: {s.patient_profile}',
            f'Present: {s.present}',
            f'Absent : {s.absent}',
            f'Labs   : {s.measurements}',
            f'Facts  : {sorted(s.reactive_facts.keys())}',
            f'Calcs  : {s.calculators}',
        ))

    def _cmd_findings(self, args: list[str]) -> str:
        query = ' '.join(args).lower().strip()
        items = [
            f for f in kb_findings(self.engine)
            if not query or query in f['id'].lower() or query in str(f.get('name', '')).lower()
        ]
        if not items:
            return 'No matching INTERNIST-1 findings.'
        lines = [
            f"  {f['id']:<34} {f.get('name', '')}{' [derived]' if f.get('derived_only') else ''}"
            for f in items[:30]
        ]
        if len(items) > 30:
            lines.append(f'  ... (+{len(items) - 30} more; pass a search filter)')
        return '\n'.join(lines)

    def _cmd_profile(self, args: list[str]) -> str | None:
        if not args:
            return f'Current profile: {self.session.patient_profile}'

        profile: dict[str, Any] = {}
        baselines: dict[str, float] = {}
        comorbs = list((self.session.patient_profile or {}).get('comorbidities') or ())

        for k, v in parse_kv(args):
            if k.startswith(('baseline.', 'base.')):
                baselines[k.split('.', 1)[1]] = float(v)
            elif k in ('comorbidity', 'comorbidities'):
                comorbs.extend(slugify_label(x) for x in v.split(',') if x.strip())
            else:
                profile[PROFILE_ALIASES.get(k, k)] = parse_scalar(v)

        if baselines:
            profile['baselines'] = baselines
        if comorbs:
            profile['comorbidities'] = list(dict.fromkeys(comorbs))

        self._sync_update(patient_profile = profile)
        self.notice = f'Updated profile: {profile}'
        return None

    def _cmd_lab(self, args: list[str]) -> str | None:
        if not args:
            return f'Current labs: {self.session.measurements}'

        meas: dict[str, float] = {}
        units: dict[str, str] = {}

        if all('=' in a for a in args):
            for k, v in parse_kv(args):
                meas[k] = float(v)
        elif len(args) in (2, 3) and '=' not in args[0]:
            meas[args[0]] = float(args[1])
            if len(args) == 3:
                units[args[0]] = args[2]
        else:
            self.notice = 'Usage: lab <name> <val> [unit]  OR  lab k1=v1 k2=v2 ...'
            return None

        self._sync_update(measurements = meas, measurement_units = units or None)
        self.notice = f'Recorded lab(s): {meas}'
        return None

    def _cmd_reactive_fact(self, cmd: str, args: list[str]) -> None:
        if not args:
            self.notice = f'Usage: {cmd} <name> [name2 ...]'
            return
        prefix = FACT_PREFIX[cmd]
        facts = [t if (not prefix or ':' in t) else f'{prefix}{slugify_label(t)}' for t in args]
        self._sync_update(reactive_facts = facts)
        self.notice = f"Added {', '.join(facts)}"

    def _cmd_calcs(self, args: list[str]) -> str:
        query = ' '.join(args).lower().strip()
        names = sorted(k for k in CLINICAL_CALCULATOR_FNS if not query or query in k.lower())
        return f'Clinical calculators ({len(names)}):\n  ' + ', '.join(names)

    def _cmd_calc(self, args: list[str]) -> str | None:
        if not args:
            return self._cmd_calcs([])

        name = args[0]
        if name not in CLINICAL_CALCULATOR_FNS:
            matches = [k for k in CLINICAL_CALCULATOR_FNS if name.lower() in k.lower()]
            hint = f" Did you mean: {', '.join(matches[:5])}?" if matches else ''
            self.notice = f"Unknown calculator '{name}'.{hint}"
            return None

        kwargs = {k: parse_scalar(v) for k, v in parse_kv(args[1:])}
        res = self._sync_update(calculators = {name: kwargs})
        out = (res.get('calculators') or {}).get(name, {})
        extras = ', '.join(f'{k}={v}' for k, v in out.items() if k != 'score' and v not in (None, ''))
        self.notice = f"Calculator {name}: score={out.get('score')}" + (f' ({extras})' if extras else '')
        return None

    def _cmd_therapy(self, args: list[str]) -> str | None:
        triggers = kb_therapy_triggers(self.engine)
        if not args:
            if not triggers:
                return 'No MYCIN therapy.regimen ladders in this KB.'
            return 'Available MYCIN therapy ladders:\n' + '\n'.join(
                f"  * {k.split('.', 1)[1]} ({k})" for k in triggers
            )

        if args[0].lower() in ('clear', 'none', 'off'):
            retract = [self.active_therapy_key] if exists(self.active_therapy_key) else []
            self.active_therapy_key = None
            self._sync_update(retract_backward_facts = retract, backward_goals = ())
            self.notice = 'Cleared active therapy goal.'
            return None

        key = args[0] if '.' in args[0] else f'patient.{slugify_label(args[0])}'
        prev_key = self.active_therapy_key
        retract = [prev_key] if (exists(prev_key) and prev_key != key) else []
        self.active_therapy_key = key

        res = self._sync_update(
            retract_backward_facts = retract,
            backward_facts = {key: True},
            backward_goals = ('therapy.regimen',),
        )
        sb = res.get('safety_backtrack')
        if isinstance(sb, dict):
            vetoed = [v['regimen'] for v in (sb.get('vetoed_candidates') or ())]
            self.notice = f"Therapy ({key}): vetoed={vetoed} => selected={sb.get('selected_regimen')}"
        else:
            self.notice = f'Evaluated therapy trigger {key}.'
        return None

    def _cmd_retract(self, args: list[str]) -> None:
        if not args:
            self.notice = 'Usage: retract <key|finding|drug:x|home_med:x|lab:x>'
            return

        if self.mode == 'mycin' and exists(self.backward_session):
            for key in args:
                self.backward_session.retract_fact(key)
            self.notice = f"Retracted MYCIN fact(s): {', '.join(args)}"
            return

        rf_ret, meas_ret, find_ret, bf_ret = [], [], [], []
        s = self.session
        for item in args:
            if item.startswith('lab:'):
                meas_ret.append(item.split(':', 1)[1])
            elif item in s.measurements:
                meas_ret.append(item)
            elif item in s.present or item in s.absent:
                find_ret.append(item)
            elif item in s.reactive_facts:
                rf_ret.append(item)
            elif item in s.backward_facts:
                bf_ret.append(item)
            else:
                slug = slugify_label(item)
                matched = [k for k in s.reactive_facts if k.endswith(f':{slug}')]
                if matched:
                    rf_ret.extend(matched)
                else:
                    find_ret.append(item)

        self._sync_update(
            retract_reactive_facts = rf_ret,
            retract_measurements = meas_ret,
            retract_findings = find_ret,
            retract_backward_facts = bf_ret,
        )
        self.notice = f"Retracted {', '.join(args)}"

    def _cmd_toggle_kb(self, enable: bool, args: list[str]) -> None:
        if not args:
            self.notice = f"Usage: {'enable' if enable else 'disable'} <kb_slug>"
            return

        prev = self.session
        if enable:
            self.engine.enable_kb(*args)
        else:
            self.engine.disable_kb(*args)

        self.session = self.engine.start_session(
            patient_profile = prev.patient_profile,
            backward_goals = prev.backward_goals or None,
            measurement_units = prev.measurement_units or None,
        )
        self._sync_update(
            present = list(prev.present),
            absent = list(prev.absent),
            present_cfs = dict(prev.present_cfs) or None,
            measurements = dict(prev.measurements) or None,
            reactive_facts = list(prev.reactive_facts.keys()) or None,
            backward_facts = dict(prev.backward_facts) or None,
            calculators = dict(prev.calculators) or None,
        )
        self.notice = f"{'Enabled' if enable else 'Disabled'} KB(s): {', '.join(args)}"

    # interactive loop

    def run_commands(self, commands: list[str], *, echo: bool = True) -> str:
        orig_out = self.out_stream
        capture = io.StringIO()
        self.out_stream = capture

        try:
            self._emit(self.render_screen())
            for raw in commands:
                if not self.running:
                    break
                if echo:
                    self._emit(f'\n> {raw}')
                out = self.handle_line(raw)
                if exists(out):
                    self._emit(out)
                elif self.running:
                    self._emit(self.render_screen())
        finally:
            self.out_stream = orig_out

        return capture.getvalue()

    def _read_line(self, prompt: str, *, use_input: bool) -> str | None:
        if use_input:
            return input(prompt)
        self.out_stream.write(prompt)
        self.out_stream.flush()
        line = self.in_stream.readline()
        if line == '':
            return None
        self._emit(line.rstrip('\n'))
        return line

    def loop(self):
        use_input = (
            self.in_stream is sys.stdin
            and self.out_stream is sys.stdout
            and bool(getattr(sys.stdin, 'isatty', lambda: False)())
        )
        need_render = True

        while self.running:
            if need_render:
                if self.clear_screen:
                    self.out_stream.write('\033[2J\033[H')
                self._emit(self.render_screen())

            prompt = self._c(f'\n[{self.kb_spec}:{self.mode}]> ', 'bold', 'bright_cyan')
            try:
                line = self._read_line(prompt, use_input = use_input)
            except (KeyboardInterrupt, EOFError):
                self._emit('\nExiting Clinical Expert TUI.')
                break

            if not exists(line):
                break

            out = self.handle_line(line)
            if not exists(out):
                need_render = True
                continue

            self._emit('\n' + out)
            if not (self.clear_screen and self.running):
                need_render = False
                continue

            try:
                pause = self._c('\n[Enter to continue]', 'dim')
                if use_input:
                    input(pause)
                else:
                    self.in_stream.readline()
            except (KeyboardInterrupt, EOFError):
                break

            need_render = True

# cli

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description = 'Minimal TUI for the Clinical Expert System')
    parser.add_argument('kb', nargs = '?', default = 'antimicrobial', help = 'KB slug(s) or preset')
    parser.add_argument('--mode', default = 'auto', choices = ['auto', 'mycin', 'internist', 'consult'])
    parser.add_argument('--backend', default = 'nim', choices = ['nim', 'postgresql'])
    parser.add_argument('--no-color', action = 'store_true')
    parser.add_argument('--color', action = 'store_true')
    parser.add_argument('--no-clear', action = 'store_true')
    args = parser.parse_args(argv)

    color = False if args.no_color else (True if args.color else None)
    clear_screen = False if args.no_clear else None

    ExpertTUI(
        args.kb,
        mode = args.mode,
        backend = args.backend,
        color = color,
        clear_screen = clear_screen,
    ).loop()

if __name__ == '__main__':
    main()
