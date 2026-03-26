#!/usr/bin/env python3
"""
siril_log_parser.py

First-pass parser for Siril GUI log files.

What it does:
- splits the log into "runs" starting at "Starting script ..."
- counts important warnings/errors
- summarizes registration outcomes
- lists skipped images
- counts zero-FWHM / nan-roundness frames
- shows command frequencies
- can filter to one script name if desired

Usage examples:
    python3 siril_log_parser.py /path/to/2026-03-26T16.12.09.log
    python3 siril_log_parser.py /path/to/log --script bdm-min.ssf
    python3 siril_log_parser.py /path/to/log --json

This is intentionally parser-only for now. It does not try to launch Siril.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any


RE_SCRIPT_START = re.compile(r'^\d{2}:\d{2}:\d{2}:\s+Starting script (.+)$')
RE_CMD = re.compile(r'^\d{2}:\d{2}:\d{2}:\s+Running command: (.+)$')
RE_CAPPED = re.compile(r'The number of stars has capped, readapting threshold and filtering')
RE_SKIP = re.compile(r'Cannot perform star matching: try #\d+\. Image (\d+) skipped')
RE_ZERO_FWHM = re.compile(r'FWHM:\s+0\.00 px')
RE_NAN_ROUND = re.compile(r'roundness:\s+nan')
RE_REG_TOTAL = re.compile(r'Total:\s+(\d+)\s+failed,\s+(\d+)\s+registered\.')
RE_REG_DONE = re.compile(r'Registration finished\.')
RE_NOT_FOUND = re.compile(r'not found\.\[any_allowed_extension\]')
RE_ERROR = re.compile(r'Error code:\s+(\d+)\s+-\s+(.+)$')
RE_FWHM_VAL = re.compile(r'FWHM:\s+([0-9]+(?:\.[0-9]+)?) px')
RE_MATCH = re.compile(r'Matching stars in image (\d+): done')
RE_FINDSTAR = re.compile(r'Found\s+(\d+)\s+(Gaussian|Moffat) profile stars in image, channel #0 \(FWHM ([0-9.]+)\)')
RE_SEQ_PROC_OK = re.compile(r'Sequence processing succeeded\.')
RE_SEQ_PROC_FAIL = re.compile(r'Sequence processing failed\.')
RE_STACK_SEQ = re.compile(r'Stacking sequence\s+(.+)$')


@dataclass
class RunSummary:
    script_path: str
    script_name: str
    start_line: int
    commands: Counter = field(default_factory=Counter)
    capped_events: int = 0
    skipped_images: list[int] = field(default_factory=list)
    zero_fwhm_count: int = 0
    nan_roundness_count: int = 0
    positive_registration_fwhm: list[float] = field(default_factory=list)
    match_images: list[int] = field(default_factory=list)
    findstar_counts: list[int] = field(default_factory=list)
    findstar_fwhm: list[float] = field(default_factory=list)
    findstar_profiles: Counter = field(default_factory=Counter)
    registration_totals: list[dict[str, int]] = field(default_factory=list)
    registration_finished: int = 0
    file_not_found: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    sequence_processing_succeeded: int = 0
    sequence_processing_failed: int = 0
    stacked_sequences: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["commands"] = dict(self.commands)
        d["findstar_profiles"] = dict(self.findstar_profiles)
        d["skipped_images"] = sorted(set(self.skipped_images))
        if self.positive_registration_fwhm:
            vals = self.positive_registration_fwhm
            d["registration_fwhm_stats"] = {
                "count": len(vals),
                "min": min(vals),
                "max": max(vals),
                "mean": round(sum(vals) / len(vals), 3),
            }
        else:
            d["registration_fwhm_stats"] = {"count": 0}
        if self.findstar_counts:
            counts = self.findstar_counts
            fwhm = self.findstar_fwhm
            d["findstar_stats"] = {
                "samples": len(counts),
                "min_star_count": min(counts),
                "max_star_count": max(counts),
                "mean_star_count": round(sum(counts) / len(counts), 1),
                "min_findstar_fwhm": min(fwhm),
                "max_findstar_fwhm": max(fwhm),
                "mean_findstar_fwhm": round(sum(fwhm) / len(fwhm), 3),
            }
        else:
            d["findstar_stats"] = {"samples": 0}
        return d


def parse_log(path: Path, script_filter: str | None = None) -> list[RunSummary]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    runs: list[RunSummary] = []
    current: RunSummary | None = None

    def push_current() -> None:
        nonlocal current
        if current is None:
            return
        if script_filter is None or current.script_name == script_filter:
            runs.append(current)
        current = None

    for i, line in enumerate(lines, start=1):
        m = RE_SCRIPT_START.search(line)
        if m:
            push_current()
            script_path = m.group(1).strip()
            current = RunSummary(
                script_path=script_path,
                script_name=Path(script_path).name,
                start_line=i,
            )
            continue

        if current is None:
            continue

        if (m := RE_CMD.search(line)):
            current.commands[m.group(1).strip()] += 1

        if RE_CAPPED.search(line):
            current.capped_events += 1

        if (m := RE_SKIP.search(line)):
            current.skipped_images.append(int(m.group(1)))

        if RE_ZERO_FWHM.search(line):
            current.zero_fwhm_count += 1

        if RE_NAN_ROUND.search(line):
            current.nan_roundness_count += 1

        if (m := RE_REG_TOTAL.search(line)):
            current.registration_totals.append({
                "failed": int(m.group(1)),
                "registered": int(m.group(2)),
            })

        if RE_REG_DONE.search(line):
            current.registration_finished += 1

        if RE_NOT_FOUND.search(line):
            current.file_not_found.append(line.strip())

        if (m := RE_ERROR.search(line)):
            current.errors.append({"code": int(m.group(1)), "message": m.group(2).strip(), "line": i})

        if (m := RE_FWHM_VAL.search(line)):
            val = float(m.group(1))
            if val > 0:
                current.positive_registration_fwhm.append(val)

        if (m := RE_MATCH.search(line)):
            current.match_images.append(int(m.group(1)))

        if (m := RE_FINDSTAR.search(line)):
            current.findstar_counts.append(int(m.group(1)))
            current.findstar_profiles[m.group(2)] += 1
            current.findstar_fwhm.append(float(m.group(3)))

        if RE_SEQ_PROC_OK.search(line):
            current.sequence_processing_succeeded += 1

        if RE_SEQ_PROC_FAIL.search(line):
            current.sequence_processing_failed += 1

        if (m := RE_STACK_SEQ.search(line)):
            current.stacked_sequences.append(m.group(1).strip())

    push_current()
    return runs


def render_text(runs: list[RunSummary]) -> str:
    out: list[str] = []
    if not runs:
        return "No matching script runs found."

    for idx, run in enumerate(runs, start=1):
        d = run.to_dict()
        out.append(f"Run {idx}: {run.script_name}")
        out.append(f"  script path: {run.script_path}")
        out.append(f"  start line: {run.start_line}")
        if run.commands:
            cmd_str = ", ".join(f"{k}={v}" for k, v in run.commands.most_common())
            out.append(f"  commands: {cmd_str}")
        if run.stacked_sequences:
            out.append(f"  stacked sequences: {', '.join(run.stacked_sequences)}")
        out.append(f"  capped events: {run.capped_events}")
        out.append(f"  skipped images: {sorted(set(run.skipped_images)) or 'none'}")
        out.append(f"  zero-FWHM lines: {run.zero_fwhm_count}")
        out.append(f"  nan-roundness lines: {run.nan_roundness_count}")
        out.append(f"  registration-finished markers: {run.registration_finished}")
        if run.registration_totals:
            totals = "; ".join(f"{t['failed']} failed / {t['registered']} registered" for t in run.registration_totals)
            out.append(f"  registration totals: {totals}")
        out.append(f"  sequence processing: ok={run.sequence_processing_succeeded}, failed={run.sequence_processing_failed}")
        out.append(f"  positive registration FWHM stats: {d['registration_fwhm_stats']}")
        out.append(f"  findstar stats: {d['findstar_stats']}")
        out.append(f"  findstar profiles: {dict(run.findstar_profiles) or '{}'}")
        if run.errors:
            out.append("  errors:")
            for err in run.errors:
                out.append(f"    - line {err['line']}: code {err['code']} - {err['message']}")
        if run.file_not_found:
            out.append("  file-not-found examples:")
            for s in run.file_not_found[:5]:
                out.append(f"    - {s}")
        out.append("")
    return "\n".join(out).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Siril GUI logs and summarize script runs.")
    parser.add_argument("logfile", type=Path, help="Path to Siril .log file")
    parser.add_argument("--script", help="Only summarize runs for this script name, e.g. bdm-min.ssf")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable text")
    parser.add_argument("--out", type=Path, help="Optional output file for the summary")
    args = parser.parse_args()

    runs = parse_log(args.logfile, script_filter=args.script)
    if args.json:
        text = json.dumps([r.to_dict() for r in runs], indent=2)
    else:
        text = render_text(runs)

    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
