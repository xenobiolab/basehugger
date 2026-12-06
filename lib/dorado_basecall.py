#!/usr/bin/env python3
"""
dorado_basecall.py

Run Dorado basecalling on a POD5 file or directory and write a BAM.

CLI arguments:
- `input`: POD5 file or directory (positional)
- `output`: Output BAM path (positional)
- `--device`, `--max-reads`, `--read-ids`, `--recursive`, `--trim`,
  `--no-emit-moves`, `--overwrite`

By: J. R. Sumabat, G. M. Loia
Updated: 12/6/26
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import xu_hyperparams as params
except ImportError:
    params = None


def configured(name: str, fallback):
    return getattr(params, name, fallback) if params is not None else fallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Basecall a POD5 file or directory with Dorado and emit BAM."
    )
    parser.add_argument("input", type=Path, help="POD5 file or directory")
    parser.add_argument("output", type=Path, help="Output BAM path")
    parser.add_argument(
        "--dorado",
        default=configured("DORADO_PATH", "dorado"),
        help="Dorado executable (default: DORADO_PATH from xu_hyperparams.py)",
    )
    parser.add_argument(
        "--model",
        default=configured("DORADO_MODEL", "sup"),
        help="Dorado model name or path (default: DORADO_MODEL from xu_hyperparams.py)",
    )
    parser.add_argument(
        "--min-qscore",
        type=int,
        default=configured("DORADO_MIN_QSCORE", 7),
        help="Minimum Q score (default: DORADO_MIN_QSCORE from xu_hyperparams.py)",
    )
    parser.add_argument("--device", help="Dorado device, for example cuda:0 or cpu")
    parser.add_argument("--max-reads", type=int, help="Maximum number of reads to basecall")
    parser.add_argument("--read-ids", type=Path, help="Newline-delimited read ID file")
    parser.add_argument("--recursive", action="store_true", help="Search input directories recursively")
    parser.add_argument("--trim", action="store_true", help="Allow Dorado trimming (default: --no-trim)")
    parser.add_argument("--no-emit-moves", action="store_true", help="Do not include move tables in the BAM")
    parser.add_argument(
        "--atomic",
        action="store_true",
        help="Write to a hidden temporary file and rename it after validation",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output BAM")
    return parser.parse_args()


def resolve_executable(value: str) -> str:
    expanded = os.path.expanduser(value)
    if os.path.sep in expanded:
        path = Path(expanded)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise SystemExit(f"Dorado executable is unavailable or not executable: {path}")
        return str(path)
    found = shutil.which(expanded)
    if found is None:
        raise SystemExit(f"Dorado executable was not found on PATH: {expanded}")
    return found


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if not input_path.exists():
        raise SystemExit(f"Input does not exist: {input_path}")
    if args.read_ids is not None and not args.read_ids.expanduser().is_file():
        raise SystemExit(f"Read ID file does not exist: {args.read_ids.expanduser()}")
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists (use --overwrite): {output_path}")

    dorado = resolve_executable(args.dorado)
    model = os.path.expanduser(args.model)
    command = [dorado, "basecaller", model]
    command.append("--trim" if args.trim else "--no-trim")
    if not args.no_emit_moves:
        command.append("--emit-moves")
    if args.min_qscore is not None:
        command.extend(["--min-qscore", str(args.min_qscore)])
    if args.device:
        command.extend(["--device", args.device])
    if args.max_reads is not None:
        command.extend(["--max-reads", str(args.max_reads)])
    if args.read_ids is not None:
        command.extend(["--read-ids", str(args.read_ids.expanduser().resolve())])
    if args.recursive:
        command.append("--recursive")
    command.append(str(input_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_path = (
        output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
        if args.atomic
        else output_path
    )
    print("Running:", " ".join(command), file=sys.stderr)
    try:
        with write_path.open("wb") as output_handle:
            subprocess.run(command, stdout=output_handle, check=True)
        if write_path.stat().st_size == 0:
            raise RuntimeError("Dorado produced an empty BAM")
        samtools = shutil.which("samtools")
        if samtools:
            subprocess.run([samtools, "quickcheck", str(write_path)], check=True)
        if args.atomic:
            os.replace(write_path, output_path)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        if args.atomic:
            write_path.unlink(missing_ok=True)
        print(f"Basecalling failed: {error}", file=sys.stderr)
        return 1

    print(f"Basecalling complete: {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
