#!/usr/bin/env python3
"""
xu_plot_signal: Spaghetti plot of per-read normalized signal (DNA vs XNA) around an XNA site.
DNA = light gray; XNA = red, blue, or gold (matches other figure scripts). Bold Arial throughout;
PDF/SVG written so text remains editable in Illustrator.

Required: pass each input file with its own flag (--canonical-pod5, --canonical-bam,
--modified-pod5, --modified-bam, --bed). Kmer table: set KMER_MODEL_PATH below, or
--remora-model, or REMORA_MODEL env.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os
from pathlib import Path
import argparse
import matplotlib as mpl
import matplotlib.pyplot as plt

import sys
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

try:
    from lib.xu_helper_scripts.xu_font_utils import setup_editable_fonts
except ImportError:
    try:
        from ..xu_font_utils import setup_editable_fonts
    except ImportError:
        from xu_font_utils import setup_editable_fonts
from matplotlib.collections import LineCollection
import numpy as np
import pod5
import pysam
from remora import io, refine_signal_map
import logging

# Suppress findfont warnings when generating on headless servers/Ubuntu
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)


# ----- Set this to your Remora kmer model TSV (overridden by --remora-model or REMORA_MODEL) -----
KMER_MODEL_PATH = "/path/to/remora/9mer_10-4-1.tsv"

# DNA = light gray; XNA = red/blue/gold (same hex as plot_xna_fraction_single, mini_conf_mat_compact, sens_spec_barplot)
COLOR_DNA = "#b8b8b8"
COLOR_XNA = {
    "red": "#CC0000",
    "blue": "#0055CC",
    "gold": "#CC8F1C",
}
# Lighter shade for XNA base highlight
COLOR_XNA_HIGHLIGHT = {
    "red": "#ffcccb",
    "blue": "#add8e6",
    "gold": "#ffe8ad",
}

FLANK = 14
CHROM = "contig1"
N_READS = 75
ALPHA_XNA = 0.5   # lower opacity for XNA traces
ALPHA_DNA = 0.4   # light gray traces
BIN_JITTER = 0.08


def apply_style():
    """Bold sans-serif everywhere; PDF/SVG suitable for Illustrator (text stays editable)."""
    setup_editable_fonts()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ['Arial', 'DejaVu Sans', 'Helvetica'],
        "font.weight": "bold",
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "xtick.labelweight": "bold",
        "ytick.labelweight": "bold",
        "axes.linewidth": 2.0,
        "lines.linewidth": 0.75,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "savefig.dpi": 300,
        "figure.dpi": 150,
        "axes.edgecolor": "black",
        "axes.grid": False,
        "axes.axisbelow": False,
        "text.usetex": False,
    })


def style_axes(ax, xlabel=None, ylabel=None):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(2.0)
    ax.set_frame_on(True)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=8, fontweight="bold", fontfamily="Arial")
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=8, fontweight="bold", fontfamily="Arial")


def set_signal_yticks(ax, yticks=None):
    if yticks is None:
        yticks = [-2, 0, 2]
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(t) for t in yticks], fontweight="bold", fontfamily="Arial")


def set_base_center_ticks(ax, start, end, label_every=None):
    centers = np.arange(start, end) + 0.5
    width = end - start
    if label_every is None:
        label_every = 1 if width <= 35 else 2 if width <= 70 else 5 if width <= 150 else 10
    labels = [str(p) if (k % label_every) == 0 else "" for k, p in enumerate(range(start, end))]
    ax.set_xticks(centers)
    ax.set_xticklabels(labels, fontweight="bold", fontfamily="Arial")


def load_xna_sites(bed_file, chrom):
    sites = []
    with open(bed_file) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.strip().split()
            if fields[0] == chrom:
                start, end = int(fields[1]), int(fields[2])
                name = fields[3] if len(fields) > 3 else "XNA"
                sites.append((start, end, name))
    return sites


def compressed_time_polyline(sm_region, ref_start, ref_end, strand, jitter=0.08):
    sig = sm_region.norm_signal
    s2s = sm_region.seq_to_sig_map
    nb = len(sm_region.seq)
    n_sig = len(sig)

    def base_left(b):
        return (ref_start + b) if strand == "+" else ((ref_end - 1) - b)

    left = max(0.0, min(0.5, jitter))
    right = 1.0 - left
    xs_parts, ys_parts = [], []
    for b in range(nb):
        s0 = s2s[b]
        s1 = s2s[b + 1] if (b + 1) < len(s2s) else None
        if s0 is None or s1 is None or s0 < 0 or s1 > n_sig or s1 <= s0:
            xs_parts.append(np.array([np.nan]))
            ys_parts.append(np.array([np.nan]))
            continue
        seg = sig[s0:s1]
        n = seg.size
        L = base_left(b)
        xs = np.array([L + 0.5]) if n == 1 else (L + np.linspace(left, right, n))
        xs_parts.append(xs)
        ys_parts.append(seg.astype(float, copy=False))
    if not xs_parts:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs_parts), np.concatenate(ys_parts)


def micro_segments(ax, xs, ys, color, alpha=0.15, seg_frac=0.6, lw=0.4):
    if xs.size == 0:
        return
    half = 0.5 * seg_frac
    x0, x1 = xs - half, xs + half
    segs = np.stack([np.column_stack([x0, ys]), np.column_stack([x1, ys])], axis=1)
    lc = LineCollection(segs, colors=[color], linewidths=lw, alpha=alpha)
    ax.add_collection(lc)


def samples_as_points(sm_region, ref_start, ref_end, strand, jitter=0.10):
    sig = sm_region.norm_signal
    s2s = sm_region.seq_to_sig_map
    nb = len(sm_region.seq)
    n_sig = len(sig)

    def base_left(b):
        return (ref_start + b) if strand == "+" else ((ref_end - 1) - b)

    left = max(0.0, min(0.5, jitter))
    right = 1.0 - left
    xs_list, ys_list = [], []
    for b in range(nb):
        s0 = s2s[b]
        s1 = s2s[b + 1] if (b + 1) < len(s2s) else None
        if s0 is None or s1 is None or s0 < 0 or s1 > n_sig or s1 <= s0:
            continue
        seg = sig[s0:s1]
        n = seg.size
        L = base_left(b)
        xs = np.array([L + 0.5]) if n == 1 else (L + np.linspace(left, right, n))
        xs_list.append(xs)
        ys_list.append(seg.astype(float, copy=False))
    if not xs_list:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs_list), np.concatenate(ys_list)


def collect_lines(pod5_path, bam_path, chrom, start, end, n_reads, refiner, bin_jitter):
    dr = pod5.DatasetReader(pod5_path)
    bam_fh = pysam.AlignmentFile(bam_path, "rb")
    lines = []
    kept = total = 0
    for bam_aln in bam_fh.fetch(chrom, start, end):
        total += 1
        try:
            pod5_read = dr.get_read(bam_aln.query_name)
        except KeyError:
            continue
        io_read = io.Read.from_pod5_and_alignment(pod5_read, bam_aln)
        io_read.set_refine_signal_mapping(refiner, ref_mapping=False)
        io_read.set_refine_signal_mapping(refiner, ref_mapping=True)
        sm_region = io_read.extract_ref_reg(
            io_read.ref_reg.adjust(
                start_adjust=start - io_read.ref_reg.start,
                end_adjust=end - io_read.ref_reg.end,
            )
        )
        strand = io_read.ref_reg.strand
        xs, ys = compressed_time_polyline(sm_region, start, end, strand, jitter=bin_jitter)
        if xs.size:
            lines.append((xs, ys))
            kept += 1
            if kept >= n_reads:
                break
    return lines, kept, total


def main():
    parser = argparse.ArgumentParser(
        description="Spaghetti plot: DNA (light gray) vs XNA (red/blue/gold) normalized signal around an XNA site. Bold Arial; Illustrator-editable output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Required file inputs
    parser.add_argument("-c", "--canonical-pod5", type=Path, required=True,
                        help="DNA (canonical) POD5 file")
    parser.add_argument("-b", "--canonical-bam", type=Path, required=True,
                        help="DNA (canonical) sorted BAM file")
    parser.add_argument("-m", "--modified-pod5", type=Path, required=True,
                        help="XNA (modified) POD5 file")
    parser.add_argument("-p", "--modified-bam", type=Path, required=True,
                        help="XNA (modified) sorted BAM file")
    parser.add_argument("-e", "--bed", type=Path, required=True,
                        help="BED file with XNA site(s): chrom  start  end  [name]")
    # Output
    parser.add_argument("-o", "--output", type=Path, default=Path("./signal_plot"),
                        help="Output path: directory (figures get auto stem) or file path (stem used for all formats)")
    parser.add_argument("-f", "--format", type=str, default="pdf,svg",
                        help="Output formats, comma-separated (e.g. pdf,svg)")
    # Optional
    parser.add_argument("--color", type=str, choices=["red", "blue", "gold"], default="red",
                        help="XNA trace color (matches other figure scripts)")
    parser.add_argument("--remora-model", type=Path, default=None,
                        help="Path to Remora kmer levels TSV. Or set REMORA_MODEL env.")
    parser.add_argument("--flank", type=int, default=FLANK, help="Bases flanking XNA site")
    parser.add_argument("-n", "--n-reads", type=int, default=N_READS, help="Max reads per condition")
    parser.add_argument("--chrom", type=str, default=CHROM, help="Reference contig name in BED")
    args = parser.parse_args()

    can_pod5 = args.canonical_pod5.resolve()
    can_bam = args.canonical_bam.resolve()
    mod_pod5 = args.modified_pod5.resolve()
    mod_bam = args.modified_bam.resolve()
    xna_bed = args.bed.resolve()
    for path, name in [
        (can_pod5, "canonical POD5"), (can_bam, "canonical BAM"),
        (mod_pod5, "modified POD5"), (mod_bam, "modified BAM"),
        (xna_bed, "BED"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Not found: {name} -> {path}")

    out_path = args.output.resolve()
    if out_path.suffix:
        out_dir = out_path.parent
        out_stem = out_path.stem
    else:
        out_dir = out_path if out_path.is_dir() or not out_path.exists() else out_path.parent
        out_dir = Path(out_dir)
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
        out_stem = f"signal_{args.chrom}"
    formats = [s.strip().lower() for s in args.format.split(",") if s.strip()]

    remora_path = args.remora_model or os.environ.get("REMORA_MODEL") or KMER_MODEL_PATH
    if not remora_path:
        raise ValueError("Remora kmer model path required: set KMER_MODEL_PATH in script, or --remora-model, or REMORA_MODEL env")
    remora_path = Path(remora_path).resolve()
    if not remora_path.exists():
        raise FileNotFoundError(f"Remora model not found: {remora_path}")

    sites = load_xna_sites(str(xna_bed), args.chrom)
    if not sites:
        raise ValueError(f"No XNA sites for {args.chrom} in {xna_bed}")
    xna_start, xna_end, _ = sites[0]
    start = xna_start - args.flank
    end = xna_end + args.flank

    refiner = refine_signal_map.SigMapRefiner(
        kmer_model_filename=str(remora_path),
        do_rough_rescale=True,
        scale_iters=0,
        do_fix_guage=True,
    )
    can_lines, kept_can, total_can = collect_lines(
        str(can_pod5), str(can_bam), args.chrom, start, end, args.n_reads, refiner, BIN_JITTER,
    )
    mod_lines, kept_mod, total_mod = collect_lines(
        str(mod_pod5), str(mod_bam), args.chrom, start, end, args.n_reads, refiner, BIN_JITTER,
    )
    if not can_lines and not mod_lines:
        raise RuntimeError("No signal mapped in the requested region.")

    color_xna = COLOR_XNA[args.color]
    color_xna_hl = COLOR_XNA_HIGHLIGHT[args.color]
    out_stem = f"{out_stem}_{start}-{end}_signal"
    print(f"[INFO] Canonical: {kept_can}/{total_can} reads; Modified: {kept_mod}/{total_mod} reads")

    apply_style()
    ylo, yhi = -2, 2
    fig, ax = plt.subplots(figsize=(5.9, 3.6))

    for xs, ys in can_lines:
        if xs.size:
            ax.plot(xs, ys, color=COLOR_DNA, alpha=ALPHA_DNA, linewidth=0.75, rasterized=True)
    for xs, ys in mod_lines:
        if xs.size:
            ax.plot(xs, ys, color=color_xna, alpha=ALPHA_XNA, linewidth=0.75, rasterized=True)

    ax.axvspan(xna_start, xna_start + 1, color=color_xna_hl, alpha=0.25, linewidth=0)

    ax.set_xlim(start, end)
    ax.margins(x=0)
    ax.set_ylim(ylo - 0.4, yhi + 0.4)
    set_signal_yticks(ax)
    set_base_center_ticks(ax, start, end)
    style_axes(ax, xlabel=f"Position on {args.chrom}", ylabel="Normalized signal")

    plt.tight_layout(pad=0.9)
    for ext in formats:
        out_file = out_dir / f"{out_stem}.{ext}"
        plt.savefig(out_file, bbox_inches="tight")
        print(f"[INFO] Wrote {out_file}")
    plt.close(fig)


if __name__ == "__main__":
    main()
