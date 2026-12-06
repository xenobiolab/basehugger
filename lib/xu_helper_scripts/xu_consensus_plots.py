"""
xu_consensus_plots.py

Consensus plots written by `inference`, `consensus` and `pair`:
  plot_x_fraction       UB basecall fraction with a sequence logo underneath
  plot_chromatogram     Sanger-style chromatogram of basecall fractions
  plot_fraction_heatmap Basecall fraction (A, C, G, T, UB) at each position
  plot_likelihood       Posterior P(UB) (P(UB pair) for pair) over ln odds

The UB is shown with its FASTA letter (B, S, P, Z, D, X); tables keep the column suffix _X.

Publication style: Arial (Type 42, editable in Illustrator), 6.0 pt tick labels,
6.5 pt axis titles, 0.8 pt closed spines drawn in front of the data, outward ticks,
one colour per UB chemistry, and the reference sequence above each plot with the UB
in bold purple. Positions are 0-based normalized positions.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import logomaker
import logging
import json

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# ─────────────────────────────────────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'text.usetex': False,
    'mathtext.default': 'regular',
    'axes.linewidth': 0.8,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3.0,
    'ytick.major.size': 3.0,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

TICK_PT = 6.0
LABEL_PT = 6.5
LETTER_PT = 4.2
LINE_W = 0.85

UB_COLORS = {
    'B': '#0071bc', 'Sn': '#0071bc',            # blue
    'P': '#cc8f1c', 'Zn': '#cc8f1c',            # gold
    'Ds': '#cc0000', 'Diol-Px': '#cc0000',      # red
}
NEUTRAL = '#585858'
SPINE = '#111111'
UB_LETTER = '#6a1b9a'
BASE_COLORS = {'A': '#2e9e4f', 'C': '#1f5fbf', 'G': '#e8a33d', 'T': '#d62728'}

PLOT_H = 0.50            # main panel height (in)
H_POST, H_ODDS = 0.26, 0.56
YLIM_FRACTION = (-0.02, 1.085)   # 0.02 in of headroom above 1.0 on a 0.26 in panel
MARGIN = dict(left=0.45, right=0.12, bottom=0.32, top=0.22)


def ub_color(ub):
    return UB_COLORS.get(ub, NEUTRAL)


def ub_letter(ub):
    """FASTA letter of a UB name (B for B, S for Sn, ...); X when the UB is unknown."""
    try:
        from lib import bh_xna
        return bh_xna.letter(ub) if ub else 'X'
    except (ImportError, KeyError, ValueError):
        return 'X'


def ub_from_path(path):
    """UB of an inference run, read from basehugger_inference.json in a parent folder."""
    folder = os.path.dirname(os.path.abspath(path))
    for _ in range(4):
        record = os.path.join(folder, 'basehugger_inference.json')
        if os.path.isfile(record):
            try:
                with open(record) as handle:
                    return json.load(handle).get('xna')
            except (OSError, ValueError):
                return None
        folder = os.path.dirname(folder)
    return None


def plot_width(n_positions):
    return max(1.70, 0.042 * n_positions)


def new_figure(panel_heights, n_positions, gap=0.0):
    """Figure with stacked panels of fixed physical size; returns (fig, [axes top→bottom])."""
    width = plot_width(n_positions)
    total_w = MARGIN['left'] + width + MARGIN['right']
    total_h = MARGIN['bottom'] + sum(panel_heights) + gap * (len(panel_heights) - 1) + MARGIN['top']
    fig = plt.figure(figsize=(total_w, total_h), facecolor='white')
    axes, y = [], total_h - MARGIN['top']
    for height in panel_heights:
        y -= height
        axes.append(fig.add_axes([MARGIN['left'] / total_w, y / total_h, width / total_w, height / total_h]))
        y -= gap
    return fig, axes


def style_axes(ax):
    """Closed 4-edge spines and outward ticks, in front of all data."""
    for side in ('bottom', 'left', 'top', 'right'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_zorder(100)
    ax.tick_params(axis='both', which='both', length=3.0, width=0.8, direction='out', pad=2,
                   labelsize=TICK_PT, zorder=100, top=False, right=False)
    ax.xaxis.set_zorder(100)
    ax.yaxis.set_zorder(100)
    ax.grid(False)


def position_axis(ax, positions, label=True):
    positions = np.asarray(positions)
    ax.set_xlim(positions.min() - 0.5, positions.max() + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if label:
        ax.set_xlabel("Position (nt, 5' → 3')", fontsize=LABEL_PT, labelpad=2.0)
    else:
        ax.tick_params(axis='x', labelbottom=False)


def draw_sequence(ax, positions, letters, y_pos=1.04, ub=None):
    """Reference sequence above the axes; the UB as its letter in bold purple."""
    if letters is None or len(positions) > 120:
        return
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for pos, char in zip(positions, letters):
        if not isinstance(char, str) or not char:
            continue
        is_ub = char not in 'ACGTN'
        ax.text(pos, y_pos, ub_letter(ub) if is_ub else char, transform=trans,
                ha='center', va='bottom', color=UB_LETTER if is_ub else SPINE, clip_on=False,
                fontproperties=FontProperties(family=['Courier New', 'Courier', 'monospace'],
                                              size=LETTER_PT, weight='bold' if is_ub else 'normal'))


def save(fig, path):
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0.04, dpi=600)
    plt.close(fig)
    print(f'Saved {path}')


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_x_fraction(results_df, output_path, output_prefix='consensus_basecall', ub=None, reference=None):
    """UB basecall fraction per position, with a sequence logo of all five classes underneath."""
    df = results_df.sort_values('position')
    x = df['position'].values
    fig, (ax1, ax2) = new_figure([PLOT_H, 0.30], len(x), gap=0.06)

    ax1.plot(x, df['fraction_X'], color=ub_color(ub), linewidth=LINE_W, zorder=3)
    ax1.set_ylim(YLIM_FRACTION)
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_yticklabels(['0', '0.5', '1'])
    ax1.set_ylabel(f'{ub_letter(ub)} fraction', fontsize=LABEL_PT)
    position_axis(ax1, x, label=False)
    style_axes(ax1)
    draw_sequence(ax1, x, reference, ub=ub)

    letter = ub_letter(ub)
    logo_df = pd.DataFrame({(letter if b == 'X' else b): pd.to_numeric(df[f'fraction_{b}'], errors='coerce').fillna(0).values
                            for b in 'ACGTX'}, index=x)
    colors = dict(BASE_COLORS, **{letter: UB_LETTER})
    logomaker.Logo(logo_df, ax=ax2, color_scheme=colors, font_name='Arial',
                   vpad=0.05, width=0.9, show_spines=True)
    ax2.set_ylim(0, 1.06)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['0', '1'])
    ax2.set_ylabel('Frac.', fontsize=LABEL_PT)
    position_axis(ax2, x)
    style_axes(ax2)
    fig.align_ylabels([ax1, ax2])

    save(fig, os.path.join(output_path, f'{output_prefix}_x_fraction.pdf'))


def plot_chromatogram(results_df, output_path, output_prefix='consensus_basecall', ub=None, reference=None):
    """Gaussian peak per class at each position, height = basecall fraction."""
    df = results_df.sort_values('position')
    x = df['position'].values
    probs = df[[f'fraction_{b}' for b in 'ACGTX']].apply(pd.to_numeric, errors='coerce').fillna(0).values
    fig, (ax,) = new_figure([PLOT_H], len(x))

    sigma = 0.35 / 3
    x_fine = np.linspace(x.min() - 0.5, x.max() + 0.5, max(400, 40 * len(x)))
    colors = [BASE_COLORS[b] for b in 'ACGT'] + [UB_LETTER]
    for k in range(5):
        y = np.zeros_like(x_fine)
        for pos, p in zip(x, probs[:, k]):
            if p > 0.01:
                y = np.maximum(y, p * np.exp(-((x_fine - pos) ** 2) / (2 * sigma ** 2)))
        ax.plot(x_fine, y, color=colors[k], linewidth=0.6, zorder=3)

    ax.set_ylim(0, 1.085)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(['0', '0.5', '1'])
    ax.set_ylabel('BC fraction', fontsize=LABEL_PT)
    position_axis(ax, x)
    style_axes(ax)
    called = np.array(list('ACGTX'))[probs.argmax(axis=1)]
    draw_sequence(ax, x, reference if reference is not None else called, ub=ub)

    save(fig, os.path.join(output_path, f'{output_prefix}_chromatogram.pdf'))


def plot_fraction_heatmap(results_df, output_path, output_prefix='consensus_basecall', ub=None, reference=None):
    """Basecall fraction of each class (rows) at each position (columns)."""
    df = results_df.sort_values('position')
    x = df['position'].values
    matrix = np.vstack([pd.to_numeric(df[f'fraction_{b}'], errors='coerce').fillna(0).values for b in 'ACGTX'])
    fig, (ax,) = new_figure([0.55], len(x))

    cmap = LinearSegmentedColormap.from_list('ub', ['#ffffff', ub_color(ub)])
    image = ax.imshow(matrix, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest',
                      extent=(x.min() - 0.5, x.max() + 0.5, 4.5, -0.5), zorder=1)
    ax.set_yticks(range(5))
    ax.set_yticklabels(['A', 'C', 'G', 'T', ub_letter(ub)])
    ax.set_ylabel('Basecall', fontsize=LABEL_PT)
    position_axis(ax, x)
    style_axes(ax)
    draw_sequence(ax, x, reference, ub=ub)

    cax = fig.add_axes([ax.get_position().x1 + 0.01, ax.get_position().y0, 0.012, ax.get_position().height])
    bar = fig.colorbar(image, cax=cax, ticks=[0, 1])
    bar.ax.tick_params(labelsize=TICK_PT, length=2, width=0.6)
    bar.outline.set_linewidth(0.6)
    bar.set_label('Fraction', fontsize=LABEL_PT, labelpad=1)

    save(fig, os.path.join(output_path, f'{output_prefix}_fraction_heatmap.pdf'))


def plot_likelihood(table, output_path, output_prefix, ln_odds_col, posterior_col,
                    ub=None, reference=None, ub_label=None):
    """Posterior P(UB) (top) over ln odds (bottom) from a strand or pairwise likelihood table."""
    df = table.sort_values('normalized_position')
    x = df['normalized_position'].values - 1
    ln_odds = pd.to_numeric(df[ln_odds_col], errors='coerce').values
    posterior = pd.to_numeric(df[posterior_col], errors='coerce').values
    color = ub_color(ub)
    fig, (ax_p, ax_o) = new_figure([H_POST, H_ODDS], len(x))

    ax_p.plot(x, posterior, color=color, linewidth=LINE_W, zorder=3)
    ax_p.set_ylim(YLIM_FRACTION)
    ax_p.set_yticks([0, 1])
    ax_p.set_yticklabels(['0', '1'])
    ax_p.set_ylabel(f'P({ub_label or ub_letter(ub)})', fontsize=LABEL_PT)
    position_axis(ax_p, x, label=False)
    style_axes(ax_p)
    draw_sequence(ax_p, x, reference, ub=ub)

    ax_o.axhline(0, color='#cccccc', linestyle=':', linewidth=0.5, zorder=1)
    ax_o.plot(x, ln_odds, color=color, linewidth=LINE_W, zorder=3)
    finite = ln_odds[np.isfinite(ln_odds)]
    if finite.size:
        lo, hi = min(finite.min(), 0), max(finite.max(), 0)
        span = (hi - lo) or 1
        ax_o.set_ylim(lo - 0.05 * span, hi + 0.12 * span)
        ticks = MaxNLocator(nbins=3, integer=True).tick_values(lo, hi)
        ax_o.set_yticks([t for t in ticks if lo - 0.05 * span <= t <= hi])
    ax_o.set_ylabel('ln Odds', fontsize=LABEL_PT)
    position_axis(ax_o, x)
    style_axes(ax_o)
    fig.align_ylabels([ax_p, ax_o])

    save(fig, os.path.join(output_path, f'{output_prefix}_likelihood.pdf'))
