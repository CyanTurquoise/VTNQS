"""Plot every recorded VMC energy estimate and a labeled trailing mean."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    directory = args.run_directory
    with (directory / 'training.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    protocol = json.loads((directory / 'protocol.json').read_text())
    steps = np.array([int(row['step']) for row in rows])
    energy = np.array([float(row['energy_per_site']) for row in rows])
    trailing = np.array([energy[max(0, i-19):i+1].mean() for i in range(len(energy))])
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 12,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'legend.frameon': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.plot(steps, energy, color='#9ab1c5', linewidth=0.8, alpha=0.8,
            label=f"Recorded energy ({protocol['samples_per_step']} samples/update)")
    ax.plot(steps, trailing, color='#245d82', linewidth=1.7,
            label='Trailing mean (up to 20 updates)')
    ax.set_xlabel('VMC update')
    ax.set_ylabel(r'Energy per site, $E/N$ ($J=1$)')
    ax.set_title(f"{protocol.get('model', 'VTNQS')}: {protocol['lattice_size']} × {protocol['lattice_size']} "
                 'periodic Heisenberg', loc='left', pad=30)
    ax.text(0, 1.035, f"Spin ½  |  Adam, LR = {protocol['learning_rate']:g}  |  "
            f"seed {protocol['seed']}  |  {protocol['world_size']} GPUs",
            transform=ax.transAxes, fontsize=8, color='#444444')
    ax.set_xlim(1, protocol['steps'])
    ax.grid(axis='y', color='#dce1e5', linewidth=0.5, alpha=0.7)
    ax.legend(loc='best', fontsize=8)
    prefix = directory / 'energy_per_site_vs_steps'
    fig.savefig(prefix.with_suffix('.png'), dpi=600)
    fig.savefig(prefix.with_suffix('.pdf'))
    fig.savefig(prefix.with_suffix('.svg'))
    plt.close(fig)
    (directory / 'figure_notes.json').write_text(json.dumps({
        'source': 'training.csv', 'rows_plotted': len(rows), 'rows_excluded': 0,
        'finite_energy_rows': int(np.isfinite(energy).sum()),
        'smoothing': 'trailing arithmetic mean, maximum window 20; raw rows all shown',
        'independent_runs': 1, 'uncertainty_band': None,
        'row_semantics': protocol['energy_row_semantics'],
        'interpretation': 'single-seed training trajectory; no ground-state convergence claim',
    }, indent=2))
    print(prefix.with_suffix('.png'))


if __name__ == '__main__':
    main()
