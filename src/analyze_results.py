import glob
import math
import colorsys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple


SPLIT_COLUMNS = {
    'train_loss': 0,
    'train_f1': 1,
    'val_loss': 2,
    'val_f1': 3,
    'test_loss': 4,
    'test_f1': 5,
}
SPLIT_ORDER = ('train', 'val', 'test')
SPLIT_GRADIENT_FACTORS = {
    'train': 1.4,
    'val': 1.0,
    'test': 0.6,
}
SPLIT_GRADIENT_LEVEL_LABELS = {
    'train': 'light',
    'val': 'mid',
    'test': 'dark',
}
GRADIENT_LEGEND_BASE_COLOR = (0.12156862745098039, 0.4666666666666667, 0.7058823529411765)
SPLIT_LINE_KWARGS = {
    'train': {'lw': 2.5, 'ls': '-', 'alpha': 0.9},
    'val': {'lw': 2.5, 'ls': '-', 'alpha': 0.9},
    'test': {'lw': 2.5, 'ls': '-', 'alpha': 0.9},
}


def split_legend_label(split_key: str) -> str:
    level = SPLIT_GRADIENT_LEVEL_LABELS[split_key]
    return f"{split_key.capitalize()} ({level} shade)"


def adjust_lightness(color: Tuple[float, float, float], factor: float) -> Tuple[float, float, float]:
    r, g, b = color[:3]
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0.05, min(0.95, l * factor))
    r2, g2, b2 = colorsys.hls_to_rgb(h, l, s)
    return (r2, g2, b2)


def split_color_for_model(model_name: str, model_colors: Dict[str, Tuple[float, float, float]], split_key: str) -> Tuple[float, float, float]:
    base_color = model_colors.get(model_name, GRADIENT_LEGEND_BASE_COLOR)
    return adjust_lightness(base_color, SPLIT_GRADIENT_FACTORS[split_key])


def get_split_line_kwargs(split_key: str, *, legend: bool = False) -> Dict[str, float]:
    kwargs = SPLIT_LINE_KWARGS[split_key].copy()
    if legend:
        kwargs.pop('alpha', None)
    return kwargs


def make_split_line_handles(
    model_names: Sequence[str],
    model_colors: Dict[str, Tuple[float, float, float]],
    splits: Sequence[str] | None = None,
) -> List[Tuple[Tuple[Line2D, ...], str]]:
    handles: List[Tuple[Tuple[Line2D, ...], str]] = []
    valid_models = [name for name in model_names if name in model_colors]
    if not valid_models:
        return handles
    use_splits = splits if splits is not None else SPLIT_ORDER
    for split in use_splits:
        kwargs = get_split_line_kwargs(split, legend=True)
        lines = tuple(
            Line2D(
                [],
                [],
                color=split_color_for_model(name, model_colors, split),
                **kwargs,
            )
            for name in valid_models
        )
        if lines:
            handles.append((lines, split_legend_label(split)))
    return handles


def make_split_patch_handles(
    model_names: Sequence[str],
    model_colors: Dict[str, Tuple[float, float, float]],
    splits: Sequence[str] | None = None,
) -> List[Tuple[Tuple[Patch, ...], str]]:
    handles: List[Tuple[Tuple[Patch, ...], str]] = []
    valid_models = [name for name in model_names if name in model_colors]
    if not valid_models:
        return handles
    use_splits = splits if splits is not None else SPLIT_ORDER
    for split in use_splits:
        patches = tuple(
            Patch(
                facecolor=split_color_for_model(name, model_colors, split),
                edgecolor='black',
            )
            for name in valid_models
        )
        if patches:
            handles.append((patches, split_legend_label(split)))
    return handles

# Simple configuration block for users who prefer editing variables directly.
TRAINING_ROOT = Path("training")
OUTPUT_ROOT = Path("analysis_results")
SUBJECT_GRID_COLS = 3
DATASET_MODELS = {
    "BallSqueezingHD_modified": [
        # "CNN2D_BaselineV2_lr1e-3",
        "CNN2D_BaselineV2_lr1e-4",
        # "CNN2D_BaselineV2_lr1e-5",
        # "CNN2D_BaselineV2_lr1e-6",
        # "CNN2D_BaselineV2_lr1e-7",
    ],
    "FreshMotor": [
        "CNN2D_BaselineV2_lr1e-3",
    ],
    # "BallSqueezingHD_modified_plus_FreshMotor": [
    #     "CNN2D_BaselineV2_lr1e-3_mix10",
    #     "CNN2D_BaselineV2_lr1e-3_mix20",
    #     "CNN2D_BaselineV2_lr1e-3_mix50",
    #     "CNN2D_BaselineV2_lr1e-3_mix100",
    # ],
}

# Width (fraction of figure) reserved for legends placed to the right
LEGEND_AX_WIDTH = 0.12
# Horizontal gap (fraction of figure width) between plot area and legend column
LEGEND_GAP = 0.02

def get_model_colors(model_names):
    cmap = plt.colormaps.get_cmap('tab10')
    return {name: cmap(idx % cmap.N) for idx, name in enumerate(model_names)}


# Helper: create a figure with a right-side legend column using GridSpec.
def make_grid_with_right_legend(rows, cols, legend_frac=LEGEND_AX_WIDTH, w_per_col=4, h_per_row=3):
    """Return (fig, axes_array, legend_ax).

    axes_array is a 2D numpy array of shape (rows, cols) containing Axes.
    The legend_ax occupies the right-most column spanning all rows.
    """
    from matplotlib.gridspec import GridSpec

    # Compute a reasonable figsize: each data column gets w_per_col inches,
    # each row gets h_per_row inches; legend gets proportional width.
    fig_w = cols * w_per_col + legend_frac * w_per_col
    fig_h = max(1, rows) * h_per_row
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Compute legend column width in 'units' relative to each data column unit=1.
    # Let plot_area_fraction = 1 - legend_frac - LEGEND_GAP. Legend units should
    # scale so legend width approximates legend_frac fraction of total width.
    plot_area_fraction = max(0.001, 1.0 - legend_frac - LEGEND_GAP)
    legend_units = cols * (legend_frac / plot_area_fraction)

    gs = GridSpec(rows, cols + 1, figure=fig, width_ratios=[1] * cols + [legend_units], hspace=0.4)
    axes = np.empty((rows, cols), dtype=object)
    for r in range(rows):
        for c in range(cols):
            axes[r, c] = fig.add_subplot(gs[r, c])

    legend_ax = fig.add_subplot(gs[:, -1])
    legend_ax.axis('off')
    return fig, axes, legend_ax

def load_metrics(training_root: Path, dataset: str, model_name: str) -> Dict[str, np.ndarray]:
    loss_dir = training_root / dataset / model_name / 'loss'
    if not loss_dir.exists():
        raise FileNotFoundError(f"Loss directory not found for model '{model_name}' at {loss_dir}")

    pattern = str(loss_dir / "mats_*.npy")
    subject_files = glob.glob(pattern)
    if not subject_files:
        raise FileNotFoundError(f"No metric files matched pattern {pattern}")

    metrics = {}
    for file_path in subject_files:
        subject = Path(file_path).stem
        idx = subject.rfind('sub-')
        if idx != -1:
            subject = subject[idx:]
        metrics[subject] = np.load(file_path)
    return metrics


def get_subjects(models_data: Dict[str, Dict[str, np.ndarray]]) -> List[str]:
    subjects = set()
    for model_data in models_data.values():
        subjects.update(model_data.keys())
    return sorted(subjects)


def prepare_output_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def split_subjects_by_source(models_data, subjects):
    subject_sources = {}
    for model_name, subject_data in models_data.items():
        for subject in subject_data:
            subject_sources.setdefault(subject, set()).add(model_name)
    overlapping, unique = [], []
    for subject in subjects:
        sources = subject_sources.get(subject, set())
        if len(sources) > 1:
            overlapping.append(subject)
        else:
            unique.append(subject)
    return overlapping, unique


def arrange_subject_order(models_data, subjects, dataset_models, cols):
    common, unique = split_subjects_by_source(models_data, subjects)
    if not unique:
        return subjects

    flat_subjects = []
    for dataset in dataset_models:
        dataset_subjects = sorted({
            subject
            for model_name in dataset_models[dataset]
            for subject in models_data.get(model_name, {})
        })
        for subject in dataset_subjects:
            if subject in common and subject not in flat_subjects:
                flat_subjects.append(subject)
        dataset_unique = sorted(subject for subject in dataset_subjects if subject in unique)
        if dataset_unique:
            padding = (-len(flat_subjects)) % cols
            flat_subjects.extend([None] * padding)
            flat_subjects.extend(dataset_unique)

    seen = set()
    ordered = []
    for subject in flat_subjects:
        if subject is None:
            ordered.append(None)
            continue
        if subject not in seen:
            ordered.append(subject)
            seen.add(subject)
    return ordered


def plot_metric_train_test_multi(dataset_models_labeled, models_data, output_dir: Path, metric_prefix: str, model_order, model_colors, cols_per_dataset=SUBJECT_GRID_COLS):
    """Create a combined figure with one subgrid per dataset arranged horizontally.
    Each dataset occupies a block of cols_per_dataset columns and enough rows to
    show all its subjects; empty slots are left blank.
    """
    # Prepare per-dataset subject lists (preserve dataset order). If a subject
    # appears in multiple datasets, assign it to the first dataset encountered so
    # it's plotted only once (overlaid with all available models).
    datasets = list(dataset_models_labeled.keys())
    per_dataset_subjects_orig = []
    for dataset in datasets:
        models = dataset_models_labeled[dataset]
        subjects = sorted({s for m in models for s in models_data.get(m, {})})
        per_dataset_subjects_orig.append(subjects)

    # Assign shared subjects to the first dataset where they appear
    assigned_dataset = {}
    for d_idx, subjects in enumerate(per_dataset_subjects_orig):
        for s in subjects:
            if s not in assigned_dataset:
                assigned_dataset[s] = d_idx

    # Build per-dataset subject lists after assignment (subjects unique to that block)
    per_dataset_subjects = []
    for d_idx, subjects in enumerate(per_dataset_subjects_orig):
        per_dataset_subjects.append([s for s in subjects if assigned_dataset.get(s) == d_idx])

    # compute grid size: stack dataset blocks vertically. Each dataset occupies
    # cols_each columns and rows_each[d] rows; total rows is the sum of the
    # per-dataset rows so datasets appear one below another.
    cols_each = cols_per_dataset
    n_datasets = len(datasets)
    cols_total = cols_each
    rows_each = [max(1, math.ceil(len(s) / cols_each)) for s in per_dataset_subjects]
    rows_total = sum(rows_each) if rows_each else 1

    fig, axes, legend_ax = make_grid_with_right_legend(rows_total, cols_total)
    ylabel = "F1" if metric_prefix == 'f1' else "Loss"

    # track starting row for each dataset block so blocks stack vertically
    row_offset = 0
    for d_idx, subjects in enumerate(per_dataset_subjects):
        start_row = row_offset
        for i in range(rows_each[d_idx] * cols_each):
            r = start_row + (i // cols_each)
            c = i % cols_each
            ax = axes[r][c]
            if i < len(subjects):
                subject = subjects[i]
                # ensure the axis is visible (previous logic may have
                # accidentally turned it off when reusing axes)
                ax.set_axis_on()
                for model_name in model_order:
                    subject_data = models_data.get(model_name, {})
                    arr = subject_data.get(subject)
                    if arr is None:
                        continue
                    train = arr[:, SPLIT_COLUMNS['train_f1' if metric_prefix == 'f1' else 'train_loss']]
                    test = arr[:, SPLIT_COLUMNS['test_f1' if metric_prefix == 'f1' else 'test_loss']]
                    val = arr[:, SPLIT_COLUMNS['val_f1' if metric_prefix == 'f1' else 'val_loss']]
                    epochs = np.arange(len(train))
                    ax.plot(
                        epochs,
                        train,
                        color=split_color_for_model(model_name, model_colors, 'train'),
                        **SPLIT_LINE_KWARGS['train'],
                    )
                    ax.plot(
                        epochs,
                        test,
                        color=split_color_for_model(model_name, model_colors, 'test'),
                        **SPLIT_LINE_KWARGS['test'],
                    )
                    ax.plot(
                        epochs,
                        val,
                        color=split_color_for_model(model_name, model_colors, 'val'),
                        **SPLIT_LINE_KWARGS['val'],
                    )
                ax.set_title(subject)
                ax.set_xlabel("Epoch")
                ax.set_ylabel(ylabel)
                ax.grid(alpha=0.3)
            else:
                ax.axis('off')
        # advance the row offset for the next dataset block
        row_offset += rows_each[d_idx]

    model_handles = [
        Line2D([], [], color=split_color_for_model(m, model_colors, 'val'), lw=3, label=m)
        for m in model_order
        if m in model_colors
    ]
    split_handles = make_split_line_handles(model_order, model_colors)
    legend_handles: List[object] = model_handles.copy()
    legend_labels: List[str] = [h.get_label() for h in model_handles]
    for handle, label in split_handles:
        legend_handles.append(handle)
        legend_labels.append(label)
    # place legend in the dedicated legend axis returned by make_grid_with_right_legend
    if legend_handles:
        handler_map = {tuple: HandlerTuple(ndivide=None)}
        legend_ax.legend(
            legend_handles,
            legend_labels,
            loc='center',
            ncol=1,
            frameon=True,
            title="Legend",
            handler_map=handler_map,
        )
    fig.suptitle(f"Subjects - {metric_prefix.upper()} Train/Test (by dataset)")
    fig.tight_layout()
    save_path = output_dir / f"subjects_{metric_prefix}_train_test.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_f1_bar_subjects_multi(dataset_models_labeled, models_data, output_dir: Path, model_order, model_colors, cols_per_dataset=SUBJECT_GRID_COLS):
    # Similar to plot_metric_train_test_multi but plotting bars per subject per dataset
    datasets = list(dataset_models_labeled.keys())
    per_dataset_subjects_orig = [sorted({s for m in dataset_models_labeled[ds] for s in models_data.get(m, {})}) for ds in datasets]
    # Assign shared subjects to the first dataset where they appear
    assigned_dataset = {}
    for d_idx, subjects in enumerate(per_dataset_subjects_orig):
        for s in subjects:
            if s not in assigned_dataset:
                assigned_dataset[s] = d_idx
    per_dataset_subjects = [ [s for s in subjects if assigned_dataset.get(s) == d_idx] for d_idx, subjects in enumerate(per_dataset_subjects_orig) ]
    # Stack dataset blocks vertically: each dataset gets cols_each columns and
    # rows_each[d] rows; total rows is the sum across datasets.
    cols_each = cols_per_dataset
    n_datasets = len(datasets)
    cols_total = cols_each
    rows_each = [max(1, math.ceil(len(s) / cols_each)) for s in per_dataset_subjects]
    rows_total = sum(rows_each) if rows_each else 1

    fig, axes, legend_ax = make_grid_with_right_legend(rows_total, cols_total)
    split_labels = list(SPLIT_ORDER)

    # stack dataset blocks vertically
    row_offset = 0
    for d_idx, subjects in enumerate(per_dataset_subjects):
        start_row = row_offset
        for i in range(rows_each[d_idx] * cols_each):
            r = start_row + (i // cols_each)
            c = i % cols_each
            ax = axes[r][c]
            if i < len(subjects):
                subject = subjects[i]
                # ensure axis is visible (avoid accidentally hidden axes)
                ax.set_axis_on()
                bar_width = 0.8 / max(1, len(model_order))
                x = np.arange(len(split_labels))
                for idx, model_name in enumerate(model_order):
                    # Get the array for this subject/model; skip if missing. We
                    # overlay models from all datasets for this subject (no
                    # duplication because subjects shared across datasets are
                    # assigned to a single dataset block above).
                    arr = models_data.get(model_name, {}).get(subject)
                    if arr is None:
                        continue
                    stats = extract_best_epoch_metrics(arr)
                    values = [stats['train'], stats['val'], stats['test']]
                    stds = [0.0 for _ in values]
                    offset = (idx - len(model_order) / 2) * bar_width + bar_width / 2
                    colors = [
                        split_color_for_model(model_name, model_colors, split)
                        for split in split_labels
                    ]
                    bars = ax.bar(
                        x + offset,
                        values,
                        bar_width,
                        label=model_name,
                        color=colors,
                        edgecolor='black',
                        yerr=stds,
                        capsize=3,
                    )
                    for b, v, s in zip(bars, values, stds):
                        xpos = b.get_x() + b.get_width() / 2
                        ypos = max(0.01, v * 0.02)
                        txt = f"{v:.2f} ± {s:.2f}"
                        face_rgb = np.array(b.get_facecolor()[:3])
                        luminance = 0.2126 * face_rgb[0] + 0.7152 * face_rgb[1] + 0.0722 * face_rgb[2]
                        text_color = 'white' if luminance < 0.5 else 'black'
                        ax.text(xpos, ypos, txt, ha='center', va='bottom', rotation=90, fontsize=7, color=text_color)
                ax.set_xticks(x, [s.upper() for s in split_labels])
                ax.set_ylabel("F1 Score")
                ax.set_title(subject)
                ax.grid(axis='y', alpha=0.25)
            else:
                ax.axis('off')
        # advance the row offset for the next dataset block
        row_offset += rows_each[d_idx]

    model_handles = [
        Patch(facecolor=split_color_for_model(m, model_colors, 'val'), label=m)
        for m in model_order
        if m in model_colors
    ]
    split_handles = make_split_patch_handles(model_order, model_colors)
    legend_handles: List[object] = model_handles.copy()
    legend_labels: List[str] = [h.get_label() for h in model_handles]
    for handle, label in split_handles:
        legend_handles.append(handle)
        legend_labels.append(label)
    if legend_handles:
        handler_map = {tuple: HandlerTuple(ndivide=None)}
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            ncol=min(4, len(legend_handles)),
            frameon=True,
            handler_map=handler_map,
            bbox_to_anchor=(0.5, 1.04),
            borderpad=0.3,
            labelspacing=0.3,
            handlelength=1.2,
            handletextpad=0.4,
            title="Legend",
        )
    fig.suptitle("Per Subject F1 at Best Validation Epoch (by dataset)")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_path = output_dir / "subjects_f1_bar.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def make_subject_grid(subjects, cols=3, sharey=False):
    rows = math.ceil(len(subjects) / cols) or 1
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * 4, rows * 3),
        squeeze=False,
        sharey=sharey,
    )
    flat_axes = axes.flatten()
    # enable grid on each subplot that will contain data to improve readability
    for i, ax in enumerate(flat_axes):
        if i < len(subjects):
            ax.grid(alpha=0.3)
        else:
            # hide unused subplots
            ax.axis('off')
    return fig, flat_axes


def extract_best_epoch_metrics(arr: np.ndarray) -> Dict[str, float]:
    val_idx = SPLIT_COLUMNS['val_f1']
    best_epoch = int(np.argmax(arr[:, val_idx]))
    return {
        'train': float(arr[best_epoch, SPLIT_COLUMNS['train_f1']]),
        'val': float(arr[best_epoch, SPLIT_COLUMNS['val_f1']]),
        'test': float(arr[best_epoch, SPLIT_COLUMNS['test_f1']]),
    }


def plot_metric_train_test(subjects, models_data, output_dir: Path, metric_prefix: str, model_order, model_colors):
    split_keys = {
        'loss': ('train_loss', 'test_loss'),
        'f1': ('train_f1', 'test_f1'),
    }[metric_prefix]
    if not subjects:
        return
    # build grid with a right-side legend column
    rows = math.ceil(len(subjects) / SUBJECT_GRID_COLS) or 1
    fig, axes_array, legend_ax = make_grid_with_right_legend(rows, SUBJECT_GRID_COLS)
    # flatten axes in row-major order to match previous make_subject_grid output
    axes = axes_array.flatten()
    ylabel = "F1" if metric_prefix == 'f1' else "Loss"
    for ax, subject in zip(axes, subjects):
        if subject is None:
            ax.axis('off')
            continue
        for model_name in model_order:
            subject_data = models_data.get(model_name, {})
            arr = subject_data.get(subject)
            if arr is None:
                continue
            train = arr[:, SPLIT_COLUMNS[split_keys[0]]]
            test = arr[:, SPLIT_COLUMNS[split_keys[1]]]
            epochs = np.arange(len(train))
            ax.plot(
                epochs,
                train,
                color=split_color_for_model(model_name, model_colors, 'train'),
                **SPLIT_LINE_KWARGS['train'],
            )
            ax.plot(
                epochs,
                test,
                color=split_color_for_model(model_name, model_colors, 'test'),
                **SPLIT_LINE_KWARGS['test'],
            )
        ax.set_title(subject)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
    model_handles = [
        Line2D([], [], color=split_color_for_model(model_name, model_colors, 'val'), lw=3, label=model_name)
        for model_name in model_order
        if model_name in model_colors
    ]
    split_handles = make_split_line_handles(model_order, model_colors, splits=('train', 'test'))
    legend_handles: List[object] = model_handles.copy()
    legend_labels: List[str] = [h.get_label() for h in model_handles]
    for handle, label in split_handles:
        legend_handles.append(handle)
        legend_labels.append(label)
    if legend_handles:
        handler_map = {tuple: HandlerTuple(ndivide=None)}
        legend_ax.legend(
            legend_handles,
            legend_labels,
            loc='center',
            ncol=1,
            frameon=True,
            title="Legend",
            handler_map=handler_map,
        )
    fig.suptitle(f"Subjects - {metric_prefix.upper()} Train/Test")
    fig.tight_layout()
    save_path = output_dir / f"subjects_{metric_prefix}_train_test.png"
    # Legend is inside the figure; save without requesting bbox_inches='tight'
    # so the subplot grid can occupy the full width.
    fig.savefig(save_path, dpi=200)
    plt.close(fig)




def collect_best_epoch_stats(models_data):
    subject_stats = {}
    for model_name, subjects in models_data.items():
        per_model = {}
        for subject, arr in subjects.items():
            per_model[subject] = extract_best_epoch_metrics(arr)
        subject_stats[model_name] = per_model
    return subject_stats


def plot_f1_bar_subjects(subjects, best_stats, output_dir: Path, model_order, model_colors):
    if not subjects:
        return
    # create a grid with a right legend column
    rows = math.ceil(len(subjects) / SUBJECT_GRID_COLS) or 1
    fig, axes_array, legend_ax = make_grid_with_right_legend(rows, SUBJECT_GRID_COLS)
    axes = axes_array.flatten()
    split_labels = list(SPLIT_ORDER)
    for ax, subject in zip(axes, subjects):
        if subject is None:
            ax.axis('off')
            continue
        bar_width = 0.8 / max(1, len(model_order))
        x = np.arange(len(split_labels))
        for idx, model_name in enumerate(model_order):
            stats = best_stats.get(model_name, {}).get(subject)
            if stats is None:
                continue
            values = [stats['train'], stats['val'], stats['test']]
            stds = [0.0 for _ in values]
            offset = (idx - len(model_order) / 2) * bar_width + bar_width / 2
            colors = [
                split_color_for_model(model_name, model_colors, split)
                for split in split_labels
            ]
            bars = ax.bar(
                x + offset,
                values,
                bar_width,
                label=model_name,
                color=colors,
                edgecolor='black',
                yerr=stds,
                capsize=3,
            )
            for b, v, s in zip(bars, values, stds):
                xpos = b.get_x() + b.get_width() / 2
                ypos = max(0.01, v * 0.02)
                txt = f"{v:.2f} ± {s:.2f}"
                face_rgb = np.array(b.get_facecolor()[:3])
                luminance = 0.2126 * face_rgb[0] + 0.7152 * face_rgb[1] + 0.0722 * face_rgb[2]
                text_color = 'white' if luminance < 0.5 else 'black'
                ax.text(xpos, ypos, txt, ha='center', va='bottom', rotation=90, fontsize=7, color=text_color)
        ax.set_xticks(x, [s.upper() for s in split_labels])
        ax.set_ylabel("F1 Score")
        ax.set_title(subject)
        ax.grid(axis='y', alpha=0.25)
    model_handles = [
        Patch(facecolor=split_color_for_model(m, model_colors, 'val'), label=m)
        for m in model_order
        if m in model_colors
    ]
    split_handles = make_split_patch_handles(model_order, model_colors)
    legend_handles: List[object] = model_handles.copy()
    legend_labels: List[str] = [h.get_label() for h in model_handles]
    for handle, label in split_handles:
        legend_handles.append(handle)
        legend_labels.append(label)
    if legend_handles:
        handler_map = {tuple: HandlerTuple(ndivide=None)}
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            ncol=min(4, len(legend_handles)),
            frameon=True,
            handler_map=handler_map,
            bbox_to_anchor=(0.5, 1.04),
            borderpad=0.3,
            labelspacing=0.3,
            handlelength=1.2,
            handletextpad=0.4,
            title="Legend",
        )
    fig.suptitle("Per Subject F1 at Best Validation Epoch")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_path = output_dir / "subjects_f1_bar.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_across_subjects_boxplot(subject_stats, output_dir: Path, model_order, model_colors):
    models = [m for m in model_order if subject_stats.get(m)]
    if not models:
        return
    splits = list(SPLIT_ORDER)
    data = []
    positions = []
    colors = []
    base_positions = np.arange(len(splits)) + 1
    offsets = np.linspace(-0.15, 0.15, len(models)) if len(models) > 1 else [0]

    for split_idx, split in enumerate(splits):
        base = base_positions[split_idx]
        for model_idx, model_name in enumerate(models):
            values = [stats[split] for stats in subject_stats.get(model_name, {}).values()]
            if not values:
                continue
            pos = base + offsets[model_idx]
            data.append(values)
            positions.append(pos)
            colors.append(split_color_for_model(model_name, model_colors, split))

    if not data:
        return

    # make_grid_with_right_legend returns (fig, axes_array, legend_ax).
    # For a 1x1 grid, extract the single Axes object from the returned array.
    fig, axes_array, legend_ax = make_grid_with_right_legend(1, 1)
    ax = axes_array.flatten()[0]
    box = ax.boxplot(data, positions=positions, widths=0.12, patch_artist=True)
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    for median in box['medians']:
        median.set_color('black')

    ax.set_xticks(base_positions, [s.upper() for s in splits])
    ax.set_xlim(0.5, len(splits) + 0.5)
    ax.set_ylabel("F1 Score")
    ax.set_title("Across Subjects F1 Distribution")
    ax.grid(axis='y', alpha=0.25)
    model_handles = [
        Line2D([0], [0], color=split_color_for_model(model, model_colors, 'val'), lw=4, label=model)
        for model in models
        if model in model_colors
    ]
    split_handles = make_split_patch_handles(models, model_colors)
    legend_handles: List[object] = model_handles.copy()
    legend_labels: List[str] = [h.get_label() for h in model_handles]
    for handle, label in split_handles:
        legend_handles.append(handle)
        legend_labels.append(label)
    if legend_handles:
        handler_map = {tuple: HandlerTuple(ndivide=None)}
        legend_ax.legend(
            legend_handles,
            legend_labels,
            title="Legend",
            loc='center',
            frameon=True,
            handler_map=handler_map,
        )
    fig.tight_layout()
    save_path = output_dir / "across_subjects_f1_boxplot.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_across_subjects_bar(subject_stats, output_dir: Path, model_order, model_colors):
    models = [m for m in model_order if subject_stats.get(m)]
    if not models:
        return
    splits = list(SPLIT_ORDER)
    x = np.arange(len(splits))
    width = 0.8 / len(models)

    # Use the axes array and extract the single Axes for plotting.
    fig, axes_array, legend_ax = make_grid_with_right_legend(1, 1)
    ax = axes_array.flatten()[0]
    all_bars = []
    for idx, model_name in enumerate(models):
        means, stds = [], []
        for split in splits:
            values = [stats[split] for stats in subject_stats.get(model_name, {}).values()]
            if values:
                means.append(np.mean(values))
                stds.append(np.std(values))
            else:
                means.append(np.nan)
                stds.append(0.0)
        offset = (idx - (len(models) - 1) / 2) * width
        colors = [split_color_for_model(model_name, model_colors, split) for split in splits]
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=model_name,
            color=colors,
            edgecolor='black',
        )
        all_bars.append((bars, means, stds))

    ax.set_xticks(x, [s.upper() for s in splits])
    ax.set_ylabel("F1 Score")
    ax.set_title("Across Subjects Mean ± Std F1")
    ax.grid(axis='y', alpha=0.25)
    legend_items: List[Patch] = []
    legend_labels: List[str] = []
    seen_datasets = set()
    for model in models:
        if model not in model_colors:
            continue
        dataset_name = model.split(" | ")[0]
        if dataset_name in seen_datasets:
            continue
        seen_datasets.add(dataset_name)
        legend_items.append(Patch(facecolor=split_color_for_model(model, model_colors, 'val')))
        legend_labels.append(dataset_name)
    if legend_items:
        legend_ax.legend(
            legend_items,
            legend_labels,
            title="Datasets",
            loc='center',
            frameon=True,
        )
    fig.tight_layout()
    save_path = output_dir / "across_subjects_f1_bar.png"
    # annotate bars with mean ± std vertically inside each bar
    for bars, means, stds in all_bars:
        for b, m, s in zip(bars, means, stds):
            xpos = b.get_x() + b.get_width() / 2
            ypos = max(0.01, m * 0.02)
            txt = f"{m:.2f} ± {s:.2f}"
            # choose contrasting color for text
            try:
                face_rgb = b.get_facecolor()[:3]
                text_color = 'white' if np.mean(face_rgb) < 0.7 else 'black'
            except Exception:
                text_color = 'black'
            ax.text(xpos, ypos, txt, ha='center', va='bottom', rotation=90, fontsize=8, color=text_color)

    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def collect_models_data(dataset_models: Dict[str, List[str]], training_root: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Loads metrics for every dataset/model entry and flattens them into a single dictionary keyed by
    'DATASET | MODEL' so downstream plotting can show cross-dataset comparisons in one figure.
    """
    models_data = {}
    for dataset, models in dataset_models.items():
        for model_name in models:
            if not model_name:
                continue
            label = f"{dataset} | {model_name}"
            models_data[label] = load_metrics(training_root, dataset, model_name)
    return models_data


def main():
    dataset_models = {dataset: list(models) for dataset, models in DATASET_MODELS.items()}
    training_root = TRAINING_ROOT
    output_dir = OUTPUT_ROOT
    prepare_output_dir(output_dir)

    models_data = collect_models_data(dataset_models, training_root)
    if not models_data:
        raise SystemExit("No dataset/model combinations configured. Please update DATASET_MODELS.")

    model_order = list(models_data.keys())
    print("Analyzing combinations:")
    for label in model_order:
        print(f" - {label}")

    subjects = get_subjects(models_data)
    # arrange_subject_order expects dataset->model keys that match the keys used in models_data
    # models_data keys are labeled as "{dataset} | {model_name}" by collect_models_data, so
    # build a matching mapping and pass that to arrange_subject_order.
    labeled_dataset_models = {
        dataset: [f"{dataset} | {m}" for m in models if m]
        for dataset, models in dataset_models.items()
    }
    subject_order = arrange_subject_order(models_data, subjects, labeled_dataset_models, cols=SUBJECT_GRID_COLS)
    per_subject_dir = output_dir / "per_subject"
    prepare_output_dir(per_subject_dir)

    model_colors = get_model_colors(model_order)

    # Per-subject plots: arrange dataset blocks side-by-side so that subjects
    # coming from the FreshMotor dataset appear to the right of the
    # BallSqueezingHD_modified subjects. Use the *_multi functions which build
    # one large figure with a block per dataset.
    plot_metric_train_test_multi(labeled_dataset_models, models_data, per_subject_dir, metric_prefix='loss', model_order=model_order, model_colors=model_colors)
    plot_metric_train_test_multi(labeled_dataset_models, models_data, per_subject_dir, metric_prefix='f1', model_order=model_order, model_colors=model_colors)

    # Summary stats and across-subject figures (F1-based summaries)
    best_stats = collect_best_epoch_stats(models_data)
    # per-dataset block bar plot (FreshMotor block will appear on the right)
    plot_f1_bar_subjects_multi(labeled_dataset_models, models_data, per_subject_dir, model_order=model_order, model_colors=model_colors)

    plot_across_subjects_boxplot(best_stats, output_dir, model_order=model_order, model_colors=model_colors)
    plot_across_subjects_bar(best_stats, output_dir, model_order=model_order, model_colors=model_colors)

    print(f"Analysis complete. Figures saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
