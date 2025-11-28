import json
import torch
import pickle
import numpy as np
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
plt.style.use('ggplot')
from pathlib import Path
from torch import nn
import torch.nn as nn
import torch
import os
from torch import optim
import os

from models import CNN2D_BaselineV2, CNN2DModel, Dataset, PreloadedDataset

torch.cuda.is_available()

# !pip install xarray
import xarray as xr

DATASET_ROOT = Path("/home/orabe/sparse_to_dense_fnirs/datasets/processed")
DENSE_DATASET_NAME = "BallSqueezingHD_modified"
SPARSE_DATASET_NAME = "FreshMotor"
SPARSE_SAMPLE_RATIO = 0.20  # fraction of sparse dataset to mix into dense training set
SPARSE_SAMPLE_SEED = 1337

DATASET_CONFIG = {
    # Dense BallSqueezingHD_modified data drives all evaluation splits.
    "BallSqueezingHD_modified": {
        "role": "dense",
        "train_sessions": {'run-1', 'run-2'},
        "validation_sessions": {'run-3'},
        "test_sessions": {'run-3'},
        "frequencies": {
            "train": [0.2, 0.5, 0.7],
            "validation": [0.5],
            "test": [0.5],
        },
        "usage": {"train": True, "validation": True, "test": True},
    },
    # FreshMotor acts as sparse data augmentation and must never leak into val/test.
    "FreshMotor": {
        "role": "sparse",
        "train_sessions": {'run-left2s', 'run-right2s', 'run-left3s', 'run-right3s'},
        "validation_sessions": set(),
        "test_sessions": set(),
        "frequencies": {
            "train": [0.2, 0.5, 0.7],
            "validation": [],
            "test": [],
        },
        "usage": {"train": True, "validation": False, "test": False},
    },
}


def format_lr_tag(lr: float) -> str:
    """Return learning rate in compact scientific notation (e.g., 1e-4)."""
    tag = f"{lr:.0e}".replace('+', '')
    return tag.replace('e-0', 'e-').replace('e+0', 'e+')


def build_model(model_spec):
    """Instantiate the selected model."""
    return model_spec['builder']()


def make_dataset(file_paths, preload):
    """Create dataset, optionally preloading all data into RAM.

    Args:
        file_paths: Iterable of filesystem paths.
        preload: If True, eagerly load all samples into RAM.
    """
    if isinstance(file_paths, np.ndarray):
        file_paths = file_paths.tolist()
    file_paths = list(file_paths)

    if preload:
        return PreloadedDataset(file_paths, pin_memory=True)
    return Dataset(file_paths)


def build_loader(file_paths, batch_size, shuffle=True, preload=True):
    """Create DataLoader for the given file paths."""
    dataset = make_dataset(file_paths, preload=preload)
    params = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': 0 if preload else 4,
        'pin_memory': True,
    }
    return torch.utils.data.DataLoader(dataset, **params)


def load_meta_events(dataset_name: str, freqs) -> dict:
    """Load meta-event dictionaries for each requested frequency."""
    base_dir = DATASET_ROOT / dataset_name
    meta_events = {}
    for freq in freqs:
        freq_str = f"{freq:g}"
        meta_path = base_dir / f"frq{freq_str}" / f"meta_event_{freq_str}.pkl"
        with open(meta_path, 'rb') as handle:
            meta_events[freq] = pickle.load(handle)
    return meta_events


def load_files_to_sessions(dataset_name: str) -> dict:
    """Load the files-to-sessions mapping for the given dataset."""
    mapping_path = DATASET_ROOT / dataset_name / "files_to_sessions.pkl"
    with open(mapping_path, 'rb') as handle:
        return pickle.load(handle)


def collect_subject_files(meta_events, files_to_sessions, allowed_sessions):
    """Return per-subject lists of files filtered by allowed sessions (if provided)."""
    subject_files = {}
    for freq_meta in meta_events.values():
        for subject, files in freq_meta.items():
            for file_path in files:
                run_name = files_to_sessions.get(file_path)
                if run_name is None:
                    raise KeyError(f"Missing run mapping for file {file_path}")
                if allowed_sessions and run_name not in allowed_sessions:
                    continue
                subject_files.setdefault(subject, []).append(file_path)
    return subject_files


def read_segment_label(segment_path: str) -> int:
    with open(segment_path, 'rb') as handle:
        segment = pickle.load(handle)
    return int(segment['class'])


def summarize_label_counts(subject_files, files_to_sessions):
    """Return label statistics per subject/run and overall."""
    total = {"segments": 0, "per_class": {}}
    per_subject = {}
    per_run = {}

    for subject, files in subject_files.items():
        subj_stats = {"segments": 0, "per_class": {}}
        for fp in files:
            label = str(read_segment_label(fp))
            run_name = files_to_sessions.get(fp, "unknown")

            subj_stats["segments"] += 1
            subj_stats["per_class"][label] = subj_stats["per_class"].get(label, 0) + 1
            run_stats = per_run.setdefault(run_name, {"segments": 0, "per_class": {}})
            run_stats["segments"] += 1
            run_stats["per_class"][label] = run_stats["per_class"].get(label, 0) + 1
            total["segments"] += 1
            total["per_class"][label] = total["per_class"].get(label, 0) + 1
        per_subject[subject] = subj_stats

    return {
        "per_subject": per_subject,
        "per_run": per_run,
        "total": total,
    }


def stratified_subject_sample(subject_files, ratio, rng):
    """Sample roughly uniform amount of files per subject according to ratio."""
    if ratio <= 0 or not subject_files:
        return [], {}

    total_candidates = sum(len(files) for files in subject_files.values())
    if total_candidates == 0:
        return [], {}
    if ratio >= 1:
        counts = {sub: len(files) for sub, files in subject_files.items()}
        flattened = [fp for files in subject_files.values() for fp in files]
        return flattened, counts

    target = int(round(total_candidates * ratio))
    target = max(1, min(target, total_candidates))

    pools = {}
    for subject, files in subject_files.items():
        if files:
            pools[subject] = rng.permutation(files).tolist()
    if not pools:
        return [], {}

    subject_ids = list(pools.keys())
    rng.shuffle(subject_ids)
    base_quota = target // len(subject_ids)
    selected = []
    counts = {subject: 0 for subject in subject_ids}

    for subject in subject_ids:
        pool = pools[subject]
        take = min(base_quota, len(pool))
        if take:
            selected.extend(pool[:take])
            counts[subject] += take
            pools[subject] = pool[take:]

    taken = sum(counts.values())
    remaining = target - taken
    while remaining > 0:
        available = [subject for subject in subject_ids if pools[subject]]
        if not available:
            break
        rng.shuffle(available)
        for subject in available:
            if remaining == 0 or not pools[subject]:
                continue
            selected.append(pools[subject].pop())
            counts[subject] += 1
            remaining -= 1
            if remaining == 0:
                break

    counts = {sub: cnt for sub, cnt in counts.items() if cnt > 0}
    return selected, counts


def filter_files_by_freq(file_paths, freq_tags):
    """Keep only file paths containing at least one of the provided frequency tags."""
    if not freq_tags:
        return list(file_paths)
    tags = set(freq_tags)
    return [fp for fp in file_paths if any(tag in fp for tag in tags)]


def split_dense_subject_data(subject, meta_events, files_to_sessions, train_sessions, val_sessions, test_sessions, val_freqs, test_freqs):
    """Return train/val/test dense files for the LOSO fold excluding the provided subject."""
    train_files, val_files = [], []
    for freq_meta in meta_events.values():
        for sub, files in freq_meta.items():
            if sub == subject:
                continue
            for fp in files:
                run_name = files_to_sessions.get(fp)
                if run_name is None:
                    raise KeyError(f"Missing run mapping for file {fp}")
                if run_name in train_sessions:
                    train_files.append(fp)
                elif run_name in val_sessions:
                    val_files.append(fp)
    val_tags = [f"frq{freq:g}" for freq in val_freqs]
    val_files = filter_files_by_freq(val_files, val_tags)

    # Test data: only the withheld subject, dense test sessions, allowed frequencies.
    test_candidates = []
    for freq in test_freqs:
        freq_tag = f"frq{freq:g}"
        subject_entries = meta_events.get(freq, {}).get(subject, [])
        for fp in subject_entries:
            run_name = files_to_sessions.get(fp)
            if run_name in test_sessions and freq_tag in fp:
                test_candidates.append(fp)

    return np.array(train_files), np.array(val_files), np.array(test_candidates)


def main():
    model_variants = {
        'baseline': {
            'label': 'CNN2D_BaselineV2',
            'builder': CNN2D_BaselineV2,
        },
        'cnn2d': {
            'label': 'CNN2DModel',
            'builder': lambda: CNN2DModel(num_classes=2),
        },
    }

    lr = 1e-3
    batch_size = 32
    use_preloaded_dataset = True
    dense_dataset_name = DENSE_DATASET_NAME
    sparse_dataset_name = SPARSE_DATASET_NAME if SPARSE_SAMPLE_RATIO > 0 else None
    # selected_model_key = 'baseline'
    selected_model_key = 'cnn2d'

    if selected_model_key not in model_variants:
        raise ValueError(f"Unknown model key '{selected_model_key}'. Available: {list(model_variants)}")

    model_spec = model_variants[selected_model_key]
    lr_tag = format_lr_tag(lr)
    mix_suffix = f"_mix{int(round(SPARSE_SAMPLE_RATIO * 100))}" if sparse_dataset_name else ""
    model_name = f"{model_spec['label']}_lr{lr_tag}{mix_suffix}"

    training_dir_name = dense_dataset_name if not sparse_dataset_name else f"{dense_dataset_name}_plus_{sparse_dataset_name}"
    training_root = os.path.join("training", training_dir_name)
    experiment_root = os.path.join(training_root, model_name)
    models_dir = os.path.join(experiment_root, 'models')
    loss_dir = os.path.join(experiment_root, 'loss')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(loss_dir, exist_ok=True)
    log_json_path = os.path.join(experiment_root, 'data_usage.json')

    dense_cfg = DATASET_CONFIG.get(dense_dataset_name)
    if not dense_cfg:
        raise ValueError(f"No configuration for dense dataset '{dense_dataset_name}'")
    if not (dense_cfg["usage"]["validation"] and dense_cfg["usage"]["test"]):
        raise ValueError("Dense dataset must support validation and test usage.")
    dense_train_freqs = dense_cfg["frequencies"]["train"]
    dense_val_freqs = dense_cfg["frequencies"]["validation"]
    dense_test_freqs = dense_cfg["frequencies"]["test"]
    if not dense_train_freqs:
        raise ValueError("Dense dataset must provide at least one training frequency.")
    if not dense_val_freqs:
        raise ValueError("Dense dataset must provide at least one validation frequency.")
    if not dense_test_freqs:
        raise ValueError("Dense dataset must provide at least one test frequency.")
    dense_freqs_to_load = sorted(set(dense_train_freqs + dense_val_freqs + dense_test_freqs))
    dense_meta_events = load_meta_events(dense_dataset_name, dense_freqs_to_load)
    dense_files_to_sessions = load_files_to_sessions(dense_dataset_name)
    train_sessions = dense_cfg["train_sessions"]
    validation_sessions = dense_cfg["validation_sessions"]
    test_sessions = dense_cfg["test_sessions"]
    log_data = {
        "model_name": model_name,
        "learning_rate": lr,
        "learning_rate_tag": lr_tag,
        "sparse_ratio": SPARSE_SAMPLE_RATIO if sparse_dataset_name else 0.0,
        "dense_dataset": {
            "name": dense_dataset_name,
            "role": dense_cfg["role"],
            "train_sessions": sorted(train_sessions),
            "validation_sessions": sorted(validation_sessions),
            "test_sessions": sorted(test_sessions),
            "frequencies": {
                "train": dense_train_freqs,
                "validation": dense_val_freqs,
                "test": dense_test_freqs,
            },
        },
        "sparse_dataset": None,
        "folds": [],
    }

    sparse_rng = None
    sparse_subject_files = {}
    if sparse_dataset_name:
        sparse_cfg = DATASET_CONFIG.get(sparse_dataset_name)
        if not sparse_cfg:
            raise ValueError(f"No configuration for sparse dataset '{sparse_dataset_name}'")
        if not sparse_cfg["usage"]["train"]:
            raise ValueError(f"Sparse dataset '{sparse_dataset_name}' is not marked for training usage.")
        sparse_train_freqs = sparse_cfg["frequencies"]["train"]
        if not sparse_train_freqs:
            raise ValueError(f"Sparse dataset '{sparse_dataset_name}' must provide training frequencies.")
        sparse_rng = np.random.default_rng(SPARSE_SAMPLE_SEED)
        sparse_meta_events = load_meta_events(sparse_dataset_name, sparse_train_freqs)
        sparse_files_to_sessions = load_files_to_sessions(sparse_dataset_name)
        sparse_train_sessions = sparse_cfg["train_sessions"]
        sparse_subject_files = collect_subject_files(sparse_meta_events, sparse_files_to_sessions, sparse_train_sessions)
        sparse_stats = summarize_label_counts(sparse_subject_files, sparse_files_to_sessions)
        log_data["sparse_dataset"] = {
            "name": sparse_dataset_name,
            "role": sparse_cfg["role"],
            "train_sessions": sorted(sparse_train_sessions),
            "frequencies": {"train": sparse_train_freqs},
            "ratio": SPARSE_SAMPLE_RATIO,
            "total_segments": sparse_stats["total"]["segments"],
            "label_stats": sparse_stats,
        }
    else:
        sparse_stats = {}

    dense_subjects = sorted(dense_meta_events[dense_train_freqs[0]].keys())

    # train-data
    for REMOVE_SUB in dense_subjects: #iterate over the subjects in a LOSO evaluation. 
        train_data_dense, validation_data, test_data = split_dense_subject_data(
            REMOVE_SUB,
            dense_meta_events,
            dense_files_to_sessions,
            train_sessions,
            validation_sessions,
            test_sessions,
            dense_val_freqs,
            dense_test_freqs,
        )

        sparse_subset = []
        sparse_counts = {}
        if sparse_rng and sparse_subject_files:
            sparse_subset, sparse_counts = stratified_subject_sample(sparse_subject_files, SPARSE_SAMPLE_RATIO, sparse_rng)

        train_combined = train_data_dense.tolist()
        train_combined.extend(sparse_subset)
        train_data = np.array(train_combined)

        train_summary = (
            f"Fold remove-subject {REMOVE_SUB}: train total={train_data.shape[0]} "
            f"(dense={train_data_dense.shape[0]}, sparse={len(sparse_subset)}), "
            f"validate={validation_data.shape[0]}, test={len(test_data)}"
        )
        print(train_summary)
        if sparse_subset:
            sparse_summary = ', '.join(f"{sub}:{cnt}" for sub, cnt in sorted(sparse_counts.items()))
            print(f"Sparse augmentation sample counts -> {sparse_summary}")
        cuda_available = torch.cuda.is_available()
        print('CUDA:', cuda_available)

        fold_entry = {
            "removed_subject": REMOVE_SUB,
            "train": {
                "total": int(train_data.shape[0]),
                "dense": int(train_data_dense.shape[0]),
                "sparse": int(len(sparse_subset)),
            },
            "validation_segments": int(validation_data.shape[0]),
            "test_segments": int(len(test_data)),
            "sparse_sample_counts": sparse_counts,
            "sparse_sample_total": int(len(sparse_subset)),
            "cuda_available": cuda_available,
        }
        log_data["folds"].append(fold_entry)
        with open(log_json_path, 'w', encoding='utf-8') as handle:
            json.dump(log_data, handle, indent=2)

        # Dataloaders (preloaded by default for speed)
        training_generator = build_loader(train_data, batch_size=batch_size, shuffle=True, preload=use_preloaded_dataset)
        validation_generator = build_loader(validation_data, batch_size=batch_size, shuffle=True, preload=use_preloaded_dataset)
        testing_generator = build_loader(test_data, batch_size=batch_size, shuffle=True, preload=use_preloaded_dataset)

        # model
        model = build_model(model_spec)
        model_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        fold_entry["model_parameter_count"] = int(model_param_count)
        print('number of parameters:', model_param_count)

        model.cuda()
        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, betas=(0.9, 0.999))
        loss_function = nn.CrossEntropyLoss()

        mats = []
        f1_max = -np.inf
        for epoch in range(200):
            print('\nEpoch-----------{}------{}'.format(epoch, model_name))

            model.train()
            train_f1, train_loss = [], []
            for it, (x, y) in enumerate(training_generator):
                optim.zero_grad()
                
                #x = x.flatten(1, 2)
                y_hat = model(x.cuda())
                loss = loss_function(y_hat, y.cuda())
                loss.backward()
                optim.step()

                f1 = f1_score(y.cpu().numpy(), y_hat.argmax(dim=-1).detach().cpu().numpy(), average='micro')
                train_f1.append(f1)
                train_loss.append(loss.item())
                print('\r[{:04d}] loss: {:.2f} f1-score: {:.2f}'.format(it, loss.item(), f1), end='')

            print('\n-----Train- loss {:.4f} and f1: {:.2f}'.format(np.mean(train_loss), np.mean(train_f1)))

            model.eval()
            val_loss, val_f1= [], []
            for it, (x, y) in enumerate(validation_generator):
                
                #x = x.flatten(1, 2)
                y_hat = model(x.cuda())
                loss = loss_function(y_hat, y.cuda())
                f1 = f1_score(y.cpu().numpy(), y_hat.argmax(dim=-1).detach().cpu().numpy(), average='micro')
                print('\r[{:04d}] validation loss: {:.2f} f1-score: {:.2f}'.format(it,loss.item(), f1), end='')
                val_f1.append(f1)
                val_loss.append(loss.item())
            print('\n-----Validation- loss {:.4f} and f1: {:.2f}'.format(np.mean(val_loss), np.mean(val_f1)))
            
            #save-the-model based on validation data
            if np.mean(val_f1) > f1_max:
                print('the performance increased from:', f1_max, ' to ', np.mean(val_f1))
                f1_max = np.mean(val_f1)
                torch.save(
                    model.state_dict(),
                    os.path.join(models_dir, 'model_{}_{}.tm'.format(model_name, REMOVE_SUB))
                )

            test_loss, test_f1= [], []
            for it, (x, y) in enumerate(testing_generator):
                #x = x.flatten(1, 2)
                y_hat = model(x.cuda())
                loss = loss_function(y_hat, y.cuda())
                f1 = f1_score(y.cpu().numpy(), y_hat.argmax(dim=-1).detach().cpu().numpy(), average='micro')
                print('\r[{:04d}] testing loss: {:.2f} f1-score: {:.2f}'.format(it,loss.item(), f1), end='')
                test_f1.append(f1)
                test_loss.append(loss.item())
            print('\n-----LOSO Test- loss {:.4f} and f1: {:.2f}'.format(np.mean(test_loss), np.mean(test_f1)))

            mats.append([np.mean(train_loss), np.mean(train_f1), np.mean(val_loss), np.mean(val_f1), np.mean(test_loss), np.mean(test_f1)])
            temp = np.array(mats)
            
            np.save(
                os.path.join(loss_dir, 'mats_{}_{}'.format(model_name, REMOVE_SUB)),
                np.array(mats)
            )

        fold_entry["epochs_ran"] = len(mats)
        fold_entry["best_val_f1"] = float(f1_max if f1_max != -np.inf else float("nan"))
        with open(log_json_path, 'w', encoding='utf-8') as handle:
            json.dump(log_data, handle, indent=2)

    print('Training completed.')

if __name__ == "__main__":
    main()
