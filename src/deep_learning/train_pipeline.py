"""Training loop: 3 seeds per model, tuning on VAL only, TEST evaluated once per seed."""
import os
import random
import time

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks

from deep_learning.evaluation import (
    compute_metrics,
    find_best_threshold_on_val,
    plot_training_curves,
)

SEEDS = [42, 123, 2026]

METRIC_KEYS = [
    "accuracy", "roc_auc", "macro_f1",
    "precision_class0", "recall_class0", "f1_class0",
    "precision_class1", "recall_class1", "f1_class1",
    "runtime_sec",
]


def set_all_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def run_experiment(
    model_label,
    model_builder,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    use_class_weight=False,
    tune_threshold=False,
    use_lr_scheduler=False,
    max_epochs=500,
    batch_size=32,
    seeds=SEEDS,
):
    seed_results = []
    best_val_auc = -1.0
    best_artifacts = {}

    class_weight_dict = None
    if use_class_weight:
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
        class_weight_dict = {0: float(w[0]), 1: float(w[1])}

    print(f"\n{'=' * 90}\nTraining Model: {model_label} | Seeds: {seeds}\n{'=' * 90}")

    for seed in seeds:
        set_all_seeds(seed)
        model = model_builder(X_train.shape[1])

        cb_list = [
            callbacks.EarlyStopping(
                monitor="val_auc" if use_class_weight else "val_loss",
                mode="max" if use_class_weight else "min",
                patience=15 if use_class_weight else 10,
                restore_best_weights=True,
                verbose=0,
            )
        ]
        if use_lr_scheduler:
            cb_list.append(callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=0
            ))

        t0 = time.perf_counter()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=max_epochs, batch_size=batch_size,
            class_weight=class_weight_dict, callbacks=cb_list, verbose=0,
        )
        runtime_sec = time.perf_counter() - t0

        # Validation: AUC + optional threshold tuning (VAL ONLY)
        val_probs = model.predict(X_val, verbose=0).ravel()
        val_auc = compute_metrics(y_val, val_probs)["roc_auc"]
        thresh = find_best_threshold_on_val(y_val, val_probs)[0] if tune_threshold else 0.50

        # Single evaluation on TEST
        test_probs = model.predict(X_test, verbose=0).ravel()
        m = compute_metrics(y_test, test_probs, threshold=thresh)
        m.update(seed=seed, val_auc=val_auc,
                 epochs_trained=len(history.history["loss"]),
                 runtime_sec=float(runtime_sec))
        seed_results.append(m)

        print(
            f"  [Seed {seed}] Epochs: {m['epochs_trained']:3d} | Time: {runtime_sec:5.2f}s | "
            f"Thresh: {thresh:.2f} | Acc: {m['accuracy']:.4f} | AUC: {m['roc_auc']:.4f} | "
            f"C0-F1: {m['f1_class0']:.4f} | C1-Rec: {m['recall_class1']:.4f} | "
            f"C1-F1: {m['f1_class1']:.4f} | Macro-F1: {m['macro_f1']:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_artifacts = {
                "model": model, "history": history, "test_probs": test_probs,
                "test_metrics": m, "threshold": thresh, "seed": seed,
            }

    plot_training_curves(best_artifacts["history"], model_label)
    print(f"\nBest Validation Seed ({best_artifacts['seed']}) Per-Class Test Report:")
    print(best_artifacts["test_metrics"]["report_str"])

    summary = {"Model": model_label}
    for k in METRIC_KEYS:
        vals = [r[k] for r in seed_results]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))
    return summary, best_artifacts
