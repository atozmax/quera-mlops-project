from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import Settings
from .data import DatasetSplit


@dataclass
class TrainingBundle:
    preprocessor_pipeline: Pipeline
    model: Any
    inference_pipeline: Pipeline
    model_family: str
    candidate_name: str
    resampling_strategy: str
    model_params: dict[str, Any]
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray
    y_train_resampled: pd.Series
    metrics: dict[str, float]
    classification_report: dict[str, Any]
    confusion_matrix: list[list[int]]
    feature_names: list[str]
    report_dir: Path


def build_preprocessor(settings: Settings) -> ColumnTransformer:
    numeric_transformer = Pipeline([("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        [
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, settings.numeric_columns),
            ("cat", categorical_transformer, settings.categorical_columns),
        ],
        remainder="drop",
    )


def _resample_training_data(
    X_train_transformed: np.ndarray,
    y_train: pd.Series,
    strategy: str,
    random_state: int,
) -> tuple[np.ndarray, pd.Series]:
    if strategy == "none":
        return np.asarray(X_train_transformed), y_train.reset_index(drop=True)
    if strategy == "oversample_only":
        sampler = RandomOverSampler(random_state=random_state)
        X_resampled, y_resampled = sampler.fit_resample(
            X_train_transformed,
            y_train,
        )
        return np.asarray(X_resampled), pd.Series(
            y_resampled,
            name=y_train.name,
        )
    raise ValueError(f"Unsupported resampling strategy: {strategy}")


def _train_model(
    split: DatasetSplit,
    settings: Settings,
    model: Any,
    model_family: str,
    candidate_name: str,
    resampling_strategy: str,
    model_params: dict[str, Any],
    report_dir: Path,
) -> TrainingBundle:
    preprocessor = build_preprocessor(settings)
    X_train_transformed = np.asarray(
        preprocessor.fit_transform(split.X_train, split.y_train)
    )
    X_test_transformed = np.asarray(preprocessor.transform(split.X_test))

    X_train_resampled, y_train_resampled = _resample_training_data(
        X_train_transformed=X_train_transformed,
        y_train=split.y_train,
        strategy=resampling_strategy,
        random_state=settings.random_state,
    )

    model.fit(X_train_resampled, y_train_resampled)
    probabilities = np.asarray(model.predict_proba(X_test_transformed)[:, 1])
    predictions = (probabilities >= settings.prediction_threshold).astype(int)

    metrics = calculate_metrics(split.y_test, predictions, probabilities)
    report = classification_report(
        split.y_test,
        predictions,
        digits=6,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(split.y_test, predictions)
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    preprocessor_pipeline = Pipeline([("preprocess", preprocessor)])
    inference_pipeline = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    write_evaluation_artifacts(
        report_dir=report_dir,
        y_true=split.y_test,
        predictions=predictions,
        probabilities=probabilities,
        metrics=metrics,
        report=report,
        matrix=matrix,
        feature_names=feature_names,
        settings=settings,
        split=split,
        model_family=model_family,
        candidate_name=candidate_name,
        resampling_strategy=resampling_strategy,
        model_params=model_params,
        feature_importances=getattr(model, "feature_importances_", None),
    )

    return TrainingBundle(
        preprocessor_pipeline=preprocessor_pipeline,
        model=model,
        inference_pipeline=inference_pipeline,
        model_family=model_family,
        candidate_name=candidate_name,
        resampling_strategy=resampling_strategy,
        model_params=dict(model_params),
        X_train_transformed=X_train_transformed,
        X_test_transformed=X_test_transformed,
        y_train_resampled=y_train_resampled,
        metrics=metrics,
        classification_report=report,
        confusion_matrix=matrix.astype(int).tolist(),
        feature_names=feature_names,
        report_dir=report_dir,
    )


def train_selected_model(split: DatasetSplit, settings: Settings) -> TrainingBundle:
    model_params = settings.model_params
    model_params["random_state"] = settings.random_state
    model = XGBClassifier(**model_params)
    return _train_model(
        split=split,
        settings=settings,
        model=model,
        model_family=settings.model_family,
        candidate_name=settings.model_name,
        resampling_strategy=settings.resampling_strategy,
        model_params=model_params,
        report_dir=settings.xgboost_report_dir,
    )


def train_random_forest_model(
    split: DatasetSplit,
    settings: Settings,
) -> TrainingBundle:
    model_params = settings.baseline_model_params
    model_params["random_state"] = settings.random_state
    model = RandomForestClassifier(**model_params)
    return _train_model(
        split=split,
        settings=settings,
        model=model,
        model_family=settings.baseline_model_family,
        candidate_name=settings.baseline_model_name,
        resampling_strategy=settings.baseline_resampling_strategy,
        model_params=model_params,
        report_dir=settings.baseline_report_dir,
    )


def calculate_metrics(
    y_true: pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    return {
        "test_accuracy": float(accuracy_score(y_true, predictions)),
        "test_precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "test_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "test_f1": float(f1_score(y_true, predictions, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_true, probabilities)),
        "test_pr_auc": float(average_precision_score(y_true, probabilities)),
    }


def write_evaluation_artifacts(
    report_dir: Path,
    y_true: pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    metrics: dict[str, float],
    report: dict[str, Any],
    matrix: np.ndarray,
    feature_names: list[str],
    settings: Settings,
    split: DatasetSplit,
    model_family: str,
    candidate_name: str,
    resampling_strategy: str,
    model_params: dict[str, Any],
    feature_importances: Any = None,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (report_dir / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (report_dir / "confusion_matrix.json").write_text(
        json.dumps(matrix.astype(int).tolist(), indent=2), encoding="utf-8"
    )
    (report_dir / "feature_names.json").write_text(
        json.dumps(feature_names, indent=2), encoding="utf-8"
    )
    (report_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "config_path": str(settings.config_path),
                "feature_table": settings.feature_table,
                "dataset_version": settings.dataset_version,
                "candidate_name": candidate_name,
                "model_family": model_family,
                "prediction_threshold": settings.prediction_threshold,
                "resampling_strategy": resampling_strategy,
                "model_params": model_params,
                "split": split.metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix)
    axis.set_title("Confusion matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    for row in range(2):
        for column in range(2):
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr, label=f"AUC={metrics['test_roc_auc']:.4f}")
    axis.plot([0, 1], [0, 1], linestyle="--")
    axis.set_title("ROC curve")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision, label=f"AP={metrics['test_pr_auc']:.4f}")
    axis.set_title("Precision-recall curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    pd.DataFrame(
        {
            "threshold": np.append(thresholds, np.nan),
            "precision": precision,
            "recall": recall,
        }
    ).to_csv(report_dir / "threshold_analysis.csv", index=False)

    predictions_frame = split.test_context.reset_index(drop=True).copy()
    predictions_frame["actual"] = np.asarray(y_true)
    predictions_frame["prediction"] = predictions
    predictions_frame["late_probability"] = probabilities
    predictions_frame["error_type"] = np.select(
        [
            (predictions_frame["actual"] == 1)
            & (predictions_frame["prediction"] == 0),
            (predictions_frame["actual"] == 0)
            & (predictions_frame["prediction"] == 1),
        ],
        ["false_negative", "false_positive"],
        default="correct",
    )
    predictions_frame.to_csv(report_dir / "test_predictions.csv", index=False)
    predictions_frame.loc[
        predictions_frame["error_type"] != "correct"
    ].to_csv(report_dir / "error_analysis.csv", index=False)

    if feature_importances is not None:
        importance_frame = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": np.asarray(feature_importances, dtype=float),
            }
        ).sort_values("importance", ascending=False)
        importance_frame.to_csv(report_dir / "feature_importance.csv", index=False)
