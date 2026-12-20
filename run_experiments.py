"""Сравнение моделей Wine в MLflow.

Скрипт скачивает версию ClearML Dataset, проверяет SHA-256 файла wine.csv,
обучает несколько конфигураций и выбирает лучшую по validation.
Test считается один раз, уже после выбора.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

# Подсказка MLflow для агентов только шумит в учебном запуске
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import warnings

import matplotlib

# Сервер без окна: график только сохраняем в файл
matplotlib.use("Agg")
# Целевая переменная целочисленная, предупреждение MLflow здесь ожидаемо
warnings.filterwarnings("ignore", category=UserWarning, module="mlflow.types.utils")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Одно зерно на split и на все модели
RANDOM_STATE = 42
# MLflow 3 сохраняет sklearn через skops и просит явно доверять узлам дерева
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
EXPERIMENT_NAME = "miit-mlops-practice-4-redkinAM"
SURNAME = "redkinAM"

# Одинаковый набор метрик во всех запусках
METRIC_NAMES = [
    "accuracy",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
]

# Конфигурации различаются по смыслу, а не одной косметической константой
CONFIGS = [
    {
        "run_name": "logreg-c0.1-lbfgs",
        "model_family": "logistic_regression",
        "model_type": "LogisticRegression",
        "params": {
            "C": 0.1,
            "solver": "lbfgs",
            "max_iter": 200,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "logreg-c1-lbfgs",
        "model_family": "logistic_regression",
        "model_type": "LogisticRegression",
        "params": {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 500,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "logreg-c10-saga",
        "model_family": "logistic_regression",
        "model_type": "LogisticRegression",
        "params": {
            "C": 10.0,
            "solver": "saga",
            "max_iter": 2000,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "rf-shallow",
        "model_family": "random_forest",
        "model_type": "RandomForestClassifier",
        "params": {
            "n_estimators": 20,
            "max_depth": 2,
            "min_samples_leaf": 8,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "rf-medium",
        "model_family": "random_forest",
        "model_type": "RandomForestClassifier",
        "params": {
            "n_estimators": 150,
            "max_depth": 8,
            "min_samples_leaf": 2,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "rf-deep",
        "model_family": "random_forest",
        "model_type": "RandomForestClassifier",
        "params": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 1,
            "random_state": RANDOM_STATE,
        },
    },
]


def sha256_file(path: Path) -> str:
    """Считает SHA-256 файла."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_sha256(path: Path, expected: str) -> None:
    """Завершает запуск, если хэш файла не совпал с ожидаемым."""
    actual = sha256_file(path)
    if actual != expected:
        raise SystemExit(
            f"SHA-256 не совпал для {path}: {actual} != {expected}"
        )


def download_wine(dataset_id: str, expected_sha: str) -> Path:
    """Скачивает финализированную версию Dataset и находит wine.csv."""
    from clearml import Dataset

    dataset = Dataset.get(dataset_id=dataset_id)
    local_copy = Path(dataset.get_local_copy())
    matches = sorted(local_copy.rglob("wine.csv"))
    if len(matches) != 1:
        raise SystemExit(f"Ожидался один wine.csv, найдено: {matches}")
    check_sha256(matches[0], expected_sha)
    return matches[0]


def read_wine_table(path: Path) -> pd.DataFrame:
    """Читает проверенный CSV. Порядок строк не меняем: от него зависит split."""
    frame = pd.read_csv(path)
    if "" in frame.columns or "Unnamed: 0" in frame.columns:
        raise SystemExit("В wine.csv есть безымянный столбец индекса")
    if "target" not in frame.columns:
        raise SystemExit("В wine.csv нет столбца target")
    if frame.isna().any().any():
        raise SystemExit("В wine.csv есть пропуски")
    return frame


def make_splits(frame: pd.DataFrame, random_state: int) -> dict[str, pd.DataFrame | pd.Series]:
    """Делит таблицу на 60/20/20 со стратификацией. Test дальше не участвует в выборе."""
    features = frame.drop(columns=["target"])
    target = frame["target"]

    # Сначала отделяем test (20%). Оставшиеся 80% делим 75/25, это 60% и 20% от всей таблицы.
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=random_state,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval,
        y_trainval,
        test_size=0.25,
        stratify=y_trainval,
        random_state=random_state,
    )
    return {
        "X_train": x_train,
        "X_val": x_val,
        "X_test": x_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def split_payload(splits: dict) -> dict:
    """Сохраняет состав split, чтобы его можно было сверить между запусками."""
    return {
        "random_state": RANDOM_STATE,
        "train_index": [int(i) for i in splits["X_train"].index],
        "val_index": [int(i) for i in splits["X_val"].index],
        "test_index": [int(i) for i in splits["X_test"].index],
    }


def build_model(model_family: str, params: dict) -> Pipeline:
    """Собирает модель. Логистическая регрессия всегда идёт со StandardScaler."""
    if model_family == "logistic_regression":
        classifier = LogisticRegression(
            C=params["C"],
            solver=params["solver"],
            max_iter=params["max_iter"],
            random_state=params["random_state"],
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", classifier),
        ])

    if model_family == "random_forest":
        # Лесу масштабирование не нужно, но Pipeline даёт тот же способ predict
        classifier = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=params["random_state"],
        )
        return Pipeline([("model", classifier)])

    raise ValueError(f"Неизвестное семейство модели: {model_family}")


def quality_metrics(model, features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """Считает один и тот же набор метрик."""
    predicted = model.predict(features)
    return {
        "accuracy": float(accuracy_score(target, predicted)),
        "precision_weighted": float(
            precision_score(target, predicted, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(target, predicted, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(target, predicted, average="weighted", zero_division=0)
        ),
    }


def params_for_mlflow(params: dict) -> dict[str, str | int | float]:
    """MLflow не принимает None, поэтому безлимитную глубину пишем строкой."""
    logged = {}
    for key, value in params.items():
        logged[key] = "None" if value is None else value
    return logged


def format_params(model_family: str, params: dict) -> str:
    """Короткая строка параметров для таблицы отчёта."""
    if model_family == "logistic_regression":
        return (
            f"C={params['C']}, solver={params['solver']}, "
            f"max_iter={params['max_iter']}"
        )
    return (
        f"n_estimators={params['n_estimators']}, "
        f"max_depth={params['max_depth']}, "
        f"min_samples_leaf={params['min_samples_leaf']}"
    )


def save_confusion_matrix(target, predicted, path: Path, title: str) -> None:
    """Рисует матрицу ошибок и сохраняет PNG."""
    labels = sorted(set(target) | set(predicted))
    matrix = confusion_matrix(target, predicted, labels=labels)
    fig, axis = plt.subplots(figsize=(4, 4))
    axis.imshow(matrix)
    axis.set_title(title)
    axis.set_xlabel("Предсказание")
    axis.set_ylabel("Факт")
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels)
    axis.set_yticklabels(labels)
    for row in range(len(labels)):
        for col in range(len(labels)):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_per_class(target, predicted, path: Path) -> None:
    """Сохраняет precision/recall/f1 по каждому классу."""
    report = classification_report(target, predicted, output_dict=True, zero_division=0)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def get_or_create_experiment(name: str) -> str:
    """Возвращает ID эксперимента. Повторный запуск не создаёт второе имя."""
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        return mlflow.create_experiment(name)
    if experiment.lifecycle_stage == "deleted":
        mlflow.MlflowClient().restore_experiment(experiment.experiment_id)
    return experiment.experiment_id


def log_one_run(
    experiment_id: str,
    config: dict,
    splits: dict,
    split_file: Path,
    dataset_id: str,
    dataset_sha: str,
    session_id: str,
) -> tuple[str, Pipeline]:
    """Обучает одну конфигурацию и пишет validation-метрики. Test здесь не трогаем."""
    model = build_model(config["model_family"], config["params"])
    x_train = splits["X_train"]
    y_train = splits["y_train"]

    with mlflow.start_run(experiment_id=experiment_id, run_name=config["run_name"]) as active:
        mlflow.log_params(params_for_mlflow(config["params"]))
        mlflow.log_param("model_type", config["model_type"])
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.set_tags({
            "model_family": config["model_family"],
            "dataset_id": dataset_id,
            "dataset_sha256": dataset_sha,
            "session_id": session_id,
            "student": SURNAME,
        })

        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - started

        # Только validation. Test остаётся закрытым до выбора модели.
        metrics = quality_metrics(model, splits["X_val"], splits["y_val"])
        metrics["training_time"] = float(training_time)
        mlflow.log_metrics(metrics)

        signature = infer_signature(x_train, model.predict(x_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=x_train.iloc[:5],
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        mlflow.log_artifact(str(split_file), artifact_path="split")

        predicted = model.predict(splits["X_val"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            matrix_path = folder / "confusion_matrix.png"
            per_class_path = folder / "per_class_metrics.json"
            save_confusion_matrix(
                splits["y_val"],
                predicted,
                matrix_path,
                "Validation",
            )
            save_per_class(splits["y_val"], predicted, per_class_path)
            mlflow.log_artifact(str(matrix_path), artifact_path="validation")
            mlflow.log_artifact(str(per_class_path), artifact_path="validation")

        return active.info.run_id, model


def choose_best(experiment_id: str, session_id: str) -> pd.Series:
    """Ищет запуски этого прогона и сортирует по validation F1."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.session_id = '{session_id}'",
        order_by=["metrics.f1_weighted DESC", "metrics.training_time ASC"],
    )
    if runs.empty:
        raise SystemExit("search_runs не вернул запуски текущего прогона")
    if "metrics.f1_weighted" not in runs.columns or runs["metrics.f1_weighted"].isna().any():
        raise SystemExit("Не у всех запусков есть metrics.f1_weighted")
    return runs.iloc[0]


def required_param_names(model_family: str) -> list[str]:
    """Обязательные параметры зависят от семейства модели."""
    common = ["model_type", "random_state"]
    if model_family == "logistic_regression":
        return common + ["C", "solver", "max_iter"]
    return common + ["n_estimators", "max_depth", "min_samples_leaf"]


def missing_keys(actual: dict, required: list[str]) -> list[str]:
    """Какие обязательные ключи не записаны или пустые."""
    missing = []
    for key in required:
        if key not in actual or actual[key] in (None, ""):
            missing.append(key)
    return missing


def verify_loaded_model(
    run_id: str,
    original_model,
    x_test: pd.DataFrame,
    model_family: str,
) -> dict:
    """Загружает модель по URI и сравнивает предсказания с исходной."""
    model_uri = f"runs:/{run_id}/model"
    loaded = mlflow.sklearn.load_model(model_uri)
    model_info = mlflow.models.get_model_info(model_uri)

    # Проверяем именно DataFrame с исходными именами столбцов
    loaded_pred = loaded.predict(x_test)
    original_pred = original_model.predict(x_test)
    predictions_match = bool((loaded_pred == original_pred).all())

    run = mlflow.get_run(run_id)
    param_gaps = missing_keys(run.data.params, required_param_names(model_family))
    metric_names = METRIC_NAMES + ["training_time"] + [f"test_{name}" for name in METRIC_NAMES]
    metric_gaps = missing_keys(run.data.metrics, metric_names)
    tag_gaps = missing_keys(
        run.data.tags,
        ["model_family", "dataset_id", "dataset_sha256"],
    )

    return {
        "run_id": run_id,
        "model_uri": model_uri,
        "model_family": model_family,
        "accepts_original_columns": True,
        "predictions_match": predictions_match,
        "signature_present": model_info.signature is not None,
        "input_example_logged": model_info.saved_input_example_info is not None,
        "required_params_present": not param_gaps,
        "required_metrics_present": not metric_gaps,
        "required_tags_present": not tag_gaps,
        "missing_params": param_gaps,
        "missing_metrics": metric_gaps,
        "missing_tags": tag_gaps,
        "checked_rows": int(len(x_test)),
    }


def verification_ok(result: dict) -> bool:
    """Все обязательные проверки должны пройти."""
    return all([
        result["accepts_original_columns"],
        result["predictions_match"],
        result["signature_present"],
        result["input_example_logged"],
        result["required_params_present"],
        result["required_metrics_present"],
        result["required_tags_present"],
    ])


def comparison_frame(experiment_id: str, session_id: str) -> pd.DataFrame:
    """Таблица запусков для отчёта и ClearML."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.session_id = '{session_id}'",
        order_by=["metrics.f1_weighted DESC", "metrics.training_time ASC"],
    )
    rows = []
    for _, run in runs.iterrows():
        family = run.get("tags.model_family")
        if family == "logistic_regression":
            params_text = (
                f"C={run.get('params.C')}, solver={run.get('params.solver')}, "
                f"max_iter={run.get('params.max_iter')}"
            )
        else:
            params_text = (
                f"n_estimators={run.get('params.n_estimators')}, "
                f"max_depth={run.get('params.max_depth')}, "
                f"min_samples_leaf={run.get('params.min_samples_leaf')}"
            )
        rows.append({
            "run_id": run["run_id"],
            "run_name": run.get("tags.mlflow.runName"),
            "model_family": family,
            "params": params_text,
            "f1_weighted": run.get("metrics.f1_weighted"),
            "accuracy": run.get("metrics.accuracy"),
            "precision_weighted": run.get("metrics.precision_weighted"),
            "recall_weighted": run.get("metrics.recall_weighted"),
            "training_time": run.get("metrics.training_time"),
        })
    return pd.DataFrame(rows)


def time_quality_note(table: pd.DataFrame) -> str:
    """Короткий вывод: качество на validation и время обучения."""
    best = table.iloc[0]
    fastest = table.loc[table["training_time"].idxmin()]
    slowest = table.loc[table["training_time"].idxmax()]
    spread = float(table["f1_weighted"].max() - table["f1_weighted"].min())
    return (
        f"Лучший validation F1 = {best['f1_weighted']:.4f} у {best['run_name']} "
        f"({best['model_family']}), обучение {best['training_time']:.4f} с.\n"
        f"Самый быстрый запуск: {fastest['run_name']}, "
        f"{fastest['training_time']:.4f} с, F1 = {fastest['f1_weighted']:.4f}.\n"
        f"Самый медленный: {slowest['run_name']}, "
        f"{slowest['training_time']:.4f} с, F1 = {slowest['f1_weighted']:.4f}.\n"
        f"Разброс validation F1 между конфигурациями: {spread:.4f}. "
        "Выбор делается по F1, а не по скорости. "
        "При равном F1 остаётся более быстрый запуск."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперименты Wine в MLflow")
    parser.add_argument("--dataset-id", required=True, help="ClearML Dataset ID версии Wine")
    parser.add_argument("--dataset-sha256", required=True, help="Ожидаемый SHA-256 файла wine.csv")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI. Если не задан, берётся MLFLOW_TRACKING_URI или sqlite:///mlflow.db",
    )
    return parser.parse_args()


def resolve_tracking_uri(explicit: str | None) -> str:
    """URI из аргумента важнее переменной окружения."""
    if explicit:
        return explicit
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def main() -> None:
    args = parse_args()
    tracking_uri = resolve_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    wine_path = download_wine(args.dataset_id, args.dataset_sha256)
    frame = read_wine_table(wine_path)
    # Split создаётся один раз и передаётся во все конфигурации
    splits = make_splits(frame, RANDOM_STATE)
    session_id = uuid.uuid4().hex
    experiment_id = get_or_create_experiment(EXPERIMENT_NAME)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    split_file = artifacts_dir / "split_indices.json"
    split_file.write_text(
        json.dumps(split_payload(splits), indent=2),
        encoding="utf-8",
    )

    trained: dict[str, Pipeline] = {}
    for config in CONFIGS:
        run_id, model = log_one_run(
            experiment_id=experiment_id,
            config=config,
            splits=splits,
            split_file=split_file,
            dataset_id=args.dataset_id,
            dataset_sha=args.dataset_sha256,
            session_id=session_id,
        )
        trained[run_id] = model
        print(f"run: {config['run_name']} {run_id}")

    best = choose_best(experiment_id, session_id)
    best_run_id = best["run_id"]
    best_family = best["tags.model_family"]
    best_model = trained[best_run_id]

    # До записи test-метрик их не должно быть: выбор шёл только по validation
    before = mlflow.get_run(best_run_id)
    if any(name.startswith("test_") for name in before.data.metrics):
        raise SystemExit("Test-метрики появились до выбора модели")

    test_metrics = quality_metrics(best_model, splits["X_test"], splits["y_test"])
    test_to_log = {f"test_{name}": value for name, value in test_metrics.items()}
    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_metrics(test_to_log)
        predicted = best_model.predict(splits["X_test"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            matrix_path = folder / "confusion_matrix.png"
            per_class_path = folder / "per_class_metrics.json"
            save_confusion_matrix(splits["y_test"], predicted, matrix_path, "Test")
            save_per_class(splits["y_test"], predicted, per_class_path)
            mlflow.log_artifact(str(matrix_path), artifact_path="test")
            mlflow.log_artifact(str(per_class_path), artifact_path="test")

    verification = verify_loaded_model(
        best_run_id,
        best_model,
        splits["X_test"],
        best_family,
    )
    verification["experiment_id"] = experiment_id
    verification["experiment_name"] = EXPERIMENT_NAME
    verification["dataset_id"] = args.dataset_id
    verification["dataset_sha256"] = args.dataset_sha256
    verification["tracking_uri"] = tracking_uri
    verification["session_id"] = session_id

    verification_path = Path("verification.json")
    verification_path.write_text(
        json.dumps(verification, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_artifact(str(verification_path), artifact_path="verification")

    table = comparison_frame(experiment_id, session_id)
    table_path = artifacts_dir / "comparison.csv"
    table.to_csv(table_path, index=False)

    model_path = artifacts_dir / "best_model.joblib"
    joblib.dump(best_model, model_path)

    summary = {
        "experiment_id": experiment_id,
        "experiment_name": EXPERIMENT_NAME,
        "run_id": best_run_id,
        "run_name": best.get("tags.mlflow.runName"),
        "model_family": best_family,
        "model_type": best.get("params.model_type"),
        "params": {
            key.removeprefix("params."): best.get(key)
            for key in best.index
            if key.startswith("params.") and pd.notna(best.get(key))
        },
        "validation_metrics": {
            name: float(best.get(f"metrics.{name}"))
            for name in METRIC_NAMES + ["training_time"]
        },
        "test_metrics": test_to_log,
        "dataset_id": args.dataset_id,
        "dataset_sha256": args.dataset_sha256,
        "tracking_uri": tracking_uri,
        "split": {
            "random_state": RANDOM_STATE,
            "train": int(len(splits["y_train"])),
            "val": int(len(splits["y_val"])),
            "test": int(len(splits["y_test"])),
        },
    }
    summary_path = artifacts_dir / "best_run.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    note = time_quality_note(table)
    (artifacts_dir / "time_quality.txt").write_text(note + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(note)
    print(f"experiment_id={experiment_id}")
    print(f"best_run_id={best_run_id}")
    print(f"test_f1={test_metrics['f1_weighted']:.6f}")

    if not verification_ok(verification):
        print("Проверка модели не пройдена")
        print(json.dumps(verification, indent=2, ensure_ascii=False))
        sys.exit(1)

    if len(trained) < 6:
        print("Записано меньше шести запусков")
        sys.exit(1)


if __name__ == "__main__":
    main()
