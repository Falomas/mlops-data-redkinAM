"""Публикует лучшую модель Wine в ClearML.

Ключи не хранятся в коде. Нужен clearml-init или переменные окружения
CLEARML_API_ACCESS_KEY и CLEARML_API_SECRET_KEY.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from clearml import OutputModel, Task
from clearml.backend_api.session.session import Session


PROJECT = "MIIT/MLOps/practice_4/redkinAM"
TASK_NAME = "wine-best-model"
# Имена классов Wine из scikit-learn совпадают с target 0, 1, 2
CLASS_LABELS = {"class_0": 0, "class_1": 1, "class_2": 2}


def load_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Нет файла {path}. Сначала запустите run_experiments.py")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Регистрация лучшей модели в ClearML")
    parser.add_argument("--summary", default="artifacts/best_run.json")
    parser.add_argument("--verification", default="verification.json")
    parser.add_argument("--comparison", default="artifacts/comparison.csv")
    parser.add_argument("--model", default="artifacts/best_model.joblib")
    args = parser.parse_args()

    summary = load_json(Path(args.summary))
    verification = load_json(Path(args.verification))
    comparison_path = Path(args.comparison)
    model_path = Path(args.model)

    if not verification.get("predictions_match"):
        raise SystemExit("Модель не прошла проверку, публиковать её нельзя")
    if not comparison_path.exists() or not model_path.exists():
        raise SystemExit("Нет таблицы сравнения или файла модели")
    if summary.get("run_id") != verification.get("run_id"):
        raise SystemExit("run ID в summary и verification.json различаются")

    # Не подключаем автолог MLflow: эксперимент уже записан отдельно
    task = Task.init(
        project_name=PROJECT,
        task_name=TASK_NAME,
        reuse_last_task_id=False,
        auto_connect_frameworks=False,
    )
    task.connect(
        {
            "mlflow_run_id": summary["run_id"],
            "mlflow_experiment_id": summary["experiment_id"],
            "dataset_id": summary["dataset_id"],
            "dataset_sha256": summary["dataset_sha256"],
            "model_family": summary["model_family"],
            "model_type": summary["model_type"],
            "tracking_uri": summary["tracking_uri"],
        },
        name="links",
    )
    task.connect(summary["params"], name="model")
    task.connect(summary["validation_metrics"], name="validation")
    task.connect(summary["test_metrics"], name="test")

    logger = task.get_logger()
    for name, value in summary["validation_metrics"].items():
        logger.report_single_value(name, float(value))
    for name, value in summary["test_metrics"].items():
        logger.report_single_value(name, float(value))

    task.upload_artifact("verification", artifact_object=str(Path(args.verification)))
    task.upload_artifact("comparison", artifact_object=str(comparison_path))
    task.upload_artifact("best_run", artifact_object=str(Path(args.summary)))

    output_model = OutputModel(
        task=task,
        framework="scikit-learn",
        name="wine-best-model",
    )
    output_model.update_labels(CLASS_LABELS)
    output_model.set_metadata("mlflow_run_id", summary["run_id"], v_type="str")
    output_model.set_metadata("dataset_id", summary["dataset_id"], v_type="str")
    output_model.set_metadata("dataset_sha256", summary["dataset_sha256"], v_type="str")
    # Адрес хранилища берётся из локальной конфигурации, ключи в код не попадают
    output_model.update_weights(
        weights_filename=str(model_path),
        upload_uri=Session.get_files_server_host(),
        auto_delete_file=False,
        async_enable=False,
    )
    # Публикуем только после локальной проверки предсказаний
    output_model.publish()
    print(f"clearml_task_id={task.id}")
    print(f"clearml_model_id={output_model.id}")
    task.close()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as error:
        print(f"ClearML: {error}")
        sys.exit(1)
