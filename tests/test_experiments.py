"""Проверки split и структуры MLflow run. ClearML здесь не нужен."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mlflow
import pandas as pd

import run_experiments as exp


class SplitTests(unittest.TestCase):
    def test_ratios_and_stratification(self) -> None:
        # 100 строк, три класса. 60/20/20 считается точно.
        target = [0] * 40 + [1] * 30 + [2] * 30
        frame = pd.DataFrame({
            "x": range(100),
            "target": target,
        })
        splits = exp.make_splits(frame, exp.RANDOM_STATE)
        self.assertEqual(len(splits["y_train"]), 60)
        self.assertEqual(len(splits["y_val"]), 20)
        self.assertEqual(len(splits["y_test"]), 20)

        full_share = frame["target"].value_counts(normalize=True).sort_index()
        for part in ("y_train", "y_val", "y_test"):
            share = splits[part].value_counts(normalize=True).sort_index()
            for label in full_share.index:
                self.assertAlmostEqual(share[label], full_share[label], places=2)

        # Повтор с тем же зерном даёт те же строки
        again = exp.make_splits(frame, exp.RANDOM_STATE)
        self.assertEqual(
            list(splits["X_train"].index),
            list(again["X_train"].index),
        )
        self.assertEqual(
            list(splits["X_test"].index),
            list(again["X_test"].index),
        )


class HashTests(unittest.TestCase):
    def test_mismatch_stops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wine.csv"
            path.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                exp.check_sha256(path, "0" * 64)


class ConfigTests(unittest.TestCase):
    def test_six_different_configs(self) -> None:
        families = [item["model_family"] for item in exp.CONFIGS]
        self.assertGreaterEqual(families.count("logistic_regression"), 3)
        self.assertGreaterEqual(families.count("random_forest"), 3)
        signatures = [
            tuple(sorted(item["params"].items()))
            for item in exp.CONFIGS
        ]
        self.assertEqual(len(set(signatures)), len(signatures))
        for item in exp.CONFIGS:
            self.assertEqual(item["params"]["random_state"], exp.RANDOM_STATE)


class RunStructureTests(unittest.TestCase):
    def test_logged_run_has_required_fields(self) -> None:
        frame = pd.DataFrame({
            "x1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 2,
            "x2": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 2,
            "target": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] * 2,
        })
        splits = exp.make_splits(frame, exp.RANDOM_STATE)
        config = exp.CONFIGS[1]

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mlflow.set_tracking_uri(f"sqlite:///{folder / 'test.db'}")
            experiment_id = exp.get_or_create_experiment("test-structure")
            same_id = exp.get_or_create_experiment("test-structure")
            self.assertEqual(experiment_id, same_id)

            split_file = folder / "split.json"
            split_file.write_text("{}", encoding="utf-8")
            run_id, model = exp.log_one_run(
                experiment_id=experiment_id,
                config=config,
                splits=splits,
                split_file=split_file,
                dataset_id="dataset-id",
                dataset_sha="abc",
                session_id="session-1",
            )

            best = exp.choose_best(experiment_id, "session-1")
            self.assertEqual(best["run_id"], run_id)
            # До выбора test-метрик нет
            self.assertNotIn("test_f1_weighted", mlflow.get_run(run_id).data.metrics)

            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics({
                    f"test_{name}": 0.5 for name in exp.METRIC_NAMES
                })

            result = exp.verify_loaded_model(
                run_id,
                model,
                splits["X_test"],
                config["model_family"],
            )
            self.assertTrue(exp.verification_ok(result), result)
            # SQLite на Windows держит файл, пока соединение открыто
            store = mlflow.tracking._tracking_service.utils._get_store()
            engine = getattr(store, "engine", None)
            if engine is not None:
                engine.dispose()


if __name__ == "__main__":
    unittest.main()
