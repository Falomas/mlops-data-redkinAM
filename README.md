# Практики 3 и 4. Версии данных и эксперименты

Студент: redkinAM  
Репозиторий: https://github.com/Falomas/mlops-data-redkinAM

Практика 3 хранит версии Iris и Wine в DVC и ClearML Dataset.  
Практика 4 сравнивает модели на файле `wine.csv` из версии `1.1.0`.

## Окружение

Нужен Python 3.12 и [Poetry](https://python-poetry.org/).

```powershell
poetry env use python
poetry install
poetry run python --version
poetry run python -m pip check
```

Если команда `python` указывает не на 3.12, передайте полный путь к интерпретатору 3.12.

Ключи ClearML в репозиторий не кладём. Один раз локально:

```powershell
poetry run clearml-init
```

Файл появится в домашней папке (`clearml.conf`) и не коммитится.

## Данные

Wine для экспериментов скачивается по Dataset ID, а не из рабочей папки.

```text
WINE_ID     = 6cae7ef77c2f4ae6942c32f406d9ecdd
WINE_SHA256 = 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
```

Восстановление таблиц практики 3 из DVC, если нужен локальный checkout:

```powershell
dvc pull
poetry run python check_data.py
```

Remote по умолчанию — локальная папка вне репозитория, путь записан в `.dvc/config`. На другой машине смените его и повторите `dvc pull`:

```powershell
dvc remote modify storage url <путь-к-remote>
```

## MLflow

Сервер с отдельным SQLite backend и отдельной папкой артефактов:

```powershell
New-Item -ItemType Directory -Force -Path mlflow_backend, mlflow_artifacts | Out-Null
poetry run mlflow server --backend-store-uri sqlite:///mlflow_backend/mlflow.db --artifacts-destination ./mlflow_artifacts --host 127.0.0.1 --port 8080
```

Интерфейс: http://127.0.0.1:8080

В другом терминале, из корня репозитория:

```powershell
poetry run python run_experiments.py --tracking-uri http://127.0.0.1:8080 --dataset-id 6cae7ef77c2f4ae6942c32f406d9ecdd --dataset-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
```

Без сервера можно передать `sqlite:///mlflow.db` или переменную `MLFLOW_TRACKING_URI`. Повторный запуск добавляет runs в тот же experiment `miit-mlops-practice-4-redkinAM`.

Проверка структуры runs:

```powershell
poetry run python -m unittest tests.test_experiments -v
```

## ClearML

После успешного `run_experiments.py`:

```powershell
poetry run python register_clearml.py
```

Task: `MIIT/MLOps/practice_4/redkinAM` / `wine-best-model`.  
Модель публикуется только если `verification.json` подтвердил совпадение предсказаний.
