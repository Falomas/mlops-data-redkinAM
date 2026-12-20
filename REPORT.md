# Отчёт: версионирование данных с DVC и ClearML

Студент: **redkinAM**  
Репозиторий: https://github.com/Falomas/mlops-data-redkinAM

## Версии окружения

| Пакет | Версия |
|---|---|
| Python | 3.12.14 |
| DVC | 3.67.1 |
| ClearML | 2.1.12 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |

Зависимости также зафиксированы в `pyproject.toml` и `poetry.lock`.

## DVC remote

Локальный remote вне репозитория:

```text
C:\Users\Anton\Documents\VSCode\python\dz3\dvc-remote-redkinAM
```

Имя remote: `storage` (default). Секретов нет.

## Git commits и tags

| Метка / ветка | Commit | Описание |
|---|---|---|
| tag `data-v1` / база | `59a090f` | только `iris.csv` |
| `feature/wine` | `4177c48` | добавлен `wine.csv` |
| `feature/iris-features` | `8c6f7c2` | Iris с `sepal_area`, `petal_area` |
| merge | `63639fd` | итог: Iris+features и Wine |
| `main` HEAD | `7c2f777` | отчёт со ссылкой на GitHub |

## Хэши DVC

| Объект | SHA-256 / md5 |
|---|---|
| итоговый `data.dvc` | `96dfda4219f2457ea0fdce7cb7d69cb89dd0e55680d6be9b639f3f5624c1aefb` |
| md5 директории `data` (из `data.dvc`) | `957c42d7c9ecafed014287db892a5935.dir` |
| `iris.csv` (итоговый, с признаками) | `3e1ba63f55da2aabc432d00b1670140f5162bf9ef34b837598ec2fc176c9ff26` |
| `wine.csv` | `38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60` |
| `iris.csv` (база data-v1) | `6d700503c9c2e2c71d187b889a87af8a8d3a6dd5bae1266d46f4ee4db5a6349f` |

## Восстановление из чистого clone

1. `git clone` репозитория в новую директорию `mlops-data-redkinAM-clone`.
2. `dvc pull` из remote `storage`.
3. `python check_data.py` — проверка пройдена.

Получены те же SHA-256:

- iris.csv: `3e1ba63f55da2aabc432d00b1670140f5162bf9ef34b837598ec2fc176c9ff26` (150×7)
- wine.csv: `38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60` (178×14)

## ClearML Dataset

- Project: `MIIT/MLOps/practice_3/redkinAM`
- Name: `sklearn-tabular-redkinAM`

| Переменная | Dataset ID | Version | Parent | Состав |
|---|---|---|---|---|
| `BASE_ID` | `de17ca23c9e2411f911e42b9cfd79068` | 1.0.0 | — | только `iris.csv` |
| `WINE_ID` | `6cae7ef77c2f4ae6942c32f406d9ecdd` | 1.1.0 | `BASE_ID` | `iris.csv` + `wine.csv` |
| `IRIS_FEATURES_ID` | `0562cf0cb22a4d3483927cd1d7e170db` | 2.0.0 | `BASE_ID` | изменённый `iris.csv` |

### Dependency graph

```text
de17ca23... (1.0.0 base) ──┬── 6cae7ef7... (1.1.0 wine)
                           └── 0562cf0c... (2.0.0 iris_features)
```

Версии `1.1.0` и `2.0.0` — две ветви от одной базы. У `2.0.0` parent = `BASE_ID`, а не `WINE_ID`.

### Скачанные версии

**1.0.0** (`BASE_ID`)

- files: `iris.csv`
- added: `iris.csv`
- iris SHA-256: `6d700503c9c2e2c71d187b889a87af8a8d3a6dd5bae1266d46f4ee4db5a6349f`
- форма: 150×5, столбцы: sepal/petal length/width, target

**1.1.0** (`WINE_ID`)

- files: `iris.csv`, `wine.csv`
- added: `wine.csv`
- iris SHA-256: тот же, что у базы
- wine SHA-256: `38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60`
- формы: 150×5 и 178×14

**2.0.0** (`IRIS_FEATURES_ID`)

- files: `iris.csv`
- modified: `iris.csv`
- iris SHA-256: `3e1ba63f55da2aabc432d00b1670140f5162bf9ef34b837598ec2fc176c9ff26`
- форма: 150×7, добавлены `sepal_area`, `petal_area`
- `wine.csv` отсутствует

## Сравнительная таблица (наблюдения из работы)

| Свойство | DVC | ClearML Dataset |
|---|---|---|
| Идентификатор версии | Git commit + хэш в `data.dvc` (например `6c292fc` и md5 `957c42d7...`) | Dataset ID (`de17ca23...`, `6cae7ef7...`, `0562cf0c...`) |
| Расположение метаданных | `.dvc`-файлы и `.dvc/config` в Git | ClearML Server (project/name/version + ID) |
| Расположение файлов | DVC cache + remote `dvc-remote-redkinAM` | ClearML File Server `files.clear.ml` |
| Создание дочерней версии | Новая Git-ветка + `dvc add` + commit | `Dataset.create(..., parent_datasets=[BASE_ID])` |
| Переключение версии | `git switch` + `dvc checkout` | `Dataset.get(dataset_id=...)` |
| Восстановление на чистой машине | `git clone` + `dvc pull` — проверено на clone | `Dataset.get` + `get_mutable_local_copy` в пустую папку |
| Ветвление | Две Git-ветки `feature/wine` и `feature/iris-features` | Две ветви lineage от `BASE_ID` |
| Слияние | `git merge` + DVC merge driver объединил `data.dvc` автоматически | Несколько parents или новая производная версия; в этой работе слияние делали только в DVC |
| Связь с Git | Версия данных жёстко связана с коммитом | Dataset существует независимо от Git |
| UI | Нет встроенного UI (только локальные команды) | Web UI: app.clear.ml, страницы datasets |

## Ответы на вопросы

1. **Какой объект однозначно определяет версию данных в DVC?**  
   Пара: Git-коммит (состояние `data.dvc`) и содержимое в DVC cache/remote по md5 из `.dvc`-файла. Одного имени файла недостаточно.

2. **Почему одного Git-коммита недостаточно без DVC remote?**  
   В Git лежит только маленький `data.dvc`. Сами CSV в remote/cache. Без `dvc push`/`dvc pull` чистый clone получит метаданные, но не восстановит файлы.

3. **Чем Dataset version отличается от Dataset ID?**  
   Version (`1.0.0`) — человекочитаемая метка, её можно повторить или перепутать. Dataset ID — уникальный идентификатор конкретной финализированной версии.

4. **Почему `finalize()` нельзя считать созданием следующей версии?**  
   `finalize()` только закрывает текущую mutable-версию и делает её immutable. Следующую версию создаёт новый `Dataset.create(...)`.

5. **Как доказать, что version `2.0.0` создана от базы, а не от `1.1.0`?**  
   По `get_dependency_graph()`: parent у `0562cf0c...` равен `de17ca23...` (`BASE_ID`). `WINE_ID` в предках нет. В составе нет `wine.csv`, modified = `iris.csv`.

6. **Что будет, если после `git switch` не сделать `dvc checkout`?**  
   Обновится только `data.dvc`, а файлы в `data/` могут остаться от предыдущей ветки. Например, после перехода на `main` с базой `wine.csv` мог бы остаться в workspace.

7. **Когда удобнее DVC, а когда ClearML?**  
   DVC удобнее, когда данные должны жить вместе с Git-ветками и code review (как merge `feature/wine` и `feature/iris-features`). ClearML удобнее для отдельного lineage датасетов, UI и шаринга версий по Dataset ID без клонирования всего Git-репозитория.

## Эксперименты

Практика 4. Все запуски обучены на `wine.csv` из ClearML Dataset `1.1.0`. Файл скачан по `WINE_ID`, SHA-256 совпал с практикой 3. При несовпадении скрипт завершается с ошибкой.

### Версии окружения практики 4

| Пакет | Версия |
|---|---|
| Python | 3.12.16 |
| MLflow | 3.18.2 |
| ClearML | 1.18.0 |
| scikit-learn | 1.9.1 |

Проверка: `poetry run python --version` и `poetry run python -m pip check` (сломанных зависимостей нет).

### Схема split

- доли 60 / 20 / 20: сначала `test_size=0.2`, затем от остатка `test_size=0.25`;
- стратификация по `target`;
- одно зерно `random_state=42` для split и всех моделей;
- split создаётся один раз и передаётся во все запуски, индексы пишутся в артефакт `split/split_indices.json`;
- test не используется до выбора модели.

В Wine 178 строк, поэтому доли округляются: train 106, validation 36, test 36.

### Данные и MLflow

- Dataset ID: `6cae7ef77c2f4ae6942c32f406d9ecdd`
- SHA-256 `wine.csv`: `38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60`
- адрес MLflow: `http://127.0.0.1:8080`
- backend store: `sqlite:///mlflow_backend/mlflow.db`
- артефакты отдельно: `./mlflow_artifacts`
- experiment: `miit-mlops-practice-4-redkinAM`
- experiment ID: `1`

Повторный запуск добавляет новые runs в тот же experiment, новое имя не создаётся.

### Таблица запусков

Сортировка по validation F1. При равенстве F1 выше оказывается более быстрый запуск.

| run ID | model family | основные параметры | validation F1 | training time, с |
|---|---|---|---:|---:|
| `80a670870e184bfd9104f5aa88817409` | random_forest | n_estimators=20, max_depth=2, min_samples_leaf=8 | 0.9724 | 0.0261 |
| `8cbd6c24dc034f368673ea8f5c4c15ca` | random_forest | n_estimators=150, max_depth=8, min_samples_leaf=2 | 0.9448 | 0.1752 |
| `009c6cbfa4e7437dbca7db26b8ace078` | random_forest | n_estimators=300, max_depth=None, min_samples_leaf=1 | 0.9448 | 0.3502 |
| `baef3c8dbc74493099780169fd7d026c` | logistic_regression | C=0.1, solver=lbfgs, max_iter=200 | 0.9435 | 0.0079 |
| `b03c09b367444cc492c89d692f91b9a9` | logistic_regression | C=1.0, solver=lbfgs, max_iter=500 | 0.9435 | 0.0082 |
| `2ee0286578284956a51c74e4a68ed0c0` | logistic_regression | C=10.0, solver=saga, max_iter=2000 | 0.9147 | 0.0140 |

У каждой модели одинаковые метрики validation: accuracy, precision_weighted, recall_weighted, f1_weighted и training_time. Теги: `model_family`, `dataset_id`, `dataset_sha256`. Логистическая регрессия сохранена как Pipeline со StandardScaler. У модели есть signature и пример из пяти строк.

### Выбор модели

Лучший MLflow run ID: `80a670870e184bfd9104f5aa88817409` (`rf-shallow`).

Выбор сделан только по validation F1. На 106 строках train глубокий лес не улучшил качество: `rf-medium` и `rf-deep` дали одинаковый F1 0.9448 и учились дольше. Ограниченный лес (`max_depth=2`, 20 деревьев) обобщил лучше и занял 0.026 с. Логистическая регрессия быстрее (около 0.008 с), но F1 ниже. Большой `C=10` с solver `saga` оказался худшим. Поэтому взята не самая быстрая модель, а лучшая по validation.

Test посчитан один раз после выбора:

| метрика | значение |
|---|---:|
| test_accuracy | 0.9722 |
| test_precision_weighted | 0.9744 |
| test_recall_weighted | 0.9722 |
| test_f1_weighted | 0.9723 |

Загруженная модель `runs:/80a670870e184bfd9104f5aa88817409/model` принимает test с исходными именами столбцов, signature есть, предсказания совпали с исходной моделью. Результат в `verification.json`.

Матрица ошибок и метрики по классам лежат в артефактах `validation/` и `test/` лучшего run.

### ClearML

- project: `MIIT/MLOps/practice_4/redkinAM`
- task: `wine-best-model`
- Task ID: `04e139cad8fd476ebed76d2d487cc051`
- Model ID: `e781b0f0a1404001bf34c10754a9f3e6`
- страница: https://app.clear.ml/projects/6c0935b65d5143e4b82331d494f8377c/experiments/04e139cad8fd476ebed76d2d487cc051/output/log

В Task есть параметры лучшей конфигурации, validation и test метрики, `verification.json`, таблица сравнения, файл модели, MLflow run ID, Dataset ID и SHA-256. Модель опубликована после проверки. Framework: scikit-learn. Метки классов: `class_0`, `class_1`, `class_2`.

### Запуск в чистом окружении

```powershell
poetry install
poetry run python --version
poetry run python -m pip check
poetry run clearml-init
New-Item -ItemType Directory -Force -Path mlflow_backend, mlflow_artifacts | Out-Null
poetry run mlflow server --backend-store-uri sqlite:///mlflow_backend/mlflow.db --artifacts-destination ./mlflow_artifacts --host 127.0.0.1 --port 8080
```

Во втором терминале:

```powershell
poetry run python run_experiments.py --tracking-uri http://127.0.0.1:8080 --dataset-id 6cae7ef77c2f4ae6942c32f406d9ecdd --dataset-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
poetry run python register_clearml.py
poetry run python -m unittest tests.test_experiments -v
```

Ключи ClearML в репозиторий не входят.
