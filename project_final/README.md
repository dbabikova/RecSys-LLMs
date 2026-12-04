# FAR-Trans Ranker. Этап 1

[Воспроизводимость HW2](REPRO_CHECK.md) · [Dev-протокол](DEV_PROTOCOL.md) · [Результаты бейзлайнов](results/baselines.md)

## Воспроизведение

Запускайте из корня `RecSys-LLMs` с Python 3.11 или новее. Прогон выполнен на Python 3.13.9 в Windows. Скрипт использует стандартную библиотеку.

По умолчанию нужен локальный `project_group_2module/data/hw2/inputs/starter_used_in_colab.py` и четыре исходных CSV в `project_group_2module/data/hw2/temporal/raw/`. Хеши и ревизия стартера указаны в [DEV_PROTOCOL.md](DEV_PROTOCOL.md). Для других путей передайте `--starter <файл>` и `--data-dir <папка>` в команды `repro`, `freeze` и `run`. Скрипт сверяет SHA-256 входов с HW2 перед каждым из этих шагов.

Выполняйте команды по порядку. При ненулевом коде выхода остановитесь на соответствующем шаге. Команда `repro` сверяет оба средних nDCG@10 с HW2 и записывает итог в `REPRO_CHECK.md`.

```powershell
python -B project_final/run_baselines.py repro
python -B project_final/run_baselines.py freeze
python -B project_final/run_baselines.py run
python -B project_final/run_baselines.py report
```

В локальной среде вместо `python` можно использовать
`& ./project_group_2module/.venv-hw2-ranker/Scripts/python.exe`.

`freeze` строит `users_val.txt`, `users_dev.txt` и `DEV_PROTOCOL.json` из подтверждённого HW2-прогона и исходных CSV. `run` передаёт замороженные списки стартеру через `--users-file` и запускает каждое окно с `--candidate-count 50`. Для subprocess установлен `PYTHONHASHSEED=42`.

Результаты находятся в [outputs/val/baselines/](outputs/val/baselines/) и [outputs/dev/baselines/](outputs/dev/baselines/). В Git сохранены `protocol.json`, `metrics.json` с полной точностью и `runtime.json` для каждого окна. Стартер также формирует локальные `contexts.jsonl`, `predictions.csv` и `per_user.csv`. `report` строит [baselines.md](results/baselines.md) по сохранённым метрикам и времени вызова стартера на каждое окно.
