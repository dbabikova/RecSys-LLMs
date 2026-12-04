# FAR-Trans Ranker. Dev-протокол

## Источники

В HW2 `verify_stage1.py` запускал стартер из локальной папки `project_group_2module/data/hw2/inputs/`.
Используем тот же файл `starter_used_in_colab.py`. Он побайтово совпадает с локальным
`teacher_08d4e734.py`. Ревизия преподавателя в [HW2 SOURCES.json](../project_group_2module/hw2/SOURCES.json)
зафиксирована сокращённым commit ID [`08d4e734`](https://github.com/dryjins/RecSys-LLMs/blob/08d4e734/project/far-trans/starter.py).
SHA-256 обоих локальных файлов:
`bf6b7c0b0b271e057e82547eff23738e65bc9cdbb626703d13d1801ff99aab80`.

Локальная папка данных HW2 относительно корня репозитория:
`project_group_2module/data/hw2/temporal/raw/`. Все четыре хеша совпали с `source_csv_sha256` из HW2.

| Файл | SHA-256 |
| --- | --- |
| `transactions.csv` | `358871fa1311a802799df86e56c3d633513566965b01412d058e0f8fbe6cd54b` |
| `asset_information.csv` | `33f9897b14087068fba53a0bc9e24a0031b096bd3ad3e977e534153f29b7a590` |
| `customer_information.csv` | `c4ad52ebca90e32bf3df5eb64f362b7a3437b77d978b22627cc46927fe7064af` |
| `close_prices.csv` | `6ba1fe8390b31dfb3ab4e3e824910f9e8da4684cb6074cdb82eb6422a323656d` |
