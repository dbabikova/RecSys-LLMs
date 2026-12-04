"""Reproduce HW2 and run the frozen FAR-Trans baseline protocol."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter


PROJECT = Path(__file__).resolve().parent
HW2 = PROJECT.parent / "project_group_2module"
SOURCE = HW2 / "data/hw2/inputs/starter_used_in_colab.py"
DATA = HW2 / "data/hw2/temporal/raw"
METHODS = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell")
SCORES = ("ndcg_at_10", "ndcg_at_10_nonempty")
COUNTS = ("users", "nonempty_truth_users", "empty_truth_users")
TOLERANCE = 1e-9


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_inputs(starter, data):
    sources = read_json(HW2 / "hw2/SOURCES.json")
    expected_starter = sources["local_input_sha256"]["starter_used_in_colab.py"]
    require(sha256(starter) == expected_starter, f"Starter SHA-256 differs: {starter}")
    for name, expected in sources["source_csv_sha256"].items():
        require(sha256(data / name) == expected, f"Dataset SHA-256 differs: {name}")
    return sources


def run_starter(starter, data, window, *flags):
    out = PROJECT / "outputs" / window / "baselines"
    command = [
        sys.executable, "-B", str(starter), "run",
        "--data-dir", str(data), "--output-dir", str(out), *flags,
    ]
    start = perf_counter()
    subprocess.run(command, check=True, env={**os.environ, "PYTHONHASHSEED": "42"})
    elapsed = perf_counter() - start
    metrics = read_json(out / "metrics.json")
    protocol = read_json(out / "protocol.json")
    require(metrics["protocol_hash"] == protocol["protocol_hash"],
            f"{window}: metrics and protocol hashes differ")
    return metrics, protocol, elapsed


def repro(starter, data, sources):
    reference = read_json(HW2 / "hw2/JUNE_RESULTS.json")["shared_baselines"]
    metrics, protocol, _ = run_starter(starter, data, "repro")
    methods = metrics["methods"]
    require(set(methods) == set(reference) == set(METHODS), "Unexpected methods")
    same_protocol = protocol["protocol_hash"] == sources["protocol_hash"]
    counts_match = all(methods[m][key] == reference[m][key] for m in METHODS for key in COUNTS)
    deltas = {m: [abs(methods[m][key] - reference[m][key]) for key in SCORES] for m in METHODS}
    passed = same_protocol and counts_match and max(map(max, deltas.values())) <= TOLERANCE
    lines = [
        "# Проверка воспроизводимости HW2",
        "",
        f"**Результат — {'совпало' if passed else 'расхождение'}.** "
        "Допуск для абсолютной разницы — `1e-9`.",
        "",
        "Стартер запущен с настройками HW2 по умолчанию. Cutoff — 2021-06-01, "
        "правый край окна — 2021-07-01 (исключительно), warm, candidate count 50, k=10, повторы разрешены.",
        "Сравнение выполнено с `shared_baselines` в "
        "[HW2 JUNE_RESULTS.json](../project_group_2module/hw2/JUNE_RESULTS.json).",
        "",
        f"Хеш протокола HW2 — `{sources['protocol_hash']}`.",
        f"Хеш нового прогона — `{protocol['protocol_hash']}`.",
        "Хеш протокола включает упорядоченный список пользователей.",
        f"В прогоне {len(protocol['users'])} пользователей, "
        f"{methods['popularity']['nonempty_truth_users']} с непустой truth и "
        f"{len(protocol['eligible_assets'])} eligible assets.",
        f"Размеры выборок по всем методам {'совпали' if counts_match else 'различаются'}.",
        "",
        "| Метод | HW2 all | Прогон all | Δ all | HW2 nonempty | Прогон nonempty | Δ nonempty |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        ref_all, ref_nonempty = (reference[method][key] for key in SCORES)
        all_score, nonempty_score = (methods[method][key] for key in SCORES)
        delta_all, delta_nonempty = deltas[method]
        lines.append(
            f"| {method} | {ref_all} | {all_score} | {delta_all:g} | "
            f"{ref_nonempty} | {nonempty_score} | {delta_nonempty:g} |"
        )
    (PROJECT / "REPRO_CHECK.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    require(passed, "HW2 reproduction differs. See REPRO_CHECK.md.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("repro",))
    parser.add_argument("--starter", type=Path, default=SOURCE)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    sources = check_inputs(args.starter, args.data_dir)
    repro(args.starter, args.data_dir, sources)


if __name__ == "__main__":
    main()
