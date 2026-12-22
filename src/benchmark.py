"""Шаг 11. Сравнение pandas и Polars на типизированных файлах шага 10."""

import argparse
import gc
import json
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter

import psutil


# Название набора, столбец для группировки, числовое поле, порог.
SPECS = {
    "poseidon": ("Poseidon", "type", "magnitude", 2.0),
    "usgs": ("USGS", "type", "mag", 2.0),
    "volcano": ("Извержения вулканов", "volcano_type", "vei", 2),
}
OPERATIONS = {
    "read": "Чтение Parquet",
    "filter": "Фильтрация",
    "group": "Группировка и медиана",
    "sort": "Сортировка",
    "join": "Соединение со справочником",
    "chain": "Цепочка операций (Polars Lazy)",
}
LAZY = "group_lazy"

# Два небольших справочника для левого соединения по исходной метке.
EVENTS = {
    "earthquake": "Землетрясение",
    "quarry blast": "Карьерный взрыв",
    "explosion": "Взрыв",
    "other event": "Другое событие",
    "chemical explosion": "Химический взрыв",
    "nuclear explosion": "Ядерный взрыв",
    "experimental explosion": "Экспериментальный взрыв",
    "ice quake": "Ледотрясение",
    "rock burst": "Горный удар",
    "landslide": "Оползень",
    "collapse": "Обрушение",
    "sonic boom": "Звуковой удар",
    "sonicboom": "Звуковой удар",
    "Rock Slide": "Обвал",
    "rockslide": "Обвал",
    "mine collapse": "Обрушение шахты",
    "mining explosion": "Взрыв при горных работах",
    "quarry": "Карьер",
    "volcanic eruption": "Извержение вулкана",
    "meteorite": "Метеорит",
    "induced or triggered event": "Индуцированное событие",
    "accidental explosion": "Случайный взрыв",
    "acoustic noise": "Акустический шум",
    "not reported": "Тип не указан",
}
VOLCANOES = {
    "Stratovolcano": "Стратовулкан",
    "Caldera": "Кальдера",
    "Shield volcano": "Щитовой вулкан",
    "Complex volcano": "Сложный вулкан",
    "Compound volcano": "Составной вулкан",
    "Cinder cone": "Шлаковый конус",
    "Lava dome": "Лавовый купол",
    "Maar": "Маар",
    "Submarine volcano": "Подводный вулкан",
    "Submarine volcanoes": "Подводные вулканы",
    "Subglacial volcano": "Подледниковый вулкан",
    "Pyroclastic shield": "Пирокластический щит",
    "Pyroclastic cone": "Пирокластический конус",
    "Tuff cone": "Туфовый конус",
    "Lava cone": "Лавовый конус",
    "Fissure vent": "Трещинное жерло",
    "Volcanic field": "Вулканическое поле",
    "Pumice cone": "Пемзовый конус",
    "Mud volcano": "Грязевой вулкан",
    "Crater rows": "Цепочки кратеров",
}


def process_peak_mb(process):
    """Пиковая резидентная память всего процесса по данным ОС."""
    if sys.platform == "win32":
        return process.memory_info().peak_wset / 1e6
    if sys.platform.startswith("linux"):
        # VmHWM относится к адресному пространству текущего запуска Python.
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024 / 1e6
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak * 1024 / 1e6


def measure(action, operation, repeats, records):
    """Один прогрев, затем замеры времени и оценка пика RSS каждой операции."""
    process = psutil.Process()
    warm = action()
    del warm
    for i in range(1, repeats + 1):
        gc.collect()
        stop = threading.Event()
        ready = threading.Event()
        readings = [process.memory_info().rss]

        def watch():
            ready.set()
            while not stop.wait(0.002):
                readings.append(process.memory_info().rss)

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        ready.wait()
        try:
            start = perf_counter()
            result = action()
            elapsed = perf_counter() - start
            readings.append(process.memory_info().rss)
        finally:
            stop.set()
            thread.join()

        records.append(
            {
                "op": operation,
                "repeat": i,
                "seconds": elapsed,
                "base_mb": readings[0] / 1e6,
                "peak_mb": max(readings) / 1e6,
                "samples": len(readings),
            }
        )
        if i < repeats:
            del result
    return result


def pandas_steps(path, key, value, limit, lookup):
    import pandas as pd

    labels = pd.DataFrame({"key": list(lookup), "name_ru": list(lookup.values())})

    def read():
        return pd.read_parquet(path, engine="pyarrow")

    def select(df):
        mask = df[key].notna() & df[value].notna() & (df[value] >= limit)
        return df.loc[mask]

    def group(df):
        values = df[value].astype("float64")
        result = values.groupby(df[key], observed=True, sort=False).median()
        out = result.rename("median").rename_axis("key").reset_index()
        out["key"] = out["key"].astype(str)
        return out

    def sort(df):
        return df.sort_values(
            ["median", "key"], ascending=[False, True], ignore_index=True
        )

    def join(df):
        return df.merge(labels, on="key", how="left", sort=False)

    def chain():
        return join(sort(group(select(read()))))

    return read, select, group, sort, join, chain


def polars_steps(path, key, value, limit, lookup):
    import polars as pl

    labels = pl.DataFrame({"key": list(lookup), "name_ru": list(lookup.values())})

    def read():
        return pl.read_parquet(path)

    def select(df):
        x = pl.col(value)
        return df.filter(
            pl.col(key).is_not_null() & x.is_not_null() & x.is_not_nan() & (x >= limit)
        )

    def group(df):
        return (
            df.group_by(key)
            .agg(pl.col(value).cast(pl.Float64).median().alias("median"))
            .select(pl.col(key).cast(pl.String).alias("key"), "median")
        )

    def sort(df):
        return df.sort(["median", "key"], descending=[True, False])

    def join(df):
        return df.join(labels, on="key", how="left", maintain_order="left")

    def chain():
        query = sort(group(select(pl.scan_parquet(path))))
        return query.join(
            labels.lazy(), on="key", how="left", maintain_order="left"
        ).collect()

    return read, select, group, sort, join, chain


def worker(engine, scenario, dataset, path, repeats):
    """Выполняется дочерним процессом. Импортируется только измеряемая библиотека."""
    _, key, value, limit = SPECS[dataset]
    lookup = VOLCANOES if dataset == "volcano" else EVENTS
    factory = pandas_steps if engine == "pandas" else polars_steps
    read, select, group, sort, join, chain = factory(path, key, value, limit, lookup)
    records = []
    result = {"engine": engine, "scenario": scenario, "records": records}

    if scenario == "chain":
        final = measure(chain, "chain", repeats, records)
    else:
        raw = measure(read, "read", repeats, records)
        result["shape"] = list(raw.shape)
        subset = measure(lambda: select(raw), "filter", repeats, records)
        result["selected"] = len(subset)
        del raw
        if not len(subset):
            raise ValueError(
                f"После фильтрации {dataset} не осталось строк. Проверь порог."
            )

        grouped = measure(lambda: group(subset), "group", repeats, records)
        if engine == "polars":
            # Обе группировки получают одну и ту же уже отфильтрованную таблицу.
            lazy = measure(
                lambda: group(subset.lazy()).collect(), LAZY, repeats, records
            )
            if sort(grouped).rows() != sort(lazy).rows():
                raise ValueError("Различаются медианы Polars Eager и Polars Lazy.")
            del lazy
        del subset
        ordered = measure(lambda: sort(grouped), "sort", repeats, records)
        final = measure(lambda: join(ordered), "join", repeats, records)
        if len(final) != len(grouped):
            raise ValueError("После соединения изменилось число групп.")

    # Итоговая таблица мала. Сравнение библиотек выполняется вне замеров.
    result["process_peak"] = max(
        process_peak_mb(psutil.Process()), max(r["peak_mb"] for r in records)
    )
    if engine == "pandas":
        final["name_ru"] = final["name_ru"].fillna("")
        result["rows"] = final.to_dict(orient="records")
    else:
        result["rows"] = final.fill_null("").to_dicts()
    return result


def run_dataset(path, dataset, repeats=3):
    """Запустить четыре отдельных процесса, проверить результаты и вернуть измерения."""
    if repeats < 3:
        raise ValueError("Укажи минимум три повтора.")
    jobs = {}
    for scenario in ("stages", "chain"):
        for engine in ("pandas", "polars"):
            label = "отдельные операции" if scenario == "stages" else "цепочка целиком"
            print(f"  {engine} • {label}", flush=True)
            cmd = [
                sys.executable,
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                engine,
                scenario,
                dataset,
                str(path),
                str(repeats),
            ]
            done = subprocess.run(
                cmd, capture_output=True, encoding="utf-8", errors="replace"
            )
            if done.returncode:
                raise RuntimeError(
                    f"Ошибка при запуске {engine} ({label}).\n{done.stderr[-4000:]}"
                )
            jobs[engine, scenario] = json.loads(done.stdout)

    p, q = jobs["pandas", "stages"], jobs["polars", "stages"]
    if p["shape"] != q["shape"] or p["selected"] != q["selected"]:
        raise ValueError("Различаются размеры входных или отфильтрованных таблиц.")
    for job in jobs.values():
        if job["rows"] != p["rows"]:
            raise ValueError(
                f"Различаются ключи, медианы, порядок или подписи для {job['engine']}."
            )
    return list(jobs.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение обработки таблиц из шага 10"
    )
    parser.add_argument("engine", choices=["pandas", "polars"])
    parser.add_argument("scenario", choices=["stages", "chain"])
    parser.add_argument("dataset", choices=list(SPECS))
    parser.add_argument("path", type=Path)
    parser.add_argument("repeats", type=int)
    args = parser.parse_args()
    print(json.dumps(worker(**vars(args)), ensure_ascii=True, allow_nan=False))
