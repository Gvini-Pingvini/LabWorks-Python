"""Шаг 10. Схема для Poseidon, USGS и каталога извержений."""

import codecs
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa


FILES = {
    "poseidon": "poseidon.csv",
    "usgs": "USGS_Global_Earthquake_Catalog.csv",
    "volcano": "global_volcano_eruption_intelligence.csv",
}
TITLES = {"poseidon": "Poseidon", "usgs": "USGS", "volcano": "Извержения вулканов"}
GROUPS = {"poseidon": "type", "usgs": "type", "volcano": "country"}
TEXT = pd.ArrowDtype(pa.string())
SCHEMA = {}


def rule(fields, dtype, why):
    """Назначить одно правило полям с одинаковой семантикой."""
    for name in fields.split():
        if name in SCHEMA:
            raise ValueError(f"Два правила для {name}")
        SCHEMA[name] = (dtype, why)


rule(
    "id noaa_event_id linked_tsunami_event_id linked_earthquake_event_id",
    "text",
    "Ключ события. Возможны буквы и начальные нули. Словарь растёт с каталогом.",
)
rule(
    "noaa_location_id volcanoLocationNewNum volcanoLocationNum",
    "text",
    "Код объекта. Важны символы, дефисы и начальные нули, арифметика не нужна.",
)
rule(
    "place location_description",
    "text",
    "Свободное описание места. Состав фраз не ограничен справочником.",
)
rule(
    "eruption_agent_codes eruption_agent_decoded",
    "text",
    "Перечень из нескольких причин. Сочетания и порядок могут меняться.",
)
rule(
    "dataset_version", "text", "Номер версии может содержать несколько точек и суффикс."
)


rule(
    "time updated",
    "utc",
    "Время события или обновления с часовым поясом приводим к UTC.",
)
rule(
    "retrieved_date build_timestamp",
    "date",
    "Календарная дата выгрузки или сборки. В исходнике часовой пояс не указан.",
)
rule(
    "eruption_date",
    "historical",
    "Полная дата может быть раньше 1677 года. Микросекунды расширяют диапазон дат. Год отдельно.",
)
rule(
    "year",
    "Int32",
    "Год бывает отрицательным. Знаковое поле с запасом для древних событий.",
)
rule("month day", "UInt8", "Месяц от 1 до 12, день от 1 до 31. Возможны пропуски.")
rule(
    "hour minute second",
    "UInt8",
    "Часы 0–23, минуты 0–59, секунды до 60. Достаточно байта.",
)
rule(
    "lat_bin lon_bin",
    "UInt16",
    "Номер градусной ячейки может превышать 255 при охвате 360°.",
)


rule(
    "type status",
    "category",
    "Повторяющийся тип события или статус проверки из справочника.",
)
rule("mag_type magType", "category", "Ограниченный перечень шкал магнитуды.")
rule(
    "net locationSource magSource data_source",
    "category",
    "Коды сетей и источников повторяются для многих событий.",
)
rule(
    "volcano_name volcano_type",
    "category",
    "Название или класс вулкана из каталога объектов.",
)
rule(
    "country country_continent country_region country_subregion tectonic_region",
    "category",
    "Названия территорий из повторяющегося географического справочника.",
)
rule(
    "eruption_status eruption_time_code",
    "category",
    "Справочник статусов и обозначений точности датировки.",
)
rule(
    "century decade era season_northern_hemisphere",
    "category",
    "Метка календарной группы или сезона многократно используется в каталоге.",
)
rule(
    "hemisphere_ns hemisphere_ew", "category", "Два возможных полушария для каждой оси."
)
rule(
    "vei_category damage_tier vei_risk_tier volcano_activity_category",
    "category",
    "Классы интенсивности, ущерба, риска или активности имеют отдельные шкалы.",
)
rule(
    "tsunami is_significant publish is_eruption tsunami_confirmed ring_of_fire "
    "island_volcano has_casualties",
    "boolean",
    "Двоичный признак с возможным отсутствием ответа. Истина, ложь или пропуск.",
)
rule("vei", "UInt8", "Порядковая шкала VEI от 0 до 8 с возможными пропусками.")
rule(
    "deathsAmountOrderTotal deathsAmountOrder damage_scale_total damage_scale_direct "
    "housesDestroyedAmountOrderTotal housesDestroyedAmountOrder injuriesAmountOrder "
    "injuriesAmountOrderTotal missingAmountOrder missingAmountOrderTotal",
    "UInt8",
    "Код порядковой шкалы ущерба. Для небольших неотрицательных уровней хватает байта.",
)


rule(
    "sig nst mag_nst magNst volcano_eruption_count_in_dataset",
    "UInt32",
    "Неотрицательный балл или счётчик. Сотни и тысячи значений могут превысить 255.",
)
rule(
    "deaths_total deaths_direct injuries_direct injuries_total structures_destroyed "
    "structures_destroyed_total missing_persons missing_persons_total",
    "UInt32",
    "Число людей или строений в событии может исчисляться миллионами. Допустим пропуск.",
)
rule(
    "country_population",
    "UInt64",
    "Численность населения исчисляется миллиардами, нужен запас роста.",
)
rule(
    "elevation_m",
    "Int32",
    "Высота в целых метрах может быть отрицательной у подводных вулканов.",
)
rule(
    "latitude longitude",
    "float64",
    "Широта в пределах ±90°, долгота ±180°. Сохраняем точность для сопоставления координат.",
)
rule(
    "depth magnitude mag dmin rms gap horizontal_error depth_error mag_error "
    "horizontalError depthError magError",
    "float32",
    "Измерения и погрешности. Около семи значащих цифр с проверкой отклонения при приведении.",
)
rule(
    "energy_joules log_energy energy_release_joules_approx ejecta_volume_km3_min",
    "float64",
    "Шкала охватывает много порядков. Сохраняем точность для расчётов энергии и объёма.",
)
rule(
    "damage_est_millions_usd damage_total_millions_usd",
    "float64",
    "Оценки ущерба в миллионах с дробной частью. Не уменьшаем точность при суммировании.",
)
rule(
    "country_area_km2 avg_eruption_return_period_years",
    "float64",
    "Площади и интервалы могут охватывать много порядков и иметь дробную часть.",
)
rule(
    "est_plume_height_km human_impact_score composite_hazard_score row_completeness_pct",
    "float32",
    "Высота, индексы и проценты. Достаточно порядка семи значащих цифр.",
)


def find_source(root, key, mode):
    """Повторяем пути из шагов 6 и 9, включая пробел перед расширением."""
    folder = Path(root) / "data" / ("raw" if mode == "full" else "interim")
    name = FILES[key] if mode == "full" else f"{key}_sample.csv"
    path = folder / name
    if path.is_file():
        return path
    matches = [
        p
        for p in folder.glob("*")
        if p.is_file()
        and p.suffix.lower() == ".csv"
        and p.stem.strip().lower() == Path(name).stem.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Проверь CSV из шага 6 по пути {path}")


def csv_settings(path):
    with path.open("rb") as file:
        sample = file.read(65536)
    if sample.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        try:
            codecs.getincrementaldecoder("utf-8-sig")().decode(sample)
            encoding = "utf-8-sig"
        except UnicodeDecodeError:
            encoding = "cp1251"
    with path.open(encoding=encoding) as file:
        header = file.readline()
    sep = max([",", ";", "\t", "|"], key=header.count)
    return dict(
        encoding=encoding,
        sep=sep,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )


def historical_date(value):
    """Сохраняем точность до дня, когда в исходной строке есть полная дата."""
    if pd.isna(value):
        return None
    for fmt in ("%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def read_typed_csv(path, key):
    """Применить схему при чтении. Вернуть таблицу, обоснования и журнал исключений."""
    options = csv_settings(Path(path))
    names = pd.read_csv(path, nrows=0, **options).columns
    if GROUPS[key] not in names:
        raise ValueError(
            f"В {path.name} нет поля {GROUPS[key]}. Проверь заголовок и разделитель."
        )
    unknown = [c for c in names if c not in SCHEMA]
    if unknown:
        raise ValueError(f"Добавь в src/config.py правила для новых полей {unknown}")
    types = {c: SCHEMA[c][0] for c in names}
    reasons = {c: SCHEMA[c][1] for c in names}

    dtypes = {}
    for c, kind in types.items():
        if kind == "category":
            dtypes[c] = "category"
        elif kind in {"text", "historical", "date", "utc"}:
            dtypes[c] = TEXT
        elif kind == "boolean":
            dtypes[c] = "boolean"
        elif key == "volcano" and kind.startswith("float"):
            dtypes[c] = TEXT  # Смешанные десятичные знаки и повреждённые записи.
    df = pd.read_csv(path, dtype=dtypes, **options)
    if df.empty:
        raise ValueError(f"Нет записей в {path.name}")
    issues = []

    def record(col, mask, message):
        bad = df.loc[mask, col]
        if len(bad):
            issues.append(
                pd.DataFrame(
                    {
                        "Номер записи": bad.index + 1,
                        "Столбец": col,
                        "Исходное значение": bad.astype(str).to_numpy(),
                        "Причина": message,
                    }
                )
            )

    for c, kind in types.items():
        s = df[c]
        if kind in {"text", "category", "boolean"}:
            continue
        if kind == "utc":
            df[c] = pd.to_datetime(s, format="ISO8601", utc=True, errors="raise")
        elif kind == "date":
            fmt = "%d.%m.%Y" if c == "retrieved_date" else "%d.%m.%Y %H:%M"
            try:
                df[c] = pd.to_datetime(s, format=fmt, errors="raise")
            except ValueError:
                df[c] = pd.to_datetime(s, format="ISO8601", errors="raise")
        elif kind == "historical":
            dates = pd.Series(
                [historical_date(x) for x in s], index=s.index, dtype="datetime64[us]"
            )
            incomplete = s.notna() & dates.isna()
            record(
                c,
                incomplete,
                "Нет полной календарной даты. Исходная запись сохранена в журнале.",
            )
            df[c] = dates
            reasons[c] += (
                " Неполные даты отмечены NaT. Исходная запись сохранена в журнале."
            )
        elif kind.startswith("float"):
            values = s
            if not pd.api.types.is_numeric_dtype(s):
                cleaned = s.astype(TEXT).str.strip().str.replace(",", ".", regex=False)
                values = pd.to_numeric(cleaned, errors="coerce").astype("float64")
                invalid = s.notna() & values.isna()
                if invalid.any():
                    record(
                        c,
                        invalid,
                        "Запись не распознана как число. Столбец оставлен текстовым.",
                    )
                    df[c] = s.astype(TEXT)
                    reasons[c] += (
                        " Есть неоднозначные записи. До очистки сохраняем весь столбец как текст."
                    )
                    continue
            values = values.astype("float64")
            if kind == "float32":
                small = values.astype("float32")
                if np.allclose(small, values, rtol=1e-6, atol=0, equal_nan=True):
                    df[c] = small
                else:
                    df[c] = values
                    reasons[c] += " Погрешность превысила допуск, оставлен float64."
            else:
                df[c] = values
        else:
            values = pd.to_numeric(s, errors="raise")
            limits = np.iinfo(kind.lower())
            clean = values.dropna()
            if len(clean) and (
                clean.min() < limits.min
                or clean.max() > limits.max
                or (pd.api.types.is_float_dtype(clean) and (clean % 1 != 0).any())
            ):
                raise ValueError(
                    f"Столбец {c} содержит значения вне диапазона {kind}. Проверь исходник."
                )
            df[c] = values.astype(kind)
    journal = (
        pd.concat(issues, ignore_index=True)
        if issues
        else pd.DataFrame(
            columns=["Номер записи", "Столбец", "Исходное значение", "Причина"]
        )
    )
    return df, reasons, journal
