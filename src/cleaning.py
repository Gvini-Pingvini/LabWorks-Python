"""Общие функции шагов 12 и 13. Все пути записи находятся вне data/raw."""
from pathlib import Path
import csv
import gc
import json
import re
import calendar
import logging
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
from . import config as cfg

STR = "string[pyarrow]"
STEPS = {
    "names": "Имена столбцов", "missing": "Скрытые пропуски",
    "types": "Типы и даты", "duplicates": "Дубликаты и ключи",
    "categories": "Категории", "text": "Текст", "units": "Единицы",
    "limits": "Предметные ограничения", "profile": "Пропуски по группам",
    "outliers": "Выбросы", "save": "Сохранение и объединение",
}
KEY = {"poseidon": "id", "usgs": "id", "volcano": "noaa_event_id"}
GROUP = {"poseidon": "type", "usgs": "type", "volcano": "volcano_type"}
VALUE = {"poseidon": "magnitude", "usgs": "mag", "volcano": "vei"}
MARKERS = ["", "-", "—", "–", "?", "null", "none", "n/a", "nan", "нет данных", "не указано"]
TODAY = date.today()


def standard(name):
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"[^\w]+|_+", "_", name.strip().lower()).strip("_")


RULES = {standard(k): v[0] for k, v in cfg.SCHEMA.items()}


def export(df, path):
    df.to_csv(path, sep=";", index=False, encoding="utf-8-sig", decimal=",")


def locate(key, raw):
    name = cfg.FILES[key]
    hits = [p for p in raw.glob("*") if p.is_file() and p.suffix.lower() == ".csv"
            and p.stem.strip().lower() == Path(name).stem.lower()]
    if len(hits) != 1:
        raise FileNotFoundError(f"В {raw} нужен один файл {name}. Найдено {len(hits)}.")
    return hits[0]


def names(df, key, job):
    cols = list(map(standard, df))
    if "" in cols or len(set(cols)) != len(cols):
        raise ValueError(f"{key} — после переименования возникли пустые или совпадающие имена")
    original = list(df)
    df.columns = cols
    absent = {KEY[key], GROUP[key], VALUE[key], "latitude", "longitude",
              "year" if key == "volcano" else "time"} - set(cols)
    if absent:
        raise ValueError(f"У {key} отсутствуют поля {sorted(absent)}. Проверь CSV и разделитель.")
    export(pd.DataFrame({"Исходное": original, "Новое": cols}), job.dir / f"{key}_columns.csv")
    return df, 0, f"Переименовано полей — {sum(a!=b for a,b in zip(original, cols))}"


def missing(df, key, job):
    touched = np.zeros(len(df), bool)
    for c in df:
        s = df[c]
        # Числовые маркеры и даты проверяем также при преобразовании типов.
        if RULES.get(c) not in ("text", "category", "historical", "date", "utc", None):
            continue
        stripped = s.str.strip()
        mask = stripped.str.lower().isin(MARKERS)
        if c == KEY[key]:
            mask |= stripped.eq("0").fillna(False)
        clean = stripped.mask(mask)
        touched |= (s.notna() & (mask | s.ne(stripped).fillna(False))).to_numpy(bool)
        df[c] = clean
    return df, int(touched.sum()), "Нули магнитуды, глубины и координат сохранены"


def invalid(df, key, job, col, mask, reason, touched):
    mask = mask.fillna(False)
    if mask.any():
        ids = df.index[mask]
        rows = pd.DataFrame({"Запись": ids + 1, "Поле": col,
                             "Значение": df.loc[mask, col].astype(str).to_numpy(), "Причина": reason})
        rows.to_csv(job.dir / f"{key}_issues.csv", mode="a", index=False,
                    header=False, sep=";", encoding="utf-8")
        touched |= mask.to_numpy(bool)


def types(df, key, job):
    touched = np.zeros(len(df), bool)
    changed = 0
    for c in df:
        s = df[c]
        kind = RULES.get(c, "text")
        if kind in ("category", "text"):
            continue
        changed += 1
        if kind == "utc":
            result = pd.to_datetime(s, format="ISO8601", utc=True, errors="coerce")
        elif kind == "date":
            result = pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce")
        elif kind == "historical":
            result = pd.Series([cfg.historical_date(v) for v in s], index=s.index, dtype="datetime64[us]")
            # Не приписываем событию 1 января при неизвестных дне или месяце.
            if {"day","month"} <= set(df):
                result = result.mask(df.day.isna() | df.month.isna())
        elif kind == "boolean":
            result = s.str.lower().map({"true": True, "false": False, "1": True, "0": False,
                                       "yes": True, "no": False}).astype("boolean")
        else:
            clean = s.str.strip()
            if key == "volcano":
                clean = clean.str.replace(",", ".", regex=False)
            x = pd.to_numeric(clean, errors="coerce").astype("float64")
            x = x.where(np.isfinite(x))
            if kind.startswith(("UInt", "Int")):
                bounds = np.iinfo(kind.lower())
                good = x.between(bounds.min, bounds.max) & x.eq(np.trunc(x))
                result = x.where(good).astype(kind)
            else:
                result = x
        invalid(df, key, job, c, s.notna() & result.isna(),
                "Неполная дата или значение не соответствует типу", touched)
        df[c] = result
    return df, len(df) if changed else 0, f"Изменены типы {changed} полей. Строк с исключениями — {touched.sum()}"


def duplicates(df, key, job):
    col = KEY[key]
    missing_id = df[col].isna()
    if missing_id.any():
        df.loc[missing_id].to_parquet(job.dir / f"{key}_no_id.parquet", index=False)
    df = df.loc[~missing_id] if missing_id.any() else df
    # Полное совпадение возможно только при равных идентификаторах.
    repeated = df[col].duplicated(keep=False)
    part = df.loc[repeated]
    exact = part.duplicated(keep="last")
    part = part.loc[~exact]
    date_col = {"usgs":"updated", "poseidon":"time", "volcano":"eruption_date"}[key]
    if date_col in part:
        part = part.sort_values(date_col, kind="stable", na_position="first")
    survivors = part.drop_duplicates(col, keep="last")
    removed = df.index[repeated].difference(survivors.index)
    if len(removed):
        df = df.drop(index=removed)
    msg = f"Нет ключа — {missing_id.sum()}, полных повторов — {exact.sum()}, иных по ключу — {len(part)-len(survivors)}"
    return df, 0, msg


def categories(df, key, job):
    touched = np.zeros(len(df), bool)
    for c in list(df):
        if RULES.get(c) != "category":
            continue
        s = df[c]
        v = s.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        if c == "type":
            v = v.replace({"rock slide": "rockslide", "sonicboom": "sonic boom",
                           "not reported": pd.NA})
        if c == "volcano_type":
            v = v.replace({"submarine volcanoes": "submarine volcano"})
        touched |= (s.notna() & (v.isna() | s.ne(v).fillna(False))).to_numpy(bool)
        df[c] = v.astype("category")
    labels = df[GROUP[key]].astype(STR).fillna("не указан")
    counts = labels.value_counts()
    rare = counts[(counts < 5) & (counts.index != "не указан")].index
    df["kind_group"] = labels.mask(labels.isin(rare), "прочие").astype("category")
    return df, len(df), f"Нормализовано строк — {touched.sum()}. Группа «прочие» для {len(rare)} меток с частотой < 5"


def text(df, key, job):
    touched = np.zeros(len(df), bool)
    for c in ["place", "location_description", "volcano_name", "eruption_agent_decoded"]:
        if c not in df:
            continue
        s = df[c]
        v = (s.str.replace(r"<[^>]*>", " ", regex=True)
             .str.replace("&nbsp;", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip())
        v = v.mask(v.str.lower().isin(MARKERS + ["unknown", "not reported"]))
        touched |= (s.notna() & (v.isna() | s.ne(v).fillna(False))).to_numpy(bool)
        df[c] = v
    return df, int(touched.sum()), "Очищены описания места и подписи"


def units(df, key, job):
    if key == "volcano":
        cols = [c for c in df if c.endswith("_millions_usd")]
        for col in cols:
            df[col.replace("_millions_usd", "_usd")] = df.pop(col) * 1_000_000
        return df, len(df) if cols else 0, "Оценки ущерба переведены из миллионов долларов в доллары США"
    df.rename(columns={"depth":"depth_km", "mag":"magnitude"}, inplace=True)
    return df, 0, "Глубина в км. Метод магнитуды сохранён. VEI хранится отдельно"


def limits(df, key, job):
    touched = np.zeros(len(df), bool)
    def clear(col, mask, reason):
        mask = mask.fillna(False) & df[col].notna()
        if mask.any():
            invalid(df, key, job, col, mask, reason, touched)
            df.loc[mask, col] = pd.NA
    for col, low, high in [
        ("latitude",-90,90), ("longitude",-180,180), ("gap",0,360), ("vei",0,8),
        ("month",1,12), ("day",1,31), ("hour",0,23), ("minute",0,59), ("second",0,60),
        ("row_completeness_pct",0,100), ("year",-1000000,job.today.year),
    ]:
        if col in df:
            clear(col, ~df[col].between(low,high), f"Допустимые границы {low}…{high}")
    for col in ["energy_joules","energy_release_joules_approx","ejecta_volume_km3_min","rms",
                "dmin","mag_error","horizontal_error","depth_error","damage_est_usd","damage_total_usd",
                "avg_eruption_return_period_years","country_area_km2","est_plume_height_km"]:
        if col in df:
            clear(col, df[col]<0, "Отрицательная величина недопустима")
    for col in ["time","updated","retrieved_date","build_timestamp","eruption_date"]:
        if col in df:
            high = pd.Timestamp(job.today, tz=df[col].dt.tz) + pd.Timedelta(days=1)
            clear(col, df[col]>=high,"Дата позже контрольного дня")
    if {"time","updated"} <= set(df):
        clear("updated", df.updated < df.time, "Обновление раньше события")
    if key == "volcano":
        for i, row in df[["year","month","day"]].iterrows():
            y,m,d = row
            if pd.notna(y) and pd.notna(m) and pd.notna(d):
                if d > calendar.monthrange(int(y), int(m))[1] or (y,m,d) > (job.today.year,job.today.month,job.today.day):
                    clear("day", pd.Series(df.index == i, index=df.index), "Невозможная дата")
        dt = df.eruption_date.dt
        bad = (df.year.isna() | df.month.isna() | df.day.isna() |
               (dt.year != df.year) | (dt.month != df.month) | (dt.day != df.day))
        clear("eruption_date", bad, "Дата неполная или отличается от компонентов")
        for a,b in [("deaths_direct","deaths_total"),("injuries_direct","injuries_total"),
                    ("structures_destroyed","structures_destroyed_total"),("missing_persons","missing_persons_total")]:
            if {a,b} <= set(df):
                mask = df[a] > df[b]
                clear(a,mask,"Прямое число больше общего")
                clear(b,mask,"Общее число меньше прямого")
    elif key == "poseidon":
        for c in ["year","month","day","hour","minute","second"]:
            if c in df:
                calculated = getattr(df.time.dt,c)
                conflict = df.time.notna() & (df[c].isna() | (df[c]!=calculated))
                if conflict.any():
                    touched |= conflict.to_numpy(bool)
                    df.loc[conflict,c] = calculated.loc[conflict].astype(df[c].dtype)
    return df, int(touched.sum()), "Ошибки записаны отдельно. Отрицательная магнитуда и глубина сами по себе допустимы"


def profile(df, key, job):
    group = df["kind_group"]
    na = df.isna()
    counts = na.sum()
    rates = na.groupby(group, observed=True).mean().mul(100)
    by = rates.copy()
    by.insert(0,"Записей", group.value_counts().reindex(by.index))
    export(by.round(4).rename_axis("Группа").reset_index(), job.dir / f"{key}_missing_by_group.csv")
    total = pd.DataFrame({"Поле": counts.index, "Пропусков": counts.values,
                         "Доля, %": (100*counts/len(df)).values,
                         "Максимум по группам, %": rates.max().values,
                         "Группа максимума": rates.idxmax().where(counts.gt(0)).values})
    export(total.round(4), job.dir / f"{key}_missing.csv")
    return df, 0, "Нет вымышленных заполнений. Для анализа долей проверяй число записей в группе"


def outliers(df, key, job):
    col = "vei" if key == "volcano" else "magnitude"
    x = df[col].astype(float)
    q1,q3 = x.quantile([.25,.75])
    lo,hi = q1-1.5*(q3-q1),q3+1.5*(q3-q1)
    iqr = (x<lo) | (x>hi)
    std = x.std(ddof=0)
    z = ((x-x.mean()).abs() > 3*std)
    df["outlier_iqr"],df["outlier_z"] = iqr.mask(x.isna()).astype("boolean"),z.mask(x.isna()).astype("boolean")
    export(pd.DataFrame([{"Поле":col,"Сравнено":x.count(),"Нижняя IQR":lo,"Верхняя IQR":hi,
                         "Среднее":x.mean(),"Сигма":std,"IQR":iqr.sum(),"Z":z.sum(),
                         "Оба":(iqr&z).sum(),"Только IQR":(iqr&~z).sum(),"Только Z":(~iqr&z).sum()}]),
           job.dir / f"{key}_outliers.csv")
    return df, len(df), f"IQR — {iqr.sum()}, |z| > 3 — {z.sum()}, оба — {(z&iqr).sum()}. Сильные события оставлены"


def save(df, key, job):
    path = job.out.parent / f"{key}_clean.parquet"
    if path == job.out:
        raise ValueError("Для общей таблицы выбери другое имя")
    df.to_parquet(path, index=False, compression="snappy")
    return df, 0, "Сохранены все профильные поля, включая флаги выбросов"


def common(df, key):
    """Общая проекция. Частичные даты, шкалы и происхождение различаем явно."""
    volcano = key == "volcano"
    dt = df["eruption_date" if volcano else "time"].dt
    date_str = dt.strftime("%Y-%m-%d") if not volcano else df.eruption_date.map(
        lambda v: None if pd.isna(v) else v.date().isoformat())
    out = pd.DataFrame(index=df.index)
    out["source"] = key
    out["event_id"] = df[KEY[key]]
    out["kind"] = df[GROUP[key]].astype(STR).fillna("не указан")
    out["event_date"] = date_str
    out["time_utc"] = None if volcano else dt.strftime("%H:%M:%S.%f")
    out["year_only"] = df.year.where(df.eruption_date.isna()) if volcano else None
    out["month_only"] = df.month.where(df.eruption_date.isna() & df.year.notna()) if volcano else None
    for c in ["latitude","longitude","depth_km","magnitude","mag_type","vei"]:
        out[c] = df.get(c)
    out["description"] = df.get("location_description" if volcano else "place")
    out["outlier_iqr"] = df.outlier_iqr
    out["outlier_z"] = df.outlier_z
    return out


FIELDS = [(c, pa.string()) for c in ["source","event_id","kind","event_date","time_utc"]]
FIELDS += [("year_only",pa.int32()),("month_only",pa.int16())]
FIELDS += [(c,pa.float64()) for c in ["latitude","longitude","depth_km","magnitude"]]
FIELDS += [("mag_type",pa.string()),("vei",pa.int16()),("description",pa.string()),
           ("outlier_iqr",pa.bool_()),("outlier_z",pa.bool_())]
SCHEMA = pa.schema(FIELDS)


def combine(job):
    n = 0
    parts = []
    tmp = job.out.with_suffix(".parquet.part")
    with pq.ParquetWriter(tmp, SCHEMA, compression="snappy") as writer:
        for key in job.keys:
            src = pq.ParquetFile(job.out.parent / f"{key}_clean.parquet")
            before = n
            for batch in src.iter_batches(batch_size=80000):
                frame = common(batch.to_pandas(), key)
                tab = pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False)
                writer.write_table(tab)
                n += len(tab)
            parts.append([key,src.metadata.num_rows,n-before])
    if n != sum(x[1] for x in parts) or pq.ParquetFile(tmp).metadata.num_rows != n:
        raise ValueError("При объединении изменилось количество строк")
    tmp.replace(job.out)
    export(pd.DataFrame(parts,columns=["Источник","До","После"]),job.dir/"union.csv")
    return n


FUNCTIONS = {name: globals()[name] for name in STEPS}


def load(path, job, key):
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(f"Требуется исходный CSV. Проверь {path}")
    options = cfg.csv_settings(path)
    with path.open(encoding=options["encoding"], newline="") as stream:
        cols = next(csv.reader(stream, delimiter=options["sep"]), [])
    if len(cols)<3 or len(cols)!=len(set(cols)) or not cols:
        raise ValueError(f"Проверь заголовок и разделитель в {path.name}")
    bad_file = job.dir / f"{key}_bad_rows.csv"
    rejected = 0
    with bad_file.open("w", encoding="utf-8-sig", newline="") as log:
        writer = csv.writer(log, delimiter=";")
        writer.writerow(["Строка","Ожидалось","Получено","Текст"])
        def reject(row):
            nonlocal rejected
            writer.writerow([row.number, row.expected_columns, row.actual_columns, row.text])
            rejected += 1
            return "skip"
        reader = pcsv.open_csv(
            path,
            read_options=pcsv.ReadOptions(encoding=options["encoding"], block_size=2**20),
            parse_options=pcsv.ParseOptions(delimiter=options["sep"],newlines_in_values=True,
                                            invalid_row_handler=reject),
            convert_options=pcsv.ConvertOptions(column_types={c:pa.string() for c in cols},
                                                 strings_can_be_null=True, null_values=[""]))
        frames, count = [], 0
        for batch in reader:
            if job.mode=="sample":
                batch = batch.slice(0,200000-count)
            frames.append(batch)
            count += len(batch)
            if job.mode=="sample" and count>=200000:
                break
    if not count:
        raise ValueError(f"{path.name} — нет читаемых записей")
    table = pa.Table.from_batches(frames)
    df = table.to_pandas(types_mapper=lambda dtype: pd.StringDtype(storage="pyarrow"))
    return df, rejected


class Run:
    """Обработка трёх наборов по очереди с одним рабочим файлом на источник."""
    def __init__(self, root, mode="sample", source=None, output=None, keys=None, today=TODAY):
        self.root, self.mode, self.today = Path(root).resolve(), mode, today
        if mode not in ("sample","full"):
            raise ValueError("Укажи sample или full")
        raw = Path(source).resolve() if source else self.root/"data"/"raw"
        self.keys = list(keys or cfg.FILES)
        if raw.is_file():
            if len(self.keys)!=1:
                raise ValueError("Для одного файла укажи --dataset poseidon, usgs или volcano")
            self.paths = {self.keys[0]:raw}
        elif raw.is_dir():
            self.paths = {k:locate(k,raw) for k in self.keys}
        else:
            raise FileNotFoundError(f"Нет папки или файла {raw}")
        processed = self.root / "data" / "processed"
        if mode=="sample":
            processed = processed / "sample"
        subset = "-".join(self.keys) if self.keys != list(cfg.FILES) else ""
        if subset:
            processed = processed / subset
        self.out = Path(output).resolve() if output else processed/"clean.parquet"
        if self.out.suffix.lower()!=".parquet":
            raise ValueError("Путь результата должен оканчиваться на .parquet")
        self.dir = self.root/"data"/"interim"/"step12"/mode/subset
        for p in (self.out.parent,self.dir):
            if p.resolve().is_relative_to((self.root/"data"/"raw").resolve()) or p.resolve().is_relative_to(raw if raw.is_dir() else raw.parent):
                raise ValueError("Нельзя записывать результаты в папку исходников")
            p.mkdir(exist_ok=True,parents=True)
        self.rows=[]
        self.number=0

    def step(self, stage):
        import pyarrow.feather as feather
        if self.number >= len(STEPS) or stage != list(STEPS)[self.number]:
            raise RuntimeError("Выполняй ячейки последовательно. Для нового запуска перезапусти ядро.")
        if stage=="names":
            for old in ("run.json","verification.json"):
                (self.dir/old).unlink(missing_ok=True)
        reports=[]
        for key in self.keys:
            work = self.dir/f"{key}_work.feather"
            rejected=0
            if stage=="names":
                df,rejected=load(self.paths[key],self,key)
                export(pd.DataFrame(columns=["Запись","Поле","Значение","Причина"]),self.dir/f"{key}_issues.csv")
                (self.dir/f"{key}_no_id.parquet").unlink(missing_ok=True)
            else:
                with pd.option_context("mode.string_storage","pyarrow"):
                    df = feather.read_feather(work, memory_map=False)
            n,m = df.shape
            n += rejected
            df,changed,msg = FUNCTIONS[stage](df,key,self)
            if rejected:
                msg += f". Пропущено повреждённых записей — {rejected}"
            if stage not in ("save","profile"):
                # Исходное положение нужно для диагностики после удаления повторов.
                tmp=work.with_suffix(".tmp")
                feather.write_feather(pa.Table.from_pandas(df,preserve_index=True),tmp,compression="lz4")
                tmp.replace(work)
            rec={"Источник":key,"Этап":STEPS[stage],"Обработано":n,"До":n,"После":len(df),
                 "Изменено":int(changed),"Удалено":n-len(df),"Потери, %":round(100*(n-len(df))/max(n,1),6),
                 "Полей до":m,"Полей после":df.shape[1],"Что сделано":msg}
            reports.append(rec)
            self.rows.append(rec)
            logging.info("%s",rec)
            del df
            gc.collect()
        if stage=="save":
            count=combine(self)
            reports.append({"Источник":"Все","Этап":"Объединение","Обработано":count,"До":count,
                            "После":count,"Изменено":count,"Удалено":0,"Потери, %":0,
                            "Полей до":sum(x["Полей после"] for x in reports),"Полей после":len(SCHEMA),
                            "Что сделано":"Общая проекция. Без сопоставления независимых идентификаторов."})
            self.rows.append(reports[-1])
            totals=[]
            for key in self.keys:
                history=[r for r in self.rows if r["Источник"]==key]
                n,m=history[0]["До"],history[-1]["После"]
                totals.append([key,n,m,history[0]["Полей до"],history[-1]["Полей после"],
                               100*(n-m)/n,"Требуется обоснование" if m<.9*n else "Порог 10 % не превышен"])
                (self.dir/f"{key}_work.feather").unlink(missing_ok=True)
            export(pd.DataFrame(totals,columns=["Источник","Строк до","Строк после","Полей до",
                                               "Полей после","Потери, %","Проверка"]),self.dir/"summary.csv")
            (self.dir/"run.json").write_text(json.dumps({"mode": self.mode,"keys":self.keys,
                     "date":str(self.today),"rows":count},indent=2),encoding="utf8")
        export(pd.DataFrame(self.rows),self.dir/"stages.csv")
        self.number+=1
        return pd.DataFrame(reports)

    def run(self, until="save"):
        for stage in STEPS:
            self.step(stage)
            if stage==until:
                break
        return self.out
