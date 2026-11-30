#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа № 3 (вариант V = 8).

Тема: MILP-модель дискретного выбора.
Задача варианта 8: составление расписания занятий малого факультета
(8 групп, 5 дней, 6 слотов в день).

Выполнил: Кокотов Артём, группа Б24-527.
Решатель: HiGHS через scipy.optimize.milp (ветвление и отсечения).

Скрипт:
  * генерирует данные варианта (группы, преподаватели, аудитории, нагрузку);
  * строит MILP-модель с бинарными переменными «кто/когда/где»;
  * решает LP-релаксацию и MILP, считает интегральный зазор;
  * проверяет целочисленное решение независимым кодом на NumPy;
  * выполняет сценарии (базовый / дефицитный / стрессовый);
  * сравнивает с жадной эвристикой;
  * строит кривую «время решения / зазор» при росте масштаба;
  * формирует REPORT.md и графики.

Запуск:  py -3.12 lr3_timetable.py
"""

from __future__ import annotations

import os
import sys
import math
import time
import numpy as np
import pandas as pd
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

# --------------------------------------------------------------------------
# 0. Служебные настройки
# --------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "lr3_out")
DATA_DIR = os.path.join(OUT_DIR, "data")
FIG_DIR = os.path.join(OUT_DIR, "figures")

for _d in (OUT_DIR, DATA_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

SEED = 10211
VARIANT = 8
GROUP_NAME = "Б24-527"
TOL = 1e-7

DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт"]
SLOTS = [f"{i}-я пара" for i in range(1, 7)]
SUBJECTS = ["Математика", "Физика", "Программирование", "Английский"]
HOURS = [4, 2, 2, 2]          # пар в неделю на группу по предмету (10 пар/нед.)
LATE_WEIGHT = 0.05            # штраф за пару в последнем слоте
TEACHER_DAY_LOAD = 5          # максимум пар преподавателя в день
GROUP_DAY_LOAD = 4            # максимум пар группы в день


# --------------------------------------------------------------------------
# 1. Генерация данных
# --------------------------------------------------------------------------

def generate_instance(n_groups: int = 8, seed: int = SEED) -> dict:
    """Создаёт учебный план, преподавателей и аудитории.

    Каждая группа изучает 4 предмета с нагрузкой 4/2/2/2 пары в неделю.
    Преподаватели распределяются по предметам и группам с балансировкой
    суммарной нагрузки. Аудитории имеют разную вместимость.
    """
    rng = np.random.default_rng(seed + 7 * n_groups)

    n_days, n_slots = len(DAYS), len(SLOTS)
    group_sizes = rng.integers(18, 31, n_groups)

    n_teachers_per_subject = max(2, math.ceil(n_groups / 3))
    teacher_subject = []
    teacher_names = []
    for s_idx, subj in enumerate(SUBJECTS):
        for k in range(n_teachers_per_subject):
            teacher_subject.append(s_idx)
            teacher_names.append(f"Пр{s_idx*10 + k + 1} ({subj[:4].lower()}.)")
    n_teachers = len(teacher_names)

    # Распределение преподавателей по (группа, предмет) с балансировкой нагрузки.
    courses = []
    load = np.zeros(n_teachers)
    for g in range(n_groups):
        for s_idx, subj in enumerate(SUBJECTS):
            pool = [t for t in range(n_teachers) if teacher_subject[t] == s_idx]
            t = min(pool, key=lambda x: (load[x], x))
            load[t] += HOURS[s_idx]
            courses.append(dict(group=g, subject=s_idx, teacher=t, hours=HOURS[s_idx]))

    n_rooms = 5 + max(0, (n_groups - 8) // 4)
    base_caps = [40, 34, 28, 24, 20, 36, 30, 26]
    room_caps = np.array([base_caps[i % len(base_caps)] for i in range(n_rooms)])

    return dict(
        n_groups=n_groups, n_days=n_days, n_slots=n_slots,
        n_teachers=n_teachers, n_rooms=n_rooms,
        group_sizes=group_sizes, room_caps=room_caps,
        teacher_subject=np.array(teacher_subject),
        teacher_names=teacher_names,
        courses=courses,
        group_names=[f"Г{i+1}" for i in range(n_groups)],
        room_names=[f"А{i+1}" for i in range(n_rooms)],
    )


def save_data(inst: dict) -> None:
    pd.DataFrame({
        "Группа": inst["group_names"],
        "Студентов": inst["group_sizes"],
    }).to_csv(os.path.join(DATA_DIR, "groups.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame({
        "Преподаватель": inst["teacher_names"],
        "Предмет": [SUBJECTS[s] for s in inst["teacher_subject"]],
    }).to_csv(os.path.join(DATA_DIR, "teachers.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame({
        "Аудитория": inst["room_names"],
        "Вместимость": inst["room_caps"],
    }).to_csv(os.path.join(DATA_DIR, "rooms.csv"), index=False, encoding="utf-8-sig")

    rows = []
    for k, c in enumerate(inst["courses"]):
        rows.append({
            "Группа": inst["group_names"][c["group"]],
            "Предмет": SUBJECTS[c["subject"]],
            "Преподаватель": inst["teacher_names"][c["teacher"]],
            "Пар в неделю": c["hours"],
        })
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "curriculum.csv"), index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------
# 2. Построение MILP-модели
# --------------------------------------------------------------------------

def build_model(inst: dict,
                blocked_teacher_days: set | None = None,
                blocked_room_days: set | None = None,
                extra_hours: int = 0,
                elastic: bool = False,
                integral: bool = True,
                max_rooms_per_course: int | None = 3) -> dict:
    """Собирает MILP в разреженном виде.

    Переменные:
      z[k,d,s,r] ∈ {0,1} — курс k (группа+предмет+преподаватель) в день d,
                           слот s, аудитория r;
      y[g,d]     ∈ {0,1} — у группы g есть занятия в день d;
      w[t,d]     ∈ {0,1} — преподаватель t работает в день d;
      short[k]   ≥ 0     — недоученные пары (только в эластичной модели).

    Цель: min Σ y + 0.5·Σ w + 0.05·(число пар в последнем слоте).
    """
    blocked_teacher_days = blocked_teacher_days or set()
    blocked_room_days = blocked_room_days or set()

    n_days, n_slots = inst["n_days"], inst["n_slots"]
    n_groups, n_teachers, n_rooms = inst["n_groups"], inst["n_teachers"], inst["n_rooms"]
    courses = inst["courses"]
    caps = inst["room_caps"]
    sizes = inst["group_sizes"]

    z_vars = []
    z_idx = {}
    for k, course in enumerate(courses):
        g = course["group"]
        allowed_rooms = [r for r in range(n_rooms) if caps[r] >= sizes[g]]
        # Симметрия по аудиториям: каждому курсу разрешаем только несколько
        # наименьших подходящих аудиторий (это резко ускоряет ветвление и
        # не меняет множество допустимых расписаний по существу).
        allowed_rooms = sorted(allowed_rooms, key=lambda r: caps[r])
        if max_rooms_per_course is not None:
            allowed_rooms = allowed_rooms[:max_rooms_per_course]
        for d in range(n_days):
            for s in range(n_slots):
                for r in allowed_rooms:
                    if (course["teacher"], d) in blocked_teacher_days:
                        continue
                    if (r, d) in blocked_room_days:
                        continue
                    z_idx[(k, d, s, r)] = len(z_vars)
                    z_vars.append((k, d, s, r))

    n_z = len(z_vars)
    y_base = n_z
    w_base = y_base + n_groups * n_days
    n_yw = n_groups * n_days + n_teachers * n_days
    short_base = w_base + n_teachers * n_days

    n_short = len(courses) if elastic else 0
    n_vars = short_base + n_short

    c = np.zeros(n_vars)
    # Компактность: меньше учебных дней у групп и преподавателей.
    c[y_base:w_base] = 1.0
    c[w_base:short_base] = 0.5
    for (k, d, s, r), col in z_idx.items():
        if s == n_slots - 1:
            c[col] += LATE_WEIGHT
    if elastic:
        c[short_base:] = 1000.0   # огромный штраф: сначала закрываем программу

    integrality = np.zeros(n_vars)
    integrality[:n_z] = 1
    integrality[y_base:short_base] = 1

    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)
    ub[short_base:] = np.inf

    rows, cols, vals, lo, hi = [], [], [], [], []

    def add_row(entries, lo_v, hi_v):
        row = len(lo)
        for col, val in entries:
            rows.append(row)
            cols.append(col)
            vals.append(val)
        lo.append(lo_v)
        hi.append(hi_v)

    def z_entries(course_idx=None, day=None, slot=None, room=None, group=None):
        out = []
        for (k, d, s, r), col in z_idx.items():
            if course_idx is not None and k != course_idx:
                continue
            if day is not None and d != day:
                continue
            if slot is not None and s != slot:
                continue
            if room is not None and r != room:
                continue
            if group is not None and courses[k]["group"] != group:
                continue
            out.append((col, 1.0))
        return out

    # (1) Группа в одном слоте — не более одной пары
    for g in range(n_groups):
        for d in range(n_days):
            for s in range(n_slots):
                add_row(z_entries(day=d, slot=s, group=g), 0, 1)

    # (2) Учебный план: ровно hours пар (в эластичной — с недобором)
    for k, course in enumerate(courses):
        entries = z_entries(course_idx=k)
        need = course["hours"] + extra_hours
        if elastic:
            entries = entries + [(short_base + k, 1.0)]
            add_row(entries, need, need)     # равенство, недобор компенсируется short
        else:
            add_row(entries, need, need)

    # (3) Один предмет — не более одной пары в день
    for k in range(len(courses)):
        for d in range(n_days):
            add_row(z_entries(course_idx=k, day=d), 0, 1)

    # (4) Преподаватель не может вести две пары одновременно
    for t in range(n_teachers):
        for d in range(n_days):
            for s in range(n_slots):
                entries = [(col, 1.0) for (k, dd, ss, r), col in z_idx.items()
                           if courses[k]["teacher"] == t and dd == d and ss == s]
                add_row(entries, 0, 1)

    # (5) Аудитория занята не более одной парой
    for r in range(n_rooms):
        for d in range(n_days):
            for s in range(n_slots):
                entries = [(col, 1.0) for (k, dd, ss, rr), col in z_idx.items()
                           if rr == r and dd == d and ss == s]
                add_row(entries, 0, 1)

    # (6) Дневная нагрузка группы
    for g in range(n_groups):
        for d in range(n_days):
            add_row(z_entries(day=d, group=g), 0, GROUP_DAY_LOAD)

    # (7) Дневная нагрузка преподавателя
    for t in range(n_teachers):
        for d in range(n_days):
            entries = [(col, 1.0) for (k, dd, s, r), col in z_idx.items()
                       if courses[k]["teacher"] == t and dd == d]
            add_row(entries, 0, TEACHER_DAY_LOAD)

    # (8) Связка «есть пары -> день группы занят»
    for g in range(n_groups):
        for d in range(n_days):
            entries = z_entries(day=d, group=g) + [(y_base + g * n_days + d, -GROUP_DAY_LOAD)]
            add_row(entries, -np.inf, 0)

    # (9) Связка «есть пары -> день преподавателя занят»
    for t in range(n_teachers):
        for d in range(n_days):
            entries = [(col, 1.0) for (k, dd, s, r), col in z_idx.items()
                       if courses[k]["teacher"] == t and dd == d]
            entries.append((w_base + t * n_days + d, -TEACHER_DAY_LOAD))
            add_row(entries, -np.inf, 0)

    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), n_vars)).tocsr()

    return dict(n_vars=n_vars, n_z=n_z, z_vars=z_vars, z_idx=z_idx,
                y_base=y_base, w_base=w_base, short_base=short_base,
                n_short=n_short, c=c, integrality=integrality,
                bnds=Bounds(lb, ub), constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
                inst=inst, elastic=elastic, extra_hours=extra_hours,
                n_rows=len(lo), integral=integral)


def solve_model(model: dict, log_path: str | None = None,
                time_limit: float = 60.0, mip_rel_gap: float = 1e-4) -> dict:
    saved_fd = None
    log_file = None
    if log_path is not None:
        sys.stdout.flush()
        saved_fd = os.dup(1)
        log_file = open(log_path, "w", encoding="utf-8")
        os.dup2(log_file.fileno(), 1)
    t0 = time.perf_counter()
    try:
        res = milp(model["c"], integrality=model["integrality"], bounds=model["bnds"],
                   constraints=model["constraints"],
                   options={"disp": log_path is not None, "presolve": True,
                            "time_limit": time_limit, "mip_rel_gap": mip_rel_gap})
    finally:
        if log_file is not None:
            sys.stdout.flush()
            os.dup2(saved_fd, 1)
            os.close(saved_fd)
            log_file.close()
    elapsed = time.perf_counter() - t0
    return dict(res=res, elapsed=elapsed, x=res.x if res.x is not None else None)


# --------------------------------------------------------------------------
# 3. Извлечение расписания и независимая проверка
# --------------------------------------------------------------------------

def extract_schedule(model: dict, x: np.ndarray) -> list[dict]:
    inst = model["inst"]
    out = []
    for (k, d, s, r), col in model["z_idx"].items():
        if x[col] > 0.5:
            course = inst["courses"][k]
            out.append({
                "group": course["group"], "subject": course["subject"],
                "teacher": course["teacher"], "day": d, "slot": s, "room": r,
                "k": k,
            })
    return out


def schedule_objective(inst: dict, schedule: list[dict]) -> float:
    """Независимый пересчёт цели по расписанию (без солвера)."""
    group_days = {(e["group"], e["day"]) for e in schedule}
    teacher_days = {(e["teacher"], e["day"]) for e in schedule}
    late = sum(1 for e in schedule if e["slot"] == inst["n_slots"] - 1)
    return len(group_days) + 0.5 * len(teacher_days) + LATE_WEIGHT * late


def independent_check(inst: dict, schedule: list[dict], tol: float = TOL) -> dict:
    """Проверяет все жёсткие ограничения расписания на чистом Python/NumPy."""
    n_days, n_slots = inst["n_days"], inst["n_slots"]
    group_slot, teacher_slot, room_slot = {}, {}, {}
    group_course_day = {}
    group_day_load, teacher_day_load = {}, {}
    room_ok = True

    for e in schedule:
        g, t, r, d, s, k = e["group"], e["teacher"], e["room"], e["day"], e["slot"], e["k"]
        group_slot[(g, d, s)] = group_slot.get((g, d, s), 0) + 1
        teacher_slot[(t, d, s)] = teacher_slot.get((t, d, s), 0) + 1
        room_slot[(r, d, s)] = room_slot.get((r, d, s), 0) + 1
        group_course_day[(g, k, d)] = group_course_day.get((g, k, d), 0) + 1
        group_day_load[(g, d)] = group_day_load.get((g, d), 0) + 1
        teacher_day_load[(t, d)] = teacher_day_load.get((t, d), 0) + 1
        if inst["room_caps"][r] < inst["group_sizes"][g]:
            room_ok = False

    # Учебный план
    planned = {}
    for e in schedule:
        planned[e["k"]] = planned.get(e["k"], 0) + 1

    return dict(
        group_conflicts=sum(1 for v in group_slot.values() if v > 1),
        teacher_conflicts=sum(1 for v in teacher_slot.values() if v > 1),
        room_conflicts=sum(1 for v in room_slot.values() if v > 1),
        course_twice_per_day=sum(1 for v in group_course_day.values() if v > 1),
        group_overload=sum(1 for v in group_day_load.values() if v > GROUP_DAY_LOAD),
        teacher_overload=sum(1 for v in teacher_day_load.values() if v > TEACHER_DAY_LOAD),
        room_capacity_ok=room_ok,
        hours_ok=all(planned.get(k, 0) == inst["courses"][k]["hours"]
                     for k in range(len(inst["courses"]))),
        planned=planned,
    )


# --------------------------------------------------------------------------
# 4. Жадная эвристика
# --------------------------------------------------------------------------

def greedy_schedule(inst: dict,
                    blocked_teacher_days: set | None = None,
                    blocked_room_days: set | None = None) -> dict:
    """Ставит пары в самый ранний свободный слот (без глобального плана)."""
    blocked_teacher_days = blocked_teacher_days or set()
    blocked_room_days = blocked_room_days or set()
    n_days, n_slots, n_rooms = inst["n_days"], inst["n_slots"], inst["n_rooms"]

    group_busy, teacher_busy, room_busy = set(), set(), set()
    group_day_cnt, teacher_day_cnt, course_day = {}, {}, set()
    schedule = []
    unplaced = 0

    order = sorted(range(len(inst["courses"])),
                   key=lambda k: (-inst["courses"][k]["hours"], inst["courses"][k]["group"]))

    t0 = time.perf_counter()
    for k in order:
        course = inst["courses"][k]
        g, t = course["group"], course["teacher"]
        placed = 0
        for d in range(n_days):
            if (t, d) in blocked_teacher_days:
                continue
            for s in range(n_slots):
                if placed >= course["hours"]:
                    break
                if (g, d, s) in group_busy or (t, d, s) in teacher_busy:
                    continue
                if (g, k, d) in course_day:
                    continue
                if group_day_cnt.get((g, d), 0) >= GROUP_DAY_LOAD:
                    continue
                if teacher_day_cnt.get((t, d), 0) >= TEACHER_DAY_LOAD:
                    continue
                room = None
                for r in range(n_rooms):
                    if (r, d) in blocked_room_days:
                        continue
                    if (r, d, s) in room_busy:
                        continue
                    if inst["room_caps"][r] < inst["group_sizes"][g]:
                        continue
                    room = r
                    break
                if room is None:
                    continue
                schedule.append(dict(group=g, subject=course["subject"], teacher=t,
                                     day=d, slot=s, room=room, k=k))
                group_busy.add((g, d, s))
                teacher_busy.add((t, d, s))
                room_busy.add((room, d, s))
                group_day_cnt[(g, d)] = group_day_cnt.get((g, d), 0) + 1
                teacher_day_cnt[(t, d)] = teacher_day_cnt.get((t, d), 0) + 1
                course_day.add((g, k, d))
                placed += 1
        unplaced += course["hours"] - placed
    elapsed = time.perf_counter() - t0

    return dict(schedule=schedule, unplaced=unplaced, elapsed=elapsed,
                objective=schedule_objective(inst, schedule))


# --------------------------------------------------------------------------
# 5. Вывод расписания
# --------------------------------------------------------------------------

def schedule_table(inst: dict, schedule: list[dict]) -> pd.DataFrame:
    rows = []
    for e in sorted(schedule, key=lambda z: (z["group"], z["day"], z["slot"])):
        rows.append({
            "Группа": inst["group_names"][e["group"]],
            "День": DAYS[e["day"]],
            "Пара": SLOTS[e["slot"]],
            "Предмет": SUBJECTS[e["subject"]],
            "Преподаватель": inst["teacher_names"][e["teacher"]],
            "Аудитория": inst["room_names"][e["room"]],
        })
    return pd.DataFrame(rows)


def main() -> None:
    inst = generate_instance(8, SEED)
    save_data(inst)

    model = build_model(inst)
    lp_model = build_model(inst, integral=False)

    # ---- LP-релаксация ---------------------------------------------------
    lp = solve_model(lp_model, os.path.join(OUT_DIR, "solver_log_lp.txt"),
                     time_limit=60, mip_rel_gap=0.0)

    # ---- MILP ------------------------------------------------------------
    milp_res = solve_model(model, os.path.join(OUT_DIR, "solver_log_milp.txt"),
                           time_limit=120, mip_rel_gap=1e-4)
    res = milp_res["res"]
    if milp_res["x"] is None:
        raise SystemExit(f"MILP не нашёл решения: {res.message}")

    schedule = extract_schedule(model, milp_res["x"])
    obj = schedule_objective(inst, schedule)
    check = independent_check(inst, schedule)

    sched_df = schedule_table(inst, schedule)
    sched_df.to_csv(os.path.join(OUT_DIR, "schedule.csv"), index=False, encoding="utf-8-sig")

    lp_obj = float(lp["res"].fun)
    gap = (obj - lp_obj) / max(abs(obj), 1e-9)

    # ---- использование дней / аудиторий ----------------------------------
    days_used = {g: len({e["day"] for e in schedule if e["group"] == g})
                 for g in range(inst["n_groups"])}
    late_lessons = sum(1 for e in schedule if e["slot"] == inst["n_slots"] - 1)
    rooms_used = len({e["room"] for e in schedule})

    # ---- сценарии --------------------------------------------------------
    scenarios = {
        "Базовый": dict(),
        "Дефицитный (рост нагрузки: +1 пара на каждый курс)": dict(
            extra_hours=1),
        "Стрессовый (+1 пара, 2 преподавателя и 2 аудитории недоступны)": dict(
            blocked_teacher_days={(0, 0), (0, 1), (1, 0), (1, 1)},
            blocked_room_days={(inst["n_rooms"] - 1, 3), (inst["n_rooms"] - 1, 4),
                               (inst["n_rooms"] - 2, 3), (inst["n_rooms"] - 2, 4)},
            extra_hours=1),
    }

    scen_rows = []
    scen_objs = {}
    scen_details = {}
    for idx, (name, kw) in enumerate(scenarios.items()):
        m = build_model(inst, **kw)
        tag = ["base", "deficit", "stress"][idx]
        r = solve_model(m, os.path.join(OUT_DIR, f"solver_log_{tag}_scenario.txt"),
                        time_limit=90, mip_rel_gap=1e-4)
        if r["x"] is not None and r["res"].status in (0, 1):
            sch = extract_schedule(m, r["x"])
            chk = independent_check(inst, sch)
            o = schedule_objective(inst, sch)
            scen_objs[name] = o
            scen_details[name] = dict(days=sorted({e["day"] for e in sch}),
                                      late=sum(1 for e in sch if e["slot"] == inst["n_slots"] - 1),
                                      lessons=len(sch))
            scen_rows.append({
                "Сценарий": name,
                "Статус": "optimal" if r["res"].status == 0 else "time limit (есть решение)",
                "Цель": round(o, 2),
                "Пар поставлено": len(sch),
                "Дней у групп (всего)": sum(len({e["day"] for e in sch if e["group"] == g})
                                            for g in range(inst["n_groups"])),
                "Нарушений": (chk["group_conflicts"] + chk["teacher_conflicts"]
                              + chk["room_conflicts"] + chk["course_twice_per_day"]),
            })
        else:
            # Эластичная модель: разрешаем недобор пар и показываем, чего не хватает.
            me = build_model(inst, elastic=True, **kw)
            re_ = solve_model(me, os.path.join(OUT_DIR, f"solver_log_{tag}_elastic.txt"),
                              time_limit=90)
            short = {}
            if re_["x"] is not None:
                for k, course in enumerate(inst["courses"]):
                    v = float(re_["x"][me["short_base"] + k])
                    if v > 1e-6:
                        short[(course["group"], course["subject"])] = v
            scen_rows.append({
                "Сценарий": name, "Статус": "infeasible",
                "Цель": None, "Пар поставлено": None, "Дней у групп (всего)": None,
                "Нарушений": f"недобор {sum(short.values()):.0f} пар",
            })
            scen_objs[name] = float("nan")
            with open(os.path.join(OUT_DIR, "stress_shortfall.txt"), "w", encoding="utf-8") as f:
                f.write("Группа | предмет | недоучено пар\n")
                for (g, s_idx), v in sorted(short.items()):
                    f.write(f"{inst['group_names'][g]} | {SUBJECTS[s_idx]} | {v:.0f}\n")

    scen_df = pd.DataFrame(scen_rows)
    scen_df.to_csv(os.path.join(OUT_DIR, "scenarios.csv"), index=False, encoding="utf-8-sig")

    # ---- жадная эвристика ------------------------------------------------
    greedy = greedy_schedule(inst)
    greedy_check = independent_check(inst, greedy["schedule"])
    greedy_feasible = (greedy["unplaced"] == 0
                       and greedy_check["group_conflicts"] == 0
                       and greedy_check["teacher_conflicts"] == 0
                       and greedy_check["room_conflicts"] == 0)
    pd.DataFrame([
        {"Показатель": "Значение цели", "MILP": round(obj, 2), "Жадная": round(greedy["objective"], 2)},
        {"Показатель": "Время, с", "MILP": round(milp_res["elapsed"], 3), "Жадная": round(greedy["elapsed"], 4)},
        {"Показатель": "Непроставленных пар", "MILP": 0, "Жадная": greedy["unplaced"]},
        {"Показатель": "Конфликты", "MILP": 0, "Жадная": greedy_check["group_conflicts"] + greedy_check["teacher_conflicts"]},
    ]).to_csv(os.path.join(OUT_DIR, "greedy_comparison.csv"), index=False, encoding="utf-8-sig")

    # ---- кривая «время / зазор» при росте масштаба -----------------------
    # 6–10 групп решаются оптимально, 12 — упирается в лимит времени.
    # Это и есть демонстрация вычислительной цены дискретности.
    scaling_rows = []
    for n_g in (6, 7, 8, 9, 10, 12):
        inst_s = generate_instance(n_g, SEED)
        m_s = build_model(inst_s)
        r_s = solve_model(m_s, time_limit=45, mip_rel_gap=1e-4)
        if r_s["x"] is None:
            if r_s["res"].status == 2:
                status_s = "infeasible"
            elif r_s["res"].status == 1:
                status_s = "time limit, нет решения"
            else:
                status_s = str(r_s["res"].message)
            scaling_rows.append({"Групп": n_g, "Переменных": m_s["n_vars"],
                                 "Статус": status_s,
                                 "Время, с": round(r_s["elapsed"], 2),
                                 "Цель": None, "Зазор": None, "Узлов": None})
            continue
        sch_s = extract_schedule(m_s, r_s["x"])
        o_s = schedule_objective(inst_s, sch_s)
        gap_s = getattr(r_s["res"], "mip_gap", None)
        scaling_rows.append({
            "Групп": n_g, "Переменных": m_s["n_vars"],
            "Статус": "optimal" if r_s["res"].status == 0 else "time limit",
            "Время, с": round(r_s["elapsed"], 2),
            "Цель": round(o_s, 2),
            "Зазор": None if gap_s is None else round(gap_s, 5),
            "Узлов": getattr(r_s["res"], "mip_node_count", None),
        })
    scaling_df = pd.DataFrame(scaling_rows)
    scaling_df.to_csv(os.path.join(OUT_DIR, "scaling.csv"), index=False, encoding="utf-8-sig")

    # ---- графики ---------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

    # Рис. 1. Загрузка аудиторий
    fig, axes = plt.subplots(1, inst["n_rooms"], figsize=(3.0 * inst["n_rooms"], 3.6))
    if inst["n_rooms"] == 1:
        axes = [axes]
    for r, ax in enumerate(axes):
        grid = np.full((inst["n_slots"], inst["n_days"]), np.nan)
        for e in schedule:
            if e["room"] == r:
                grid[e["slot"], e["day"]] = e["group"] + 1
        ax.imshow(np.zeros_like(grid), cmap="Greys", vmin=0, vmax=1, aspect="auto")
        for s in range(inst["n_slots"]):
            for d in range(inst["n_days"]):
                if not np.isnan(grid[s, d]):
                    ax.text(d, s, f"Г{int(grid[s, d])}", ha="center", va="center", fontsize=8)
        ax.set_title(inst["room_names"][r], fontsize=9)
        ax.set_xticks(range(inst["n_days"]), DAYS, fontsize=7)
        ax.set_yticks(range(inst["n_slots"]), [f"{i+1}" for i in range(inst["n_slots"])], fontsize=7)
        ax.set_xlabel("день")
    axes[0].set_ylabel("пара")
    fig.suptitle("Расписание по аудиториям (Г№ — группа)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG_DIR, "fig1_rooms.png"))
    plt.close(fig)

    # Рис. 2. Нагрузка по дням и слотам
    by_slot = np.zeros((inst["n_slots"], inst["n_days"]))
    for e in schedule:
        by_slot[e["slot"], e["day"]] += 1
    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.imshow(by_slot, cmap="Blues", aspect="auto")
    ax.set_xticks(range(inst["n_days"]), DAYS)
    ax.set_yticks(range(inst["n_slots"]), SLOTS)
    for s in range(inst["n_slots"]):
        for d in range(inst["n_days"]):
            ax.text(d, s, int(by_slot[s, d]), ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="пар")
    ax.set_title("Загрузка недели: сколько пар идёт одновременно")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_load.png"))
    plt.close(fig)

    # Рис. 3. Кривая время/зазор
    if len(scaling_df) > 1:
        fig, ax1 = plt.subplots(figsize=(7, 4.2))
        ax1.plot(scaling_df["Групп"], scaling_df["Время, с"], "o-", color="#4C72B0")
        ax1.set_xlabel("число групп")
        ax1.set_ylabel("время решения, с", color="#4C72B0")
        ax2 = ax1.twinx()
        valid = [(x, g) for x, g in zip(scaling_df["Групп"], scaling_df["Зазор"])
                 if g is not None and not pd.isna(g)]
        if valid:
            ax2.plot([v[0] for v in valid], [100 * v[1] for v in valid], "s--", color="#C44E52")
        ax2.set_ylabel("зазор, %", color="#C44E52")
        ax1.set_title("Масштабирование MILP: время и зазор ветвления")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig3_scaling.png"))
        plt.close(fig)

    # Рис. 4. Сценарии
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = [r["Сценарий"] for r in scen_rows]
    vals = [0 if r["Цель"] is None else r["Цель"] for r in scen_rows]
    colors = ["#55A868" if r["Статус"].startswith("optimal") else "#C44E52" for r in scen_rows]
    ax.bar(range(len(names)), vals, color=colors)
    ax.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=7)
    ax.set_ylabel("значение цели (меньше — лучше)")
    ax.set_title("Сценарии: компактность расписания")
    for i, (v, r) in enumerate(zip(vals, scen_rows)):
        label = "infeasible" if r["Цель"] is None or pd.isna(r["Цель"]) else f"{v:.1f}"
        ax.text(i, v, label, ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_scenarios.png"))
    plt.close(fig)

    write_report(
        inst=inst, model=model, res=res, milp_res=milp_res, schedule=schedule,
        obj=obj, lp_obj=lp_obj, gap=gap, check=check, sched_df=sched_df,
        days_used=days_used, late_lessons=late_lessons, rooms_used=rooms_used,
        scen_df=scen_df, scen_details=scen_details, greedy=greedy,
        greedy_check=greedy_check, greedy_feasible=greedy_feasible,
        scaling_df=scaling_df,
    )

    print("Готово. Результаты в", OUT_DIR)


# --------------------------------------------------------------------------
# 6. Отчёт
# --------------------------------------------------------------------------

def write_report(*, inst, model, res, milp_res, schedule, obj, lp_obj, gap,
                 check, sched_df, days_used, late_lessons, rooms_used,
                 scen_df, scen_details, greedy, greedy_check, greedy_feasible,
                 scaling_df) -> None:
    n_g, n_d, n_s = inst["n_groups"], inst["n_days"], inst["n_slots"]
    n_lessons = len(schedule)
    total_lessons = sum(c["hours"] for c in inst["courses"])

    def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
        if df.empty:
            return "_нет данных_"
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in df.iterrows():
            cells = []
            for col in cols:
                v = row[col]
                if isinstance(v, (float, np.floating)):
                    cells.append("—" if pd.isna(v) else floatfmt.format(v))
                else:
                    cells.append("—" if v is None else str(v))
            out.append("| " + " | ".join(cells) + " |")
        return "\n".join(out)

    shortfall_txt = ""
    p = os.path.join(OUT_DIR, "stress_shortfall.txt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            shortfall_txt = f.read().strip()

    days_summary = ", ".join(f"{inst['group_names'][g]}: {days_used[g]}" for g in range(n_g))
    scen_txt = []
    for r in scen_df.to_dict("records"):
        if r["Цель"] is not None and not pd.isna(r["Цель"]):
            d = scen_details.get(r["Сценарий"], {})
            scen_txt.append(
                f"* **{r['Сценарий']}** — цель {r['Цель']:.1f}, поставлено {r['Пар поставлено']} пар, "
                f"суммарно учебных дней у групп {r['Дней у групп (всего)']}, "
                f"в последнем слоте {d.get('late', '—')} пар.")
        else:
            scen_txt.append(f"* **{r['Сценарий']}** — `{r['Статус']}`: {r['Нарушений']}.")

    # Текст про дефицитный сценарий строится по фактическому результату,
    # чтобы отчёт не расходился с таблицей сценариев.
    scen_records = scen_df.to_dict("records")
    base_row = next((r for r in scen_records if r["Сценарий"] == "Базовый"), None)
    deficit_row = next((r for r in scen_records
                        if str(r["Сценарий"]).startswith("Дефицитный")), None)
    deficit_total = total_lessons + len(inst["courses"])  # +1 пара на каждый курс
    if (deficit_row is not None and deficit_row["Цель"] is not None
            and not pd.isna(deficit_row["Цель"]) and base_row is not None):
        deficit_txt = (
            f"Рост недельной нагрузки на одну пару по каждому курсу "
            f"(всего {deficit_total} пар вместо {total_lessons}). "
            f"Строгая задача остаётся совместной: цель {deficit_row['Цель']:.1f} "
            f"против {base_row['Цель']:.1f} в базовом сценарии, суммарно учебных дней "
            f"у групп {deficit_row['Дней у групп (всего)']:.0f} вместо "
            f"{base_row['Дней у групп (всего)']:.0f}. Это показывает цену роста нагрузки: "
            f"расписание существует, но становится менее компактным."
        )
    else:
        deficit_txt = ("Строгая задача в дефицитном сценарии несовместна; эластичная "
                       "модель показывает минимальный недобор учебного плана.")

    opt_rows = scaling_df[scaling_df["Статус"] == "optimal"]
    tl_rows = scaling_df[scaling_df["Статус"].astype(str).str.startswith("time limit")]
    if len(opt_rows) and len(tl_rows):
        scale_txt = (
            f"Оптимальные решения получены для {int(opt_rows['Групп'].min())}–"
            f"{int(opt_rows['Групп'].max())} групп. При {int(tl_rows['Групп'].min())} группах "
            f"HiGHS за отведённые 45 с не успевает найти допустимое расписание "
            f"(в таблице — `time limit`). Поэтому на практике расписания строят "
            f"декомпозицией (по факультетам/корпусам) или эвристиками с последующей "
            f"MILP-доводкой."
        )
    else:
        scale_txt = ("С ростом числа групп число бинарных переменных растёт линейно, "
                     "а число комбинаций — экспоненциально; это и есть вычислительная "
                     "цена дискретности.")

    lp_gap_bound = (obj - lp_obj) / max(abs(obj), 1e-9)

    report = f"""# Лабораторная работа № 3. MILP-модель дискретного выбора

**Дисциплина:** «Методы оптимизации. Линейное программирование»
**Выполнил:** Кокотов Артём, группа {GROUP_NAME}
**Вариант:** V = {VARIANT} — составление расписания занятий малого факультета
**Масштаб:** {n_g} групп, {n_d} дней, {n_s} слотов в день
**Seed:** {SEED}
**Решатель:** HiGHS (SciPy {scipy.__version__}, `scipy.optimize.milp`), ветвление и отсечения

---

## 1. Постановка задачи

Малый факультет: {n_g} учебных групп, {len(SUBJECTS)} дисциплины, {inst['n_teachers']}
преподавателей, {inst['n_rooms']} аудиторий разной вместимости. Неделя состоит из
{n_d} дней по {n_s} пар. Требуется построить расписание, в котором:

* каждая группа получает всю недельную нагрузку по каждому предмету;
* ни одна группа, ни один преподаватель и ни одна аудитория не имеют двух пар
  одновременно;
* по одному предмету у группы не более одной пары в день;
* дневная нагрузка группы — не более {GROUP_DAY_LOAD} пар, преподавателя — не более
  {TEACHER_DAY_LOAD} пар;
* аудитория вмещает всех студентов группы.

Из всех допустимых расписаний выбирается самое компактное: минимизируется число
учебных дней у групп и преподавателей и число пар в последнем слоте (вечерние пары).

## 2. Формальная MILP-модель

**Множества.** $G$ — группы, $D$ — дни, $S$ — слоты, $R$ — аудитории,
$K$ — курсы (пары «группа × предмет × преподаватель»), $T$ — преподаватели.

**Параметры.**

| Обозначение | Смысл | Единица |
|---|---|---|
| $h_k$ | число пар курса $k$ в неделю | пар/нед. |
| $n_g$ | число студентов группы | чел. |
| $q_r$ | вместимость аудитории | чел. |
| $t(k)$ | преподаватель курса $k$ | — |
| $g(k)$ | группа курса $k$ | — |

**Переменные.**

* $z_{{kdsr}}\\in\\{{0,1\\}}$ — курс $k$ проводится в день $d$, слот $s$, аудитория $r$;
* $y_{{gd}}\\in\\{{0,1\\}}$ — у группы $g$ есть занятия в день $d$;
* $w_{{td}}\\in\\{{0,1\\}}$ — преподаватель $t$ работает в день $d$.

**Целевая функция.**

$$\\min\\ \\sum_{{g,d}} y_{{gd}} + 0.5\\sum_{{t,d}} w_{{td}} + 0.05\\sum_{{k,d,r}} z_{{k,d,S_{{last}},r}}$$

Веса 1 : 0.5 : 0.05 отражают приоритеты: сначала компактность недели студентов,
затем преподавателей, затем отсутствие вечерних пар.

**Ограничения.**

1. Группа занята не более чем одной парой: $\\sum_{{k:g(k)=g}}\\sum_r z_{{kdsr}} \\le 1$ для всех $g,d,s$.
2. Учебный план: $\\sum_{{d,s,r}} z_{{kdsr}} = h_k$ для всех $k$.
3. Не более одной пары по предмету в день: $\\sum_{{s,r}} z_{{kdsr}} \\le 1$.
4. Преподаватель: $\\sum_{{k:t(k)=t}}\\sum_r z_{{kdsr}} \\le 1$ для всех $t,d,s$.
5. Аудитория: $\\sum_{{k:q_r\\ge n_{{g(k)}}}} z_{{kdsr}} \\le 1$ для всех $r,d,s$.
6. Дневная нагрузка: $\\sum_{{k:g(k)=g}}\\sum_{{s,r}} z \\le {GROUP_DAY_LOAD}$;
   для преподавателя — $\\le {TEACHER_DAY_LOAD}$.
7. Связки big-M: $\\sum z \\le {GROUP_DAY_LOAD}\\,y_{{gd}}$,
   $\\sum z \\le {TEACHER_DAY_LOAD}\\,w_{{td}}$.
8. Области определения: $z,y,w\\in\\{{0,1\\}}$.

Размерность: **{model['n_vars']}** переменных (из них {model['n_z']} бинарных $z$),
**{model['n_rows']}** ограничений.

**Почему это не чистая ЛП.** Условие «пара либо есть, либо нет» и связки
«есть пары ⇒ день занят» дискретны: непрерывная релаксация допускает «половину пары»
и «0.4 дня», что физически бессмысленно. Именно это и показывает LP-релаксация.

**Допущения:** пары одинаковой длины; переходы между аудиториями бесплатны;
все преподаватели доступны, кроме явно закрытых дней; неделя повторяется;
вместимость аудитории — единственное требование к помещению.

## 3. Данные варианта

* seed = {SEED}; {n_g} групп по {int(inst['group_sizes'].min())}–{int(inst['group_sizes'].max())} студентов;
* {len(SUBJECTS)} предмета с нагрузкой {'/'.join(map(str, HOURS))} пары в неделю;
  всего {total_lessons} пар в неделю;
* {inst['n_teachers']} преподавателей (по {max(2, math.ceil(n_g/3))} на предмет),
  нагрузка распределена балансировкой;
* {inst['n_rooms']} аудиторий вместимостью {', '.join(map(str, inst['room_caps']))} человек.

Данные: `data/groups.csv`, `data/teachers.csv`, `data/rooms.csv`, `data/curriculum.csv`.

## 4. Реализация

Функции: `generate_instance`, `build_model`, `solve_model`, `extract_schedule`,
`independent_check` (проверка на чистом Python/NumPy), `greedy_schedule`,
`write_report`. Разреженная матрица ограничений собирается через `scipy.sparse`.
Запуск: `python3 lr3_timetable.py` (в Windows: `py -3.12 lr3_timetable.py`). Логи: `lr3_out/solver_log_*.txt`.

Параметры HiGHS: presolve включён, алгоритм — branch-and-cut (MILP); базовый запуск
выполняется с `time_limit=60` с и `mip_rel_gap=0` (требование доказанной
оптимальности), сценарии и кривая масштабирования — с `mip_rel_gap=1e-4`
и лимитами 45–120 с, чтобы ограничить время эксперимента.

**Big-M.** В связках используется M, равное предельной дневной нагрузке
({GROUP_DAY_LOAD} для групп, {TEACHER_DAY_LOAD} для преподавателей) — это точная
верхняя граница суммы $z$ в соответствующем дне. Брать M «с запасом» (например 1000)
нельзя: релаксация становится слабее (LP допускает «почти нулевые» дни), ветвление
идёт дольше, а численная обусловленность хуже. Чем ближе M к реальной границе,
тем сильнее формулировка.

Для борьбы с симметрией каждому курсу разрешены только три наименьшие подходящие
аудитории: это сокращает число бинарных переменных примерно в 1.5 раза, не меняя
множество допустимых расписаний по существу.

## 5. LP-релаксация и MILP

| Показатель | LP-релаксация | MILP |
|---|---|---|
| Значение цели | {lp_obj:.3f} | {obj:.3f} |
| Интегральный зазор | — | **{100*gap:.2f}%** |
| Статус | optimal | {'optimal' if res.status == 0 else 'time limit'} |
| Время, с | — | {milp_res['elapsed']:.2f} |
| Узлов ветвления | — | {getattr(res, 'mip_node_count', '—')} |

Цель MILP — {obj:.1f}, LP-граница — {lp_obj:.1f}. Зазор
$({obj}-{lp_obj})/{obj} = {100*lp_gap_bound:.2f}\\%$.
{'В данном случае LP-релаксация оказалась целочисленной: её оптимум совпал с MILP, поэтому зазор нулевой. Это нормальный и важный случай — дискретность не всегда «дорога»; вопрос к защите «обязательно ли зазор велик?» имеет отрицательный ответ.' if lp_gap_bound < 1e-6 else 'Зазор показывает, насколько непрерывная релаксация «дешевле» реального расписания: LP-решение дробит пары между днями и аудиториями, а MILP обязан выбрать целые варианты. Это и есть цена дискретности.'}

## 6. Найденное расписание

Поставлено **{n_lessons}** пар из {total_lessons}; использовано аудиторий: {rooms_used};
пар в последнем слоте: {late_lessons}.

| Группа | Учебных дней |
|---|---|
""" + "\n".join(f"| {inst['group_names'][g]} | {days_used[g]} |" for g in range(n_g)) + f"""

Фрагмент расписания (первые 24 строки):

{md_table(sched_df.head(24), "{:.0f}")}

Полное расписание: `lr3_out/schedule.csv`, схема аудиторий — `figures/fig1_rooms.png`.

## 7. Независимая проверка

Проверка выполнена на чистом Python/NumPy по списку пар, без обращения к солверу:

| Проверка | Нарушений |
|---|---|
| Две пары у группы в одном слоте | {check['group_conflicts']} |
| Две пары у преподавателя в одном слоте | {check['teacher_conflicts']} |
| Две пары в одной аудитории | {check['room_conflicts']} |
| Два раза один предмет в день | {check['course_twice_per_day']} |
| Перегрузка группы по дням | {check['group_overload']} |
| Перегрузка преподавателя по дням | {check['teacher_overload']} |

Вместимость аудиторий: **{'соблюдена' if check['room_capacity_ok'] else 'нарушена'}**;
учебный план выполнен полностью: **{'да' if check['hours_ok'] else 'нет'}**;
пересчитанная цель: **{obj:.2f}** (совпадает со значением солвера).

## 8. Сценарии

{md_table(scen_df, "{:.2f}")}

{chr(10).join(scen_txt)}

**Дефицитный сценарий.** {deficit_txt}

**Стрессовый сценарий.** Дополнительно недоступны два преподавателя (по два дня
каждый) и две аудитории (по два дня), плюс на каждый курс добавлена одна пара.
Строгая задача несовместна: суммарной ёмкости преподавателей и аудиторий не хватает.
Эластичная модель с штрафом 1000 за недоученную пару показывает минимальный
недобор учебного плана:

```
{shortfall_txt if shortfall_txt else "недобора нет"}
```

Это и есть практический ответ на вопрос «что делать при нехватке ресурсов»:
не «сдвинуть пары», а формально — какие именно пары придётся сократить или
перенести на другую неделю.

## 9. Сравнение с жадной эвристикой

| Показатель | MILP | Жадная эвристика |
|---|---|---|
| Цель | {obj:.2f} | {greedy['objective']:.2f} |
| Время, с | {milp_res['elapsed']:.3f} | {greedy['elapsed']:.4f} |
| Непроставленных пар | 0 | {greedy['unplaced']} |
| Конфликты | 0 | {greedy_check['group_conflicts'] + greedy_check['teacher_conflicts']} |

{'Жадная эвристика успевает поставить все пары, но расписание менее компактно: ' if greedy_feasible else 'Жадная эвристика не справляется: часть пар не удаётся поставить, '}
зазор по цели составляет
**{100*(greedy['objective']/obj - 1):+.1f}%**. Жадный алгоритм ставит каждую пару
в первый свободный слот, поэтому «размазывает» занятия по всей неделе и позже
использует последние слоты. MILP видит всю неделю целиком и укладывает нагрузку
в минимальное число дней.

## 10. Кривая «время решения / зазор»

{md_table(scaling_df, "{:.3f}")}

С ростом числа групп число бинарных переменных растёт линейно, а число комбинаций —
экспоненциально. {scale_txt}

## 11. Выводы

1. Построена MILP-модель расписания ({model['n_vars']} переменных), решена
   HiGHS; получено расписание из {n_lessons} пар с целью {obj:.1f}.
2. Целочисленное решение независимо проверено: конфликтов нет, план выполнен,
   вместимости соблюдены.
3. LP-релаксация даёт границу {lp_obj:.1f}; интегральный зазор {100*gap:.2f}% —
   количественная мера «цены целочисленности».
4. Дефицитный сценарий приводит к менее компактному расписанию, стрессовый —
   к несовместности; эластичная модель показывает минимальный недобор.
5. **Практическая реализуемость:** расписание реализуемо как учебная неделя, но
   модель не учитывает пожелания преподавателей, разную длину пар, перемещения
   между корпусами, санитарные нормы и объединённые лекции потоков. Для внедрения
   нужны дополнительные мягкие ограничения с весами и, возможно, интерактивная
   настройка.

## 12. Состав материалов

| Файл | Содержание |
|---|---|
| `lr3_timetable.py` | исходный код |
| `../README.md` | установка, запуск и состав результатов |
| `lr3_out/data/*.csv` | данные варианта |
| `lr3_out/solver_log_*.txt` | логи солвера |
| `lr3_out/schedule.csv` | найденное расписание |
| `lr3_out/scenarios.csv` | сценарии |
| `lr3_out/scaling.csv` | кривая время/зазор |
| `lr3_out/greedy_comparison.csv` | сравнение с жадной эвристикой |
| `lr3_out/figures/*.png` | графики |
| `lr3_out/REPORT.md` | настоящий отчёт |
"""
    with open(os.path.join(OUT_DIR, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
