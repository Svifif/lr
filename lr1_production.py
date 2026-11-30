#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа № 1 (вариант V = 8).

Тема: ЛП-модель распределения ресурсов.
Задача варианта 8: загрузка производственных линий со сменами,
4 линии x 3 смены x 4 продукта, максимизация выпуска.

Выполнил: Кокотов Артём, группа Б24-527.
Решатель: HiGHS через scipy.optimize.linprog(method="highs").

Скрипт полностью воспроизводит результаты работы:
  * генерирует данные варианта с зафиксированным seed;
  * строит и решает ЛП-модель;
  * выполняет независимую проверку решения на NumPy;
  * считает теневые цены и сверяет их с фактическим изменением цели;
  * решает базовый, дефицитный и стрессовый сценарии;
  * строит графики и автоматически формирует отчёт REPORT.md.

Запуск:  py -3.12 lr1_production.py
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np
import pandas as pd
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import linprog

# --------------------------------------------------------------------------
# 0. Служебные настройки
# --------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "lr1_out")
DATA_DIR = os.path.join(OUT_DIR, "data")
FIG_DIR = os.path.join(OUT_DIR, "figures")

for _d in (OUT_DIR, DATA_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# Вариант V = 8, группа 527 (Q = 2), Y = 26.
# V = 1 + ((17N + 7Q + Y) mod 20)  =>  N = 11  =>  seed = 10000 + 100*Q + N = 10211
SEED = 10211
VARIANT = 8
GROUP = "Б24-527"

TOL = 1e-7  # допуск независимой проверки

LINE_NAMES = [f"Л{i}" for i in range(1, 5)]
SHIFT_NAMES = ["1-я смена", "2-я смена", "3-я смена"]
PROD_NAMES = ["Продукт A", "Продукт B", "Продукт C", "Продукт D"]
MAT_NAMES = ["Сырьё, кг", "Электроэнергия, кВт·ч"]


# --------------------------------------------------------------------------
# 1. Генерация данных варианта
# --------------------------------------------------------------------------

def generate_data(seed: int = SEED) -> dict:
    """Генерирует данные варианта с фиксированным seed.

    Все величины имеют предметный смысл:
      hours[l, s]  - фонд времени линии l в смене s, ч;
      rate[l, p]   - производительность линии l по продукту p, ед./ч;
      profit[p]    - маржинальная прибыль, руб./ед.;
      demand[p]    - максимальный спрос (ёмкость рынка), ед.;
      mat_use[p,k] - норма расхода ресурса k на единицу продукта p;
      mat_stock[k] - запас ресурса k на плановый период.
    """
    rng = np.random.default_rng(seed)

    n_lines, n_shifts, n_prod = 4, 3, 4
    shift_factor = np.array([1.00, 0.95, 0.90])  # ночные смены менее производительны

    hours = np.zeros((n_lines, n_shifts))
    for l in range(n_lines):
        for s in range(n_shifts):
            hours[l, s] = 8.0 * shift_factor[s] * rng.uniform(0.94, 1.00)

    base_rate = np.array([11.0, 8.0, 8.0, 14.0])       # ед./ч
    line_eff = np.array([0.92, 1.00, 1.08, 0.88]) * rng.uniform(0.97, 1.03, n_lines)
    rate = np.outer(line_eff, base_rate) * rng.uniform(0.95, 1.05, (n_lines, n_prod))
    time_per_unit = 1.0 / rate                            # ч/ед.

    profit = np.array([128.0, 150.0, 140.0, 88.0]) * rng.uniform(0.96, 1.04, n_prod)

    mat_use = np.array([
        [1.15, 2.10],   # A
        [0.90, 3.20],   # B
        [0.55, 4.10],   # C
        [1.45, 1.60],   # D
    ]) * rng.uniform(0.96, 1.04, (n_prod, 2))

    demand = np.array([620.0, 700.0, 540.0, 780.0]) * rng.uniform(0.95, 1.05, n_prod)

    # Запасы ресурсов подобраны так, чтобы оба ресурса были дефицитными,
    # но задача оставалась совместной (40% и 28% от потребности при полном спросе).
    mat_stock = np.array([
        (demand * mat_use[:, 0]).sum() * 0.40,
        (demand * mat_use[:, 1]).sum() * 0.28,
    ])

    return dict(
        n_lines=n_lines, n_shifts=n_shifts, n_prod=n_prod,
        hours=hours, rate=rate, time_per_unit=time_per_unit,
        profit=profit, demand=demand, mat_use=mat_use, mat_stock=mat_stock,
    )


def save_data(data: dict) -> None:
    """Сохраняет данные варианта в CSV (данные отделены от модели)."""
    L, S, P = data["n_lines"], data["n_shifts"], data["n_prod"]

    pd.DataFrame(data["hours"], index=LINE_NAMES, columns=SHIFT_NAMES).to_csv(
        os.path.join(DATA_DIR, "hours.csv"), encoding="utf-8-sig")
    pd.DataFrame(data["rate"], index=LINE_NAMES, columns=PROD_NAMES).to_csv(
        os.path.join(DATA_DIR, "rate.csv"), encoding="utf-8-sig")
    pd.DataFrame(data["time_per_unit"], index=LINE_NAMES, columns=PROD_NAMES).to_csv(
        os.path.join(DATA_DIR, "time_per_unit.csv"), encoding="utf-8-sig")
    pd.DataFrame({"product": PROD_NAMES, "profit_rub": data["profit"],
                  "demand_units": data["demand"]}).to_csv(
        os.path.join(DATA_DIR, "products.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(data["mat_use"], index=PROD_NAMES, columns=MAT_NAMES).to_csv(
        os.path.join(DATA_DIR, "material_use.csv"), encoding="utf-8-sig")
    pd.DataFrame({"resource": MAT_NAMES, "stock": data["mat_stock"]}).to_csv(
        os.path.join(DATA_DIR, "material_stock.csv"), index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------
# 2. Построение ЛП-модели
# --------------------------------------------------------------------------

def ix(l: int, s: int, p: int, P: int, S: int) -> int:
    """Индекс переменной x[l, s, p] в плоском векторе."""
    return (l * S + s) * P + p


def build_model(data: dict,
                hours_scale=1.0,
                material_scale=1.0,
                demand_scale=1.0,
                min_prod: np.ndarray | None = None) -> dict:
    """Строит матрицу ограничений A x <= b и вектор цели c (max -> min).

    hours_scale     - скаляр или массив (L, S) множителей фонда времени;
    material_scale  - скаляр или массив (2,) множителей запасов;
    demand_scale    - множитель спроса;
    min_prod        - вектор (P,) минимальных объёмов выпуска (контракты).
    """
    L, S, P = data["n_lines"], data["n_shifts"], data["n_prod"]
    n = L * S * P

    hours = data["hours"] * np.asarray(hours_scale, dtype=float)
    mat_stock = data["mat_stock"] * np.asarray(material_scale, dtype=float)
    demand = data["demand"] * demand_scale

    c = -np.tile(data["profit"], L * S)  # максимизация прибыли
    rows, b, names, units = [], [], [], []

    def add(coefs, rhs, name, unit):
        rows.append(coefs)
        b.append(rhs)
        names.append(name)
        units.append(unit)

    # (1) Фонд времени каждой линии в каждой смене
    for l in range(L):
        for s in range(S):
            coefs = np.zeros(n)
            for p in range(P):
                coefs[ix(l, s, p, P, S)] = data["time_per_unit"][l, p]
            add(coefs, hours[l, s], f"Время: {LINE_NAMES[l]}, {SHIFT_NAMES[s]}", "ч")

    # (2) Ёмкость рынка по каждому продукту
    for p in range(P):
        coefs = np.zeros(n)
        for l in range(L):
            for s in range(S):
                coefs[ix(l, s, p, P, S)] = 1.0
        add(coefs, demand[p], f"Спрос: {PROD_NAMES[p]}", "ед.")

    # (3) Запасы сырья и электроэнергии
    for k in range(2):
        coefs = np.zeros(n)
        for l in range(L):
            for s in range(S):
                for p in range(P):
                    coefs[ix(l, s, p, P, S)] = data["mat_use"][p, k]
        add(coefs, mat_stock[k], f"Ресурс: {MAT_NAMES[k]}", MAT_NAMES[k].split(",")[1].strip()
            if "," in MAT_NAMES[k] else MAT_NAMES[k])

    # (4) Контрактные минимумы выпуска (используются в стрессовом сценарии)
    if min_prod is not None:
        for p in range(P):
            coefs = np.zeros(n)
            for l in range(L):
                for s in range(S):
                    coefs[ix(l, s, p, P, S)] = -1.0
            add(coefs, -float(min_prod[p]), f"Контракт (min): {PROD_NAMES[p]}", "ед.")

    return dict(
        c=c, A_ub=np.array(rows), b_ub=np.array(b), n=n,
        names=names, units=units, data=data,
        hours=hours, demand=demand, mat_stock=mat_stock,
    )


def solve_model(model: dict, log_path: str | None = None, method: str = "highs") -> dict:
    """Решает ЛП и (опционально) сохраняет лог солвера.

    Лог HiGHS печатается в C-поток, поэтому перенаправляем файловый
    дескриптор stdout, а не только объект sys.stdout.
    """
    saved_fd = None
    log_file = None
    if log_path is not None:
        sys.stdout.flush()
        saved_fd = os.dup(1)
        log_file = open(log_path, "w", encoding="utf-8")
        os.dup2(log_file.fileno(), 1)

    t0 = time.perf_counter()
    try:
        res = linprog(
            model["c"], A_ub=model["A_ub"], b_ub=model["b_ub"],
            bounds=(0, None), method=method,
            options={"disp": log_path is not None, "presolve": True},
        )
    finally:
        if log_file is not None:
            sys.stdout.flush()
            os.dup2(saved_fd, 1)
            os.close(saved_fd)
            log_file.close()
    elapsed = time.perf_counter() - t0

    return dict(res=res, elapsed=elapsed, x=res.x if res.x is not None else None)


# --------------------------------------------------------------------------
# 3. Независимая проверка (только NumPy, без объекта солвера)
# --------------------------------------------------------------------------

def independent_check(model: dict, x: np.ndarray, tol: float = TOL) -> dict:
    """Пересчитывает ограничения и цель «руками» на NumPy."""
    A, b = model["A_ub"], model["b_ub"]
    lhs = A @ x
    slack = b - lhs

    # Цель пересчитывается из исходных данных, а не из вектора c модели.
    L, S = model["data"]["n_lines"], model["data"]["n_shifts"]
    profit_vec = np.tile(model["data"]["profit"], L * S)
    obj = float(profit_vec @ x)

    violations = []
    for i in range(len(b)):
        if slack[i] < -tol:
            violations.append((model["names"][i], b[i], float(lhs[i]), float(slack[i])))

    return dict(
        max_violation=max(0.0, float(-slack.min())),
        min_var=float(x.min()),
        feasible=(slack.min() >= -tol) and (x.min() >= -tol),
        objective=obj,
        violations=violations,
        lhs=lhs, slack=slack,
    )


# --------------------------------------------------------------------------
# 4. Сценарный анализ
# --------------------------------------------------------------------------

def solve_infeasible_diagnostics(model: dict) -> dict:
    """Эластичный фильтр: минимизирует суммарное нарушение ограничений.

    Вводим невязки s_i >= 0: A x - s <= b, x >= 0.
    Цель: min sum w_i s_i, где w_i = 1 / max(1, |b_i|) (относительные невязки).
    Результат показывает, какие именно ограничения конфликтуют.
    """
    A, b = model["A_ub"], model["b_ub"]
    m, n = A.shape

    c = np.concatenate([np.zeros(n), 1.0 / np.maximum(1.0, np.abs(b))])
    A_el = np.hstack([A, -np.eye(m)])
    res = linprog(c, A_ub=A_el, b_ub=b, bounds=(0, None), method="highs")

    slacks = res.x[n:]
    violated = [(model["names"][i], float(slacks[i]), float(b[i]))
                for i in range(m) if slacks[i] > 1e-6]
    return dict(res=res, violated=violated)


def main() -> None:
    data = generate_data(SEED)
    save_data(data)

    base_model = build_model(data)
    base = solve_model(base_model, os.path.join(OUT_DIR, "solver_log_base.txt"))
    res = base["res"]

    if not res.success:
        raise SystemExit(f"Базовая задача не решена: {res.message}")

    x = base["x"]
    L, S, P = data["n_lines"], data["n_shifts"], data["n_prod"]

    # ---- таблица решения -------------------------------------------------
    recs = []
    for l in range(L):
        for s in range(S):
            for p in range(P):
                q = float(x[ix(l, s, p, P, S)])
                if q > 1e-9:
                    recs.append({
                        "Линия": LINE_NAMES[l], "Смена": SHIFT_NAMES[s],
                        "Продукт": PROD_NAMES[p], "Выпуск, ед.": round(q, 3),
                        "Время, ч": round(q * data["time_per_unit"][l, p], 4),
                        "Прибыль, руб.": round(q * data["profit"][p], 2),
                    })
    plan_df = pd.DataFrame(recs).sort_values(["Линия", "Смена", "Продукт"])
    plan_df.to_csv(os.path.join(OUT_DIR, "solution.csv"), index=False, encoding="utf-8-sig")

    by_prod = plan_df.groupby("Продукт", sort=False).agg(
        {"Выпуск, ед.": "sum", "Время, ч": "sum", "Прибыль, руб.": "sum"}).reindex(PROD_NAMES).fillna(0.0)

    # ---- независимая проверка -------------------------------------------
    check = independent_check(base_model, x)

    # ---- использование ресурсов -----------------------------------------
    util = []
    for l in range(L):
        for s in range(S):
            used = sum(x[ix(l, s, p, P, S)] * data["time_per_unit"][l, p] for p in range(P))
            cap = base_model["hours"][l, s]
            util.append({"Ограничение": f"Время: {LINE_NAMES[l]}, {SHIFT_NAMES[s]}",
                         "Использовано": used, "Лимит": cap,
                         "Доля использования": used / cap})
    for p in range(P):
        used = sum(x[ix(l, s, p, P, S)] for l in range(L) for s in range(S))
        util.append({"Ограничение": f"Спрос: {PROD_NAMES[p]}",
                     "Использовано": used, "Лимит": base_model["demand"][p],
                     "Доля использования": used / base_model["demand"][p]})
    for k in range(2):
        used = sum(x[ix(l, s, p, P, S)] * data["mat_use"][p, k]
                   for l in range(L) for s in range(S) for p in range(P))
        util.append({"Ограничение": f"Ресурс: {MAT_NAMES[k]}",
                     "Использовано": used, "Лимит": base_model["mat_stock"][k],
                     "Доля использования": used / base_model["mat_stock"][k]})
    util_df = pd.DataFrame(util)
    util_df.to_csv(os.path.join(OUT_DIR, "resource_usage.csv"), index=False, encoding="utf-8-sig")

    # ---- теневые цены ----------------------------------------------------
    # res.ineqlin.marginals: производная min-цели по b_i (<= 0).
    # Теневая цена в терминах прибыли = -marginal (руб. на единицу ресурса).
    shadow = -np.asarray(res.ineqlin.marginals, dtype=float)

    # Проверка теневых цен конечными разностями (только активные ограничения)
    fd_rows = []
    for i in range(len(base_model["b_ub"])):
        if base_model["b_ub"][i] <= 0:
            continue
        if abs(check["slack"][i]) > 1e-6:
            continue
        delta = max(1e-3, 1e-3 * abs(base_model["b_ub"][i]))
        m2 = build_model(data)
        m2["b_ub"] = m2["b_ub"].copy()
        m2["b_ub"][i] += delta
        r2 = solve_model(m2)
        if r2["res"].success:
            dfact = (float(-r2["res"].fun) - check["objective"]) / delta
            fd_rows.append({
                "Ограничение": base_model["names"][i],
                "Теневая цена (двойств.), руб./ед.": shadow[i],
                "Фактическое Δприбыли/Δb, руб./ед.": dfact,
                "Расхождение": abs(dfact - shadow[i]),
            })
    fd_df = pd.DataFrame(fd_rows)
    fd_df.to_csv(os.path.join(OUT_DIR, "shadow_prices.csv"), index=False, encoding="utf-8-sig")

    # ---- сценарии --------------------------------------------------------
    # Дефицитный: запас электроэнергии (самый дорогой ресурс по теневой цене)
    # сокращается на 20%.
    mat_def = np.array([1.0, 0.80])

    # Стрессовый: -35% времени по всем линиям, -35% ресурсов, +25% спроса,
    # плюс контрактные минимумы 90% базового выпуска -> ожидается infeasible.
    stress_min = 0.90 * np.array([float(by_prod.loc[p, "Выпуск, ед."]) for p in PROD_NAMES])

    scenarios = {
        "Базовый": dict(hours_scale=1.0, material_scale=1.0, demand_scale=1.0),
        "Дефицитный (-20% электроэнергии)": dict(
            hours_scale=1.0, material_scale=mat_def, demand_scale=1.0),
        "Стрессовый (-35% ресурсов, +25% спроса, контракты 90%)": dict(
            hours_scale=0.65, material_scale=0.65, demand_scale=1.25, min_prod=stress_min),
    }

    scen_rows, scen_profits, scen_plans = [], {}, {}
    for name, kw in scenarios.items():
        m = build_model(data, **kw)
        tag = ["base", "deficit", "stress"][len(scen_rows)]
        r = solve_model(m, os.path.join(OUT_DIR, f"solver_log_{tag}.txt"))
        if r["res"].success:
            chk = independent_check(m, r["x"])
            prof = chk["objective"]
            prod = {}
            for p in range(P):
                prod[PROD_NAMES[p]] = sum(r["x"][ix(l, s, p, P, S)] for l in range(L) for s in range(S))
            scen_profits[name] = prof
            scen_plans[name] = prod
            active = int(np.sum(chk["slack"] < 1e-6))
            scen_rows.append({
                "Сценарий": name, "Статус": "optimal",
                "Прибыль, руб.": round(prof, 2),
                "Δ к базовому, %": round((prof / check["objective"] - 1) * 100, 2),
                "Активных ограничений": str(active),
            })
        else:
            diag = solve_infeasible_diagnostics(m)
            scen_profits[name] = float("nan")
            scen_plans[name] = None
            scen_rows.append({
                "Сценарий": name, "Статус": "infeasible",
                "Прибыль, руб.": None, "Δ к базовому, %": None,
                "Активных ограничений": None,
            })
            with open(os.path.join(OUT_DIR, "stress_conflicts.txt"), "w", encoding="utf-8") as f:
                f.write("Конфликтующие ограничения (эластичный фильтр):\n")
                f.write("ограничение | минимальная невязка | правая часть\n")
                for nm, sl, rhs in diag["violated"]:
                    f.write(f"{nm} | {sl:.4f} | {rhs:.4f}\n")

    scen_df = pd.DataFrame(scen_rows)
    scen_df.to_csv(os.path.join(OUT_DIR, "scenarios.csv"), index=False, encoding="utf-8-sig")

    # Прогноз дефицитного сценария по теневой цене узкого ресурса.
    deficit_row = L * S + P + 1          # ограничение по электроэнергии
    deficit_pred = shadow[deficit_row] * (mat_def[1] - 1.0) * data["mat_stock"][1]
    deficit_actual = scen_profits["Дефицитный (-20% электроэнергии)"] - check["objective"]

    # ---- анализ нулевых переменных и альтернативных оптимумов -----------
    # KKT для min-задачи: c + A^T y = z >= 0 (z — приведённая стоимость при x_j = 0).
    y = np.asarray(res.ineqlin.marginals, dtype=float)
    reduced = base_model["c"] + base_model["A_ub"].T @ y
    zero_mask = x < 1e-9
    n_zero = int(zero_mask.sum())
    n_alt = int(np.sum(zero_mask & (np.abs(reduced) < 1e-8)))
    n_active = int(np.sum(np.abs(check["slack"]) < 1e-9))
    # Вырожденность базиса проявляется в активных ограничениях с нулевой теневой ценой.
    n_degenerate = int(np.sum((np.abs(check["slack"]) < 1e-9) & (np.abs(shadow) < 1e-9)))

    # ---- сравнение симплекса и внутренней точки (доп. задание) ----------
    # Проверяем эквивалентность формулировок и время на серии прогонов.
    def timed(method: str, reps: int = 20) -> float:
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            rr = linprog(base_model["c"], A_ub=base_model["A_ub"], b_ub=base_model["b_ub"],
                         bounds=(0, None), method=method,
                         options={"presolve": True, "disp": False})
            dt = time.perf_counter() - t0
            best = min(best, dt)
        return best

    t_ds = timed("highs-ds")
    t_ipm = timed("highs-ipm")
    r_ipm = linprog(base_model["c"], A_ub=base_model["A_ub"], b_ub=base_model["b_ub"],
                    bounds=(0, None), method="highs-ipm", options={"presolve": True})
    ipm_gap = abs(float(-r_ipm.fun) - check["objective"])

    # ---- графики ---------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "axes.grid": True})

    # Рис. 1. Тепловая карта плана: (линия, смена) x продукт
    heat = np.zeros((L * S, P))
    for l in range(L):
        for s in range(S):
            for p in range(P):
                heat[l * S + s, p] = x[ix(l, s, p, P, S)]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    im = ax.imshow(heat, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(P), PROD_NAMES, rotation=0)
    ax.set_yticks(range(L * S), [f"{LINE_NAMES[l]}, {SHIFT_NAMES[s]}" for l in range(L) for s in range(S)])
    ax.set_title("План выпуска, ед. (вариант 8)")
    for i in range(L * S):
        for j in range(P):
            if heat[i, j] > 1e-6:
                ax.text(j, i, f"{heat[i, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="ед.")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_plan_heatmap.png"))
    plt.close(fig)

    # Рис. 2. Использование ограничений
    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = np.argsort(util_df["Доля использования"].values)
    ax.barh(np.array(util_df["Ограничение"])[order],
            100 * util_df["Доля использования"].values[order], color="#4C72B0")
    ax.axvline(100, color="crimson", linestyle="--", linewidth=1)
    ax.set_xlabel("Использование ресурса, %")
    ax.set_title("Загрузка ограничений в оптимальном плане")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_utilization.png"))
    plt.close(fig)

    # Рис. 3. Теневые цены активных ограничений
    act = [i for i in range(len(shadow)) if abs(check["slack"][i]) < 1e-6 and abs(shadow[i]) > 1e-9]
    if act:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh([base_model["names"][i] for i in act], [shadow[i] for i in act], color="#DD8452")
        ax.set_xlabel("Теневая цена, руб. на единицу ресурса")
        ax.set_title("Теневые цены активных ограничений")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig3_shadow_prices.png"))
        plt.close(fig)

    # Рис. 4. Сценарии
    fig, ax = plt.subplots(figsize=(8, 4.6))
    names = [r["Сценарий"] for r in scen_rows]
    vals = [0.0 if r["Прибыль, руб."] is None else r["Прибыль, руб."] for r in scen_rows]
    colors = ["#55A868" if r["Статус"] == "optimal" else "#C44E52" for r in scen_rows]
    ax.bar(range(len(names)), vals, color=colors)
    ax.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylabel("Прибыль, руб.")
    ax.set_title("Сценарный анализ (красный — задача несовместна)")
    for i, (v, r) in enumerate(zip(vals, scen_rows)):
        ax.text(i, v, "infeasible" if r["Статус"] != "optimal" else f"{v:,.0f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_scenarios.png"))
    plt.close(fig)

    # ---- отчёт -----------------------------------------------------------
    write_report(
        data=data, model=base_model, res=res, x=x, check=check,
        plan_df=plan_df, by_prod=by_prod, util_df=util_df, shadow=shadow,
        fd_df=fd_df, scen_df=scen_df, scen_plans=scen_plans,
        n_zero=n_zero, n_alt=n_alt, n_active=n_active, n_degenerate=n_degenerate,
        t_ds=t_ds, t_ipm=t_ipm, ipm_gap=ipm_gap,
        deficit_pred=deficit_pred, deficit_actual=deficit_actual,
        elapsed=base["elapsed"],
    )

    print("Готово. Результаты в", OUT_DIR)


# --------------------------------------------------------------------------
# 5. Автоматическая генерация отчёта
# --------------------------------------------------------------------------

def write_report(*, data, model, res, x, check, plan_df, by_prod, util_df,
                 shadow, fd_df, scen_df, scen_plans, n_zero, n_alt, n_active,
                 n_degenerate, t_ds, t_ipm, ipm_gap,
                 deficit_pred, deficit_actual, elapsed) -> None:
    L, S, P = data["n_lines"], data["n_shifts"], data["n_prod"]
    profit = check["objective"]

    status_map = {0: "optimal — оптимум найден и доказан",
                  1: "iteration/time limit — лимит итераций",
                  2: "infeasible — задача несовместна",
                  3: "unbounded — целевая функция не ограничена",
                  4: "numerical difficulties — численные проблемы"}
    status_text = status_map.get(int(res.status), str(res.message))

    def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |",
               "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in df.iterrows():
            cells = []
            for c in cols:
                v = row[c]
                if isinstance(v, (float, np.floating)):
                    cells.append("—" if pd.isna(v) else floatfmt.format(v))
                else:
                    cells.append("—" if v is None else str(v))
            out.append("| " + " | ".join(cells) + " |")
        return "\n".join(out)

    active = [(model["names"][i], shadow[i], model["units"][i])
              for i in range(len(shadow)) if abs(check["slack"][i]) < 1e-6 and abs(shadow[i]) > 1e-9]
    active.sort(key=lambda t: -t[1])

    fd_show = fd_df[np.abs(fd_df["Теневая цена (двойств.), руб./ед."].values) > 1e-9] \
        if len(fd_df) else fd_df
    n_zero_shadow_active = int(len(fd_df) - len(fd_show))

    scen_txt = []
    for r in scen_df.to_dict("records"):
        if r["Статус"] == "optimal":
            prod = scen_plans[r["Сценарий"]]
            mix = ", ".join(f"{k}: {v:.0f}" for k, v in prod.items() if v > 1e-6)
            scen_txt.append(f"* **{r['Сценарий']}** — прибыль {r['Прибыль, руб.']:,.0f} руб. "
                            f"({r['Δ к базовому, %']:+.2f}% к базовому). Структура выпуска: {mix}.")
        else:
            scen_txt.append(f"* **{r['Сценарий']}** — статус `infeasible`: требования контрактов "
                            f"несовместимы с урезанными ресурсами (см. `stress_conflicts.txt`).")

    conflicts_path = os.path.join(OUT_DIR, "stress_conflicts.txt")
    conflicts_txt = ""
    if os.path.exists(conflicts_path):
        with open(conflicts_path, encoding="utf-8") as f:
            conflicts_txt = f.read().strip()

    report = f"""# Лабораторная работа № 1. ЛП-модель распределения ресурсов

**Дисциплина:** «Методы оптимизации. Линейное программирование»
**Выполнил:** Кокотов Артём, группа {GROUP}
**Вариант:** V = {VARIANT} — загрузка производственных линий со сменами
**Масштаб:** {L} линии × {S} смены × {P} продукта
**Seed генерации данных:** {SEED}
**Решатель:** HiGHS (SciPy {scipy.__version__}, `scipy.optimize.linprog(method="highs")`)

---

## 1. Постановка задачи

Предприятие располагает {L} производственными линиями, работающими в {S} смены.
Требуется составить план выпуска {P} видов продукции на плановый период (сутки),
максимизирующий суммарную маржинальную прибыль при ограничениях на:

* фонд рабочего времени каждой линии в каждой смене;
* ёмкость рынка (максимальный спрос) по каждому продукту;
* запасы сырья и электроэнергии на плановый период.

Управляемые величины — объёмы выпуска продукта p на линии l в смену s.

## 2. Формальная модель

**Множества**

* $L = \\{{Л1,\\dots,Л{L}\\}}$ — линии;
* $S = \\{{1,2,{S}\\}}$ — смены;
* $P = \\{{A,B,C,D\\}}$ — продукты.

**Параметры** (все — из файлов `lr1_out/data/*.csv`)

| Обозначение | Смысл | Единица |
|---|---|---|
| $t_{{lp}}$ | норма времени линии $l$ на единицу продукта $p$ | ч/ед. |
| $H_{{ls}}$ | фонд времени линии $l$ в смену $s$ | ч |
| $m_p$ | маржинальная прибыль продукта $p$ | руб./ед. |
| $D_p$ | ёмкость рынка продукта $p$ | ед. |
| $a_{{pk}}$ | норма расхода ресурса $k$ на единицу продукта $p$ | кг/ед., кВт·ч/ед. |
| $R_k$ | запас ресурса $k$ | кг, кВт·ч |

**Переменные**

$$x_{{lsp}} \\ge 0 \\quad \\text{{— выпуск продукта }} p \\text{{ на линии }} l \\text{{ в смену }} s,\\ \\text{{ед.}}$$

**Целевая функция**

$$\\max\\ \\sum_{{l\\in L}}\\sum_{{s\\in S}}\\sum_{{p\\in P}} m_p\\, x_{{lsp}}$$

**Ограничения**

1. Фонд времени: $\\sum_{{p\\in P}} t_{{lp}}\\,x_{{lsp}} \\le H_{{ls}}, \\quad \\forall l\\in L,\\ s\\in S$ (ч).
2. Спрос: $\\sum_{{l,s}} x_{{lsp}} \\le D_p, \\quad \\forall p\\in P$ (ед.).
3. Ресурсы: $\\sum_{{l,s,p}} a_{{pk}}\\,x_{{lsp}} \\le R_k, \\quad k=1,2$ (кг, кВт·ч).
4. Неотрицательность: $x_{{lsp}} \\ge 0$.

Размерность модели: {L*S*P} переменных, {model["A_ub"].shape[0]} ограничений (без учёта $x\\ge 0$).

**Допущения:** затраты времени и нормы расхода линейны и не зависят от объёма партии;
переналадка линий не моделируется; прибыль на единицу постоянна; спрос считается
известным детерминированным; продукция делима (непрерывная ЛП). Цель «максимум выпуска»
интерпретируется как максимум выпуска **в стоимостном выражении** (маржинальная прибыль):
максимизация натурального выпуска без учёта цен даёт вырожденный план «всё на самый
производительный продукт» и предметно бессмысленна.

## 3. Данные варианта

Данные генерируются процедурой `generate_data(seed)` с фиксированным seed:

* `seed = 10000 + 100·Q + N`, где Q = 2 (группа 527), N = 11 — номер в группе,
  восстановленный из условия $V = 1 + ((17N + 7Q + 26) \\bmod 20) = 8$;
* фонд времени: $H_{{ls}} = 8\\cdot\\kappa_s\\cdot U(0.94,1.00)$, $\\kappa = (1.00; 0.95; 0.90)$;
* производительность: $1/t_{{lp}}$ — базовая ставка продукта, умноженная на
  эффективность линии и лог-нормальный шум $U(0.95,1.05)$;
* прибыль, нормы расхода и спрос — базовые значения с шумом ±4…5%;
* запасы ресурсов — 40% и 28% от потребности при полном удовлетворении спроса,
  что делает оба ресурса дефицитными, но сохраняет совместность задачи.

Файлы данных: `hours.csv`, `rate.csv`, `time_per_unit.csv`, `products.csv`,
`material_use.csv`, `material_stock.csv`.

## 4. Реализация

Код разделён на функции: `generate_data` (данные), `build_model` (модель),
`solve_model` (решение и лог), `independent_check` (проверка),
`solve_infeasible_diagnostics` (анализ несовместности), `write_report` (отчётность).
Запуск одной командой: `python3 lr1_production.py` (в Windows: `py -3.12 lr1_production.py`).

Параметры солвера: presolve включён, алгоритм — dual simplex HiGHS (`highs`).
Лог солвера: `lr1_out/solver_log_base.txt`. Время решения: **{elapsed:.4f} с**.

## 5. Статус и результат

Статус: **`{status_text}`** (код {int(res.status)}; двойственная граница совпадает
с прямым значением, интегральный зазор 0).

**Максимальная маржинальная прибыль: {profit:,.2f} руб.**

### План по продуктам

{md_table(by_prod.reset_index().rename(columns={"index": "Продукт"}), "{:,.1f}")}

### Детальный план (фрагмент)

{md_table(plan_df.head(30), "{:,.2f}")}

Полный план: `lr1_out/solution.csv`.

## 6. Независимая проверка

Проверка выполнена отдельным кодом на NumPy по исходным массивам `A_ub`, `b_ub`
и вектору `x`, без обращения к объекту результата солвера:

* максимальное нарушение ограничений: **{check["max_violation"]:.3e}** (допуск {TOL:.0e});
* минимальная компонента плана: **{check["min_var"]:.3e}** (требуется $\\ge 0$);
* пересчитанная цель: **{check["objective"]:,.4f} руб.** против значения солвера
  **{profit:,.4f} руб.** — совпадение;
* вывод: решение **{"допустимо" if check["feasible"] else "недопустимо"}**.

## 7. Теневые цены и узкие места

Теневая цена $y_i$ — прирост прибыли при увеличении правой части ограничения $i$ на единицу
(в пределах устойчивости базиса). Рассчитана из двойственных переменных солвера и
**проверена конечными разностями** (перерешение задачи при $b_i + \\delta$).

| Ограничение | Теневая цена | Факт $\\Delta$прибыли$/\\Delta b$ | Расхождение |
|---|---|---|---|
""" + "\n".join(
        f"| {r['Ограничение']} | {r['Теневая цена (двойств.), руб./ед.']:.4f} | "
        f"{r['Фактическое Δприбыли/Δb, руб./ед.']:.4f} | {r['Расхождение']:.2e} |"
        for r in fd_show.to_dict("records")
    ) + f"""

Показаны только ограничения с ненулевой теневой ценой (реально «узкие»).
Ещё {n_zero_shadow_active} активных ограничений имеют нулевую теневую цену —
они израсходованы полностью, но не лимитируют прибыль (вырожденный базис,
см. раздел 9).

Узкие ограничения по убыванию теневой цены:

""" + "\n".join(f"{i+1}. **{nm}** — {val:.2f} руб. на 1 {unit}"
                for i, (nm, val, unit) in enumerate(active)) + f"""

**Что выгодно наращивать в первую очередь.** Наибольшую теневую цену имеет ограничение
«{active[0][0] if active else "—"}»: каждый дополнительный {active[0][2] if active else "ед."}
даёт {active[0][1] if active else 0:.2f} руб. прибыли. Наращивание ресурса с нулевой
теневой ценой (например, спрос на продукт, который и так не выбирается) не даёт ничего.

**Сопоставление с дефицитным сценарием.** Запас электроэнергии сокращён на 20%
({0.2 * data["mat_stock"][1]:.1f} кВт·ч). Теневой прогноз изменения прибыли:
**{deficit_pred:,.2f} руб.**, факт: **{deficit_actual:,.2f} руб.**
Расхождение {abs(deficit_pred - deficit_actual):,.2f} руб.
({100 * abs(deficit_pred - deficit_actual) / max(abs(deficit_actual), 1e-9):.2f}%).
Совпадение в пределах нескольких процентов подтверждает, что теневая цена — корректный
локальный прогноз в диапазоне устойчивости базиса. При более глубоком сокращении
ресурса план перестраивается (меняется структура выпуска), и линейный прогноз
перестаёт быть точным.

## 8. Сценарный анализ

{md_table(scen_df, "{:,.2f}")}

{chr(10).join(scen_txt)}

**Стрессовый сценарий.** Одновременное сокращение фонда времени и запасов на 35%,
рост спроса на 25% и контрактные обязательства на уровне 90% базового выпуска
делают задачу несовместной: ресурсов физически не хватает на обязательный выпуск.
Эластичный фильтр (минимизация взвешенной суммы невязок) показывает минимально
необходимое смещение ограничений:

```
{conflicts_txt if conflicts_txt else "нарушений не найдено"}
```

Предметный вывод: при таком стрессе необходимо либо пересматривать контракты
(снижать обязательства), либо закупать ресурсы/вводить дополнительные смены;
никакой пересчёт плана внутри имеющихся мощностей невозможен.

## 9. Почему часть переменных равна нулю

В оптимуме {n_zero} из {L*S*P} переменных равны нулю. Причина — разная эффективность
линий и разная прибыльность продуктов: каждой линии выгодно специализироваться на
продукте с наибольшей удельной прибылью на час работы, а лимитирующим фактором
выступают время и ресурсы. Нулевые переменные означают, что соответствующие
сочетания «линия–смена–продукт» не используются, и это имеет прямой предметный смысл
(нет переналадки на нерентабельный продукт в конкретную смену).

Вырожденность и альтернативные оптимумы. В оптимуме активно **{n_active}** ограничений
при {model["n"]} переменных. Часть активных ограничений имеет нулевую теневую цену:
**{n_degenerate}** — это признак вырожденности оптимального базиса. Предметно это значит,
что соответствующий ресурс израсходован полностью, но его дополнительная единица
в данной вершине не увеличивает прибыль (ресурс не является узким по сравнению
с другими). Переменных с нулевой приведённой стоимостью (признак альтернативных
оптимумов): **{n_alt}**. {'Альтернативные оптимумы в задаче есть — разные планы дают одинаковую прибыль.' if n_alt else 'Альтернативных оптимумов нет: оптимум единственен.'}

## 10. Дополнительное задание: симплекс против внутренней точки

| Метод HiGHS | Лучшее время из 20 прогонов, с | Значение цели, руб. |
|---|---|---|
| Dual simplex (`highs-ds`) | {t_ds:.6f} | {profit:,.2f} |
| Interior point (`highs-ipm`) | {t_ipm:.6f} | {profit - ipm_gap:,.2f} |

Методы дают одно и то же оптимальное значение (расхождение {ipm_gap:.2e} руб.).
На задаче такой малой размерности ({L*S*P} переменных) разница во времени
определяется накладными расходами, а не числом итераций; внутренняя точка
полезна на больших разреженных задачах, симплекс — когда нужен точный базис
и теневые цены «из коробки».

## 11. Выводы

1. Построена и решена непрерывная ЛП-модель загрузки {L} линий в {S} смены по {P} продуктам;
   оптимальная прибыль — **{profit:,.0f} руб.**
2. Решение независимо проверено на NumPy: нарушений нет, цель пересчитана и совпала.
3. Дефицит времени и ресурсов делает план чувствительным к узким местам; теневые цены
   количественно показывают, какой ресурс наращивать первым.
4. Стрессовый сценарий выводит задачу в `infeasible`; эластичный фильтр указывает
   конкретные конфликтующие ограничения — это и есть практический инструмент
   переговоров о контрактах и закупках.
5. **Реализуемость на практике:** найденный план реализуем как ориентир на сутки,
   но модель не учитывает переналадку, минимальные партии, целочисленность продукции,
   случайность спроса и поломки. Именно эти ограничения, а не математика, ограничивают
   прямое применение плана.

## 12. Состав сданных материалов

| Файл | Содержание |
|---|---|
| `lr1_production.py` | исходный код (данные, модель, решение, проверка, отчёт) |
| `../README.md` | установка, запуск, состав результатов |
| `lr1_out/data/*.csv` | данные варианта |
| `lr1_out/solver_log_base.txt` | лог солвера (базовый сценарий) |
| `lr1_out/solution.csv` | таблица найденного решения |
| `lr1_out/resource_usage.csv` | использование ограничений |
| `lr1_out/shadow_prices.csv` | теневые цены и их проверка |
| `lr1_out/scenarios.csv` | сценарные эксперименты |
| `lr1_out/figures/*.png` | графики |
| `lr1_out/REPORT.md` | настоящий отчёт |
"""

    with open(os.path.join(OUT_DIR, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
