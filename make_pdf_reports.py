#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сборка PDF-версий отчётов по трём лабораторным работам.

Каждый REPORT.md конвертируется в HTML (таблицы, списки, код, формулы MathJax),
в конец документа добавляются рисунки из соответствующего каталога figures/.
Затем headless Chrome/Edge печатает HTML в A4 PDF.

Запуск из каталога lab_variant_8:
    py -3.12 make_pdf_reports.py
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
from pathlib import Path

import markdown

BASE = Path(__file__).resolve().parent
BUILD = BASE / "_pdf_build"
MATHJAX = BUILD / "tex-svg.js"

REPORTS = [
    {
        "dir": "lr1_out",
        "title": "ЛР № 1. ЛП-модель распределения ресурсов",
        "figures": [
            ("fig1_plan_heatmap.png", "Тепловая карта оптимального плана выпуска по линиям, сменам и продуктам."),
            ("fig2_utilization.png", "Использование ограничений: фонд времени, спрос и запасы ресурсов."),
            ("fig3_shadow_prices.png", "Теневые цены активных ограничений."),
            ("fig4_scenarios.png", "Сравнение базового, дефицитного и стрессового сценариев."),
        ],
    },
    {
        "dir": "lr2_out",
        "title": "ЛР № 2. Транспортные и сетевые модели",
        "figures": [
            ("fig1_network_flow.png", "Схема сети 4 склада → 6 магазинов с найденными потоками и пропускными способностями."),
            ("fig2_arc_utilization.png", "Загрузка дуг: доля использованной пропускной способности."),
            ("fig3_comparison.png", "Сравнение оптимума HiGHS и жадной эвристики."),
        ],
    },
    {
        "dir": "lr3_out",
        "title": "ЛР № 3. MILP-модель дискретного выбора",
        "figures": [
            ("fig1_rooms.png", "Расписание занятий по аудиториям."),
            ("fig2_load.png", "Загрузка недели: пары по дням и слотам."),
            ("fig3_scaling.png", "Кривая «время решения / зазор» при росте числа групп."),
            ("fig4_scenarios.png", "Сравнение сценариев по значению цели."),
        ],
    },
]

CSS = """
@page {
  size: A4;
  margin: 17mm 15mm 17mm 15mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Arial", "DejaVu Sans", sans-serif;
  font-size: 10.3pt;
  line-height: 1.42;
  color: #111;
  margin: 0;
}
h1 {
  font-size: 19pt;
  line-height: 1.25;
  text-align: center;
  margin: 0 0 12pt 0;
  color: #12263f;
}
h2 {
  font-size: 13.5pt;
  margin: 17pt 0 7pt 0;
  padding-bottom: 3pt;
  border-bottom: 1px solid #b8c4d4;
  color: #12263f;
  page-break-after: avoid;
}
h3 {
  font-size: 11.5pt;
  margin: 12pt 0 5pt 0;
  color: #1c3552;
  page-break-after: avoid;
}
p { margin: 5pt 0; text-align: left; }
strong { color: #0d1b2a; }
ul, ol { margin: 5pt 0 7pt 0; padding-left: 20pt; }
li { margin: 2pt 0; }
hr {
  border: none;
  border-top: 1px solid #d0d7e0;
  margin: 12pt 0;
}
table {
  border-collapse: collapse;
  width: 100%;
  margin: 8pt 0 11pt 0;
  font-size: 8.7pt;
  line-height: 1.3;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #9aa7b6;
  padding: 3.5pt 4.5pt;
  vertical-align: top;
  text-align: left;
}
th {
  background: #e8edf3;
  font-weight: 600;
}
tr:nth-child(even) td { background: #f7f9fb; }
code {
  font-family: "Consolas", "Courier New", monospace;
  font-size: 8.8pt;
  background: #f1f3f5;
  padding: 0 2pt;
  border-radius: 2pt;
}
pre {
  background: #f6f8fa;
  border: 1px solid #d5dce4;
  border-radius: 3pt;
  padding: 7pt 8pt;
  margin: 8pt 0;
  white-space: pre-wrap;
  word-wrap: break-word;
  page-break-inside: avoid;
}
pre code {
  background: none;
  padding: 0;
  font-size: 8.4pt;
  line-height: 1.3;
}
blockquote {
  margin: 8pt 0;
  padding: 5pt 9pt;
  border-left: 3px solid #9aa7b6;
  background: #f7f9fb;
  color: #333;
}
.math-display {
  text-align: center;
  margin: 9pt 0;
  page-break-inside: avoid;
}
mjx-container { font-size: 103% !important; }
.appendix { page-break-before: always; }
figure {
  margin: 12pt 0 16pt 0;
  text-align: center;
  page-break-inside: avoid;
}
figure img {
  max-width: 100%;
  max-height: 205mm;
  border: 1px solid #d5dce4;
  border-radius: 3pt;
}
figcaption {
  margin-top: 5pt;
  font-size: 9pt;
  color: #3d4b5c;
  text-align: center;
}
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>{title}</title>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['\\\\(', '\\\\)']],
    displayMath: [['\\\\[', '\\\\]']],
    processEscapes: true
  }},
  svg: {{ fontCache: 'local' }},
  options: {{ enableMenu: false }}
}};
</script>
<script src="{mathjax}"></script>
<style>{css}</style>
</head>
<body>
{body}
</body>
</html>
"""


def protect_math(text: str):
    """Прячет LaTeX от markdown-разметки, чтобы подчёркивания не стали курсивом."""
    formulas = []

    def block_repl(match):
        formulas.append(("block", match.group(1).strip()))
        return f"\n\n@@MATHB{len(formulas) - 1}@@\n\n"

    def inline_repl(match):
        formulas.append(("inline", match.group(1).strip()))
        return f"@@MATHI{len(formulas) - 1}@@"

    text = re.sub(r"\$\$(.+?)\$\$", block_repl, text, flags=re.S)
    text = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", inline_repl, text)
    return text, formulas


def restore_math(rendered: str, formulas) -> str:
    for idx, (kind, formula) in enumerate(formulas):
        if kind == "block":
            replacement = f'<div class="math-display">\\[{formula}\\]</div>'
            rendered = re.sub(
                rf"<p>\s*@@MATHB{idx}@@\s*</p>",
                lambda _m, r=replacement: r,
                rendered,
            )
            rendered = rendered.replace(f"@@MATHB{idx}@@", replacement)
        else:
            rendered = rendered.replace(f"@@MATHI{idx}@@", f"\\({formula}\\)")
    return rendered


def hard_break_header(text: str) -> str:
    """Сохраняет построчное оформление шапки отчёта (до первого ---)."""
    lines = text.splitlines()
    result = []
    for line in lines:
        if line.strip() == "---":
            result.extend(lines[len(result):])
            break
        result.append(line.rstrip() + "  " if line.strip() else line)
    return "\n".join(result)


def figures_html(report_dir: Path, figures) -> str:
    if not figures:
        return ""
    parts = ['<section class="appendix"><h2>Приложение. Иллюстрации</h2>']
    for number, (filename, caption) in enumerate(figures, start=1):
        image = report_dir / "figures" / filename
        if not image.exists():
            print(f"  ! нет файла {image}")
            continue
        parts.append(
            "<figure>"
            f'<img src="figures/{html.escape(filename)}" alt="{html.escape(caption)}">'
            f"<figcaption>Рис. {number}. {html.escape(caption)}</figcaption>"
            "</figure>"
        )
    parts.append("</section>")
    return "\n".join(parts)


def build_html(report: dict) -> Path:
    report_dir = BASE / report["dir"]
    source = report_dir / "REPORT.md"
    text = source.read_text(encoding="utf-8")

    protected, formulas = protect_math(text)
    protected = hard_break_header(protected)
    body = markdown.markdown(
        protected,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    body = restore_math(body, formulas)
    body += "\n" + figures_html(report_dir, report["figures"])

    document = HTML_TEMPLATE.format(
        title=html.escape(report["title"]),
        mathjax=Path(os.path.relpath(MATHJAX, report_dir)).as_posix(),
        css=CSS,
        body=body,
    )
    html_path = report_dir / "REPORT.html"
    html_path.write_text(document, encoding="utf-8")
    return html_path


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    raise SystemExit("Не найден Chrome/Edge для печати PDF")


def print_pdf(browser: str, html_path: Path, pdf_path: Path) -> None:
    command = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=20000",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if result.returncode != 0 or not pdf_path.exists():
        sys.stderr.write(result.stdout + "\n" + result.stderr + "\n")
        raise SystemExit(f"Не удалось собрать {pdf_path.name}")


def main() -> None:
    if not MATHJAX.exists():
        raise SystemExit(
            "Нет _pdf_build/tex-svg.js. Скачайте MathJax:\n"
            "  https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"
        )
    browser = find_browser()
    for report in REPORTS:
        report_dir = BASE / report["dir"]
        pdf_path = report_dir / "REPORT.pdf"
        print(f"Сборка {pdf_path.relative_to(BASE)} ...")
        html_path = build_html(report)
        print_pdf(browser, html_path, pdf_path)
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        print(f"  готово: {size_mb:.2f} МБ")


if __name__ == "__main__":
    main()
