#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для автоматической упаковки 3-х лабораторных работ в отдельные ZIP-архивы.
Исключает мусорные файлы (__pycache__, .git и т.д.).
"""
import os
import zipfile

# Конфигурация архивов
LABS = [
    {
        "name": "ЛР1_Кокотов_Б24-527",
        "script": "lr1_production.py",
        "readme": "README_ЛР1.md",
        "out_dir": "lr1_out"
    },
    {
        "name": "ЛР2_Кокотов_Б24-527",
        "script": "lr2_transport.py",
        "readme": "README_ЛР2.md",
        "out_dir": "lr2_out"
    },
    {
        "name": "ЛР3_Кокотов_Б24-527",
        "script": "lr3_timetable.py",
        "readme": "README_ЛР3.md",
        "out_dir": "lr3_out"
    }
]

COMMON_FILES = ["requirements.txt"]
EXCLUDE_DIRS = {"__pycache__", ".git", "_pdf_build", ".idea", "venv"}
EXCLUDE_EXTS = {".pyc", ".log", ".DS_Store"}

def pack_lab(lab_config):
    zip_name = f"{lab_config['name']}.zip"
    print(f"📦 Упаковка: {zip_name} ...")
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # 1. Добавляем общие файлы
        for file in COMMON_FILES:
            if os.path.exists(file):
                zipf.write(file, file)
        
        # 2. Добавляем README
        readme_file = lab_config["readme"]
        if os.path.exists(readme_file):
            zipf.write(readme_file, "README.md")
        else:
            print(f"  ⚠️ Внимание: файл {readme_file} не найден!")

        # 3. Добавляем скрипт
        script_file = lab_config["script"]
        if os.path.exists(script_file):
            zipf.write(script_file, script_file)
        else:
            print(f"  ⚠️ Внимание: скрипт {script_file} не найден!")

        # 4. Добавляем папку с результатами (рекурсивно, исключая мусор)
        out_dir = lab_config["out_dir"]
        if os.path.exists(out_dir):
            for root, dirs, files in os.walk(out_dir):
                # Исключаем ненужные директории
                dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
                
                for file in files:
                    if any(file.endswith(ext) for ext in EXCLUDE_EXTS):
                        continue
                    
                    file_path = os.path.join(root, file)
                    # Архивируем с сохранением структуры папок
                    arcname = os.path.relpath(file_path, start=".")
                    zipf.write(file_path, arcname)
        else:
            print(f"  ⚠️ Внимание: папка {out_dir} не найдена! Запустите скрипт перед упаковкой.")
            
    print(f"  ✅ Готово: {zip_name} ({os.path.getsize(zip_name) / 1024:.1f} КБ)")

if __name__ == "__main__":
    print("🚀 Начало упаковки лабораторных работ...\n")
    for lab in LABS:
        pack_lab(lab)
    print("\n🎉 Все архивы успешно созданы в текущей папке!")