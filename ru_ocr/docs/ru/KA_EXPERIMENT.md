# KA OCR: обучение `PP-OCRv6_small_rec` (грузинский + английский)

Краткий отчёт по сбору датасета, обучению и валидации модели распознавания строк `PP-OCRv6_small_rec` для грузинского (мхедрули) и английского языков.

## 1. Конфигурация и словарь

- **Конфиг:** [`ru_ocr/configs/ka_PP-OCRv6_small_rec.yml`](../../configs/ka_PP-OCRv6_small_rec.yml)
- **Словарь:** [`ru_ocr/dict/ka_dict.txt`](../../dict/ka_dict.txt) — 133 символа + пробел (33 буквы мхедрули, латиница верхний/нижний регистр, цифры, 38 знаков препинания и валют, включая `₾` и `€`; мтаврули `U+1C90–U+1CB0` нормализуется в мхедрули `U+10D0–U+10F0`).
- **Архитектура:** `PPLCNetV4 small` (`train_seq_len: -1`) + `MultiHead` (`CTCHead` с `lightsvtr` + `NRTRHead`), `max_text_length: 250`, `max_w: 2400`.
- **Инициализация:** веса бэкбона и neck из `vladislavershov/ru-ocr-checkpoints-ft5` (`best_accuracy.pdparams`); классификационные головы инициализированы заново под `ka_dict.txt`.
- **Обучение:** 5 эпох (`~360k` шагов), `Adam`, `Cosine` LR от `0.0005` до `0`, `warmup_epoch: 1`, `fp16` AMP, `sorted_batch_ratio: 0.8`, `batch_size_per_card: 32` на 2× NVIDIA T4 (Kaggle, ноутбук [`ru_ocr/kaggle/ka_train_2xT4.ipynb`](../../kaggle/ka_train_2xT4.ipynb)).

## 2. Датасет

Всего в `all_train_w_h.txt` — **3 318 751** строка (**55.6% real / 44.4% synth**, доля Augraphy-деградаций ~25%).

| Источник | Строк | Деградации (Augraphy) | Kaggle-датасет |
|---|---:|---:|---|
| Real batch 1 + batch 2 (1 798 PDF, ~89.6k стр.) | `1 846 637` | `~357k` (~19.3%) | `ka-ocr-real-batch1-tar`, `ka-ocr-real-b2-clean-tar`, `ka-ocr-real-b2-deg-tar` |
| Synth `part1` (clean, `doc-generator`) | `496 505` | `0` | `ka-ocr-synth-part1-tar` |
| Synth `part2` (clean, `doc-generator`) | `485 074` | `0` | `ka-ocr-synth-part2-tar` |
| Synth `part3` (Augraphy, с `₾` = 7 895 и `€` = 14 590) | `490 535` | `490 535` (100%) | `ka-ocr-synth-part3-tar` |
| **Итого train (`all_train_w_h.txt`)** | **`3 318 751`** | **`~848k` (~25.5%)** | `ka-ocr-labels` |
| **Полный val (`all_val_w_h.txt`)** | **`37 685`** | ~19% | `ka-ocr-labels` + `ka-ocr-real-*` |
| **Быстрый val (`all_val5k_w_h.txt`)** | **`5 000`** | ~19% | `ka-ocr-val5k-tar` |

Ключевые улучшения качества данных по сравнению с сырым извлечением:
- Склейка фрагментированных текстовых объектов born-digital PDF в целые визуальные строки (`ocr_markup/backend/pdf_extract.py`, коммит `15c0a15`).
- Полное удаление `lat_only` и смешанных `AcadNusx/LitNusx` строк из реального корпуса (исключена утечка старой латинской кодировки грузинского).
- Фикс генерации валют (`₾`, `€`) и кастомных знаков в `doc-generator/docgen/balance/punctuation.py` (коммит `01c699d`).

## 3. Результаты валидации (`best_accuracy`, 5/5 эпох)

Оценка выполнена на экспортированной inference-модели (`PaddleX create_model`, `paddle gpu:0`, `batch_size=32`, сортировка по `w/h`) через [`ru_ocr/kaggle/ka_export_eval.ipynb`](../../kaggle/ka_export_eval.ipynb). Валидация — **сырая разметка текстового слоя реальных PDF** (без VLM-чистки).

| Выборка | Строк | Exact Acc | Exact (`rstrip`) | NED (≈ 1 − CER) | Ошибок | Скорость (T4) |
|---|---:|---:|---:|---:|---:|---:|
| `all_val5k_w_h.txt` | `5 000` | `95.18%` | **`95.40%`** | `0.99370` | `241` | `197.1 строк/с` (`25.4 с`) |
| **`all_val_w_h.txt` (полный)** | **`37 685`** | **`94.79%`** | **`95.04%`** | **`0.99061`** | `1 962` | `184.3 строк/с` (`204.5 с`) |

### Разбивка по длине строки на полном `all_val` (37 685 строк)

| Длина метки | Строк | Exact Acc | NED |
|---|---:|---:|---:|
| `0–15` симв. | `8 188` | `97.25%` | `0.98863` |
| `16–40` симв. | `3 852` | `95.33%` | `0.99277` |
| `41–60` симв. | `9 646` | `94.79%` | `0.99739` |
| `61+` симв. | `15 999` | `93.41%` | `0.98702` |

### Экспорт и паритет бэкендов

- Чекпоинт: `vladislavershov/ka-ocr-checkpoints` (`best_accuracy.pdparams`, `28.2 МБ`).
- Inference-модель: `model/inference` (`inference.pdiparams`, `12.08 МБ`) + `model/onnx` (конвертация через `paddlex --paddle2onnx` в Python 3.12).
- Проверка паритета: `paddle gpu:0` == `onnxruntime cpu` == `openvino cpu` — 10/10 совпадение.
- Рекомендация для инференса: делать `.rstrip()` на предсказаниях (+0.22–0.25 п.п. к exact match за счёт редких хвостовых пробелов при батч-паддинге).
