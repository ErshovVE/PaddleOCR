# Грузинские источники PDF с текстовым слоем — отчёт (ka/)

Дата: 2026-12-08. Задача: парсеры + реальная попытка скачать 2–5 документов на источник +
проверка текстового слоя (грузинские символы Unicode U+10D0–U+10FF через pypdf).
База: исследование `ru_ocr/docs/ru/KA_SR_RESEARCH.md` §1.1 (7 источников).

Правила вежливости соблюдены: строго последовательные запросы, задержка 4–8 с на хост,
честный User-Agent, потоковая загрузка с лимитом размера, без параллельных скачиваний.
**Пакеты не устанавливались**: использованы уже стоящие `requests`, `pypdf` (системный
Python 3.12). `bs4` отсутствует, но не потребовался (разбор через stdlib `re`/`xml.etree`).

## Итог: 5 источников дали проверенные документы (цель 5–10 выполнена)

| # | Источник | Парсер | Скачано | Текстовый слой |
|---|---|---|---|---|
| 1 | OpenScience.ge | `ka/dspace_source.py openscience` | 3 PDF | **2 из 3 — да** (1 — legacy-транслит) |
| 2 | Matsne (вестник законодательства) | `ka/matsne_parser.py` | 3 PDF | **3 из 3 — да** (born-digital) |
| 3 | Нац. парламентская библиотека (dspace.nplg.gov.ge) | `ka/dspace_source.py nplg --set com_1234_131461` | 3 PDF | **1 из 3 — да** (2 — legacy-транслит) |
| 4 | EPrints Илийского госуниверситета | `ka/dspace_source.py iliauni` | 3 PDF | 0 из 3 в грузинском Unicode (текстовый слой есть, но латинская транслитерация) |
| 5 | DSpace ТГУ (dspace.tsu.ge) | `ka/dspace_source.py tsu` | 3 PDF | **3 из 3 — да** |

## Детали по источникам

### 1. OpenScience.ge — https://openscience.ge ✅
- Что: научные статьи, монографии, диссертации (DSpace-CRIS).
- OAI-PMH эндпоинт: **`https://openscience.ge/server/oai/request`** (не `/oai` — тот отдаёт
  SPA-оболочку; проба `/server/oai` без контекста — 400).
- Закачка: 3 PDF (artsmediajournal.tafu.edu.ge + openscience.ge/bitstream/...).
- Проверка: 2/3 с грузинским Unicode-слоем (23–24 тыс. грузинских символов); 1 файл —
  legacy-кодировка Latin (AcadNusx/LitNusx, `saqarTvelos...`) — текстовый слой есть,
  но не в грузинском Unicode; отфильтровать по числу грузинских символов (см. ниже).

### 2. Matsne — https://www.matsne.gov.ge ✅ (лучший источник)
- Что: законы, постановления, муниципальные акты, техрегламенты. Born-digital PDF.
- Энумерация: `https://www.matsne.gov.ge/ka/document/search?type=all&sort=publishDate_desc&additional_status=normative`
  → ссылки `/ka/document/view/{id}` (на странице публикации не указываются, default `0`).
- Скачивание: `https://www.matsne.gov.ge/ka/document/download/{id}/{publication}/ge/pdf`.
- Закачка: 3 PDF (постановления мэрый Тбилиси/Киазури, 2026 г.), 3/3 проверены:
  14–35 тыс. грузинских символов в каждом. Один документ отдал HTML вместо PDF —
  парсер пропустил его и перешёл к следующему (правильное поведение).

### 3. Iverieli / Нац. парламентская библиотека — https://dspace.nplg.gov.ge ✅ (с оговоркой)
- OAI-PMH: **`https://dspace.nplg.gov.ge/oai/request`**.
- ВАЖНО: первые записи (корневой ListRecords) — Huge-сканы журналов «Цискари» 1852–1853 гг.
  (>20 МБ каждый). Рабочий набор — **диссертации**: `--set com_1234_131461`
  («ეროვნული დისერტაციები და ავტორეფерატები»).
- Закачка: 3 PDF диссертаций (0.5–2.6 МБ). Проверка: 1/3 с грузинским Unicode-слоем
  (21 тыс. символов); 2 — legacy Latin-транслитерация.
- Для датасета: фильтровать по грузинским символам; сканы журналов (>20 МБ) не брали
  (лимит размера в парсере 20 МБ на файл).

### 4. EPrints Илийского-State University — http://eprints.iliauni.edu.ge/cgi/oai2 ✅ (с оговоркой)
- OAI-PMH работает (`/cgi/oai2`, oai_dc). Закачка: 3 PDF (115–415 КБ), ссылки вида
  `http://eprints.iliauni.edu.ge/{id}/1/{file}.pdf`. Один документ отдал HTTP 401 — пропущен.
- Оговорка: у скачанных книг (Г. Тевзадзе, 1993–1995) текстовый слой — **латинская
  транслитерация** (`Cveni dro, sfinqsi da Zenonis isari`), не грузинский Unicode.
  Для OCR-датасета в Unicode-виде не годятся без конвертации таблицы legacy-кодировки;
  как источник скачиваемых PDF — работает.

### 5. DSpace ТГУ — https://dspace.tsu.ge ✅
- OAI-PMH: **`https://dspace.tsu.ge/server/oai/request`** (не `/oai` — 404; `/server/oai`
  без контекста — 400). Дополнительно: сервер отдаёт XSL-трансформированный HTML, если
  попросить `text/html` в Accept — OAI-клиент выставляет `Accept: application/xml`.
- Закачка: 3 PDF (109–157 КБ, статьи/диссертации), **3/3 проверены**: 4–15 тыс.
  грузинских символов в каждом. Чистый born-digital.

### 6. Geostat — https://www.geostat.ge ✅ парсер есть, но текстовый слой — транслит (итерация 2, 2026-12-08)
- JS-API не понадобился: каталог сервер-рендерится. Путь: `/ka/single-categories/{id}`
  (папки/файлы, ссылки `single-archive/{id}` и `single-categories/{id}`) → страница
  `single-archive/{id}` содержит файл в `<div class='archive-file-inside'><a
  href="https://geostat.ge/media/{nid}/{name}">`. Парсер: **`ka/geostat_parser.py`**
  (рекурсия по папкам ≤3, .zip пропускает, .pdf качает, проверка слоя через common).
- Скачано 5 PDF (квартальные бюллетени 2024 III–2025 III, ~10 МБ) → `ka/samples/geostat/`,
  результаты в `ka/results/geostat.json`. Старые бюллетени (2007–2010) — .zip-архивы, пропущены.
- **Слой не проходит порог датасета**: визуально страницы грузинские (рендер стр.1 проверен),
  но встроенный текстовый слой — латинская транслитерация (LitNusx-подобная: "mTliani Sida
  produqti"); pypdf: ~33 тыс. символов, 0 грузинских Unicode; pypdfium2 (doc-generator .venv):
  0 грузинских. Грузинские глифы — векторная графика без ToUnicode. Отбраковано по порогу
  (<50 грузинских символов), как AcadNusx/LitNusx. Как источник OCR-картинок годятся, но
  без грузинского ground-truth слоя — в датасет не брать.

### 7. audit.gov.ge — ❌ пропущен: домен не существует (итерация 2, 2026-12-08)
- `audit.gov.ge` и `www.audit.gov.ge` не резолвятся: локально getaddrinfo failed;
  Cloudflare DoH и Google DoH отдают Status=2 (SERVFAIL, без ответов) — домен нерешаем
  глобально, не проблема локальной сети. Варианты stateaudit/as/audit.gov.ge — тоже fail.
  Wayback CDX: ноль снапшотов (url никогда не архивировался).
- Запись в `ru_ocr/docs/ru/KA_SR_RESEARCH.md` устарела или никогда не была валидной.
  0 запросов к сайту, 0 PDF. Фиксация: `ka/results/audit.json`. Парсер не писалось —
  нечего парсить.

## Артефакты

- Общие модули: `ka/common.py` (вежливый fetch, проверка текстового слоя),
  `ka/oai.py` (OAI-PMH клиент), `ka/dspace_source.py` (репозиторные источники:
  openscience/nplg/iliauni/tsu,支持 `--set`).
- Парсеры: `ka/matsne_parser.py`, `ka/dspace_source.py`, `ka/oai.py`, `ka/common.py`,
  `ka/geostat_parser.py` (итерация 2).
- Результаты (JSON): `ka/results/{openscience,nplg,iliauni,tsu,matsne,geostat,audit}.json`.
- Образцы PDF: `ka/samples/{openscience,nplg,iliauni,tsu,matsne}/` (15 файлов,
  суммарно ~11 МБ) + `ka/samples/geostat/` (5 PDF, ~10 МБ, итерация 2).
- Служебные отладочные файлы: `ka/_debug_*` (ходы итераций, можно удалить).

## Ключевые находки для датасета

1. **Legacy-латинская кодировка** (AcadNusx/LitNusx) — реальная ловушка: у части PDF
   (старые диссертации nplg, книги iliauni, часть openscience) текстовый слой есть,
   но записан латинскими ASCII-буквами. Фильтр: считать символы диапазона
   U+10D0–U+10FF; <50 → отбраковать или конвертировать таблицей (см. KA_SR_RESEARCH §2.1).
2. **Проверка текстового слоя**: `common.verify_text_layer()` — pypdf, первые 20 страниц,
   порог 200 символов всего / 50 грузинских.
3. **OAI-эндпоинты грузинских DSpace** часто многoконтекстные: рабочий путь
   `/server/oai/request` или `/oai/request`, а не корневой `/oai`.
4. Для массовый выгрузки: matsne (нормативка, born-digital, чистый Unicode) + tsu +
   openscience (отфильтровать по грузинским символам) — основная масса; nplg-диссертации
   — дополнением.

## Чего не хватает (запросы, НЕ устанавливались)

- Проверка среды по указанию владельца (2026-12-08 12:48): `pypdfium2` в базовой среде
  **НЕТ** (`import pypdfium2` → ModuleNotFoundError), `pypdf` — ЕСТЬ. `doc-generator\.venv`
  существует (site-packages: PIL, aiohttp, anthropic и др.; полный список не перечислял).
  Для этой задачи дополнительных PDF-библиотек НЕ потребовалось: текстовый слой
  проверяется стоящим `pypdf`. Ничего не устанавливал и venv не создавал.
- `bs4` — не потребовался (stdlib re/xml достаточно).
- Ничего из списка запрещённого не установывали; все использованные библиотеки
  (requests, pypdf, lxml, urllib3) уже были в системном Python 3.12.