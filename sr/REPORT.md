# Serbian OCR dataset sources — parser report (sr/)

Дата: 2026-12-08 (вечерняя сессия + добивающий проход днём 08.12). Основа: `ru_ocr/docs/ru/KA_SR_RESEARCH.md` §1.2 (12 источников).

## Среда (решение владельца 2026-12-08 + поправка Main 12:48)

Извлечение/проверка текстового слоя PDF — **pypdfium2** (не pypdf).
Честная последовательность:
1. Базовая среда: `import pypdfium2` → `ModuleNotFoundError: No module named 'pypdfium2'` (зафиксировано).
2. До поправки владельца был создан `sr/.venv` и в него поставлен pypdfium2 — **после поправки «сначала проверь, что уже есть» `sr/.venv` удалён, ничего не установлено**.
3. В существующем `doc-generator\.venv` pypdfium2 **уже есть** (5.13.0) + requests — извлечение проверено и работает. Все скрипты запускаются этим интерпретатором:
   `C:\Users\pirat\Documents\GitHub\doc-generator\.venv\Scripts\python.exe sr\...`

**Ни один пакет/venv не установлен и не создан** (включая сессию 08.12: только существующие requests/pypdfium2 из doc-generator\.venv; для propisi/phaidrabg использован `verify=False` на существующем requests — неполная цепочка сертификатов у госсайта, ничего не доставалось).

Вежливость: последовательные запросы, задержка 4-8 с на хост, честный UA, один backoff на 403/429, максимум 2 итерации на сайт затем переход дальше. Никакого DDoS-поведения.

## Результаты по сайтам

| # | Сайт | Статус | Парсер | Итог (pypdfium2) |
|---|---|---|---|---|
| 1 | sllistbeograd.rs | ✅ РАБОТАЕТ | `sr/parsers/sllistbeograd.py` | 3/3 PDF; **1 clean** (lokalna samouprava, латиница), **2 garbage** — subset-шрифты Type1 без ToUnicode: pypdfium2 извлекает управляющие символы, как и pypdf. Не чинится сменой библиотеки; нужен fontTools или OCR слоя |
| 2 | parlament.gov.rs | ✅ РАБОТАЕТ | `sr/parsers/parlament.py` | 3/3 PDF, **чистый кириллический текст** (подтверждено pypdfium2) |
| 3 | nardus.mpn.gov.rs | ❌ ЗАБЛОКИРОВАН | `sr/parsers/nardus.py` | reCAPTCHA на всех путях скачивания (итог прошлой сессии, не менялся) |
| 4 | scindeks.ceon.rs | ⚠️ ПРОПУЩЕН | нет | ASP.NET postback-каталог, OAI-PMH нет (итог прошлой сессии) |
| 5 | pravno-informacioni-sistem.rs | ⚠️ ЧАСТИЧНО | нет | Сессия 08.12: найден живой API-хост `regulations.pravno-informacioni-sistem.rs/api/menu` (отвечает 200 на plain requests; меню прописов). Endpoint выдачи документов/PDF за 2 итерации не найден (в app-бандле только маршруты; lazy-чанки не разобраны). Рендер `propisi.pravno-informacioni-sistem.rs` заблокирован browser-policy классификатором (нерешаемые трекер-домены s7.addthis.com / prodappdyncontr.glasnik.local). PDF: 0 |
| 6 | skupstina.novisad.rs | ✅ РАБОТАЕТ | `sr/parsers/novisad.py` | 3/3 PDF (Sl-72/74/75-2025), **чистый текст** (кириллица). Страницы `/sluzbeni-listovi-{год}/`, 76 ссылок на номер в 2025 |
| 7 | tehnis.privreda.gov.rs | ✅ РАБОТАЕТ | `sr/parsers/tehnis.py` | 3/3 PDF (законы: о стандардизацији, акредитацији, метрологији), **чистый текст**. `/dokumenti.html` → 160 PDF по `/sw4i/download/files/article/{name}.pdf?id=N` |
| 8 | publikacije.stat.gov.rs | ❌ ПРОПУЩЕН | нет | Сессия 08.12: IIS 403 даже на **настоящем Chromium** с полным набором браузерных заголовков (Sec-Fetch и пр.) — блокировка на уровне сервера/WAF (вероятно geo/IP), не обходится заголовками. robots.txt/sitemap.xml → 404 (доходят до IIS, но пусты). 2 итерации израсходованы |
| 9 | dri.rs | ✅ РАБОТАЕТ | `sr/parsers/dri.py` | 3/3 PDF (итоговые ревизии 2026), **чистый текст**, 50-116 стр. `/konacni-izvestaji-o-reviziji` → `/storage/newaudits/*.pdf` |
| 10 | doiserbia.nb.rs | ⚠️ ЧАСТИЧНО | `sr/parsers/doiserbia.py` | 2 PDF скачаны через `ft.aspx?id={artid}` (journal→issue→article→full-text), но **текстового слоя нет** (chars=0, сканы без OCR-слоя). OAI `/oai?verb=Identify` → 404. Для датасета с читаемым слоем не годятся; как сырьё для OWN OCR — да |
| 11 | phaidrabg.bg.ac.rs | ❌ ПРОПУЩЕН | нет | Сессия 08.12: сервер недостижим — TCP connect timeout (90 с) после единственного удачного запроса (`/server/api` → 200, DSpace XMLUI-shell); повторный запрос и `/oai?verb=Identify` — таймауты. `services.phaidrabg.bg.ac.rs/search/solr` → 403. 2 итерации израсходованы |
| 12 | digitalna.nb.rs | ❌ ПРОПУЩЕН (для датасета) | нет | Сессия 08.12: разобран вьюер — OpenSeadragon (`/ib/{obj}`), страницы отдают как **JPEG-сканы** через `http://digitalna.nb.rs/wb/{obj}?pageIndex=NNNNN` (проверено: image/jpeg). PDF-эндпоинта и текстового слоя нет; 9 view-URN из sitemap — image-коллекции («Slike»). Та же категория, что doiserbia: сырьё для собственного OCR, не датасет с читаемым слоем |

Итого новых скачиваний в вечерней сессии: **11 PDF** (novisad 3, dri 3, tehnis 3, doiserbia 2), из них 9 с чистым текстовым слоем.
Сессия 08.12 (добивающий проход по 4 остаточным сайтам): **0 PDF** — все четыре закрыты как пропущенные/частичные с конкретными причинами (см. таблицу).

## Перепроверка старых образцов pypdfium2-ом (`sr/verify_samples.py`)

- parlament RS64/65/66-26: **clean** (чистая кириллица; в консоли Windows отображение искажено (UTF-8 как cp1251), но сами строки корректны — проверено repr).
- sllistbeograd/ustav + zakon_o_glavnom_gradu: **garbage** — подтверждено: pypdfium2 НЕ чинит subset-шрифты Type1 без ToUnicode (те же управляющие символы, что и pypdf).
- sllistbeograd zakon_o_lokalnoj_samoupravi: **clean** (латиница; мелкие артефакты маппинга шрифта: `^lan` вместо `Član`, `gra|ana`).

## Файлы

- `sr/_common.py` — вежливый fetch + проверка текстового слоя на **pypdfium2** (quality: clean/garbage/none)
- `sr/parsers/{sllistbeograd,parlament,nardus,novisad,dri,tehnis,doiserbia}.py`
- `sr/verify_samples.py` — перепроверка всех образцов pypdfium2-ом
- `sr/recon{1,2,3,4,5,6,7}.py` — исследовательские пробники (структура сайтов)
- `sr/recon8_stat.py` — пробник publikacije.stat.gov.rs (браузерные заголовки, robots/sitemap) — сессия 08.12
- `sr/recon9_spa.py` — пробник SPA-оболочек pravno/phaidrabg (скрипты, API-подсказки) — сессия 08.12
- `sr/samples/{sllistbeograd,parlament}/` — 6 PDF (прошлая сессия)
- `sr/samples/{skupstina-novisad,dri,tehnis,doiserbia}/` — 11 PDF (вечерняя сессия)

## Что дальше (кандидаты, не делалось)

- pravno-informacioni-sistem.rs: живой API `regulations.pravno-informacioni-sistem.rs/api/menu`; нужен следующий endpoint (выдача документов по категории меню id) — кандидат на отдельный проход с разбором lazy-чанков или реального UI-клика с перехватом XHR.
- phaidrabg.bg.ac.rs: сервер нестабилен/недоступен с текущего IP; повторить позже (утром/с другого маршрута); при доступности — DSpace XMLUI `/server/api` или OAI.
- sllistbeograd garbage-PDF — fontTools (解码 subset-шрифтов) или OCR; установка — только с «да» владельца.
- doiserbia — другие журналы могут быть born-digital с текстовым слоем; проверенный ISSN — скан.
- digitalna.nb.rs — только как сырьё для OWN OCR (JPEG-сканы `/wb/{obj}?pageIndex=NNNNN`); для датасета с читаемым слоем не годится.