# DwgSketch

Плагин AutoCAD 2021 + локальный движок на Python: превращает растр в чертеже (фото или рендер здания, вида) в чёрно-белый линейный рисунок «от руки» — гравюра или архитектурный скетч. Результат — обычные полилинии в DWG для оформления альбомов и презентаций. Всё работает локально и бесплатно.

## Возможности
- Одна команда `DWGSKETCH`: выбрали растр, стиль — получили блок поверх растра (положение, поворот, масштаб и клип учитываются).
- Стили: **Гравюра** (плотная, перекрёстная штриховка), **Скетч** (легче), **Контур** (почти без тона).
- Распознавание сцены (OneFormer + Depth Anything V2 Small): небо пустое, зелень — «каракули», земля и вода — горизонтальные штрихи, дальний план светлее.
- Перспектива: прямые выпрямляются, штриховка фасадов идёт к точкам схода.
- Слои `SKETCH_CONTOUR`, `SKETCH_DETAIL`, `SKETCH_HATCH_1…N`, `SKETCH_VEG` с весами линий по слоям.

## Установка (Windows, AutoCAD 2021)
1. Нужен Python 3.11+ (python.org). Видеокарта NVIDIA — желательна (CUDA), без неё работает на CPU медленнее.
2. Распакуйте архив, закройте AutoCAD и выполните:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -NoBuild
   ```
   Скрипт создаст окружение движка (`engine\.venv`, PyTorch ~3 ГБ), скачает модели (~0,9 ГБ в `%LOCALAPPDATA%\DwgSketch\models`), положит плагин в `%APPDATA%\Autodesk\ApplicationPlugins` и создаст `%APPDATA%\DwgSketch\settings.json`.
3. В AutoCAD: `IMAGEATTACH` → `DWGSKETCH`.

Из исходников: `scripts\install.ps1` (соберёт плагин сам).

## Настройки (`%APPDATA%\DwgSketch\settings.json`)
| Ключ | Значения |
|---|---|
| `style` | `engrave` / `sketch` / `outline` — стиль по умолчанию |
| `density` | `light` / `normal` / `dense` — плотность штриховки |
| `detail` | `1`…`7` — детализация (5 — очень детально, 6–7 — максимум: десятки секунд, DWG до ~600 тыс. вершин) |
| `pythonPath`, `enginePath` | путь к Python движка и папке `engine` |

Устройство: переменная окружения `DWGSKETCH_DEVICE=cpu|cuda` (по умолчанию авто).

## Ограничения v1
Только `RasterImage` (IMAGEATTACH); растр в плоскости XY; результат — не редактируемая геометрия, а линии. Тесты и сценарии ручной проверки — `docs/manual-tests.md`, модели и лицензии — `docs/models.md`.

## Разработка
`engine/` — Python (`pytest`, `ruff`), `src/DwgSketch.Core` — C# без AutoCAD (xUnit), `src/DwgSketch.Acad` — адаптер. Сборка: `scripts\build-bundle.ps1`. Спецификация — `SPEC.md`. Лицензия MIT; лицензии весов моделей — в `docs/models.md`.
