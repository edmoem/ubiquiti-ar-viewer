# Ubiquiti AR Viewer

AR-приложение, которое накладывает 3D-модели сетевого оборудования Ubiquiti поверх видео с вебкамеры. Управление жестами через MediaPipe. Написано на чистом Python с Panda3D для GPU-рендера.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey)

## Возможности

- **84 3D-модели** автоматически парсятся со [store.ui.com](https://store.ui.com) (точки доступа, свичи, гейтвеи, камеры, Access)
- **Захват щипком** — модель «прилипает» к точке между большим и указательным, сохраняет offset при захвате для естественного ощущения «в руке»
- **AR-каталог** открывается жестом ✌️ peace — навигация указательным пальцем, выбор щипком
- **Нулевая калибровка** — используется MediaPipe `world_landmarks` (метры) + универсальная оценка focal length (`fx ≈ image_width`), работает на любой вебкамере без настройки
- **GPU-рендер** через Panda3D (Metal на macOS, OpenGL на Linux) — 160K+ полигонов на 60 FPS

## Архитектура

### Pipeline

```
Вебкамера (OpenCV)
    │
    ├── фоновая текстура (DisplayRegion, sort=-10)
    │
    ▼
MediaPipe HandLandmarker (LIVE_STREAM, async callback)
    │
    ├── landmark (2D + Z) → жесты в screen-space
    └── world_landmarks (3D в метрах) → вращение + оценка глубины
    │
    ▼
Gesture state machine (гистерезис + EMA)
    │
    ▼
Сцена Panda3D (pivot модели)
    │
    ├── камера с FOV вебкамеры (60° горизонтально)
    └── позиция модели через pinhole-проекцию
```

### Ключевые инженерные решения

**1. Универсальная калибровка без участия пользователя**

MediaPipe `hand_world_landmarks` возвращает 3D-координаты в метрах относительно центра ладони. Это убирает необходимость хардкодить размер руки. В паре с pinhole-оценкой `fx = image_width` (корректно для 55–70° бытовых вебкамер) получаем метрическое 3D-позиционирование на любом железе:

```python
palm_m  = norm(wlm[0] - wlm[9])              # размер ладони в метрах
palm_px = norm((lm[0] - lm[9]) * [W, H])     # размер ладони в пикселях
depth   = palm_m * fx / palm_px              # глубина в метрах

world_x = (px - cx) / fx * depth
world_y = depth
world_z = -(py - cy) / fy * depth
```

**2. Композиция 3D и видео с корректным depth-тестом**

Вместо наложения 3D-рендера на 2D-кадр в OpenCV (что ломает глубину и освещение), кадр камеры рендерится как **текстурированная карточка за 3D-сценой** через отдельный Panda3D `DisplayRegion` с sort-порядком `-10`. Основной DisplayRegion имеет `setClearColorActive(False)`, поэтому фон просвечивает. Z-buffer работает корректно, можно применять post-processing к 3D-объектам.

**3. GLB с Draco-компрессией и WebP-текстурами**

Модели Ubiquiti используют два расширения glTF, которые не поддерживаются `panda3d-gltf`:
- `KHR_draco_mesh_compression` — сжатие геометрии от Google
- `EXT_texture_webp` — текстуры в WebP

Пайплайн `convert_models.py`:
1. Парсит GLB-заголовок вручную (12-byte префикс + JSON chunk + BIN chunk)
2. Распаковывает геометрию через `DracoPy` (positions, normals, UV)
3. Извлекает WebP из binary buffer, конвертирует в PNG через `Pillow`
4. Собирает Panda3D `Geom` с форматом `V3n3t2` (position + normal + UV)
5. Встраивает текстуру в BAM через `PNMImage` → `Texture.load()` (не как ссылку на файл)

**4. Распознавание жестов с гистерезисом**

Простые пороги вызывают мерцание на границе. Реализован гистерезис:
- Щипок срабатывает при `distance < 0.045`
- Отпускается при `distance > 0.075`

Grab offset (`model_pos - grip_pos`) запоминается в момент захвата — модель не телепортируется к точке щипка, а продолжает движение с текущей позиции. При отпускании EMA-фильтры сбрасываются, чтобы при следующем захвате не было интерполяционных артефактов.

**5. Вращение — 2D работает лучше 3D**

Z-координаты MediaPipe наименее надёжны (они предсказаны, а не измерены). Эксперименты с 3D palm coordinate frame (кросс-произведения векторов wrist→index-MCP и wrist→pinky-MCP) дали дёрганый результат. Перешёл на подход из production-проектов:
- **Roll (twist кисти)**: 2D `atan2(pinky_mcp.y - index_mcp.y, pinky_mcp.x - index_mcp.x)`
- **Pitch**: из `world_landmarks` с `np.clip` против сингулярностей

В комбинации с dead zone (игнор изменений < 0.8°) и дельта-подходом (не абсолютные углы) получается стабильное вращение.

## Установка

```bash
git clone https://github.com/edmoem/ubiquiti-ar-viewer.git
cd ubiquiti-ar-viewer

python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Протестировано на macOS (Apple Silicon, OpenGL 2.1 через Metal) и Linux (нативный OpenGL). Windows должен работать, но не проверял.

## Запуск

```bash
# 1. Парсинг 3D-моделей со store.ui.com (~1–2 мин, ~250MB)
python scrape_ubiquiti.py

# 2. Конвертация GLB (Draco/WebP) → BAM со встроенными текстурами (~2–3 мин)
python convert_models.py

# 3. Запуск AR viewer
python hand_viewer.py
```

MediaPipe hand model (~8MB) скачается автоматически при первом запуске.

## Управление

### Жесты

| Жест | Действие |
|------|----------|
| 🤏 Щипок (большой + указательный) | Захват / перемещение модели |
| ✌️ Peace (указательный + средний, 0.5с) | Открыть / закрыть меню |
| ☝️ Указательный | Навигация по списку меню |
| 🤏 Щипок в меню | Выбрать модель |

### Клавиатура

| Клавиша | Действие |
|---------|----------|
| `V` | Режимы визуализации (AR+скелет / AR чистый / камера+скелет) |
| `R` | Сброс позы модели |
| `M` | Меню |
| `↑` `↓` | Навигация |
| `Enter` | Выбор |
| `← →` | Быстрая смена модели |
| `ESC` | Выход |

## Структура проекта

```
ubiquiti-ar-viewer/
├── hand_viewer.py        # Основное приложение (Panda3D + MediaPipe)
├── scrape_ubiquiti.py    # Парсер: каталог → GLB-файлы
├── convert_models.py     # Draco decode + WebP extract → BAM
├── requirements.txt
├── .gitignore
└── models/               # Генерируется, не коммитится
    ├── catalog.json
    └── *.bam             # 84 модели, ~550MB суммарно
```

## Производительность

Замеры на MacBook Air M4 (Apple Silicon, рендер 1280×720):

| Сложность модели | FPS |
|------------------|-----|
| Low-poly (10K вершин, `ucg-ultra`) | 60 |
| Medium (50K вершин, `uvc-g5-flex`) | 60 |
| High (160K вершин, `u7-pro`) | 55–60 |
| MediaPipe hand detection (async) | 30 |

Hand tracking работает в отдельном потоке, чтобы не блокировать рендер. Просадки до 30 FPS случаются только когда MediaPipe callback и Panda3D конкурируют за GIL во время обновления текстур.

## Известные ограничения

- **Нормали из Draco** не совпадают с lighting-конвенцией Panda3D, модели рендерятся с flat shading (только текстура). Чтобы исправить, нужно пересчитывать нормали после распаковки или переходить на GLSL PBR шейдер.
- **Размер BAM** — встраивание текстур как raw RGB раздувает файлы (17MB против 5MB оригинального GLB). Приемлемо для локального кэша.
- **Вращение в руке** намеренно упрощено до translation + auto-rotation. Полноценное 6DoF-управление отброшено из-за шума Z у MediaPipe — естественное вращение кисти требует дорогой фильтрации (One Euro Filter помогает, но не стоило сложности для данного use case).

## Технологии

| Компонент | Роль |
|-----------|------|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Детекция 21 точки руки + 3D world landmarks |
| [Panda3D](https://github.com/panda3d/panda3d) | GPU-рендер 3D |
| [OpenCV](https://github.com/opencv/opencv) | Захват с камеры + обработка |
| [DracoPy](https://github.com/seung-lab/DracoPy) | Распаковка Draco-сжатых мешей |
| [Pillow](https://github.com/python-pillow/Pillow) | Конвертация WebP → PNG |
| [NumPy](https://numpy.org) | Векторизованная математика проекций и вращений |

## Лицензия

MIT. 3D-модели принадлежат Ubiquiti Inc., публично доступны через их магазин — используй только для демонстрации оборудования Ubiquiti.
