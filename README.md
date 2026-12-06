<div align="center">

# Мультидвижковый парсер документов

**Docling, PaddleOCR, Falcon-OCR, TeleOCR, Ollama VLM**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
</div>

## 📖 О проекте

FastAPI-сервис для конвертации документов (`.pdf`, `.docx`, `.pptx`, `.xlsx`, изображений) в чистый Markdown и структурированные таблицы.

- **Автоматический роутинг:** Определяет, является ли документ цифровым или сканом, и выбирает лучший движок (Docling или FalconOCR).
- **Управление VRAM:** Выгрузка активных моделей из видеопамяти при смене движка или через эндпоинт `/unload`.
- **Таблицы:** Конвертация HTML-таблиц от VLM в Markdown.

## 🤖 Стек и движки
**Парсеры:**
  - `Docling` (CUDA) + `EasyOCR`
  - `PaddleOCR` (`PPStructureV3`)
  -  `Falcon-OCR` (`Falcon-Perception`)
  -  `Qwen3-VL-4B` (Ollama) и `TeleOCR` (vLLM)
  -  `Qwen3.6-35B-A3B` и `Qwen4-35B-A3B`

**API:** `FastAPI` + `Uvicorn` + `Pydantic`

**Требования к железу:** Протестировано на **NVIDIA RTX 4070 SUPER (12 GB VRAM)**. Для работы OCR-движков требуется видеокарта NVIDIA от 6 ГБ.

## ⚒️ Установка

### 1. Основное окружение
```bash
python3 -m venv .venv
source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Изолированное окружение для `PaddleOCR` (Python 3.12)
```bash
uv venv src/parsers/paddle/.venv_paddle --python 3.12
source src/parsers/paddle/.venv_paddle/bin/activate

uv pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
uv pip install "paddleocr[doc-parser]" pandas lxml
uv pip install --no-cache-dir opencv-contrib-python-headless
```

### 3. Настройка Ollama (для VLM)
Для Qwen3-VL:
```bash
ollama pull Qwen3-VL-4B-Instruct:Q8_0
```

Для Qwen3.6 и Qwen4 необходимо скачать GGUF файл с HuggingFace и собрать его в ollama.

### 4. Запуск сервиса
```bash
source .venv/bin/activate
python src/main.py
```
Swagger UI доступен по адресу `http://127.0.0.1:8000/docs`.

## ⚙️ Структура
- `src/main.py` - FastAPI-сервис
- `src/schemas.py` - Pydantic-схемы
- `src/utils.py` - Вспомогательные инструменты
- `src/parsers/` - Раннеры движков (`docling`, `falcon`, `paddle`, `teleocr`, `ollama`)
- `src/benchmark.py` - Бенчмарк
- `src/analyze.py` - Оценка результатов бенчмарка
- `src/slicer.py` - Подготовка файлов постранично для сравнения
- `src/LLM_judge` - Оценка результатов через Gemma4
- `results/` - Сохранённые результаты (`.json`, `.md`)

## 🧮 Бенчмарк
Тесты на 16 файлах. Качество оценено Gemma4-26b-a4b по 10-балльной шкале.

| Движок | Медиана (с) | Ср. Стр/сек | Пик VRAM (МБ) | Ср. балл качества |
| :--- | :--- | :--- | :--- | :--- |
| docling | 0.57 | 2.72 | 3521 | 6.11 |
| paddle | 3.42 | 0.72 | 10321 | 4.87 |
| falcon | 5.51 | 0.39 | 8685 | **8.10** |
| teleocr | 17.71 | 0.13 | 10748 | 5.39 |
| qwen3-VL | 20.42 | 0.06 | 6694 | 7.80 |
| qwen3.6-35B | 37.97 | 0.03 | 10388 | 7.68 |

## 🔧 API

### `POST /parse`
- `file` - документ (`pdf`, `docx`, `pptx`, `xlsx`, `png`, `jpg`)
- `engine` - `"auto"`, `"docling"`, `"paddle"`, `"falcon"`, `"ollama"`, `"teleocr"`
- `lang` - `"auto"`, `"ru"`, `"en"`

### `POST /unload`
Очистка VRAM.