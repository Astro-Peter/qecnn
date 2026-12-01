# Восстановление изображений после сжатия HEVC

## Подготовка данных

Скачайте ZIP из корня репозитория, распакуйте его и откройте папку `restoration/`. Внутри уже есть код, веса и изображения. [Скачать restoration-full-frame.zip](https://raw.githubusercontent.com/Astro-Peter/qecnn/main/restoration-full-frame.zip)

При запуске из клона репозитория скопируйте папку `restoration/data/` из распакованного архива в корень клона. Папка `data/` должна находиться рядом с `model.py`:

```text
data/
├── trainrawyuv/BSD500train.yuv
├── traincompyuv/BSD500trainc.yuv
├── testrawyuv/BSD500val.yuv
└── testcompyuv/BSD500valc.yuv
```

## Запуск

Установите зависимости в окружении Python 3.10 или новее.

```sh
python -m pip install -r requirements.txt
```

| Действие | Windows | Любая платформа |
|---|---|---|
| Оценить готовые веса на 100 изображениях | `eval.bat` | `python model.py` |
| Обучить модель с нуля | `run.bat` | `python -c "from model import main; main('train')"` |

Оценка готовых весов использует два тестовых YUV-файла и сохраняет результаты в `results.json`. Для обучения нужны все четыре файла. Чтобы отключить повороты и отражения при обучении, задайте `AUGMENT_TRAINING = False` в `model.py`.

Обучение сохраняет лучшие веса по валидации в `restoration-*/restoration.pt`. Для оценки такого файла во время обучения подставьте его путь в одну из команд ниже.

```bat
eval.bat restoration-XXXX\restoration.pt
```

```sh
python -c "from model import main; main('evaluate', checkpoint='restoration-XXXX/restoration.pt')"
```

## Графики

Графики показывают результаты поставляемых весов, обученных с дополнительными повторно закодированными кадрами. Предсказания U-Net усреднены по восьми ориентациям.

![PSNR декодера x265, QECNN и U-Net для 100 изображений](doc/Figure_1.png)

![Сравнение x265, QECNN, U-Net и оригинала на тестовых фрагментах](doc/Figure_2.png)
