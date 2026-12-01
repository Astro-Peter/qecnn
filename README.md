# Восстановление изображений после сжатия HEVC

Скачайте [архив с данными и кодом](https://raw.githubusercontent.com/Astro-Peter/qecnn/archive/restoration-full-frame.zip) и распакуйте его. При запуске из клона репозитория разместите данные лабораторной работы в каталоге `data/`.

```text
data/
├── trainrawyuv/BSD500train.yuv
├── traincompyuv/BSD500trainc.yuv
├── testrawyuv/BSD500val.yuv
└── testcompyuv/BSD500valc.yuv
```

Установите зависимости в окружении Python 3.10 или новее.

```sh
python -m pip install -r requirements.txt
```

| Действие | Windows | Любая платформа |
|---|---|---|
| Оценить готовые веса на 100 изображениях | `eval.bat` | `python model.py` |
| Обучить модель с нуля | `run.bat` | `python -c "from model import main; main('train')"` |

Оценка готовых весов сохраняет покадровые значения PSNR в `results.json`. При улучшении валидации обучение сразу обновляет файл `restoration-*/restoration.pt`. Для проверки этого файла во время обучения укажите его путь.

```bat
eval.bat restoration-имя/restoration.pt
```

```sh
python -c "from model import main; main('evaluate', checkpoint='restoration-имя/restoration.pt')"
```

Оценка выбранного файла выводит PSNR в терминал. Результаты итогового теста сохраняются при завершении обучения.

По умолчанию при обучении повороты и отражения применяются к обеим частям исходной пары. Для обучения без преобразований задайте `AUGMENT_TRAINING = False` в `model.py`.

## Графики

На графиках показаны результаты поставляемых весов, обученных с дополнительными повторно закодированными кадрами. Предсказания U-Net усреднены по восьми ориентациям.

![PSNR декодера x265, QECNN и U-Net для 100 изображений](doc/Figure_1.png)

![Сравнение x265, QECNN, U-Net и оригинала на тестовых фрагментах](doc/Figure_2.png)
