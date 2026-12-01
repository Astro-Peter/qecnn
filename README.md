# Восстановление изображений после сжатия HEVC

Распакуйте данные лабораторной работы в каталог `data/` в корне репозитория.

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

Оценка сохраняет покадровые значения PSNR в `results.json`. Обучение сохраняет веса и результаты в новом каталоге `restoration-*/`.

Перед первым обучением с аугментацией установите FFmpeg с libx265 и создайте кэш командой ниже.

```sh
python -c "from model import main; main('prepare')"
```

Для обучения на исходных парах задайте `AUGMENT_TRAINING = False` в `model.py`.

## Графики

![PSNR декодера x265, QECNN и U-Net для 100 изображений](doc/Figure_1.png)

![Сравнение x265, QECNN, U-Net и оригинала на тестовых фрагментах](doc/Figure_2.png)
