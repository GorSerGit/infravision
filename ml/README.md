# Сегментация объектов и классификация состояния

YOLO11n-seg выделяет экземпляры объектов и возвращает маски. ResNet-50 классифицирует состояние кадрированного объекта. При наличии соответствующей разметки ResNet также определяет тип дефекта и оценивает долю дефекта в диапазоне от 0 до 1. Первое обучение по умолчанию использует предобученные веса YOLO и ImageNet.

## Установка на Windows

В PowerShell из папки проекта, используя Python 3.11:

```powershell
# Выполняйте команды из каталога ml.
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Для NVIDIA замените индекс установки PyTorch на https://download.pytorch.org/whl/cu124 при совместимом драйвере и используйте `--device 0`. При первом обучении скачиваются стартовые веса. Для сегментации можно передать локальный файл через `--seg-model`.

## Входные данные

- **Сегментация.** Экспорт YOLO Segmentation с `data.yaml` и парами `train/images` + `train/labels`, `valid/images` + `valid/labels` (также поддерживаются `val` и структура `images/train`, `labels/train`). Строка разметки имеет вид `class_id x1 y1 x2 y2 x3 y3 ...`, координаты нормированы от 0 до 1. Для кадров с подтверждённым отсутствием объектов нужен пустой TXT. Имена целевых классов перечислены в `config.py`. Прямоугольная YOLO-разметка из режима detection требует повторной разметки масками.
- **Классификация.** Папка с кропами и файлом `annotations.csv`. Обязательные столбцы `image,split,severity`. Дополнительные столбцы `defect,ratio,group`. `image` задаётся относительно папки CSV, `split` принимает `train` или `val`. Пустая ячейка `defect` или `ratio` означает отсутствие соответствующей метки. Для состояния без дефекта можно использовать тип `none` и долю `0`, если это подтверждено разметкой. В `group` укажите исходный объект, маршрут или серию съёмки и держите эту группу в одном сплите. Альтернативный формат для одного признака состояния — `train/severity/<класс>/фото.jpg` и `val/severity/<класс>/фото.jpg`. Для классификации нужны одинаковые наборы классов в train и val.

Пример строки CSV:

```csv
image,split,severity,defect,ratio,group
crops/pole_007.jpg,train,critical,crack,0.12,route_01
```

## Дообучение и проверка фото

```powershell
.\.venv\Scripts\python.exe run_all.py train --seg-data 'C:\data\segmentation' --classifier-data 'C:\data\classifier' --device cpu
.\.venv\Scripts\python.exe run_all.py predict 'C:\data\photo.jpg' --device cpu
```

Если нужно обучить одну модель, добавьте `--stage segmentation` или `--stage classifier`. Для объединения нескольких экспортов повторите `--seg-data`. Распределение train, val и test сохраняется. При повторном обучении передайте новый `--output` и используйте `--reuse-merged` для готовой разметки или укажите новый `--merged` для нового набора.

- Веса сегментации сохраняются в `runs/segmentation/weights/best.pt`, метрики Ultralytics по рамкам и маскам — в `runs/segmentation/results.csv`.
- Веса классификации с названиями классов сохраняются в `runs/classifier/best.pt`. Метрики по эпохам записываются в `runs/classifier/metrics.jsonl`.
- Результат обработки фото содержит `runs/prediction/preview.jpg` и `objects.json` с пиксельными полигонами, рамками, классами и оценками модели. Для другого каталога весов передайте `--seg-weights` и `--clf-weights`. Для следующего фото задайте новый `--output`.

Покрытие классов определяется данными обучения. Для оценки на материалах МГТС подготовьте независимую подборку по другим маршрутам или объектам.


## Открытые данные для первых весов

Для раздельной проверки доступны два исследовательских набора.

- [CrackForest](https://github.com/cuilimeng/CrackForest-dataset) содержит размеченные трещины дорожного покрытия. В подготовке используется метка трещины из MATLAB-разметки, внешние контуры переводятся в полигоны YOLO. Разбиение 80/20 создаётся с seed 42. Снимки без пары с маской пропускаются.
- [InsPLAD](https://data.mendeley.com/datasets/5n3fjgvfyz/1) содержит кропы компонентов ЛЭП. Скрипт скачивает нужный классификационный ZIP из большого архива Mendeley по HTTP Range. Используются исходные train/val и четыре типа состояния: без дефекта, коррозия, отсутствующий колпачок, птичье гнездо. Параметр --limit-per-class ограничивает число снимков на комбинацию компонента и метки в каждом сплите. Метка severity в этой подборке принимает два значения, normal и defective. Разметки физической доли дефекта здесь нет.

Оба источника предоставляют данные для некоммерческих исследований. Маски дорожных трещин и кропы ЛЭП проверяются независимыми командами.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python prepare_public.py crackforest
& $python prepare_public.py insplad --limit-per-class 48
& $python run_all.py train --stage segmentation --reuse-merged --merged data/annotated/crackforest --seg-epochs 30 --imgsz 416 --batch 8 --device cpu --output runs/crackforest_new
& $python run_all.py train --stage classifier --classifier-data data/annotated/insplad --clf-epochs 6 --crop-size 128 --batch 16 --device cpu --output runs/insplad_new
```

Если датасеты уже подготовлены, начните с команд обучения. Результаты каждой попытки сохраняйте в отдельный каталог. Для запуска готовых весов используйте отдельные фото подходящего типа:

```powershell
& $python run_all.py predict 'C:\data\road.jpg' --segmentation-only --seg-weights runs/crackforest_v2/segmentation/weights/best.pt --output runs/road_preview --device cpu
& $python run_all.py classify 'C:\data\power_component_crop.jpg' --clf-weights runs/insplad/classifier/best.pt --device cpu
```

У трёх исходных проектов Roboflow есть прямоугольная разметка для детекции — [Utility Pole Detection](https://universe.roboflow.com/unstructured/utility-pole-detection-birhf), [Telecom Tower Object Detection](https://universe.roboflow.com/object-detection-yolo-c8gsd/telecom-tower-object-detection) и [Utility Poles](https://universe.roboflow.com/cap6779/utility-poles-yqm8t). Дополнительно у авторов InsPLAD опубликован сегментационный набор [InsPLAD-seg](https://universe.roboflow.com/andreluizbvs/insplad-seg). Для скачивания экспорта установите пакет roboflow и задайте ROBOFLOW_API_KEY как переменную окружения. Затем запустите команды из PowerShell:

```powershell
& $python -m pip install roboflow
& $python data_loader.py utility_poles telecom_tower telephone_poles insplad_seg
& $python run_all.py train --stage segmentation --native-classes --seg-data data/raw/roboflow/insplad_seg --merged data/annotated/insplad_seg --output runs/insplad_seg --device cpu
```



## Проверенные веса

- YOLO11n-seg, CrackForest, 30 эпох. 94 изображения в train и 24 в val. Для сохранённых весов mAP50 по маскам 0,289, mAP50–95 0,057. На проверочном фото 002.jpg скрипт в окружении проекта экспортировал изображение и два полигона при пороге 0,10.
- ResNet-50, InsPLAD, 6 эпох. Использованы 528 кропов в train и 350 в val после ограничения по компоненту и типу дефекта. Точность по состоянию 91,7%, по типу дефекта 90,6%. Средняя полнота по четырём классам дефектов 82,7%, у класса missing_cap 56,7%.

Эти метрики получены на валидации открытых наборов. Для инфраструктуры МГТС потребуется отдельная проверка на целевых изображениях.

## Полный запуск без ограничения выборки

Полный классификационный набор подготовлен в data/annotated/insplad_full. В исходном ZIP 11 525 изображений. После исключения 16 точных дубликатов осталось 5 092 изображения в train и 6 417 в val. Сохранено распределение автора. В val 6 271 изображение без дефекта, поэтому при оценке используются также сбалансированная точность, macro‑F1 и метрики по каждому классу.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py prepare_public.py insplad --output data/annotated/insplad_full
& $py run_all.py train --stage classifier --classifier-data data/annotated/insplad_full --clf-epochs 4 --crop-size 128 --batch 32 --workers 2 --device cpu --output runs/insplad_full_new
```

Если папка insplad_full уже есть, выполняйте только вторую команду. Для быстрого повторного обучения на RTX 5070 используйте отдельное окружение. На этой машине выбран PyTorch 2.8 с CUDA 12.8.

```powershell
py -3.11 -m venv .venv-gpu
$gpu = '.\.venv-gpu\Scripts\python.exe'
& $gpu -m pip install --upgrade pip
& $gpu -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $gpu -m pip install -r requirements-gpu.txt
& $gpu run_all.py train --stage classifier --classifier-data data/annotated/insplad_full --clf-epochs 6 --crop-size 128 --batch 64 --workers 4 --device 0 --output runs/insplad_full_gpu_new
```

В CrackForest использованы все 118 снимков с масками. Ещё 37 снимков архива без парной разметки исключены. Для нового прогона сегментации использованы 25 дополнительных эпох на тех же train/val. На валидации mAP50 и mAP50–95 по маскам составили 24,0% и 5,23%. Предыдущие веса из runs/crackforest_v2 дали 28,9% и 5,70% соответственно и остаются основными для сегментации.

Для основного классификатора выбраны веса GPU-прогона из runs/insplad_full_gpu/classifier/best.pt. Обучение прошло 6 эпох, файл best.pt сохранён на 4-й эпохе по суммарной валидационной потере. После повторной загрузки проверены все 6 417 кропов. По состоянию точность 99,50%, сбалансированная точность 93,39%, macro‑F1 94,28%. По типу дефекта точность 99,55%, сбалансированная точность 89,79%, macro‑F1 91,91%. Показатели по классам и матрицы ошибок находятся в insplad-full-validation.json. Отдельной тестовой выборки в этом запуске не было.

## Пилот по объектам инфраструктуры

Общий YOLO11n-seg дообучен 20 эпох на RTX 5070 на 109 кадрах. Для выбора весов было 40 кадров, тест содержит 41 кадр. Источники разметки: TTPLA для проводов и башенных опор, EPRI Distribution для стоек ЛЭП и Synthetic Urban Manhole Cover для люков. Два классификатора ResNet-50 обучены по 8 эпох. Классификатор люка ожидает кроп, классификатор наклона стойки ожидает целый снимок с одной основной стойкой, как в PD-Defect.

| Тест | mAP50 масок или точность | mAP50–95 или macro-F1 |
| --- | ---: | ---: |
| Сегментация в целом | 26,20% | 12,82% |
| Стойка ЛЭП | 78,49% | 43,60% |
| Башенная опора | 23,54% | 6,69% |
| Провод | 2,67% | 0,95% |
| Люк | 0,10% | 0,03% |
| Открытый / закрытый люк, 7 синтетических кропов | 57,14% | 53,33% |
| Наклонён / прямой / непригодный кадр, 36 фото | 55,56% | 54,97% |

### Запуск сохранённых весов

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$weights = 'runs/infrastructure_joint_with_poles/segmentation/weights/best.pt'
& $py run_all.py predict 'C:\data\photo.jpg' --segmentation-only --seg-weights $weights --device 0 --output runs/infra_preview
& $py run_all.py predict 'C:\data\photo.jpg' --seg-weights $weights --case-clf manhole_cover runs/infrastructure_joint/manhole_classifier/best.pt --device 0 --output runs/infra_with_state
& $py run_all.py classify 'C:\data\one_pole.jpg' --clf-weights runs/pole_lean_pilot/classifier/best.pt --device 0
& $py propose_masks.py 'C:\data\photo.jpg' runs/manual_mask_review --device 0
```

Предложения Grounding DINO + SAM 2.1 требуют проверки перед использованием в обучении. Веса YOLO11n-seg, Grounding DINO Tiny и SAM 2.1 Tiny лежат в models, веса ImageNet ResNet-50 доступны в кэше torchvision. Шкафы, состояния проводов, трещины в стойках и повреждения креплений пока не покрыты проверенной целевой разметкой.

Подготовка выборок воспроизводится через prepare_ttpla.py (TTPLA, с параметром --poles для EPRI), prepare_manhole.py (manifest.csv из выпуска Zenodo 21291309) и prepare_pole_lean.py (PD-Defect). Обучение запускается через run_infrastructure_pilot.py и run_all.py, проверка сохранённых весов через evaluate_infrastructure_pilot.py.

## Сбор расширенной разметки для сегментации

Архивы и файлы находятся в data/raw/segmentation_full. Для крупных наборов используется файл .part до проверки. В каталоге данных есть журнал downloads.jsonl, а текущий объём и число завершённых архивов можно посмотреть без обращения к интернету.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py download_segmentation_sets.py --status
```

Скрипт download_segmentation_sets.py сохраняет релизы TTPLA, EPRI Distribution, Synthetic Urban Manhole Cover, PD-Defect, OHL-UK, GTPLD и полный архив InsPLAD со сплитами и названиями файлов источников. К релевантным маскам относятся архивы TTPLA, поля полигонов стоек EPRI, маски люков Zenodo, OHL-UK и отдельный модуль vegetation_conductor из PD-Defect. Последний также можно получить отдельно через download_pd_conductor.py. Разметка в GTPLD, PLDU и PLDM помечает линии проводов на уровне пикселей. При объединении нужно учитывать формат разметки EPRI: часть проводов — открытые полилинии.

Поднабор Power Equipment Image Dataset с масками подстанций хранится в power_equipment_substation. Альтернатива закрытым экспортам Roboflow для шкафов и люков — фото из commons_cabinets и commons_manholes. У каждой фотографии есть атрибуция в photos.jsonl. Черновые полигоны Grounding DINO + SAM 2.1 находятся в proposals и имеют статус unverified. Для обучения экземплярной сегментации сначала проверьте и скорректируйте контуры.

## Классификация после сегментации

Общий сегментатор выделяет экземпляры на фото. Для классификатора, обученного в режиме --masked-crops, берётся плотный кроп по маске, а пиксели вне маски заполняются чёрным. При обучении используется та же подготовка кропа. Чекпоинты без этого режима продолжают получать прямоугольные кропы или целое изображение при отдельном запуске classify.

У каждого типа объекта свой каталог обучающих данных. Для --masked-crops в annotations.csv нужны image, mask, split, severity. Столбец mask указывает на бинарную PNG-маску одного экземпляра в размерах исходного снимка. Пути задаются относительно каталога данных. split принимает train или val. Можно добавить столбцы group, defect и ratio. Разные экземпляры в одном кадре можно описать несколькими строками с разными масками при общем сплите.

```csv
image,mask,split,severity,group
images/frame_001.jpg,masks/frame_001_lid.png,train,open,route_01
images/frame_270.jpg,masks/frame_270_lid.png,val,closed,route_09
```

Пример обучения классификатора люков и его подключения. paths data/annotated/manhole_masks и photo.jpg заменяются путями к целевым данным.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
& $py run_all.py train --stage classifier --classifier-data data/annotated/manhole_masks --masked-crops --device 0 --output runs/manhole_masked
& $py run_all.py predict 'C:\data\photo.jpg' --seg-weights runs/infrastructure_joint_with_poles/segmentation/weights/best.pt --case-clf manhole_cover runs/manhole_masked/classifier/best.pt --top-k 3 --device 0 --output runs/masked_prediction
```

В objects.json для каждой классифицированной маски публикуется верхний класс и список candidates в порядке убывания оценки. --case-clf можно повторять для разных типов объектов. Top-k относится к альтернативным классам одной головы. Для одновременных дефектов нужна многометочная разметка и отдельная многометочная голова.

## Обучение по мере скачивания архивов

PowerShell-скрипт train_dataset.ps1 преобразует локальную разметку в YOLO и запускает отдельный прогон. По умолчанию используется RTX 5070, 20 эпох, вход 640 и батч 8. Прогоны сохраняются в уникальные папки runs. Веса сегментации находятся в segmentation/weights/best.pt, метрики по эпохам в segmentation/results.csv. Для InsPLAD и pole-lean запуск использует существующие каталоги классификации.

```powershell
# Выполняйте команды из каталога ml.
.\train_dataset.ps1 -Dataset ttpla
.\train_dataset.ps1 -Dataset ohl
.\train_dataset.ps1 -Dataset pldu -Size 960 -Batch 4
.\train_dataset.ps1 -Dataset pldm -Size 960 -Batch 4
.\train_dataset.ps1 -Dataset gtpld -Size 960 -Batch 4
.\train_dataset.ps1 -Dataset substation
.\train_dataset.ps1 -Dataset manhole -Partial -ManholeState
.\train_dataset.ps1 -Dataset epri
.\train_dataset.ps1 -Dataset pd-wire -Size 960 -Batch 4
.\train_dataset.ps1 -Dataset manhole -ManholeState
.\train_dataset.ps1 -Dataset crackforest
.\train_dataset.ps1 -Dataset insplad -Epochs 6 -Batch 64
.\train_dataset.ps1 -Dataset pole-lean -Epochs 8
```

Запускайте по одной команде. Ключ -Partial использует законченные файлы и требует наличия данных в train и val. На люках ключ -ManholeState также запускает обучение классификатора открытых и закрытых люков на кропах с маской. В PLDU, PLDM и GTPLD пиксельные линии преобразуются в полигоны с расширением на сетке исходной разметки. GTPLD использует видимый спектр и сохраняет группы полётов отдельно. EPRI в этой команде использует полигоны стоек. pd-wire использует модуль vegetation_conductor. substation использует маски проводов и башенных опор. Для TTPLA и EPRI локальный конвертер использует pyarrow==19.0.1 в окружении .venv.
