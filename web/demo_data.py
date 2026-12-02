"""Create a local database with invented observations and drawn illustrations."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from store import CABINET_TYPES, ROOT, Store, sqlite3, utc


OBJECT_TYPES = {
    'manhole': 'Колодец',
    'pole': 'Опора',
    'cabinet': 'Шкаф',
    **CABINET_TYPES,
}
EXAMPLES = (
    ('tksh', 55.745, 37.615, (0, 1)),
    ('rq', 55.753, 37.627, (1, 0)),
    ('pole', 55.757, 37.606, (2, 2)),
    ('manhole', 55.741, 37.625, (0, 0)),
)


def draw_example(path, kind, status):
    image = Image.new('RGB', (480, 300), '#e5eef5')
    drawing = ImageDraw.Draw(image)
    drawing.rectangle((0, 215, 480, 300), fill='#c1cbd2')
    if kind in CABINET_TYPES:
        drawing.rectangle((155, 65, 325, 245), fill='#a1b5c5', outline='#4f6679', width=5)
        drawing.line((240, 65, 240, 245), fill='#4f6679', width=5)
    elif kind == 'pole':
        drawing.line((240, 54, 236, 249), fill='#4f6679', width=13)
        drawing.line((167, 95, 313, 95), fill='#4f6679', width=8)
    else:
        drawing.ellipse((140, 180, 335, 263), fill='#677986', outline='#475664', width=5)
    if status:
        drawing.line((205, 200, 239, 177, 251, 203, 281, 182), fill='#a64234', width=5)
    drawing.text((16, 16), 'INFRAVISION DEMO', fill='#2e4658')
    image.save(path, quality=90)


def create_demo(target):
    target = target.resolve()
    if target.exists():
        raise FileExistsError(f'Выберите новый каталог: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / 'data'
        (staging / 'images').mkdir(parents=True)
        (staging / 'masks').mkdir()
        store = Store(staging)
        with closing(sqlite3.connect(store.db)) as db:
            db.executescript((ROOT / 'schema.sql').read_text(encoding='utf-8'))
        store.ensure_object_types(OBJECT_TYPES)
        start = datetime(2026, 11, 25, 9, tzinfo=timezone.utc)
        with store.connect(write=True) as db:
            type_ids = dict(db.execute('SELECT code,id FROM object_types'))
            for index, (kind, lat, lon, timeline) in enumerate(EXAMPLES, 1):
                db.execute('''INSERT INTO objects
                    (id,type_id,external_id,latitude,longitude,location_source,address,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?)''',
                    (index, type_ids[kind], f'DEMO-{index:03d}', lat, lon, 'synthetic',
                     f'Демонстрационная точка {index}', utc(start), utc(start)))
                for day, status in enumerate(timeline):
                    timestamp = utc(start + timedelta(days=day))
                    filename = f'demo_{index}_{day + 1}.jpg'
                    draw_example(staging / 'images' / filename, kind, status)
                    image_id = db.execute('INSERT INTO images(file_path,captured_at,uploaded_at) VALUES (?,?,?)',
                                          (f'images/{filename}', timestamp, timestamp)).lastrowid
                    damage = 'Условный дефект' if status else None
                    db.execute('''INSERT INTO observations
                        (object_id,image_id,status,damage,analyzed_at,effective_status,effective_damage)
                        VALUES (?,?,?,?,?,?,?)''', (index, image_id, status, damage, timestamp, status, damage))
                store.rebuild(db, index)
        staging.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path, nargs='?', default=ROOT / 'data')
    args = parser.parse_args()
    try:
        create_demo(args.target)
    except FileExistsError as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Демо-данные: {args.target.resolve()}')
