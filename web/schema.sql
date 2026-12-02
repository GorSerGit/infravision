PRAGMA application_id = 1229866582;
PRAGMA user_version = 3;

CREATE TABLE object_types (
    id INTEGER PRIMARY KEY CHECK(id > 0),
    code TEXT NOT NULL UNIQUE CHECK(length(code) BETWEEN 1 AND 128 AND length(trim(code)) > 0),
    name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 256 AND length(trim(name)) > 0),
    description TEXT NOT NULL DEFAULT '' CHECK(length(description) <= 4096)
) STRICT;

CREATE TABLE objects (
    id INTEGER PRIMARY KEY CHECK(id > 0),
    type_id INTEGER NOT NULL REFERENCES object_types(id) ON DELETE RESTRICT,
    external_id TEXT UNIQUE CHECK(external_id IS NULL OR length(external_id) BETWEEN 1 AND 256),
    latitude REAL NOT NULL CHECK(latitude BETWEEN -90 AND 90),
    longitude REAL NOT NULL CHECK(longitude BETWEEN -180 AND 180),
    location_accuracy_m REAL CHECK(location_accuracy_m BETWEEN 0 AND 1.7976931348623157e308),
    location_source TEXT NOT NULL DEFAULT 'unknown' CHECK(length(location_source) BETWEEN 1 AND 128),
    address TEXT CHECK(address IS NULL OR length(address) BETWEEN 1 AND 4096),
    status INTEGER NOT NULL DEFAULT 1 CHECK(status IN (0,1,2)),
    last_damage TEXT CHECK(last_damage IS NULL OR length(last_damage) BETWEEN 1 AND 4096),
    first_captured_at TEXT,
    last_captured_at TEXT,
    last_observation_id INTEGER,
    created_at TEXT NOT NULL CHECK(length(created_at)=27 AND substr(created_at,27)='Z'),
    updated_at TEXT NOT NULL CHECK(length(updated_at)=27 AND substr(updated_at,27)='Z'),
    FOREIGN KEY(id,last_observation_id) REFERENCES observations(object_id,id) ON DELETE RESTRICT,
    CHECK(status <> 0 OR last_damage IS NULL),
    CHECK((last_observation_id IS NULL AND first_captured_at IS NULL AND last_captured_at IS NULL AND status=1 AND last_damage IS NULL)
       OR (last_observation_id IS NOT NULL AND first_captured_at IS NOT NULL AND last_captured_at IS NOT NULL
           AND length(first_captured_at)=27 AND substr(first_captured_at,27)='Z'
           AND length(last_captured_at)=27 AND substr(last_captured_at,27)='Z'
           AND first_captured_at <= last_captured_at))
) STRICT;

CREATE TABLE images (
    id INTEGER PRIMARY KEY CHECK(id > 0),
    file_path TEXT NOT NULL UNIQUE CHECK(length(file_path) BETWEEN 8 AND 512 AND substr(file_path,1,7)='images/'),
    captured_at TEXT NOT NULL CHECK(length(captured_at)=27 AND substr(captured_at,27)='Z'),
    uploaded_at TEXT NOT NULL CHECK(length(uploaded_at)=27 AND substr(uploaded_at,27)='Z')
) STRICT;

CREATE TABLE observations (
    id INTEGER PRIMARY KEY CHECK(id > 0),
    object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE RESTRICT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
    status INTEGER NOT NULL CHECK(status IN (0,1,2)),
    damage TEXT CHECK(damage IS NULL OR length(damage) BETWEEN 1 AND 4096),
    bbox TEXT CHECK(bbox IS NULL OR (length(bbox)<=512 AND json_valid(bbox) AND json_type(bbox)='object'
        AND COALESCE(json_type(bbox,'$.x_min') IN ('integer','real') AND json_type(bbox,'$.y_min') IN ('integer','real')
        AND json_type(bbox,'$.x_max') IN ('integer','real') AND json_type(bbox,'$.y_max') IN ('integer','real')
        AND json_extract(bbox,'$.x_min') >= 0 AND json_extract(bbox,'$.y_min') >= 0
        AND json_extract(bbox,'$.x_max') <= 1 AND json_extract(bbox,'$.y_max') <= 1
        AND json_extract(bbox,'$.x_min') < json_extract(bbox,'$.x_max')
        AND json_extract(bbox,'$.y_min') < json_extract(bbox,'$.y_max'),0))),
    mask_path TEXT CHECK(mask_path IS NULL OR (length(mask_path) BETWEEN 7 AND 512 AND substr(mask_path,1,6)='masks/')),
    metadata TEXT NOT NULL DEFAULT '{}' CHECK(length(CAST(metadata AS BLOB))<=65536 AND json_valid(metadata) AND json_type(metadata)='object'),
    analyzed_at TEXT NOT NULL CHECK(length(analyzed_at)=27 AND substr(analyzed_at,27)='Z'),
    review_status INTEGER CHECK(review_status IN (0,1,2)),
    review_damage TEXT CHECK(review_damage IS NULL OR length(review_damage) BETWEEN 1 AND 4096),
    reviewed_at TEXT CHECK(reviewed_at IS NULL OR (length(reviewed_at)=27 AND substr(reviewed_at,27)='Z')),
    effective_status INTEGER NOT NULL CHECK(effective_status IN (0,1,2)),
    effective_damage TEXT CHECK(effective_damage IS NULL OR length(effective_damage) BETWEEN 1 AND 4096),
    UNIQUE(object_id,image_id),
    UNIQUE(object_id,id),
    CHECK(status <> 0 OR damage IS NULL),
    CHECK(effective_status <> 0 OR effective_damage IS NULL),
    CHECK((review_status IS NULL AND review_damage IS NULL AND reviewed_at IS NULL)
       OR (review_status IS NOT NULL AND reviewed_at IS NOT NULL AND (review_status <> 0 OR review_damage IS NULL))),
    CHECK(review_status IS NULL OR (effective_status=review_status AND effective_damage IS review_damage))
) STRICT;

CREATE INDEX objects_type_status ON objects(type_id,status);

CREATE INDEX objects_status ON objects(status);

CREATE INDEX objects_geo ON objects(latitude,longitude);

CREATE INDEX objects_type_geo ON objects(type_id,latitude,longitude);

CREATE INDEX images_captured ON images(captured_at,id);

CREATE INDEX observations_image ON observations(image_id);
