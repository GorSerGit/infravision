"""Connect the frozen cabinet models to the public InfraVision contract."""

from io import BytesIO
import os
from pathlib import Path
from typing import Mapping

from PIL import Image

from pipeline import Pipeline, Prediction
from supplier_runtime import SupplierRuntime


class InfraVisionPipeline(Pipeline):
    def __init__(self):
        weights = Path(os.environ.get('INFRAVISION_WEIGHTS', Path(__file__).parent / 'weights'))
        self.model = SupplierRuntime(weights, device=os.environ.get('INFRAVISION_DEVICE', 'auto'))

    def predict(self, image_bytes: bytes, record: Mapping[str, str]) -> Prediction:
        kind = record.get('type_code', '')
        if kind == 'cabinet':
            kind = record.get('cabinet_subtype', '')
        with Image.open(BytesIO(image_bytes)) as source:
            image = source.convert('RGB')
        result = self.model.analyze(image, kind)
        return Prediction(status=result.status, damage=result.damage, probabilities=result.probabilities)
