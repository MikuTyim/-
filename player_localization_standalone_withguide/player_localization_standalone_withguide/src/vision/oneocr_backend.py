"""OneOCR adapter. Instantiate ONLY inside a disposable OCR worker process.

The Microsoft engine/model are local assets, not redistributed in source.
Its private onnxruntime.dll must never be loaded into the capture/vision host.
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np


RESOURCE_DIR = Path(__file__).resolve().parents[2]/'assets'/'oneocr'
REQUIRED_FILES = ('oneocr.dll','oneocr.onemodel','onnxruntime.dll')


def resource_directory():
    directory = Path(os.environ.get('LOCAL_ONEOCR_DIR', str(RESOURCE_DIR))).resolve()
    missing = [name for name in REQUIRED_FILES if not (directory/name).is_file()]
    if missing:
        raise FileNotFoundError(f'OneOCR 资源不完整: {directory}: {", ".join(missing)}')
    return directory


class OneOCRAdapter:
    backend_name = 'OneOCR'
    prefers_full_layout = True

    def __init__(self):
        directory = resource_directory()
        wrapper = directory/'python'/'oneocr.py'
        if wrapper.is_file():
            spec = importlib.util.spec_from_file_location('_local_oneocr_wrapper',wrapper)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            import oneocr as module
        module.CONFIG_DIR = str(directory)
        self._model = module.OcrEngine()

    @staticmethod
    def _confidence(line):
        scores = []
        for word in line.get('words') or []:
            try:
                score = float(word.get('confidence'))
            except (TypeError,ValueError):
                continue
            if math.isfinite(score) and 0 <= score <= 1:
                scores.append((score,max(1,len(str(word.get('text') or '')))))
        return sum(score*weight for score,weight in scores)/sum(weight for _,weight in scores) if scores else 0.

    def __call__(self,image,**kwargs):
        started = time.perf_counter()
        if image is None or not getattr(image,'size',0):
            return None,[time.perf_counter()-started]
        if image.ndim == 2:
            image = cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image,cv2.COLOR_BGRA2BGR)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('OneOCR expects a gray/BGR/BGRA image')
        h,w = image.shape[:2]
        # OneOCR requires both image axes >=50; pad tiny HUD digits instead of
        # stretching their glyphs or returning "unsupported image size".
        left = top = 8
        right,bottom = max(8,50-w-left),max(8,50-h-top)
        prepared = cv2.copyMakeBorder(image,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(0,0,0))
        prepared = np.ascontiguousarray(prepared,dtype=np.uint8)
        raw = self._model.recognize_cv2(prepared)
        if raw.get('error'):
            raise RuntimeError(str(raw['error']))
        rows = []
        for line in raw.get('lines') or []:
            text = str(line.get('text') or '').strip()
            rect = line.get('bounding_rect')
            if not text or not rect:
                continue
            points = [[max(0.,min(float(w),float(rect[f'x{i}'])-left)),
                       max(0.,min(float(h),float(rect[f'y{i}'])-top))] for i in range(1,5)]
            if max(p[0] for p in points)<=min(p[0] for p in points) or max(p[1] for p in points)<=min(p[1] for p in points):
                continue
            rows.append([points,text,self._confidence(line)])
        rows.sort(key=lambda row:(min(p[1] for p in row[0]),min(p[0] for p in row[0])))
        if kwargs.get('use_det',True) is False:
            # RapidOCR recognition-only callers expect [[text,confidence]],
            # not detection boxes. OneOCR has a unified detection pipeline.
            if rows:
                total = sum(len(row[1]) for row in rows)
                rows = [[" ".join(row[1] for row in rows),sum(row[2]*len(row[1]) for row in rows)/total]]
        return rows or None,[time.perf_counter()-started]
