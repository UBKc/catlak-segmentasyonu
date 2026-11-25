import json
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
from ultralytics import YOLO

MODEL = "model/catlak_yolo11n_seg.pt"
VERI = "catlak.yaml"
KLASOR = Path("optimizasyon")


def hazirla(yol):
    # ultralytics ile ayni letterbox, 114 gri dolgu
    img = cv2.imread(str(yol))
    h, w = img.shape[:2]
    o = 640 / max(h, w)
    yeni = cv2.resize(img, (round(w * o), round(h * o)))
    tuval = np.full((640, 640, 3), 114, np.uint8)
    y0, x0 = (640 - yeni.shape[0]) // 2, (640 - yeni.shape[1]) // 2
    tuval[y0:y0 + yeni.shape[0], x0:x0 + yeni.shape[1]] = yeni
    x = tuval[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return x[None]


class Kalibrasyon(CalibrationDataReader):
    def __init__(self, dosyalar):
        self.it = iter([{"images": hazirla(f)} for f in dosyalar])

    def get_next(self):
        return next(self.it, None)


def olc(yol):
    r = YOLO(str(yol), task="segment").val(data=VERI, split="test", imgsz=640, batch=1, device="cpu", plots=False)
    return {"maske_map50": round(float(r.seg.map50), 4), "maske_map50_95": round(float(r.seg.map), 4),
            "cikarim_ms": round(float(r.speed["inference"]), 1),
            "boyut_mb": round(os.path.getsize(yol) / 2 ** 20, 2)}


if __name__ == "__main__":
    KLASOR.mkdir(exist_ok=True)
    cikti = Path(YOLO(MODEL).export(format="onnx", imgsz=640, simplify=True, dynamic=False))
    fp32 = KLASOR / "catlak_fp32.onnx"
    shutil.move(cikti, fp32)

    # kalibrasyon icin egitim setinden 100 goruntu, test setine hic dokunmuyorum
    egitim = sorted(Path("data/catlak/images/train").glob("*.jpg"))
    random.Random(0).shuffle(egitim)
    # son katmandaki cozme kismi int8de bozuluyor, onu disarida birakiyorum
    son = "/model.%d/" % (len(YOLO(MODEL).model.model) - 1)
    haric = [n.name for n in onnx.load(str(fp32)).graph.node if n.name.startswith(son) and n.op_type != "Conv"]
    statik = KLASOR / "catlak_int8_statik.onnx"
    quantize_static(str(fp32), str(statik), Kalibrasyon(egitim[:100]), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=haric)
    dinamik = KLASOR / "catlak_int8_dinamik.onnx"
    quantize_dynamic(str(fp32), str(dinamik), weight_type=QuantType.QUInt8)

    sonuc = {"pytorch": olc(MODEL), "onnx_fp32": olc(fp32), "int8_dinamik": olc(dinamik), "int8_statik": olc(statik)}
    (KLASOR / "sonuclar.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, indent=2))
