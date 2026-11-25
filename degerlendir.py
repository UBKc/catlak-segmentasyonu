import json
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("model/catlak_yolo11n_seg.pt")
    sonuc = {}
    for bolum in ["val", "test"]:
        r = model.val(data="catlak.yaml", split=bolum, imgsz=640, batch=8, plots=False)
        sonuc[bolum] = {
            "kutu_map50": round(float(r.box.map50), 4),
            "kutu_map50_95": round(float(r.box.map), 4),
            "maske_map50": round(float(r.seg.map50), 4),
            "maske_map50_95": round(float(r.seg.map), 4),
            "maske_precision": round(float(r.seg.mp), 4),
            "maske_recall": round(float(r.seg.mr), 4),
        }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/metrikler.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, indent=2))
