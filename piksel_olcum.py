import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("model/catlak_yolo11n_seg.pt")
    etiketler = Path("data/catlak/labels/test")
    kesisim = birlesim = tahmin_top = gercek_top = 0
    alan_farki = []
    for r in model.predict("data/catlak/images/test", conf=0.25, retina_masks=True, verbose=False, stream=True):
        h, w = r.orig_shape
        gercek = np.zeros((h, w), np.uint8)
        for satir in (etiketler / (Path(r.path).stem + ".txt")).read_text().splitlines():
            n = satir.split()[1:]
            if n:
                nokta = (np.array(n, np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
                cv2.fillPoly(gercek, [nokta], 1)
        tahmin = np.zeros((h, w), np.uint8)
        if r.masks is not None:
            for m in r.masks.data.cpu().numpy():
                tahmin |= (cv2.resize(m, (w, h)) > 0.5).astype(np.uint8)
        # butun test setindeki pikselleri toplayip tek iou hesapliyorum
        kesisim += int((tahmin & gercek).sum())
        birlesim += int((tahmin | gercek).sum())
        tahmin_top += int(tahmin.sum())
        gercek_top += int(gercek.sum())
        alan_farki.append(100.0 * (int(tahmin.sum()) - int(gercek.sum())) / (h * w))

    sonuc = {
        "piksel_iou": round(kesisim / birlesim, 4),
        "dice": round(2 * kesisim / (tahmin_top + gercek_top), 4),
        "alan_ortalama_mutlak_hata_yuzde_puan": round(float(np.mean(np.abs(alan_farki))), 3),
        "alan_ortalama_fark_yuzde_puan": round(float(np.mean(alan_farki)), 3),
        "goruntu": len(alan_farki),
    }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/piksel_olcum.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, indent=2))
