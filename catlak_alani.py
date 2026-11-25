import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kaynak", help="goruntu ya da klasor")
    p.add_argument("--model", default="model/catlak_yolo11n_seg.pt")
    p.add_argument("--esik", type=float, default=0.25)
    p.add_argument("--cikti", default="runs/alan")
    a = p.parse_args()

    Path(a.cikti).mkdir(parents=True, exist_ok=True)
    model = YOLO(a.model)
    for r in model.predict(a.kaynak, conf=a.esik, retina_masks=True, verbose=False):
        img = r.orig_img.copy()
        h, w = img.shape[:2]
        maske = np.zeros((h, w), np.uint8)
        if r.masks is not None:
            # ust uste binen maskeleri birlestiriyorum ki ayni piksel iki kez sayilmasin
            for m in r.masks.data.cpu().numpy():
                maske |= (cv2.resize(m, (w, h)) > 0.5).astype(np.uint8)
        oran = 100.0 * maske.sum() / (h * w)
        img[maske > 0] = (0.5 * img[maske > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.putText(img, "catlak alani: %.2f%%" % oran, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(Path(a.cikti) / Path(r.path).name), img)
        print("%s  catlak alani %%%.2f" % (Path(r.path).name, oran))
