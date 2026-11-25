import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip"

if __name__ == "__main__":
    veri = Path("data")
    veri.mkdir(exist_ok=True)
    zp = veri / "crack-seg.zip"
    if not zp.exists():
        urllib.request.urlretrieve(URL, zp)
    hedef = veri / "catlak"
    if not hedef.exists():
        with zipfile.ZipFile(zp) as z:
            z.extractall(hedef)

    # set zaten train/val/test olarak ayrik geliyor, ben sadece yaml yaziyorum
    yaml = ["path: " + hedef.resolve().as_posix(), "train: images/train", "val: images/val",
            "test: images/test", "names:", "  0: crack"]
    Path("catlak.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    for b in ["train", "val", "test"]:
        print(b, len(list((hedef / "images" / b).glob("*.jpg"))))
