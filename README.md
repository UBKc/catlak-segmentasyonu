# Beton ve Duvar Çatlağı Segmentasyonu

*Crack instance segmentation with YOLO11n-seg on the public-domain Ultralytics crack-seg dataset (4,029 images), trained on my own RTX 3050 Ti. Test: mask mAP50 0.591, pixel IoU 0.636, Dice 0.778. Includes a script that estimates what share of the image is cracked, and an INT8 ONNX version that runs 1.7x faster than FP32 ONNX on CPU.*

Önceki projelerimde sınıflandırma (DermaTrix, atık modeli) ve tespit (plaka, beyin tümörü) yaptım. Bu projede **segmentasyona** geçtim: model çatlağın nerede olduğunu kutuyla göstermekle kalmıyor, şeklini piksel piksel çıkarıyor. Deprem sonrası hasar tespiti, köprü ve yol bakımı gibi işlerde çatlağın sadece varlığı değil boyu ve kalınlığı da önemli, bu yüzden maske gerekiyor.

Bir çatlak bulununca görüntünün yüzde kaçının çatlak olduğunu da hesaplıyorum (`catlak_alani.py`):

![çatlak alanı örnekleri](sonuclar/catlak_alani_ornek.jpg)

## Veri

[Ultralytics Crack Segmentation](https://docs.ultralytics.com/datasets/segment/crack-seg/): Roboflow'daki "crack" setinden derlenmiş, kamu malı (Public Domain). Tek sınıf (`crack`), görüntüler 416x416.

| Bölüm | Görüntü | Kullanım |
|---|---|---|
| Eğitim | 3.717 | eğitim |
| Doğrulama | 200 | en iyi epoch'u seçmek |
| Test | 112 | sadece en sonda bir kere |

## Sonuçlar

Modeli kendi bilgisayarımdaki RTX 3050 Ti'de 100 epoch eğittim, 1 saat 25 dakika sürdü. En iyi sonuç 87. epoch'ta geldi.

| Bölüm | Maske mAP50 | Maske mAP50-95 | Maske precision | Maske recall | Kutu mAP50 |
|---|---|---|---|---|---|
| Doğrulama | 0,664 | 0,225 | 0,722 | 0,656 | 0,809 |
| **Test** | **0,591** | **0,208** | **0,743** | **0,601** | **0,722** |

mAP, her çatlağı ayrı bir nesne olarak sayıyor. Çatlakta asıl önemli olan pikseller doğru mu, onu ayrıca ölçtüm (`piksel_olcum.py`). Test setindeki bütün pikseller, güven eşiği 0,25:

| Piksel IoU | Dice | Çatlak alanı, ortalama mutlak hata |
|---|---|---|
| 0,636 | 0,778 | 0,60 yüzde puan |

Test görüntülerinde çatlak ortalama olarak görüntünün %1,98'ini kaplıyor. Yani alan tahmini ortalamada doğru (ortalama fark -0,03 puan, sistematik bir fazla ya da eksik tahmin yok), ama tek bir görüntüde göreli olarak yaklaşık %30 sapabiliyor.

<p>
<img src="sonuclar/egitim_grafigi.png" width="62%">
<img src="sonuclar/maske_pr_egrisi.png" width="36%">
</p>

| Gerçek etiketler | Model tahmini |
|---|---|
| ![etiketler](sonuclar/test_etiketleri.jpg) | ![tahminler](sonuclar/test_tahminleri.jpg) |

## Çıkardığım sonuçlar

- **Maske mAP50-95 düşük (0,21) ama bu çatlak için beklenen bir şey.** Çatlaklar birkaç piksel kalınlığında. Maske 1-2 piksel kayınca IoU hızla düşüyor, mAP50-95'teki yüksek eşikler (0,75-0,95) neredeyse hiç geçilemiyor. Bu yüzden piksel IoU ve Dice daha anlamlı bir ölçü.
- **Model soluk ve ince kolları kaçırıyor.** Test görselindeki ilk örnekte ana çatlak bulunuyor ama soldaki dikey kol bulunmuyor.
- **Bazı "yanlış" tahminler etikette eksik olan çatlaklar olabilir.** Üçüncü örnekte model sağdaki çizgiyi de çatlak olarak buluyor, etikette yok. Gözle bakınca çatlağa benziyor. Bu tür eksik etiketler skoru olduğundan düşük gösteriyor olabilir, ama bunu sayısal olarak doğrulamadım.
- **Doğrulama ile test arasında fark var** (maske mAP50: 0,664 ve 0,591). Doğrulama setini model seçmek için kullandığım için orada biraz iyimser sonuç çıkması normal.

## Cihazda çalıştırmak için küçültme (ONNX ve INT8)

Beyin tümörü ve atık projelerindeki karşılaştırmanın aynısı. Hepsi test setinde, batch 1, işlemcide (2 çekirdekli sunucu) ölçüldü.

| Model | Maske mAP50 | Maske mAP50-95 | Çıkarım (ms) | Boyut (MB) |
|---|---|---|---|---|
| PyTorch | 0,591 | 0,208 | 146,0 | 5,77 |
| ONNX FP32 | 0,589 | 0,205 | 118,9 | 11,14 |
| INT8 dinamik | 0,598 | 0,207 | 175,6 | 3,21 |
| **INT8 statik** | **0,566** | **0,190** | **70,9** | **3,44** |

- Statik INT8, ONNX FP32'den 1,7 kat hızlı ama burada **2,3 puan mAP50 kaybettirdi**. Beyin tümörü modelinde kayıp yoktu. Tahminim şu: segmentasyonda prototip maskeleri üreten katmanlar da 8 bite sıkıştırılıyor ve birkaç piksel kalınlığındaki çatlak sınırları bundan daha çok etkileniyor. Bunu ayrıca test etmedim.
- Beyin modelinde son katmanın çözme kısmı INT8'e çevrilince mAP sıfıra düşmüştü. Burada da o kısmı baştan INT8'in dışında bıraktım.
- Dinamik INT8 yine küçük ama işlemcide en yavaşı.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri_hazirla.py` | veri setini indirip açıyor, `catlak.yaml` yazıyor |
| `egit.py` | YOLO11n-seg eğitimi |
| `degerlendir.py` | doğrulama ve test setinde kutu ve maske metrikleri |
| `piksel_olcum.py` | piksel IoU, Dice ve çatlak alanı hatası |
| `catlak_alani.py` | görüntülerde çatlağı boyayıp alan yüzdesini yazıyor |
| `onnx_karsilastir.py` | ONNX'e çevirme, INT8 sıkıştırma ve karşılaştırma |
| `model/catlak_yolo11n_seg.pt` | eğitilmiş model |
| `optimizasyon/catlak_int8_statik.onnx` | sıkıştırılmış model |
| `sonuclar/` | metrikler, eğitim kaydı ve görseller |

## Çalıştırma

```
pip install -r requirements.txt
python veri_hazirla.py
python egit.py
python degerlendir.py
python piksel_olcum.py
python catlak_alani.py ornek_klasoru
python onnx_karsilastir.py
```

Ekran kartıyla eğitmek için PyTorch'un CUDA sürümü gerekiyor. Windows'ta bunu `requirements.txt`'ten **önce** kurmak lazım, yoksa pip işlemci sürümünü kuruyor ve sonradan değiştirmiyor:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

4 GB'lık ekran kartında batch 16 sorunsuz çalıştı.

Ölçüm ve tahmin betikleri repodaki `model/catlak_yolo11n_seg.pt` dosyasını kullanıyor. Yeni eğitilen modeli ölçmek için, eğitimin sonunda ekrana yazılan klasördeki `weights/best.pt` dosyasını bunun yerine kopyalamak gerekiyor.

## Lisans

AGPL-3.0 (Ultralytics AGPL-3.0 lisanslı). Veri seti kamu malı.
