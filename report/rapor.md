# Statik Engelli 2D Gridde Kapsama Yol Planlaması: Klasik, Pekiştirmeli Öğrenme ve Hibrit (RL + A\*) Yöntemlerin Karşılaştırması

*Taslak. Tüm sayılar `results/` altındaki dosyalardan gelir ve `README.md` komutlarıyla yeniden üretilebilir.*

## 1. Giriş

Kapsama yol planlaması (Coverage Path Planning, CPP), bir robotun çalışma alanındaki tüm erişilebilir noktaları engellere çarpmadan, mümkün olduğunca kısa ve az tekrarlı bir yolla ziyaret etmesini amaçlar. Temizlik, tarım, çim biçme ve arama-kurtarma gibi uygulamalarda kullanılır. Klasik yaklaşımlar (Boustrophedon/zigzag, hücresel ayrıştırma, spiral, BA\*) alanı düzenli bir desenle tarar; engeller yüzünden kalan boşlukları A\* gibi bir yol planlayıcıyla birbirine bağlar. Son yıllarda ise ızgara ortamında kapsamayı ardışık karar problemi olarak ele alan derin pekiştirmeli öğrenme (DRL) çalışmaları öne çıkmıştır [1–3].

Bu çalışmanın amacı, statik engelli 15×15 ızgarada üç zorluk seviyesinde (kolay, orta, zor) şu soruya ölçülebilir bir yanıt aramaktır: *RL tabanlı yöntemler, aynı haritalarda klasik yöntemlerle karşılaştırıldığında kapsama oranı, yol uzunluğu, tekrar ve dönüş açısından ne kadar iyidir; RL ile A\*'ı birleştiren hibrit bir yapı bunu iyileştirir mi?*

Katkılar ve kapsam:
1. Klasik (Boustrophedon, Greedy+A\*), saf RL (PPO, A2C, DQN, Double DQN) ve hibrit (RL hedef seçer, A\* yol çizer) yöntemler **aynı 300 haritada** (3 seviye × 100 seed) çalıştırılmıştır; eşli Wilcoxon testi, Holm düzeltmesi ve etki büyüklüğü raporlanmıştır.
2. Üç güncel makalenin (2025–2026) ortam, durum, ödül ve değerlendirme tasarımları tam metinlerinden çıkarılıp tek tabloda karşılaştırılmıştır (Bölüm 2.4).
3. **Olumsuz sonuç:** önerilen hibrit, tam kapsamayı garanti etse de Greedy+A\*'dan daha uzun yol çizmiştir. Saf RL yöntemleri ise bu bütçeyle zor seviyede tam kapsamaya ulaşamamıştır. Bu sonuçların olası nedenleri Bölüm 5'te tartışılmıştır.

Bölüm 2 ilgili çalışmaları, Bölüm 3 yöntemi, Bölüm 4 deney düzenini, Bölüm 5 sonuçları ve tartışmayı, Bölüm 6 sınırlılıkları içerir.

## 2. İlgili Çalışmalar

### 2.1 Garrido-Castañeda ve ark. (Sensors 2025, 25, 1592) [1]
Bir mobil robotu A2C ve PPO ile 9×9 ızgarada (Unity 3D + Stable-Baselines3) kapsama görevi için eğitirler. Durum; robotun konumu, 8 ışınlı engel sensörü ve kapsanan hücre sayısından oluşur, yani **harita verilmez**. Eylemler 4 yönlüdür. Ödül: adım başına −0.1, yeni hücre başına +0.1, serbest harekette +0.01, engele çarpmada −10 ve bölümün sona ermesi, tam kapsamada +10. Ağ, 2×64 nöronlu MLP'dir. Engelsiz senaryo 500 bin adımda eğitilmiş; 5 rastgele engelli senaryo ise 10, 20 ve 40 milyon adımda değerlendirilmiştir. 40 milyon adımlık PPO %99 başarı ve 104.8 ortalama adım, A2C ise %97 başarı ve 162.6 adım elde etmiştir. Engel sayısı 10'a çıkarıldığında (500 ortam) PPO %91.6 başarı göstermiştir. Karşılaştırma yalnızca PPO, A2C ve rastgele eylemler arasındadır; klasik bir yöntem veya A\* yoktur.

### 2.2 Chen ve ark. (Sensors 2025, 25, 416) [2]
Çim biçme robotları için **Re-DQN**'i önerirler: (i) üstel azalan dinamik ε-greedy, değerlendirme değerlerine eklenen merak gürültüsü ve sıcaklıklı softmax; (ii) ziyaret sıklığına dayalı içsel ödül r = e^(−N(s)); (iii) engel sayısına göre sıfır dolgulu dinamik girdi yapısı; (iv) yakınlık ve engel yoğunluğuna bağlı bir "teşvik katmanı" ve noisy-linear katman. Ortamda rastgele hareket eden dinamik engeller ve Perlin gürültüsüyle üretilmiş arazi yüksekliği vardır; her bölümde yeni harita üretilir. Bölüm; tam kapsamada başarıyla, engele çarpma veya sınıra ulaşmada başarısızlıkla biter. Eğitim 30 bin bölümdür. Karşılaştırılan yöntemler Boustrophedon, A\* kapsama, DQN, DDQN, Dueling DQN, PPO ve ablasyon varyantlarıdır. Tablo 5'te Re-DQN için yol uzunluğu 159, kapsama %95, tekrar %6.2 verilir.

### 2.3 Zhang, Xie, Li ve Liang (Appl. Sci. 2026, 16, 6996) [3]
DDQN, öncelikli deneyim tekrarı (PER), Noisy Networks ve Distributional DQN'i (51 atom) birleştirir. Durum 3×H×W tensörüdür (konum, engel, kapsama); ağ 3 evrişim katmanı, max-pooling ve NoisyLinear katmanlarından oluşur; eylemler 4 yönlüdür. Ödül üç terimlidir: ziyaret ödülü (yeni hücre +1, tekrar −N(ziyaret sayısı)), doğrusal hareket ödülü cos Δθ ve sınır yaklaşma ödülü (nN_max − nN_kapsanmamış)/nN_max; λ_b = λ_c = 0.2. Ortam, gerçek bir 6×6 m çim alanından türetilmiş 10×10 statik haritadır; karşılaştırma ayrıca 15×15 ve 20×20 haritalarda yapılır ve **tüm yöntemler aynı başlangıç noktasını kullanır**. Metrikler kapsama, tekrar oranı (N_rep/N_adım), dönüş sayısı ve yol uzunluğudur. 15×15 haritada önerilen yöntem %2.8 tekrar, 35.2 dönüş ve 190.4 yol uzunluğuna ulaşır; BA\* için bu değerler %8.4, 57 ve 202'dir. Makale, Makale 2'yi görev ve ortam farklılıkları nedeniyle nicel karşılaştırmaya dahil etmez; PPO/A2C ile de karşılaştırma yoktur.

### 2.4 Karşılaştırma tablosu

Tüm hücreler üç makalenin tam metninden doldurulmuştur. "Bu çalışma" sütunu bu projedir.

| Kriter | Makale 1 [1] | Makale 2 [2] | Makale 3 [3] | Bu çalışma |
|---|---|---|---|---|
| Ortam ve ölçek | 9×9 grid, Unity 3D | Çim biçme; 16×16 yörünge karşılaştırması, 10×10 arazi görselleri | 10×10 (gerçek çimden), ayrıca 15×15 ve 20×20 | 15×15 grid |
| Engel türü | Rastgele yerleşen 5 statik engel (test: 10) | Statik + rastgele hareket eden dinamik engel + arazi eğimi | Bilinen statik engeller | Statik; %8 / %16 / %26 yoğunluk (3 seviye) |
| Eylem | 4 yön (E/W/N/S) | 4 yön, sabit süre | 4 yön | 4 yön |
| Durum / gözlem | Konum + 8 ışınlı sensör + kapsanan hücre sayısı (harita yok) | Robot, hedef ve en çok n engel durumu (sıfır dolgulu); grid için durum matrisi | 3 kanal: konum, engel, kapsama | 3 kanal tam grid + 7×7 egosentrik yama |
| Ağ | MLP 2×64 | Global+yerel dal, teşvik katmanı, noisy-linear | 3 evrişim + max-pool + NoisyLinear, 4×51 atom çıkış | MLP (PPO/A2C 64-64, DQN 128-128) |
| Algoritma | A2C, PPO (SB3) | Re-DQN (DQN + yenilikler) | DDQN + PER + Noisy + Distributional | PPO, A2C, DQN, DDQN (NumPy) + hibrit |
| Ödül | Adım −0.1; yeni hücre +0.1; çarpma −10 (bölüm biter); serbest +0.01; tam kapsama +10 | Adım, çarpma, keşif, tamamlama, arazi cezası; içsel ödül e^(−N(s)) | Ziyaret (+1 / −N), cos Δθ, sınır yaklaşma (λ=0.2) | Yeni +1, tekrar −0.3, adım −0.02, doğrusal +0.05, kenar tekrar −0.03, çarpma −2 (biter), tam kapsama +10 |
| Bölüm sonu | Tam kapsama veya çarpma; 500 adım | Tam kapsama (başarı); çarpma veya sınır (başarısız) | Tam kapsama veya T=400 | Tam kapsama, çarpma, 60 adım yeni hücre yok veya 3×serbest hücre adımı |
| Eğitim bütçesi | 0.5 M (engelsiz); 10–40 M adım (engelli) | 30 000 bölüm | 3000 bölüm | PPO/A2C 2 M; DQN/DDQN 0.6 M; hibrit 0.3 M adım |
| Karşılaştırılan yöntemler | PPO, A2C, rastgele eylem | Boustrophedon, A\* kapsama, DQN, DDQN, Dueling DQN, PPO | BM, BA\*, BCD, DQN, DDQN, Rainbow | Boustrophedon, Greedy+A\*, PPO, A2C, DQN, DDQN, 2 hibrit |
| Metrikler | Başarı %, ort. adım, kapsama %, fazlalık %, en iyi bölüm; eğitimde ödül ve bölüm uzunluğu | Ort. adım, ziyaret edilen hücre, ödül; kapsama, yol uzunluğu, tekrar, uyarlanabilirlik | Kapsama, ödül, tekrar oranı, dönüş, yol uzunluğu | Kapsama, adım, yol, tekrar oranı, dönüş, hesaplama süresi |
| Değerlendirme protokolü | 100 konfigürasyon (5 engel), 500 ortam (10 engel); seed varyansı ve istatistik testi yok | Tek değer raporlanır; varyans ve istatistik testi yok | Ablasyonda 5 eğitim seed'i (ort ± std); farklı haritalara genelleme testi raporlanmaz (aşağıdaki nota bakın) | 100 harita / seviye; eşli Wilcoxon + Holm; **tek** eğitim seed'i |
| A\* ile hibrit | Yok (A\* yalnızca ilgili çalışmalarda anılır) | A\* yalnızca klasik baseline | BA\* yalnızca klasik baseline | Var (RL hedef seçer, A\* yol çizer) |
| Eksiklik / katkımız | Çok küçük harita, çok uzun eğitim, klasik baseline yok | Zayıf değerlendirme protokolü (varyans yok); Tablo 3'te Re-DQN %100/97/94, Tablo 5'te %95 kapsama, fark açıklanmıyor | Her boyut için tek harita ve sabit başlangıç gibi görünüyor; PPO/A2C ve Re-DQN ile kıyas yok | Rastgele harita ailesi, 100 seed, istatistik testi, RL ile klasik ve hibridin aynı ortamda ölçülmesi; hibrit sonucu olumsuz |

**Not (Makale 3 protokolü).** Makale 3, algoritmayı `env.reset(start=(0,0))` ile çalıştırır, her boyut için tek bir harita gösterir ve tüm yöntemlerin aynı başlangıç noktasını kullandığını belirtir. Metinde farklı rastgele haritalar üzerinde genelleme deneyi anlatılmamaktadır. Bu bizim okumamızdır; yazarlara sorulmadan kesin hüküm olarak yazılmamalıdır. Doğruysa, makaledeki çok düşük tekrar oranları (%2.7–3.7) tek bir haritaya ve başlangıca özgü bir politikadan gelir; rastgele harita ailesinde ölçülen bizim değerlerimizle doğrudan kıyaslanamaz.

**Not (Makale 1).** Giriş bölümü "500 deney" der; Bölüm 5.4'e göre 500 ortam yalnızca engel sayısı 10'a çıkarılan genelleme testinde kullanılmıştır. Ana engelli deney 100 konfigürasyondur.

### 2.5 Boşluk ve konumlandırma
Üç makalenin hiçbiri RL ile klasik global planlayıcıyı (A\*) yöntem olarak birleştirmez; A\* ve BA\* yalnızca baseline'dır. Hiçbiri aynı ortamda hem PPO/A2C ailesini hem DQN ailesini hem de klasik yöntemleri rastgele harita ailesi üzerinde istatistik testiyle karşılaştırmaz. Bu çalışma bu boşluğu doldurmayı hedefler. Ancak Bölüm 5'te görüleceği gibi, hibrit yöntemin A\*'a dayalı klasik yönteme üstünlüğü **gösterilememiştir**.

## 3. Yöntem

**Ortam.** 15×15 ızgara, 4 yönlü hareket, statik engel. Haritalar seed ile üretilir. Kolay: dağınık engeller (ort. %8). Orta: dağınık engeller ve 2–4 blok engel (%16). Zor: yoğun dağınık engeller, tek hücrelik geçitli duvarlar ve çıkmaz hücreler (%26). Başlangıçtan erişilemeyen hücreler engele çevrilir; böylece kapsama oranının paydası yalnızca erişilebilir hücrelerdir. Başlangıç, sol üst köşeye en yakın serbest hücredir. Eğitim haritaları (seed ≥ 10000) deney haritalarından (seed 0–99) ayrıktır.

**Klasik yöntemler.** *Boustrophedon:* hücreler satır sıralı, yön değiştirerek ziyaret edilir; komşu olmayan hedefe geçişlerde A\* köprüsü kullanılır (bu haliyle BA\*'a benzer; Makale 2 ve 3'teki köprüsüz Boustrophedon %67–92 kapsamada kalır). *Greedy+A\*:* BFS ile en yakın kapsanmamış hücre seçilir, yol A\* (Manhattan) ile çizilir.

**Saf RL.** Gözlem: 3 kanal tam grid (konum, engel, kapsanan) ve robot çevresinde 7×7 egosentrik yama. Ödül ve bölüm kuralları Bölüm 2.4 tablosundadır. Algoritmalar NumPy ile yazılmıştır (Stable-Baselines3/PyTorch kurulamadığı için); PPO ve A2C politikadan örnekleme, DQN ve DDQN ε = 0.05 ile değerlendirilir.

**Hibrit.** Her karar anında robotun konumuna göre yukarı, aşağı, sağ ve sol sektörlerindeki en yakın kapsanmamış hücre aday hedef olur; DDQN birini seçer, A\* robotu hedefe götürür. Her karar en az bir yeni hücre kapsadığı için bölüm daima tam kapsamayla biter. İki sürüm: *Hibrit-grid* (ham grid + aday özellikleri) ve *Hibrit* (yalnızca 21 boyutlu kompakt gözlem: aday özellikleri ve son hareket yönü).

**Metrikler.** Kapsama oranı, adım sayısı, yol uzunluğu (gerçek hareket), tekrar oranı (kapsanmış hücreye giren hareketlerin hareketlere oranı), dönüş sayısı ve hesaplama süresi. Tekrar oranı ve dönüş tanımları Makale 3'ün Denklem 27 ve 28'iyle uyumludur.

## 4. Deney Düzeni

8 yöntem × 3 seviye × 100 harita = 2400 koşu. Aynı harita setinde eşli karşılaştırma yapılır. Genel test Kruskal-Wallis, ikili testler eşli Wilcoxon işaretli sıralar (Holm düzeltmeli) ve eşli rank-biserial etki büyüklüğüdür. Ham sonuçlar `results/results.csv`, istatistikler `results/stats_*.csv`, grafikler `results/figures/` altındadır.

## 5. Sonuçlar ve Tartışma

### 5.1 Özet
1. **Greedy+A\*, tüm seviyelerde en kısa yolu veren ve %100 kapsayan yöntemdir** (229 / 218 / 229 adım). Köprülü Boustrophedon da %100 kapsar ama özellikle zorda belirgin biçimde uzun yol çizer (373 adım, %54 tekrar).
2. **Saf RL yöntemleri tam kapsamaya ulaşamamıştır.** PPO kolay/orta/zor seviyede %84 / %80 / %47, A2C %72 / %62 / %28, DQN ve DDQN %23–46 kapsama sağlamıştır. PPO, A2C'den anlamlı derecede iyidir (eşli Wilcoxon, Holm p < 0.001, etki ≈ 0.7); DQN ile DDQN arasında anlamlı fark yoktur.
3. **Hibrit, Greedy+A\*'dan anlamlı derecede kötüdür** (ör. kolay: 272 vs 229 adım, p < 1e-15, etki −1.0). Boustrophedon'a göre yalnızca orta ve zor seviyede daha kısa yol çizer. Kompakt gözlemli sürüm, grid gözlemli sürümden orta ve zor seviyede anlamlı iyidir (p < 0.001).
4. **Teşhis:** "her zaman en yakın adayı seç" kuralı hibrit ortamda 246 / 232 / 240 adım verir (30 harita); öğrenilen DDQN 269 / 257 / 269 verir ve seçimlerinin yalnızca ~%49'unda en yakın adayı seçer. Yani ajan bu basit kuralı bile öğrenememiştir. γ = 0.9 ve 0.6 denemeleri fark yaratmamıştır.

### 5.2 Sonuç tabloları (ortalama ± std, n = 100 harita / seviye)

Dikkat: tamamlanmayan saf RL bölümlerinde "adım" ve "yol" küçük çıkar; çünkü bölüm çarpma veya takılma ile erken biter. Yol uzunluğu yalnızca %100 kapsayan yöntemler arasında anlamlı kıyaslanır.

**Kolay** (n=100 harita, ort. engel oranı %8, ort. serbest hücre 207)

| Yöntem | Kapsama (%) | Adım | Yol | Tekrar (%) | Dönüş | Tamamlama (%) | Hesap (ms) |
|---|---|---|---|---|---|---|---|
| Boustrophedon | 100.0 ± 0.0 | 255 ± 8 | 255 ± 8 | 19.0 ± 3.9 | 83 ± 12 | 100 | 0.6 |
| Greedy+A* | 100.0 ± 0.0 | 229 ± 10 | 229 ± 10 | 10.1 ± 4.3 | 110 ± 12 | 100 | 9.7 |
| PPO | 84.1 ± 14.2 | 231 ± 67 | 230 ± 67 | 21.8 ± 11.6 | 116 ± 39 | 1 | 8.2 |
| A2C | 71.8 ± 19.4 | 178 ± 60 | 177 ± 60 | 14.0 ± 10.4 | 75 ± 30 | 0 | 6.1 |
| DQN | 43.2 ± 26.3 | 127 ± 90 | 126 ± 90 | 20.7 ± 18.4 | 74 ± 60 | 0 | 3.3 |
| DDQN | 45.9 ± 29.9 | 129 ± 93 | 128 ± 94 | 19.0 ± 18.6 | 67 ± 56 | 0 | 3.3 |
| Hibrit-grid (DDQN+A*) | 100.0 ± 0.0 | 276 ± 16 | 276 ± 16 | 25.1 ± 4.4 | 144 ± 13 | 100 | 17.0 |
| Hibrit (DDQN+A*) | 100.0 ± 0.0 | 272 ± 13 | 272 ± 13 | 24.1 ± 3.6 | 121 ± 11 | 100 | 19.1 |

**Orta** (n=100 harita, ort. engel oranı %16, ort. serbest hücre 189)

| Yöntem | Kapsama (%) | Adım | Yol | Tekrar (%) | Dönüş | Tamamlama (%) | Hesap (ms) |
|---|---|---|---|---|---|---|---|
| Boustrophedon | 100.0 ± 0.0 | 273 ± 21 | 273 ± 21 | 30.5 ± 6.6 | 102 ± 17 | 100 | 0.6 |
| Greedy+A* | 100.0 ± 0.0 | 218 ± 10 | 218 ± 10 | 13.5 ± 4.6 | 105 ± 13 | 100 | 8.6 |
| PPO | 80.1 ± 16.8 | 216 ± 73 | 215 ± 73 | 25.8 ± 12.9 | 113 ± 44 | 0 | 7.8 |
| A2C | 62.2 ± 23.8 | 149 ± 72 | 148 ± 72 | 16.2 ± 12.6 | 69 ± 37 | 0 | 5.4 |
| DQN | 39.0 ± 24.1 | 106 ± 76 | 105 ± 76 | 20.9 ± 18.8 | 64 ± 53 | 0 | 2.9 |
| DDQN | 38.5 ± 25.9 | 102 ± 80 | 102 ± 80 | 18.7 ± 17.4 | 56 ± 51 | 0 | 2.8 |
| Hibrit-grid (DDQN+A*) | 100.0 ± 0.0 | 270 ± 15 | 270 ± 15 | 30.0 ± 4.3 | 141 ± 12 | 100 | 16.2 |
| Hibrit (DDQN+A*) | 100.0 ± 0.0 | 258 ± 14 | 258 ± 14 | 26.9 ± 4.0 | 120 ± 12 | 100 | 17.8 |

**Zor** (n=100 harita, ort. engel oranı %26, ort. serbest hücre 167)

| Yöntem | Kapsama (%) | Adım | Yol | Tekrar (%) | Dönüş | Tamamlama (%) | Hesap (ms) |
|---|---|---|---|---|---|---|---|
| Boustrophedon | 100.0 ± 0.0 | 373 ± 78 | 373 ± 78 | 53.9 ± 8.2 | 172 ± 34 | 100 | 0.7 |
| Greedy+A* | 100.0 ± 0.0 | 229 ± 21 | 229 ± 21 | 27.3 ± 4.5 | 123 ± 13 | 100 | 6.6 |
| PPO | 47.0 ± 22.4 | 113 ± 65 | 112 ± 65 | 25.7 ± 18.1 | 65 ± 41 | 0 | 4.0 |
| A2C | 27.8 ± 18.6 | 59 ± 44 | 58 ± 44 | 13.8 ± 18.7 | 31 ± 28 | 0 | 2.1 |
| DQN | 23.6 ± 17.4 | 63 ± 52 | 62 ± 52 | 26.7 ± 24.2 | 41 ± 39 | 0 | 1.6 |
| DDQN | 24.5 ± 18.6 | 70 ± 57 | 70 ± 57 | 29.3 ± 27.2 | 46 ± 42 | 0 | 1.8 |
| Hibrit-grid (DDQN+A*) | 100.0 ± 0.0 | 280 ± 28 | 280 ± 28 | 40.5 ± 5.2 | 150 ± 16 | 100 | 12.4 |
| Hibrit (DDQN+A*) | 100.0 ± 0.0 | 264 ± 29 | 264 ± 29 | 36.7 ± 5.2 | 134 ± 15 | 100 | 13.9 |

Grafikler: `results/figures/line_coverage_time.png` (kapsama–zaman eğrisi), `box_*.png`, `bar_steps_path_time.png`, `example_paths.png`, `train_curves.png`.

### 5.3 Makalelerle tutarlılık ve farklar
- **PPO > A2C**, Makale 1'in bulgusuyla yönce uyumludur. **PPO > DQN ailesi** sıralaması Makale 2'nin Tablo 3 ve 4'ünde de görülür. **A\* tabanlı klasik yöntem ≥ PPO** sıralaması ise Makale 2'nin Tablo 3'ünde görülür (ör. fill_ratio = 0.07: A\* %93, PPO %90, DQN %78, DDQN %82); Tablo 4'te (arazi karmaşıklığı) PPO orta ve yüksek karmaşıklıkta A\*'ı geçer (%92 vs %91, %86 vs %83). Yani uyum kısmidir.
- **Makalelerden farklı olarak** saf RL'in klasik yöntemleri geçtiğini göremedik; Makale 3'te RL, BA\* ve BCD'yi geçer. Olası nedenler (hiçbiri bu çalışmada **test edilmemiştir**): (i) *eğitim bütçesi.* Makale 1, 9×9 ızgarada 5 engelli görev için 10–40 milyon adım kullanmıştır; bizim PPO'muz çok daha büyük ve çok daha değişken 15×15 harita ailesinde 2 milyon adım almıştır. (ii) *Değerlendirme protokolü.* Makale 3 tek bir haritada ve sabit başlangıçta ölçmüş gibi görünürken biz 300 farklı haritada, eğitimde görülmeyen seed'lerle ölçüyoruz. (iii) *Ağ ve gözlem.* Makale 3 evrişimli ağ kullanır; bizim MLP'miz konumsal örüntüleri zor öğrenir. (iv) *Ayar.* Hiperparametre ayarı sınırlı kalmıştır.
- **Boustrophedon:** Makale 2 ve 3'teki Boustrophedon/BM %67–92 kapsamda kalır; bizimki A\* köprüsüyle %100 kapsar. Bu bir uygulama farkıdır; sayılar doğrudan kıyaslanmamalıdır.
- Makalelerdeki mutlak sayılar (ör. Makale 3'te önerilen yöntem için tekrar %2.7–3.7, yol uzunluğu 89–337; Makale 1'de ortalama 63–105 adım) farklı harita, başlangıç ve metrik tanımları nedeniyle **bizim sayılarımızla karşılaştırılmamalıdır**.

## 6. Sınırlılıklar

- İlk tasarımda (çarpma bölümü bitirmiyor, yalnızca tam grid gözlemi) argmax PPO duvara çarpıp takıldı (kapsama %4–7), DQN ise ε azaldıkça çöktü (%50 → %12). Bu yüzden çarpmada bölümü bitirme (Makale 1 ile uyumlu), 7×7 egosentrik yama ve 60 adımlık takılma kesmesi eklendi; bunlar planın gözlem tanımından sapmadır. Eski modeller `results/models_v1_noStall/` altında tutulmuştur.
- RL ajanları Stable-Baselines3 yerine NumPy gerçeklemeleridir. Her model **tek eğitim seed'i** ile eğitilmiş ve eğitim varyansı ölçülmemiştir. Hiperparametre ayarı sınırlıdır. CNN, merak ödülü (Makale 2), PER/Noisy/Distributional (Makale 3) denenmemiştir.
- Ödül terimleri Makale 3'ün üç terimine **benzer ama aynı değildir**: bizde tekrar cezası sabittir (−0.3; makalede −N), doğrusal hareket ödülü sabit +0.05'tir (makalede cos Δθ), sınır terimi yalnızca kenar hücresine tekrar girişi cezalandırır (makalede kapsanmamış komşu sayısına dayalı).
- Hibrit için tek eğitim koşusu ve üç ek kısa deneme raporlanmıştır; daha uzun eğitim, farklı algoritma veya kuralı başlangıç politikası yapmak sonucu değiştirebilir.
- Sonuçlar 15×15 ve bu harita üreteciyle sınırlıdır; 20×20 denenmemiştir.
- Dergilerin SCI-E (SCIE) durumu, yayıncı beyanına ek olarak yazar tarafından Web of Science'ta doğrulanmıştır (Dergi bilgileri tablosuna bakın).

## Kod ve Veri Erişilebilirliği

Tüm kaynak kod, eğitilmiş modeller, ham sonuçlar ve bu rapor şu GitHub deposunda yayımlanmıştır: **<https://github.com/idezentas/coverage_project>** (sürüm etiketi `v1.0`). Kod, modeller ve sonuç dosyaları MIT lisansı altındadır. Sonuçlar `README.md`'deki komutlarla yeniden üretilebilir.

## Kaynaklar

[1] S. I. Garrido-Castañeda, J. I. Vasquez, and M. Antonio-Cruz, "Coverage path planning using actor–critic deep reinforcement learning," *Sensors*, vol. 25, no. 5, Art. no. 1592, Mar. 2025, doi: 10.3390/s25051592.

[2] Y. Chen, Z.-M. Lu, J.-L. Cui, H. Luo, and Y.-M. Zheng, "A complete coverage path planning algorithm for lawn mowing robots based on deep reinforcement learning," *Sensors*, vol. 25, no. 2, Art. no. 416, Jan. 2025, doi: 10.3390/s25020416.

[3] Y. Zhang, J. Xie, Y. Li, and J. Liang, "A deep reinforcement learning-based method for lawn full coverage path planning," *Appl. Sci.*, vol. 16, no. 14, Art. no. 6996, Jul. 2026, doi: 10.3390/app16146996.

*Kaynakların BibTeX karşılığı: `report/references.bib`. Başka bir atıf stili (APA, Springer vb.) gerekiyorsa buradan üretilebilir.*

### Dergi bilgileri (SCI-E kontrolü)

| Dergi | e-ISSN | Makale | Indeksleme (yayıncı beyanı) | Web of Science |
|---|---|---|---|---|
| Sensors | 1424-8220 | [1], [2] | "Covered by the Science Citation Index Expanded (SCIE, Web of Science)"; SCIE'ye 2004'ten beri dahil | SCIE olarak doğrulandı (yazar, 24 Kasım 2026) |
| Applied Sciences | 2076-3417 | [3] | "Covered by the Science Citation Index Expanded (SCIE, Web of Science)"; SCIE'ye 2015'ten beri dahil | SCIE olarak doğrulandı (yazar, 24 Kasım 2026) |

Yayıncı beyanları mdpi.com/journal/sensors/imprint ve mdpi.com/journal/applsci/imprint sayfalarından alınmıştır (erişim: 24 Kasım 2026). SCIE üyeliği yazar tarafından Web of Science'ta ayrıca kontrol edilmiştir.
