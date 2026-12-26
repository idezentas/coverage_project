# Kapsama (Coverage) Yol Planlama – 2D grid, statik engel

Klasik (Boustrophedon, Greedy+A*), RL (PPO, A2C, DQN, DDQN) ve hibrit (RL hedef seçer + A* yol çizer) yöntemlerin
15×15 gridde 3 zorluk seviyesinde karşılaştırması. Rapor: `report/rapor.md`.

## Çalıştırma (Python 3.12, yalnızca numpy/pandas/scipy/matplotlib/seaborn gerekir)
```
pip install -r requirements.txt
python -m unittest discover -s tests            # birim testleri
sh run_training.sh                              # PPO, A2C, hibrit-grid, DDQN, DQN  (~20 dk, tek çekirdek)
python -m planners.rl_train --algo ddqn --env hybrid_compact --steps 300000   # kompakt hibrit
python -m experiments.run_all --n_seeds 100     # results/results.csv, curves.csv
python -m analysis.summary; python -m analysis.stats; python -m analysis.plots
```
Eğitim haritaları seed 10000+, deney haritaları seed 0–99 (ayrık). Tüm yöntemler aynı haritalarda çalışır.
`results/models_v1_noStall/`: ilk (başarısız) ortam tasarımıyla eğitilmiş eski modeller, raporda anlatılan geçmiş için tutuldu.

## Lisans
Kod, eğitilmiş modeller ve sonuç dosyaları [MIT lisansı](LICENSE) altındadır. `LICENSE` içindeki telif satırındaki ad, makaledeki yazar bilgisiyle aynı olacak şekilde güncellenmelidir. Üç ilgili çalışmanın ([1]–[3]) metinleri ve şekilleri bu depoya kopyalanmamıştır; yalnızca atıf yapılmıştır.
