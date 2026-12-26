import pandas as pd

LEVEL_TR = {"easy": "Kolay", "medium": "Orta", "hard": "Zor"}
METHOD_ORDER = ["Boustrophedon", "Greedy+A*", "PPO", "A2C", "DQN", "DDQN", "Hibrit-grid (DDQN+A*)", "Hibrit (DDQN+A*)"]
METRICS = {  # kolon: (Türkçe ad, küçük mü iyi?)
    "coverage": ("Kapsama oranı (%)", False),
    "steps": ("Süre (adım sayısı)", True),
    "path_length": ("İzlenen yol uzunluğu (hareket)", True),
    "repeat_rate": ("Tekrar ziyaret oranı (%)", True),
    "turns": ("Dönüş sayısı", True),
    "time_s": ("Hesaplama süresi (sn)", True),
}


def load(path="results/results.csv"):
    df = pd.read_csv(path)
    df["level"] = pd.Categorical(df["level"], ["easy", "medium", "hard"], ordered=True)
    order = [m for m in METHOD_ORDER if m in set(df["method"])]
    df["method"] = pd.Categorical(df["method"], order, ordered=True)
    return df, order
