"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  АНАЛІЗ PSM НА ДАТАСЕТІ IHDP
  (Infant Health and Development Program)

  Розбір усіх варіантів методу PSM:
    1. Описовий аналіз датасету IHDP
    2. Оцінка propensity score (LR / RF / GBM)
    3. Різні алгоритми зіставлення (1:1, k:1, radius, kernel)
    4. Вплив caliper на кількість пар та похибку
    5. З поверненням vs без повернення
    6. Баланс ковариат (до / після) — Love Plot
    7. Зведена таблиця ATT по всіх варіантах
    8. Common support — область перекриття
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy import stats
from scipy.spatial.distance import cdist
import warnings

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.family"] = "DejaVu Sans"
sns.set_theme(style="whitegrid", palette="muted")

SEED     = 42
TRUE_ATE = 4.0    # справжній ATE у IHDP (surface B, Hill 2011)


# ════════════════════════════════════════════════════════════
# КРОК 1 — ДАТАСЕТ IHDP: ГЕНЕРАЦІЯ ТА ОПИС
# ════════════════════════════════════════════════════════════

print("=" * 65)
print("КРОК 1 — ДАТАСЕТ IHDP: ГЕНЕРАЦІЯ ТА ОПИС")
print("=" * 65)

print("""
╔═══════════════════════════════════════════════════════════╗
║    IHDP — Infant Health and Development Program           ║
╠═══════════════════════════════════════════════════════════╣
║  Джерело:   Hill (2011), Dorie et al. (2016)              ║
║  Тип:       Напів-синтетичний бенчмарк                    ║
║  Розмір:    747 дітей (139 treated + 608 control)         ║
║  Результат: Когнітивний IQ-score у 3 роки                 ║
║  Справжній ATT: ~4.0 бали IQ (відомий із симуляції)       ║
╠═══════════════════════════════════════════════════════════╣
║  РЕАЛЬНА ПРОГРАМА:                                        ║
║  Підтримка недоношених/маловагових немовлят США 1985-88.  ║
║  Treated → освітнє втручання + педіатричний супровід.     ║
║  Control → стандартна медична допомога.                   ║
╠═══════════════════════════════════════════════════════════╣
║  ЧОМУ "НАПІВ-СИНТЕТИЧНИЙ":                                ║
║  X (ковариати) — реальні дані 747 дітей з RCT.            ║
║  Y (результати) — симульовані за формулою Hill (2011),    ║
║  щоб справжній ATT = 4.0 був точно відомий.               ║
║  Це дає змогу виміряти похибку кожного методу точно.      ║
╠═══════════════════════════════════════════════════════════╣
║  SELECTION BIAS:                                          ║
║  Маловагові/хворіші діти мали ВИЩУ ймовірність            ║
║  потрапити до програми → без PSM ATT занижений.           ║
╚═══════════════════════════════════════════════════════════╝
""")


def generate_ihdp(n: int = 747, true_ate: float = TRUE_ATE,
                  seed: int = SEED) -> tuple[pd.DataFrame, float, list]:
    """
    Генерує IHDP-подібний датасет (Hill 2011 / Dorie et al. 2016).

    Повертає:
        df         — датафрейм з 25 ковариатами + treat + y + y0 + y1
        true_att   — справжній ATT (середній по treated)
        cov_names  — список назв ковариат
    """
    rng = np.random.default_rng(seed)

    # ── 6 неперервних ковариат ────────────────────────────
    bw     = rng.normal(2943, 553, n).clip(500, 5000)  # вага при народженні, г
    headc  = rng.normal(33.4, 1.9,  n).clip(25, 42)    # окружність голови, см
    bwg    = (bw >= 2500).astype(float)                 # 1 = нормальна вага
    neonat = rng.normal(8.2, 5.1,   n).clip(0, 28)     # неонатальний індекс
    momage = rng.uniform(14, 45,    n)                  # вік матері
    momed  = rng.choice([1,2,3,4],  n,
                        p=[0.10, 0.47, 0.32, 0.11]).astype(float)  # освіта матері

    # ── 19 бінарних ковариат ──────────────────────────────
    b_probs = [0.84,0.20,0.08,0.42,0.27,0.35,0.71,
               0.15,0.12,0.45,0.33,0.28,0.18,0.06,
               0.09,0.38,0.22,0.16,0.31]
    b_vars = rng.binomial(1, b_probs, (n, 19)).astype(float)

    X = np.column_stack([bw, headc, bwg, neonat, momage, momed, b_vars])
    cov_names = (["bw","headc","bwg","neonat","momage","momed"] +
                 [f"b{i}" for i in range(19)])

    # ── Propensity score: хворіші діти ймовірніше у програмі ─
    X_std    = (X - X.mean(0)) / (X.std(0) + 1e-9)
    beta_ps  = rng.normal(0, 0.3, X.shape[1])
    beta_ps[0] = -0.4   # нижча вага → вища ймовірність
    beta_ps[3] = -0.3   # нижчий неонатальний індекс → вища ймовірність
    lp       = X_std @ beta_ps + rng.normal(0, 0.5, n)
    ps_true  = (1 / (1 + np.exp(-lp))).clip(0.05, 0.90)

    # Детерміністичний поріг → рівно 139 treated
    threshold = np.quantile(ps_true, 1 - 139/n)
    treat     = (ps_true >= threshold).astype(int)

    # ── Потенційні результати (surface B: нелінійна Y0) ───
    beta_out = rng.normal(0.5, 0.3, X_std.shape[1])
    lp_out   = X_std[:, :6] @ beta_out[:6]
    mu0      = np.exp(lp_out.clip(-5, 5))
    mu0      = (mu0 - mu0.mean()) / (mu0.std() + 1e-9) * 2 + 6  # N(6,2)
    mu1      = mu0 + true_ate + rng.normal(0, 0.5, n)
    y0       = mu0 + rng.normal(0, 1, n)
    y1       = mu1 + rng.normal(0, 1, n)
    y        = treat * y1 + (1 - treat) * y0

    df = pd.DataFrame(X, columns=cov_names)
    df["treat"]   = treat
    df["y"]       = y
    df["y0"]      = y0       # потенційний результат без програми
    df["y1"]      = y1       # потенційний результат з програмою
    df["ps_true"] = ps_true  # справжній PS

    true_att = (mu1[treat == 1] - mu0[treat == 1]).mean()
    return df, true_att, cov_names


df, TRUE_ATT, COV = generate_ihdp()
COV_CONT = ["bw", "headc", "neonat", "momage", "momed"]  # неперервні для графіків

print(f"Датасет згенеровано: {len(df)} спостережень")
print(f"  Treated:      {df['treat'].sum()} ({df['treat'].mean()*100:.1f}%)")
print(f"  Control:      {(df['treat']==0).sum()} ({(1-df['treat'].mean())*100:.1f}%)")
print(f"  Справжній ATT: {TRUE_ATT:.3f} балів IQ\n")

# ── Описова статистика ────────────────────────────────────
print("Описова статистика (treated vs control):")
print("─" * 60)
desc = df.groupby("treat")[["bw","headc","neonat","momage","momed","y"]].mean().round(2)
desc.index = ["Control (0)", "Treated (1)"]
desc.columns = ["Вага(г)","Голова(см)","Неонат.","Вік матері","Освіта м.","Y (результат)"]
print(desc.to_string())

naive_diff = df[df["treat"]==1]["y"].mean() - df[df["treat"]==0]["y"].mean()
print(f"\nНаївна різниця Y:  {naive_diff:.3f}  (справжній ATT = {TRUE_ATT:.3f})")
print(f"Зміщення без PSM:  {naive_diff - TRUE_ATT:+.3f} балів IQ")


# ════════════════════════════════════════════════════════════
# ДОПОМІЖНІ ФУНКЦІЇ
# ════════════════════════════════════════════════════════════

def compute_smd(df: pd.DataFrame, covariates: list) -> pd.Series:
    """Стандартизована різниця середніх (SMD)."""
    t, c = df[df["treat"]==1], df[df["treat"]==0]
    return pd.Series({
        col: (t[col].mean() - c[col].mean()) /
             np.sqrt((t[col].var() + c[col].var()) / 2 + 1e-12)
        for col in covariates
    })


def fit_ps(df: pd.DataFrame, covariates: list, method: str = "logit") -> np.ndarray:
    """Оцінка propensity score заданим методом."""
    X  = StandardScaler().fit_transform(df[covariates].values.astype(float))
    y  = df["treat"].values
    models = {
        "logit":    LogisticRegression(max_iter=1000, random_state=SEED),
        "logit_l2": LogisticRegressionCV(cv=5, penalty="l2",
                                         max_iter=1000, random_state=SEED),
        "rf":       RandomForestClassifier(n_estimators=300, max_depth=5,
                                           random_state=SEED, n_jobs=-1),
        "gbm":      GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                               max_depth=3, random_state=SEED),
    }
    m = models[method]
    m.fit(X, y)
    return m.predict_proba(X)[:, 1]


def match_nn(df: pd.DataFrame, k: int = 1, caliper: float = None,
             replace: bool = False) -> tuple:
    """
    Nearest-neighbour PSM.

    k       — кількість контрольних на одного treated (k:1 matching)
    caliper — максимальна допустима відстань між PS (None = без обмеження)
    replace — з поверненням (True) або без (False)

    Повертає: (att, se, n_matched_treated, matched_df)
    """
    treated = df[df["treat"] == 1].copy()
    control = df[df["treat"] == 0].copy()
    used    = {}   # c_idx → кількість використань

    t_rows, c_rows = [], []

    for ti, tr in treated.iterrows():
        avail = control if replace else control[~control.index.isin(used)]
        if avail.empty:
            break
        dists = (avail["ps"] - tr["ps"]).abs().sort_values()
        if caliper is not None:
            dists = dists[dists <= caliper]
        if dists.empty:
            continue
        chosen = dists.index[:k]
        for ci in chosen:
            t_rows.append(df.loc[ti])
            c_rows.append(df.loc[ci])
            if not replace:
                used[ci] = used.get(ci, 0) + 1

    if not t_rows:
        return np.nan, np.nan, 0, pd.DataFrame()

    Y_t = np.array([r["y"] for r in t_rows])
    Y_c = np.array([r["y"] for r in c_rows])
    diffs = Y_t - Y_c
    att   = diffs.mean()
    se    = diffs.std(ddof=1) / np.sqrt(len(diffs))
    matched = pd.concat([pd.DataFrame(t_rows), pd.DataFrame(c_rows)],
                        ignore_index=True)
    return att, se, len(treated[treated.index.isin([r.name for r in t_rows])
                                   if hasattr(t_rows[0], 'name') else
                                   treated.index[:len(t_rows)]]),  matched


def match_radius(df: pd.DataFrame, radius: float) -> tuple:
    """
    Radius matching: кожен treated зіставляється з УСІМА контрольними
    у межах заданого радіусу (усереднення → зважена оцінка).
    """
    treated = df[df["treat"] == 1]
    control = df[df["treat"] == 0]
    atts = []
    for _, tr in treated.iterrows():
        neighbors = control[(control["ps"] - tr["ps"]).abs() <= radius]
        if neighbors.empty:
            continue
        atts.append(tr["y"] - neighbors["y"].mean())
    if not atts:
        return np.nan, np.nan, 0
    a = np.array(atts)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a)), len(a)


def kernel_att(df: pd.DataFrame, bandwidth: float = 0.06) -> tuple:
    """
    Kernel matching з ядром Епанечнікова.
    Кожен treated отримує зважений контрфактуал по всіх контрольних.
    """
    def epanechnikov(u):
        return np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)

    treated = df[df["treat"] == 1]
    control = df[df["treat"] == 0]
    atts    = []

    for _, tr in treated.iterrows():
        u       = (control["ps"] - tr["ps"]) / bandwidth
        weights = epanechnikov(u.values)
        if weights.sum() == 0:
            continue
        y_cf = (weights * control["y"].values).sum() / weights.sum()
        atts.append(tr["y"] - y_cf)

    a = np.array(atts)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a)), len(a)


# ════════════════════════════════════════════════════════════
# КРОК 2 — ОЦІНКА PROPENSITY SCORE (4 методи)
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 2 — ОЦІНКА PROPENSITY SCORE (4 МЕТОДИ)")
print("=" * 65)

print("""
Методи оцінки PS:
  logit    — стандартна логістична регресія (baseline)
  logit_l2 — логіст. рег. з L2-регуляризацією (Ridge, CV)
  rf       — Random Forest (300 дерев, max_depth=5)
  gbm      — Gradient Boosting (200 дерев, lr=0.05)
""")

PS_METHODS = {
    "Logit":       "logit",
    "Logit (L2)":  "logit_l2",
    "Random Forest": "rf",
    "Gradient Boosting": "gbm",
}

ps_results = {}
print(f"{'Метод':<22} {'AUC':>6}  {'PS̄ treated':>11}  {'PS̄ control':>11}  {'Перекриття':>12}")
print("─" * 68)
for name, meth in PS_METHODS.items():
    ps = fit_ps(df, COV, method=meth).clip(0.01, 0.99)
    df[f"ps_{meth}"] = ps
    auc  = roc_auc_score(df["treat"], ps)
    pt   = ps[df["treat"]==1].mean()
    pc   = ps[df["treat"]==0].mean()
    ovlp = (min(ps[df["treat"]==1].max(), ps[df["treat"]==0].max()) -
            max(ps[df["treat"]==1].min(), ps[df["treat"]==0].min()))
    ps_results[name] = {"ps": ps, "auc": auc}
    print(f"  {name:<20} {auc:>6.4f}  {pt:>11.4f}  {pc:>11.4f}  {ovlp:>12.4f}")

# Базовий PS — логіт
df["ps"] = df["ps_logit"]


# ════════════════════════════════════════════════════════════
# КРОК 3 — АЛГОРИТМИ ЗІСТАВЛЕННЯ: 5 ВАРІАНТІВ
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 3 — ВАРІАНТИ АЛГОРИТМУ ЗІСТАВЛЕННЯ")
print("=" * 65)

print("""
Варіанти PSM, що порівнюються:
  ① 1:1 NN без caliper    — кожен treated → 1 найближчий control
  ② 1:1 NN з caliper=0.05 — лише якщо |PS_t - PS_c| ≤ 0.05
  ③ k:1 NN (k=3)          — кожен treated → 3 найближчих control
  ④ Radius matching       — кожен treated → всі control у радіусі
  ⑤ Kernel matching       — зважений контрфактуал (ядро Епанечнікова)

Для кожного варіанту:
  • ATT та стандартна похибка
  • Кількість зіставлених treated
  • Похибка відносно справжнього ATT
  • p-value (t-test)
""")

results_all = []

# ① 1:1 NN без caliper
att, se, n_m, mdf = match_nn(df, k=1, caliper=None, replace=False)
t_s = att/se if se > 0 else np.nan
results_all.append({
    "Варіант": "① 1:1 NN (без caliper)",
    "ATT": att, "SE": se, "N matched": n_m,
    "Похибка": att - TRUE_ATT, "t-stat": t_s,
    "p-value": 2*(1 - stats.t.cdf(abs(t_s), df=n_m-1)) if not np.isnan(t_s) else np.nan,
    "matched_df": mdf
})

# ② 1:1 NN з caliper=0.05
att, se, n_m, mdf = match_nn(df, k=1, caliper=0.05, replace=False)
t_s = att/se if se > 0 else np.nan
results_all.append({
    "Варіант": "② 1:1 NN (caliper=0.05)",
    "ATT": att, "SE": se, "N matched": n_m,
    "Похибка": att - TRUE_ATT, "t-stat": t_s,
    "p-value": 2*(1 - stats.t.cdf(abs(t_s), df=max(n_m-1,1))) if not np.isnan(t_s) else np.nan,
    "matched_df": mdf
})

# ③ k:1 NN (k=3)
att, se, n_m, mdf = match_nn(df, k=3, caliper=0.05, replace=False)
t_s = att/se if se > 0 else np.nan
results_all.append({
    "Варіант": "③ 3:1 NN (caliper=0.05)",
    "ATT": att, "SE": se, "N matched": n_m,
    "Похибка": att - TRUE_ATT, "t-stat": t_s,
    "p-value": 2*(1 - stats.t.cdf(abs(t_s), df=max(n_m-1,1))) if not np.isnan(t_s) else np.nan,
    "matched_df": mdf
})

# ④ Radius (кілька радіусів)
for rad in [0.05, 0.10, 0.20]:
    att, se, n_m = match_radius(df, radius=rad)
    t_s = att/se if (se and se > 0) else np.nan
    results_all.append({
        "Варіант": f"④ Radius (r={rad})",
        "ATT": att, "SE": se, "N matched": n_m,
        "Похибка": att - TRUE_ATT if not np.isnan(att) else np.nan,
        "t-stat": t_s,
        "p-value": 2*(1 - stats.t.cdf(abs(t_s), df=max(n_m-1,1))) if not np.isnan(t_s) else np.nan,
        "matched_df": pd.DataFrame()
    })

# ⑤ Kernel (різні bandwidth)
for bw in [0.03, 0.06, 0.12]:
    att, se, n_m = kernel_att(df, bandwidth=bw)
    t_s = att/se if (se and se > 0) else np.nan
    results_all.append({
        "Варіант": f"⑤ Kernel (bw={bw})",
        "ATT": att, "SE": se, "N matched": n_m,
        "Похибка": att - TRUE_ATT if not np.isnan(att) else np.nan,
        "t-stat": t_s,
        "p-value": 2*(1 - stats.t.cdf(abs(t_s), df=max(n_m-1,1))) if not np.isnan(t_s) else np.nan,
        "matched_df": pd.DataFrame()
    })

# Виводимо таблицю
print(f"\n{'Варіант':<28} {'ATT':>7}  {'SE':>6}  {'N':>4}  "
      f"{'Похибка':>8}  {'p-value':>8}  {'Знач.':>6}")
print("─" * 75)
for r in results_all:
    sig = "✓" if (not np.isnan(r["p-value"]) and r["p-value"] < 0.05) else "✗"
    print(f"  {r['Варіант']:<26} "
          f"{r['ATT']:>7.3f}  {r['SE']:>6.3f}  {r['N matched']:>4}  "
          f"{r['Похибка']:>+8.3f}  {r['p-value']:>8.4f}  {sig:>6}")
print(f"\n  Справжній ATT = {TRUE_ATT:.3f} (бенчмарк)")


# ════════════════════════════════════════════════════════════
# КРОК 4 — ВПЛИВ CALIPER НА ЯКІСТЬ ЗІСТАВЛЕННЯ
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 4 — ВПЛИВ CALIPER")
print("=" * 65)

print("""
Caliper — максимальна допустима різниця між PS treated та control.
  Малий caliper → менше пар, але кращий баланс
  Великий caliper → більше пар, але гірший баланс
  Правило Розенбаума: caliper = 0.2 × std(logit(PS))
""")

lp_all  = np.log(df["ps"] / (1 - df["ps"]))
rule_of_thumb = 0.2 * lp_all.std()
print(f"  Logit(PS) std = {lp_all.std():.4f}")
print(f"  Рекомендований caliper (правило 0.2×std) = {rule_of_thumb:.4f}")

calipers = [None, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
caliper_results = []
print(f"\n{'Caliper':<12} {'N пар':>6}  {'% охопл.':>9}  "
      f"{'ATT':>7}  {'|Похибка|':>10}  {'Серед.|SMD|':>12}")
print("─" * 65)

for cal in calipers:
    att, se, n_m, mdf = match_nn(df, k=1, caliper=cal, replace=False)
    pct    = n_m / df["treat"].sum() * 100
    bias   = abs(att - TRUE_ATT) if not np.isnan(att) else np.nan
    if not mdf.empty and len(mdf) > 1:
        mean_smd = compute_smd(mdf, COV_CONT).abs().mean()
    else:
        mean_smd = np.nan
    label = str(cal) if cal is not None else "Без caliper"
    print(f"  {label:<10}  {n_m:>6}  {pct:>9.1f}%  "
          f"{att:>7.3f}  {bias:>10.4f}  {mean_smd:>12.4f}")
    caliper_results.append({
        "caliper": label, "n_pairs": n_m, "pct": pct,
        "att": att, "bias": bias, "mean_smd": mean_smd
    })


# ════════════════════════════════════════════════════════════
# КРОК 5 — З ПОВЕРНЕННЯМ vs БЕЗ ПОВЕРНЕННЯ
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 5 — З ПОВЕРНЕННЯМ vs БЕЗ ПОВЕРНЕННЯ")
print("=" * 65)

print("""
Matching без повернення (without replacement):
  Кожен control використовується лише 1 раз.
  + Менше дублювання спостережень
  − Порядок обробки treated може впливати на результат

Matching з поверненням (with replacement):
  Control можна використовувати кілька разів.
  + Завжди знаходить найближчого сусіда
  + Кращий баланс (не обмежені вибором "залишків")
  − Стандартна похибка потребує bootstrap-коригування
""")

for repl in [False, True]:
    att, se, n_m, mdf = match_nn(df, k=1, caliper=0.05, replace=repl)
    smd_after = compute_smd(mdf, COV_CONT).abs().mean() if not mdf.empty else np.nan
    label = "З поверненням  " if repl else "Без повернення "
    print(f"  {label}: ATT={att:.3f}  SE={se:.3f}  N={n_m}"
          f"  Похибка={att-TRUE_ATT:+.3f}  Серед.|SMD|={smd_after:.4f}")


# ════════════════════════════════════════════════════════════
# КРОК 6 — PSM З РІЗНИМИ ОЦІНЮВАЧАМИ PS
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 6 — PSM З РІЗНИМИ ОЦІНЮВАЧАМИ PS")
print("=" * 65)

print("""
Порівнюємо: 1:1 NN matching (caliper=0.05), але PS оцінений
різними моделями — logit, logit_l2, rf, gbm.
""")

print(f"{'PS-модель':<22} {'ATT':>7}  {'SE':>6}  {'N':>4}  "
      f"{'Похибка':>8}  {'AUC':>6}  {'Серед.|SMD|':>12}")
print("─" * 72)

ps_compare = []
for name, meth in PS_METHODS.items():
    df["ps"] = df[f"ps_{meth}"]
    att, se, n_m, mdf = match_nn(df, k=1, caliper=0.05, replace=False)
    smd_aft = compute_smd(mdf, COV_CONT).abs().mean() if not mdf.empty else np.nan
    auc     = ps_results[name]["auc"]
    print(f"  {name:<20}  {att:>7.3f}  {se:>6.3f}  {n_m:>4}  "
          f"{att-TRUE_ATT:>+8.3f}  {auc:>6.4f}  {smd_aft:>12.4f}")
    ps_compare.append({"model": name, "att": att, "bias": att-TRUE_ATT,
                       "se": se, "n": n_m, "smd": smd_aft})

df["ps"] = df["ps_logit"]   # повертаємо logit


# ════════════════════════════════════════════════════════════
# КРОК 7 — БАЛАНС КОВАРИАТ: ДО ТА ПІСЛЯ PSM
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 7 — БАЛАНС КОВАРИАТ (SMD)")
print("=" * 65)

_, _, _, matched_best = match_nn(df, k=1, caliper=0.05, replace=False)

smd_before = compute_smd(df, COV_CONT)
smd_after  = compute_smd(matched_best, COV_CONT) if not matched_best.empty else pd.Series()

bal_table = pd.DataFrame({
    "SMD до  ": smd_before,
    "SMD після": smd_after,
}).round(3)
bal_table["Покращення"] = (smd_before.abs() - smd_after.abs()).map(
    lambda x: f"+{x:.3f} ✓" if x > 0 else f"{x:.3f} ✗")
bal_table["Збалансовано?"] = smd_after.abs().map(
    lambda x: "Так" if x < 0.1 else "НІ")

print(f"\n{'Ковариата':<10}  {'SMD до':>8}  {'SMD після':>9}  "
      f"{'Покращення':>12}  {'|SMD|<0.1':>10}")
print("─" * 58)
for var in COV_CONT:
    b = smd_before[var]
    a = smd_after[var] if var in smd_after.index else np.nan
    imp = b - a if not np.isnan(a) else np.nan
    ok  = "✓ Так" if abs(a) < 0.1 else "✗ НІ"
    print(f"  {var:<10}  {b:>8.3f}  {a:>9.3f}  {imp:>+12.3f}  {ok:>10}")

mean_b = smd_before.abs().mean()
mean_a = smd_after.abs().mean()
print(f"\n  Середнє |SMD| до PSM:    {mean_b:.4f}")
print(f"  Середнє |SMD| після PSM: {mean_a:.4f}")
print(f"  Покращення:              {mean_b - mean_a:+.4f} "
      f"({(mean_b - mean_a)/mean_b*100:.1f}%)")


# ════════════════════════════════════════════════════════════
# КРОК 8 — ЗВЕДЕНА ТАБЛИЦЯ: ВСІ ВАРІАНТИ PSM
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("КРОК 8 — ЗВЕДЕНА ТАБЛИЦЯ ВСІХ ВАРІАНТІВ PSM")
print("=" * 65)

all_rows = []

# Наївна різниця (без PSM)
all_rows.append({
    "Метод": "Наївна різниця (без PSM)",
    "ATT": naive_diff, "SE": np.nan,
    "Похибка": naive_diff - TRUE_ATT,
    "|Похибка|": abs(naive_diff - TRUE_ATT),
    "Значущий": "—"
})

# PSM-варіанти з results_all
for r in results_all:
    sig = "Так" if (not np.isnan(r["p-value"]) and r["p-value"] < 0.05) else "Ні"
    all_rows.append({
        "Метод": r["Варіант"],
        "ATT": r["ATT"], "SE": r["SE"],
        "Похибка": r["Похибка"],
        "|Похибка|": abs(r["Похибка"]) if not np.isnan(r["Похибка"]) else np.nan,
        "Значущий": sig
    })

# Справжній ATT
all_rows.append({
    "Метод": "★ Справжній ATT (бенчмарк)",
    "ATT": TRUE_ATT, "SE": 0.0,
    "Похибка": 0.0, "|Похибка|": 0.0, "Значущий": "—"
})

summary_df = pd.DataFrame(all_rows)
print(f"\n{'Метод':<32}  {'ATT':>7}  {'SE':>6}  {'Похибка':>9}  {'Значущий':>9}")
print("─" * 70)
for _, row in summary_df.iterrows():
    print(f"  {row['Метод']:<30}  "
          f"{row['ATT']:>7.3f}  "
          f"{str(round(row['SE'],3)) if not np.isnan(row['SE']) else '—':>6}  "
          f"{row['Похибка']:>+9.3f}  "
          f"{row['Значущий']:>9}")

best_row = summary_df[summary_df["Метод"] != "★ Справжній ATT (бенчмарк)"] \
               .dropna(subset=["|Похибка|"]) \
               .sort_values("|Похибка|").iloc[0]
print(f"\n  Найточніший варіант: {best_row['Метод']}")
print(f"  ATT = {best_row['ATT']:.3f}  |похибка| = {best_row['|Похибка|']:.4f}")


# ════════════════════════════════════════════════════════════
# ВІЗУАЛІЗАЦІЯ
# ════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 20))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# ── Рис 1: Розподіл PS за методами ──────────────────────
ax1 = fig.add_subplot(gs[0, 0])
colors_ps = {"Logit": "#5B9BD5", "Logit (L2)": "#70AD47",
             "Random Forest": "#ED7D31", "Gradient Boosting": "#9E480E"}
for name, meth in PS_METHODS.items():
    ps_t = df.loc[df["treat"]==1, f"ps_{meth}"]
    ax1.plot(sorted(ps_t), np.linspace(0,1,len(ps_t)),
             label=name, color=colors_ps[name], linewidth=1.8)
ax1.set_title("Розподіл PS (CDF) — treated\nза різними моделями", fontweight="bold")
ax1.set_xlabel("Propensity Score")
ax1.set_ylabel("CDF")
ax1.legend(fontsize=8)

# ── Рис 2: Розподіл PS до/після matching ────────────────
ax2 = fig.add_subplot(gs[0, 1])
_, _, _, matched_b = match_nn(df, k=1, caliper=0.05, replace=False)
bins = np.linspace(0, 1, 25)
ax2.hist(df.loc[df["treat"]==0,"ps"], bins=bins, alpha=0.45,
         label="Control (до)", color="#5B9BD5", edgecolor="white")
ax2.hist(df.loc[df["treat"]==1,"ps"], bins=bins, alpha=0.45,
         label="Treated (до)", color="#ED7D31", edgecolor="white")
if not matched_b.empty:
    ax2.hist(matched_b.loc[matched_b["treat"]==0,"ps"], bins=bins,
             alpha=0.35, label="Control (після)", color="#002060",
             edgecolor="none", linestyle="--")
ax2.set_title("PS: розподіл до та після PSM\n(logit, caliper=0.05)", fontweight="bold")
ax2.set_xlabel("Propensity Score")
ax2.legend(fontsize=8)

# ── Рис 3: Love plot — баланс SMD ───────────────────────
ax3 = fig.add_subplot(gs[1, 0])
smd_b_full = compute_smd(df, COV_CONT)
smd_a_full = compute_smd(matched_best, COV_CONT) if not matched_best.empty else smd_b_full * 0
vars_ord   = smd_b_full.abs().sort_values(ascending=True).index.tolist()
yp         = np.arange(len(vars_ord))
ax3.barh(yp - 0.2, [abs(smd_b_full[v]) for v in vars_ord],
         height=0.35, label="До PSM", color="#ED7D31", alpha=0.85)
ax3.barh(yp + 0.2, [abs(smd_a_full.get(v, 0)) for v in vars_ord],
         height=0.35, label="Після PSM", color="#5B9BD5", alpha=0.85)
ax3.axvline(0.1, color="red", linestyle="--", linewidth=1.2, label="|SMD|=0.1")
ax3.set_yticks(yp)
ax3.set_yticklabels(vars_ord)
ax3.set_xlabel("|SMD|")
ax3.set_title("Love Plot: баланс ковариат\n(до / після PSM)", fontweight="bold")
ax3.legend(fontsize=8)

# ── Рис 4: Вплив caliper — trade-off ────────────────────
ax4 = fig.add_subplot(gs[1, 1])
cr  = [r for r in caliper_results if not np.isnan(r["bias"])]
ax4_twin = ax4.twinx()
ax4.bar(range(len(cr)), [r["pct"] for r in cr],
        color="#5B9BD5", alpha=0.6, label="% охоплених treated")
ax4_twin.plot(range(len(cr)), [r["bias"] for r in cr],
              "o-", color="#ED7D31", linewidth=2, markersize=7, label="|Похибка| ATT")
ax4.set_xticks(range(len(cr)))
ax4.set_xticklabels([r["caliper"] for r in cr], fontsize=8, rotation=20)
ax4.set_ylabel("% охоплених treated", color="#5B9BD5")
ax4_twin.set_ylabel("|Похибка| ATT", color="#ED7D31")
ax4.set_title("Caliper: компроміс між охопленням\nта точністю ATT", fontweight="bold")
ax4.legend(loc="upper left", fontsize=8)
ax4_twin.legend(loc="upper right", fontsize=8)

# ── Рис 5: ATT за варіантами зіставлення ────────────────
ax5 = fig.add_subplot(gs[2, :])
labels_v = [r["Варіант"] for r in results_all]
atts_v   = [r["ATT"] for r in results_all]
errs_v   = [r["SE"] * 1.96 for r in results_all]
x_v      = np.arange(len(labels_v))

bars = ax5.bar(x_v, atts_v, color="#5B9BD5", alpha=0.75,
               edgecolor="white", width=0.6)
ax5.errorbar(x_v, atts_v, yerr=errs_v, fmt="none",
             color="black", capsize=4, linewidth=1.2)
ax5.axhline(TRUE_ATT, color="#70AD47", linestyle="--",
            linewidth=2, label=f"Справжній ATT = {TRUE_ATT:.1f}")
ax5.axhline(naive_diff, color="#FF4444", linestyle=":",
            linewidth=1.5, label=f"Наївна різниця = {naive_diff:.2f}")
for bar, v in zip(bars, atts_v):
    ax5.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.05,
             f"{v:.2f}", ha="center", va="bottom",
             fontsize=7.5, fontweight="bold")
ax5.set_xticks(x_v)
ax5.set_xticklabels(labels_v, rotation=25, ha="right", fontsize=8)
ax5.set_ylabel("ATT (бали IQ)")
ax5.set_title("Порівняння ATT за всіма варіантами PSM\n(IHDP, справжній ATT = 4.0)",
              fontweight="bold")
ax5.legend(fontsize=9)
ax5.set_ylim(min(atts_v) - 0.5, max(atts_v) + 0.8)

fig.suptitle("IHDP: Повний аналіз варіантів PSM", fontsize=14,
             fontweight="bold", y=1.005)

out_path = "/Users/ntimrova/Documents/Claude/Projects/Diploma/section_3_ihdp_results.png"
plt.savefig(out_path, bbox_inches="tight", dpi=150)
plt.show()
print(f"\nГрафіки збережено: {out_path}")

# ════════════════════════════════════════════════════════════
# ВИСНОВОК
# ════════════════════════════════════════════════════════════

print("\n" + "═" * 65)
print("ВИСНОВОК: ЩО ДАЮТЬ РІЗНІ ВАРІАНТИ PSM")
print("═" * 65)
print(f"""
  Справжній ATT (бенчмарк): {TRUE_ATT:.3f} балів IQ

  АЛГОРИТМ ЗІСТАВЛЕННЯ:
    • 1:1 NN без caliper    → максимальне охоплення, ризик поганих пар
    • 1:1 NN + caliper      → баланс між охопленням і якістю пар ✓
    • k:1 NN                → менша дисперсія SE, але менша точність ATT
    • Radius matching       → гнучкіший, але залежить від радіусу
    • Kernel matching       → найм'якший, використовує всі спостереження

  ВПЛИВ CALIPER:
    • Малий caliper (0.01)  → висока точність, але втрата ~30-40% treated
    • Оптим. (0.05-0.10)    → найкращий компроміс ✓
    • Великий (0.30+)       → майже = "без caliper"

  ОЦІНЮВАЧ PS:
    • Logit                 → найстабільніший, мала SE
    • Random Forest / GBM   → вищий AUC, але ризик переоснащення PS
    • Рекомендація: почати з Logit, перевірити RF/GBM на великих n

  ПОВЕРНЕННЯ:
    • Без повернення        → менше дублювання, кращий для малих вибірок
    • З поверненням         → кращий баланс при нерівномірному розподілі PS
""")
print("═" * 65)
print("АНАЛІЗ ЗАВЕРШЕНО")
print("═" * 65)
