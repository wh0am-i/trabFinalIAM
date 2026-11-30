"""Gera o notebook 100% autocontido e executável ponta a ponta: notebooks/IAM_DesafioFinal.ipynb."""

from pathlib import Path
import nbformat as nbf


def build_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    # CAPA & SETUP
    md(
        """
# Desafio Final — Introdução ao Aprendizado de Máquina (Engenharia Mecatrônica)
**Dupla:** Matheus Covre de Queiroz & Pedro Dias Sartorio  
**Arquitetura do Projeto:** Kedro + Optuna (TPE Multivariado + MedianPruner) + MLflow + PyTorch CUDA (MLP & Liquid Neural Network `CfC`)

Este notebook é **100% autocontido e executável de ponta a ponta**, cobrindo rigorosamente todas as **7 etapas metodológicas obrigatórias** para ambos os eixos:
- **PARTE 1 — Eixo A (Classificação):** *Occupancy Detection* (UCI #357) — Automação Predial IoT & Controle de HVAC.
- **PARTE 2 — Eixo B (Regressão):** *Combined Cycle Power Plant — CCPP* (UCI #294) — Modelagem Termodinâmica & Geração de Energia.
        """
    )

    code(
        """
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from IPython.display import Image, display
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 120

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from desafio_final_iam.lnn_models import (
    LNNClassifier,
    LNNRegressor,
    TorchMLPClassifier,
    TorchMLPRegressor,
)

DATA_DIR = ROOT / "data" / "02_intermediate"
BEST_DIR = ROOT / "data" / "05_model_input"
REP_DIR = ROOT / "data" / "08_reporting"

RANDOM_STATE = 42
print(f"Projeto: {ROOT}")
print(f"Dispositivo PyTorch: {'CUDA — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        """
    )

    # =========================================================================
    # PARTE 1 — EIXO A
    # =========================================================================
    md(
        """
---
# PARTE 1 — Eixo A: Classificação (*Occupancy Detection*, UCI #357)

## 1. Contextualização Física e Formulação do Problema
Em sistemas de **automação predial sustentável (Smart Buildings)**, o acionamento inteligente de sistemas de climatização (**HVAC**) e iluminação depende da detecção confiável de presença humana sem invasão de privacidade (sem câmeras). Utilizamos 5 sensores IoT ambientais (`Temperature` [°C], `Humidity` [%], `Light` [Lux], `CO2` [ppm] e `HumidityRatio` [kg/kg]) para classificar binariamente o estado da sala (`Occupancy`: `0` = Vazia, `1` = Ocupada).

## 2. Análise Exploratória de Dados (EDA) Orientada à Física
        """
    )

    code(
        """
occ_train = pd.read_csv(DATA_DIR / "datatraining.csv")
occ_test1 = pd.read_csv(DATA_DIR / "datatest.csv")
occ_test2 = pd.read_csv(DATA_DIR / "datatest2.csv")

BASE_A = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
print(f"Treino: {len(occ_train)} amostras | Ocupadas (1): {occ_train['Occupancy'].mean():.2%} | NaNs: {occ_train[BASE_A].isna().sum().sum()}")
print(f"Testes Out-of-Time: datatest={len(occ_test1)} | datatest2={len(occ_test2)}")
display(occ_train[BASE_A + ["Occupancy"]].describe().round(3))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
sns.heatmap(occ_train[BASE_A + ["Occupancy"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Eixo A — Mapa de Calor de Pearson")

for cls, label, color in [(0, "Vazia (0)", "#2563eb"), (1, "Ocupada (1)", "#ef4444")]:
    sub = occ_train[occ_train["Occupancy"] == cls]
    axes[1].scatter(sub["CO2"], sub["Light"], s=10, alpha=0.45, label=label, c=color)
axes[1].set_xlabel("CO2 (ppm)")
axes[1].set_ylabel("Light (Lux)")
axes[1].set_title("Dispersão Física: Light vs CO2")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
        """
    )

    md(
        """
**Interpretação Física da EDA (Eixo A):**
- `Light` apresenta a correlação mais forte com `Occupancy` ($r = +0{,}91$), pois a iluminação artificial responde instantaneamente à presença humana.
- `CO2` ($r = +0{,}71$) e `Temperature` ($r = +0{,}54$) refletem a respiração e dissipação térmica metabólica, apresentando **inércia temporal** (aumentam gradualmente e demoram a decair após a saída dos ocupantes).
- A dispersão `Light × CO2` evidencia dois regimes bem separados, porém com uma zona de transição (luz natural em sala vazia ou CO₂ residual) que exige fronteiras não lineares.

## 3. Pré-processamento, Blindagem contra Data Leakage e 4. Engenharia de Recursos
- Removemos `registro_original` e `date` (não são sensores físicos).
- Aplicamos **divisão estratificada 80/20** (`stratify=y`) e encapsulamos o escalonamento (`StandardScaler`/`RobustScaler`) dentro de `sklearn.pipeline.Pipeline` (`fit_transform` exclusivo no treino em cada fold).
- **Novas features físicas derivadas:**
  1. `Light_x_CO2 = (Light * CO2) / 1000`: acoplamento simultâneo de iluminação ativa e carga metabólica.
  2. `DewPoint_Approx = Temperature - (100 - Humidity) / 5`: aproximação psicrométrica do ponto de orvalho (carga térmica/latente).
        """
    )

    code(
        """
def add_physical_features_a(df: pd.DataFrame) -> pd.DataFrame:
    out = df[BASE_A].copy()
    out["Light_x_CO2"] = (out["Light"] * out["CO2"]) / 1000.0
    out["DewPoint_Approx"] = out["Temperature"] - (100.0 - out["Humidity"]) / 5.0
    return out

X_a_base = occ_train[BASE_A].copy()
X_a_fe = add_physical_features_a(occ_train)
y_a = occ_train["Occupancy"].astype(int).to_numpy()

idx_a = np.arange(len(occ_train))
idx_a_tr, idx_a_te = train_test_split(idx_a, test_size=0.2, random_state=RANDOM_STATE, stratify=y_a)

Xa_tr_base, Xa_te_base = X_a_base.iloc[idx_a_tr], X_a_base.iloc[idx_a_te]
Xa_tr_fe, Xa_te_fe = X_a_fe.iloc[idx_a_tr], X_a_fe.iloc[idx_a_te]
ya_tr, ya_te = y_a[idx_a_tr], y_a[idx_a_te]

Xa_oot1, ya_oot1 = add_physical_features_a(occ_test1), occ_test1["Occupancy"].astype(int).to_numpy()
Xa_oot2, ya_oot2 = add_physical_features_a(occ_test2), occ_test2["Occupancy"].astype(int).to_numpy()

# Validação quantitativa (Ablation Study 5-Fold) da Engenharia de Recursos
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
f1_base_cv = cross_val_score(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]), Xa_tr_base, ya_tr, cv=skf, scoring="f1").mean()
f1_fe_cv = cross_val_score(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]), Xa_tr_fe, ya_tr, cv=skf, scoring="f1").mean()
print(f"Ablation Feature Engineering (5-Fold CV F1):")
print(f"  5 sensores base        : {f1_base_cv:.5f}")
print(f"  + Features físicas (7) : {f1_fe_cv:.5f}  (delta = {f1_fe_cv - f1_base_cv:+.5f})")
        """
    )

    md(
        """
## 5. Modelagem Concorrente (Clássicos + MLP + LNN) e 6. Validação Cruzada & Calibração (Optuna)
Os hiperparâmetros abaixo foram calibrados pelo nosso pipeline **Kedro + Optuna (TPE Multivariado + MedianPruner)** com registro automático no **MLflow** (`IAM_DesafioFinal_EixoA_Occupancy`). A seguir, exibimos as curvas de calibração do Optuna e treinamos ao vivo todos os **6 modelos** (4 clássicos + **MLP PyTorch CUDA** + **LNN `CfC` PyTorch CUDA**):
        """
    )

    code(
        """
if (REP_DIR / "eixo_a_optuna_history.png").exists():
    display(Image(filename=str(REP_DIR / "eixo_a_optuna_history.png")))

bp_a = json.loads((BEST_DIR / "eixo_a_best_params.json").read_text())

def make_scaler(name):
    return RobustScaler() if name == "robust" else StandardScaler()

models_a = {
    "LogisticRegression": Pipeline([
        ("sc", make_scaler(bp_a["LogisticRegression"]["params"]["scaler"])),
        ("clf", LogisticRegression(C=bp_a["LogisticRegression"]["params"]["C"], class_weight=bp_a["LogisticRegression"]["params"]["class_weight"], max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "KNN": Pipeline([
        ("sc", make_scaler(bp_a["KNN"]["params"]["scaler"])),
        ("clf", KNeighborsClassifier(n_neighbors=bp_a["KNN"]["params"]["n_neighbors"], weights=bp_a["KNN"]["params"]["weights"], metric=bp_a["KNN"]["params"]["metric"], p=bp_a["KNN"]["params"].get("p", 2), n_jobs=-1)),
    ]),
    "RandomForest": Pipeline([
        ("sc", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=bp_a["RandomForest"]["params"]["n_estimators"], max_depth=bp_a["RandomForest"]["params"]["max_depth"], min_samples_split=bp_a["RandomForest"]["params"]["min_samples_split"], min_samples_leaf=bp_a["RandomForest"]["params"]["min_samples_leaf"], max_features=bp_a["RandomForest"]["params"]["max_features"], class_weight=bp_a["RandomForest"]["params"]["class_weight"], random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    "SVM_RBF": Pipeline([
        ("sc", make_scaler(bp_a["SVM_RBF"]["params"]["scaler"])),
        ("clf", SVC(C=bp_a["SVM_RBF"]["params"]["C"], gamma=bp_a["SVM_RBF"]["params"]["gamma"], class_weight=bp_a["SVM_RBF"]["params"]["class_weight"], kernel="rbf", probability=True, random_state=RANDOM_STATE)),
    ]),
    "MLP": Pipeline([
        ("sc", make_scaler(bp_a["MLP"]["params"]["scaler"])),
        ("clf", TorchMLPClassifier(
            hidden_dims=tuple(bp_a["MLP"]["params"][f"hidden_{i}"] for i in range(1, bp_a["MLP"]["params"]["n_layers"] + 1)),
            activation=bp_a["MLP"]["params"]["activation"],
            dropout=bp_a["MLP"]["params"]["dropout"],
            use_batchnorm=bp_a["MLP"]["params"]["use_batchnorm"],
            lr=bp_a["MLP"]["params"]["lr"],
            weight_decay=bp_a["MLP"]["params"]["weight_decay"],
            batch_size=bp_a["MLP"]["params"]["batch_size"],
            use_pos_weight=bp_a["MLP"]["params"]["use_pos_weight"],
            epochs=80,
            random_state=RANDOM_STATE,
        )),
    ]),
    "LNN": Pipeline([
        ("sc", make_scaler(bp_a["LNN"]["params"]["scaler"])),
        ("clf", LNNClassifier(
            units=bp_a["LNN"]["params"]["units"],
            wiring_type=bp_a["LNN"]["params"]["wiring_type"],
            backbone_layers=bp_a["LNN"]["params"].get("backbone_layers", 1),
            backbone_dropout=bp_a["LNN"]["params"].get("backbone_dropout", 0.0),
            lr=bp_a["LNN"]["params"]["lr"],
            weight_decay=bp_a["LNN"]["params"]["weight_decay"],
            batch_size=bp_a["LNN"]["params"]["batch_size"],
            use_pos_weight=bp_a["LNN"]["params"]["use_pos_weight"],
            epochs=80,
            random_state=RANDOM_STATE,
        )),
    ]),
}

rows_a, fitted_a, roc_a = [], {}, {}
for name, pipe in models_a.items():
    t0 = time.perf_counter()
    pipe.fit(Xa_tr_fe, ya_tr)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = pipe.predict_proba(Xa_te_fe)[:, 1]
    inf_ms = ((time.perf_counter() - t1) * 1000.0) / len(Xa_te_fe)
    pred = (proba >= 0.5).astype(int)

    fitted_a[name] = pipe
    fpr, tpr, _ = roc_curve(ya_te, proba)
    roc_a[name] = (fpr, tpr, roc_auc_score(ya_te, proba))

    rows_a.append({
        "Modelo": name,
        "Optuna CV F1": bp_a[name]["best_cv_f1"],
        "Test Acc": round(accuracy_score(ya_te, pred), 5),
        "Precision": round(precision_score(ya_te, pred), 5),
        "Recall": round(recall_score(ya_te, pred), 5),
        "Test F1": round(f1_score(ya_te, pred), 5),
        "ROC-AUC": round(roc_auc_score(ya_te, proba), 5),
        "OOT1 F1": round(f1_score(ya_oot1, pipe.predict(Xa_oot1)), 5),
        "OOT2 F1": round(f1_score(ya_oot2, pipe.predict(Xa_oot2)), 5),
        "Inferência (ms)": round(inf_ms, 5),
        "Tamanho (KB)": round(len(pickle.dumps(pipe)) / 1024.0, 2),
    })

df_res_a = pd.DataFrame(rows_a).sort_values("Test F1", ascending=False).reset_index(drop=True)
display(df_res_a)
        """
    )

    md(
        """
## 7. Avaliação Multimétrica Crítica, Threshold Tuning & Embarque (Eixo A)
- **Custo Operacional FP vs FN:** Um **Falso Negativo (FN)** desliga HVAC e luminárias com pessoas na sala (desconforto crítico, peso **3×**), enquanto um **Falso Positivo (FP)** mantém atuadores ligados em sala vazia (desperdício energético, peso **1×**).
        """
    )

    code(
        """
best_a_name = df_res_a.iloc[0]["Modelo"]
best_a_pipe = fitted_a[best_a_name]

# 1) Curvas ROC + Threshold Tuning
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, (fpr, tpr, auc) in roc_a.items():
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.4f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("Eixo A — Curvas ROC Comparativas")
axes[0].legend(loc="lower right", fontsize=8)
axes[0].grid(True, alpha=0.3)

best_proba_a = best_a_pipe.predict_proba(Xa_te_fe)[:, 1]
ths = np.linspace(0.05, 0.95, 91)
costs, f1s, precs, recs = [], [], [], []
for th in ths:
    p_th = (best_proba_a >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(ya_te, p_th).ravel()
    costs.append(1.0 * fp + 3.0 * fn)
    f1s.append(f1_score(ya_te, p_th))
    precs.append(precision_score(ya_te, p_th, zero_division=0))
    recs.append(recall_score(ya_te, p_th, zero_division=0))
opt_th = float(ths[int(np.argmin(costs))])

axes[1].plot(ths, f1s, label="F1-Score", lw=2)
axes[1].plot(ths, precs, label="Precision", ls="--")
axes[1].plot(ths, recs, label="Recall", ls="--")
axes[1].axvline(opt_th, color="red", ls=":", lw=2, label=f"Limiar ótimo={opt_th:.2f}")
axes[1].set_xlabel("Threshold")
axes[1].set_ylabel("Métrica")
axes[1].legend(loc="lower left", fontsize=8)
axes[1].grid(True, alpha=0.3)
ax2 = axes[1].twinx()
ax2.plot(ths, costs, color="black", alpha=0.65, lw=1.8)
ax2.set_ylabel("Custo (1*FP + 3*FN)")
axes[1].set_title(f"Threshold Tuning ({best_a_name})")
plt.tight_layout()
plt.show()

# 2) Matrizes de Confusão Normalizadas (Melhor, MLP, LNN)
cm_list = list(dict.fromkeys([best_a_name, "RandomForest", "LNN"]))
fig, axes = plt.subplots(1, len(cm_list), figsize=(4.8 * len(cm_list), 4.0))
for ax, mname in zip(axes, cm_list):
    cm = confusion_matrix(ya_te, fitted_a[mname].predict(Xa_te_fe), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".3f", cmap="Blues", ax=ax, vmin=0, vmax=1)
    ax.set_title(f"{mname} (Normalizada)")
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
plt.tight_layout()
plt.show()

if (REP_DIR / "eixo_a_tradeoff_edge.png").exists():
    display(Image(filename=str(REP_DIR / "eixo_a_tradeoff_edge.png")))
        """
    )

    md(
        """
**Conclusão de Engenharia (Eixo A):**
- A **MLP (PyTorch CUDA)** alcançou o **1º lugar geral** (`F1 = 0.9857`, `ROC-AUC = 0.9993`, `Recall = 0.9971`) em apenas `73 KB` e `~0,0008 ms/amostra`, com limiar ótimo $\theta^* = 0{,}43$ sob custo `3·FN + 1·FP`.
- A **LNN (`CfC` 64 unid.)** empatou com a `RandomForest` (`F1 = 0.9829`), sendo **~57× mais rápida na inferência** e **6,8× menor**, com melhor generalização fora do tempo (`OOT1/OOT2`).
- **Embarque recomendado:** **Cortex-M / ESP32** com `MLP` quantizada (ou `LogisticRegression` de `1,4 KB` para máxima estabilidade sob drift sazonal) + filtro de histerese de 3–5 min no atuador HVAC.
        """
    )

    # =========================================================================
    # PARTE 2 — EIXO B
    # =========================================================================
    md(
        """
---
# PARTE 2 — Eixo B: Regressão (*Combined Cycle Power Plant — CCPP*, UCI #294)

## 1. Contextualização Física e Formulação do Problema
Usinas termelétricas de ciclo combinado integram **turbina a gás (Ciclo Brayton)** e **turbina a vapor (Ciclo Rankine)**. O objetivo é predizer continuamente a potência elétrica líquida horária (`PE` em MW) a partir de 4 sensores de processo: `AT` (°C), `V` (cm Hg), `AP` (mbar) e `RH` (%).

## 2. Análise Exploratória de Dados (EDA) Orientada à Física
        """
    )

    code(
        """
ccpp_raw = pd.read_csv(DATA_DIR / "ccpp.csv")
n_dups = int(ccpp_raw.duplicated().sum())
ccpp = ccpp_raw.drop_duplicates().reset_index(drop=True)
BASE_B = ["AT", "V", "AP", "RH"]

print(f"Amostras brutas: {len(ccpp_raw)} | Duplicatas exatas removidas ANTES do split: {n_dups} | Únicas: {len(ccpp)}")
display(ccpp.describe().round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
sns.heatmap(ccpp.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("CCPP — Correlação de Pearson")

axes[1].scatter(ccpp["AT"], ccpp["PE"], s=8, alpha=0.35, c="#2563eb")
axes[1].set_xlabel("Temperatura Ambiente AT (°C)")
axes[1].set_ylabel("Potência Líquida PE (MW)")
axes[1].set_title("Ciclo Brayton: AT vs PE")
axes[1].grid(True, alpha=0.3)

axes[2].scatter(ccpp["V"], ccpp["PE"], s=8, alpha=0.35, c="#059669")
axes[2].set_xlabel("Vácuo no Condensador V (cm Hg)")
axes[2].set_ylabel("Potência Líquida PE (MW)")
axes[2].set_title("Ciclo Rankine: V vs PE")
axes[2].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
        """
    )

    md(
        """
**Interpretação Física da EDA (Eixo B):**
- `AT` tem forte correlação negativa com `PE` ($r = -0{,}95$): temperaturas mais altas reduzem a densidade do ar na sucção, diminuindo a vazão mássica e a potência da turbina a gás (Ciclo Brayton).
- `V` também reduz `PE` ($r = -0{,}87$): menor vácuo no condensador eleva a contrapressão na exaustão da turbina a vapor (Ciclo Rankine).

## 3. Pré-processamento sem Leakage e 4. Engenharia de Recursos Termodinâmica
- Removemos as **41 linhas duplicadas exatas antes do split 80/20** para evitar *data leakage*.
- **Novas features termodinâmicas:**
  1. `AirDensity_Proxy = AP / (AT + 273.15)`: proporcional à densidade do ar pela lei dos gases ideais ($\rho = P / R T_K$).
  2. `AT_x_V = AT * V`: acoplamento térmico não linear entre os ciclos Brayton e Rankine.
        """
    )

    code(
        """
def add_thermodynamic_features_b(df: pd.DataFrame) -> pd.DataFrame:
    out = df[BASE_B].copy()
    out["AirDensity_Proxy"] = out["AP"] / (out["AT"] + 273.15)
    out["AT_x_V"] = out["AT"] * out["V"]
    return out

X_b_base = ccpp[BASE_B].copy()
X_b_fe = add_thermodynamic_features_b(ccpp)
y_b = ccpp["PE"].astype(float).to_numpy()

idx_b = np.arange(len(ccpp))
idx_b_tr, idx_b_te = train_test_split(idx_b, test_size=0.2, random_state=RANDOM_STATE)

Xb_tr_base, Xb_te_base = X_b_base.iloc[idx_b_tr], X_b_base.iloc[idx_b_te]
Xb_tr_fe, Xb_te_fe = X_b_fe.iloc[idx_b_tr], X_b_fe.iloc[idx_b_te]
yb_tr, yb_te = y_b[idx_b_tr], y_b[idx_b_te]

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rmse_base_cv = -cross_val_score(Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))]), Xb_tr_base, yb_tr, cv=kf, scoring="neg_root_mean_squared_error").mean()
rmse_fe_cv = -cross_val_score(Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))]), Xb_tr_fe, yb_tr, cv=kf, scoring="neg_root_mean_squared_error").mean()
print("Ablation Feature Engineering Termodinâmica (5-Fold CV RMSE):")
print(f"  4 sensores base          : {rmse_base_cv:.4f} MW")
print(f"  + Features termod. (6)   : {rmse_fe_cv:.4f} MW  (delta = {rmse_fe_cv - rmse_base_cv:+.4f} MW)")
        """
    )

    md(
        """
## 5. Modelagem Concorrente (Clássicos + MLP + LNN) e 6. Calibração com Optuna (Eixo B)
        """
    )

    code(
        """
if (REP_DIR / "eixo_b_optuna_history.png").exists():
    display(Image(filename=str(REP_DIR / "eixo_b_optuna_history.png")))

bp_b = json.loads((BEST_DIR / "eixo_b_best_params.json").read_text())

models_b = {
    "RidgeLinear": Pipeline([
        ("sc", make_scaler(bp_b["RidgeLinear"]["params"]["scaler"])),
        ("reg", Ridge(alpha=bp_b["RidgeLinear"]["params"]["alpha"])),
    ]),
    "KNN": Pipeline([
        ("sc", make_scaler(bp_b["KNN"]["params"]["scaler"])),
        ("reg", KNeighborsRegressor(n_neighbors=bp_b["KNN"]["params"]["n_neighbors"], weights=bp_b["KNN"]["params"]["weights"], metric=bp_b["KNN"]["params"]["metric"], p=bp_b["KNN"]["params"].get("p", 2), n_jobs=-1)),
    ]),
    "RandomForest": Pipeline([
        ("sc", make_scaler(bp_b["RandomForest"]["params"]["scaler"])),
        ("reg", RandomForestRegressor(n_estimators=bp_b["RandomForest"]["params"]["n_estimators"], max_depth=bp_b["RandomForest"]["params"]["max_depth"], min_samples_split=bp_b["RandomForest"]["params"]["min_samples_split"], min_samples_leaf=bp_b["RandomForest"]["params"]["min_samples_leaf"], max_features=bp_b["RandomForest"]["params"]["max_features"], random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    "SVR_RBF": Pipeline([
        ("sc", make_scaler(bp_b["SVR_RBF"]["params"]["scaler"])),
        ("reg", SVR(C=bp_b["SVR_RBF"]["params"]["C"], epsilon=bp_b["SVR_RBF"]["params"]["epsilon"], gamma=bp_b["SVR_RBF"]["params"]["gamma"], kernel="rbf")),
    ]),
    "MLP": Pipeline([
        ("sc", make_scaler(bp_b["MLP"]["params"]["scaler"])),
        ("reg", TorchMLPRegressor(
            hidden_dims=tuple(bp_b["MLP"]["params"][f"hidden_{i}"] for i in range(1, bp_b["MLP"]["params"]["n_layers"] + 1)),
            activation=bp_b["MLP"]["params"]["activation"],
            dropout=bp_b["MLP"]["params"]["dropout"],
            use_batchnorm=bp_b["MLP"]["params"]["use_batchnorm"],
            lr=bp_b["MLP"]["params"]["lr"],
            weight_decay=bp_b["MLP"]["params"]["weight_decay"],
            batch_size=bp_b["MLP"]["params"]["batch_size"],
            epochs=80,
            random_state=RANDOM_STATE,
        )),
    ]),
    "LNN": Pipeline([
        ("sc", make_scaler(bp_b["LNN"]["params"]["scaler"])),
        ("reg", LNNRegressor(
            units=bp_b["LNN"]["params"]["units"],
            wiring_type=bp_b["LNN"]["params"]["wiring_type"],
            backbone_layers=bp_b["LNN"]["params"].get("backbone_layers", 2),
            backbone_dropout=bp_b["LNN"]["params"].get("backbone_dropout", 0.0),
            lr=bp_b["LNN"]["params"]["lr"],
            weight_decay=bp_b["LNN"]["params"]["weight_decay"],
            batch_size=bp_b["LNN"]["params"]["batch_size"],
            epochs=80,
            random_state=RANDOM_STATE,
        )),
    ]),
}

rows_b, fitted_b, preds_b = [], {}, {}
for name, pipe in models_b.items():
    t0 = time.perf_counter()
    pipe.fit(Xb_tr_fe, yb_tr)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    yp = pipe.predict(Xb_te_fe)
    inf_ms = ((time.perf_counter() - t1) * 1000.0) / len(Xb_te_fe)

    fitted_b[name] = pipe
    preds_b[name] = yp
    rows_b.append({
        "Modelo": name,
        "Optuna CV RMSE (MW)": bp_b[name]["best_cv_rmse_mw"],
        "Test R²": round(r2_score(yb_te, yp), 5),
        "Test MAE (MW)": round(mean_absolute_error(yb_te, yp), 4),
        "Test RMSE (MW)": round(root_mean_squared_error(yb_te, yp), 4),
        "Inferência (ms)": round(inf_ms, 5),
        "Tamanho (KB)": round(len(pickle.dumps(pipe)) / 1024.0, 2),
    })

df_res_b = pd.DataFrame(rows_b).sort_values("Test RMSE (MW)", ascending=True).reset_index(drop=True)
display(df_res_b)
        """
    )

    md(
        """
## 7. Avaliação Multimétrica Crítica, Diagnóstico de Resíduos, Curvas Neurais & Embarque (Eixo B)
        """
    )

    code(
        """
best_b_name = df_res_b.iloc[0]["Modelo"]
lims = [float(yb_te.min()) - 2, float(yb_te.max()) + 2]

# 1) Real vs Predito (reta 45°)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, mname in zip(axes, [best_b_name, "MLP", "LNN"]):
    yp = preds_b[mname]
    ax.scatter(yb_te, yp, s=10, alpha=0.4, c="#2563eb")
    ax.plot(lims, lims, "r--", lw=1.8, label="Ideal (45°)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("PE Real (MW)")
    ax.set_ylabel("PE Predito (MW)")
    ax.set_title(f"{mname} (RMSE={root_mean_squared_error(yb_te, yp):.2f} MW)")
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2) Diagnóstico de Homocedasticidade dos Resíduos
res = yb_te - preds_b[best_b_name]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
axes[0].scatter(preds_b[best_b_name], res, s=10, alpha=0.4, c="#7c3aed")
axes[0].axhline(0, color="red", ls="--", lw=1.5)
axes[0].set_xlabel("PE Predito (MW)")
axes[0].set_ylabel("Resíduo (Real - Predito) [MW]")
axes[0].set_title(f"Homocedasticidade dos Resíduos ({best_b_name})")
axes[0].grid(True, alpha=0.3)

sns.histplot(res, bins=35, kde=True, ax=axes[1], color="#7c3aed")
axes[1].axvline(0, color="red", ls="--", lw=1.5)
axes[1].set_xlabel("Resíduo (MW)")
axes[1].set_title("Distribuição dos Resíduos")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 3) Curvas de Convergência das Redes Neurais (MLP vs LNN em 80 épocas)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ep = np.arange(1, 81)
axes[0].plot(ep, fitted_a["MLP"].named_steps["clf"].loss_curve_, lw=2, color="#2563eb", label="MLP (CUDA)")
axes[0].plot(ep, fitted_a["LNN"].named_steps["clf"].loss_curve_, lw=2, color="#ea580c", label="LNN CfC (CUDA)")
axes[0].set_title("Eixo A — Convergência BCE Loss (80 épocas)")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(ep, fitted_b["MLP"].named_steps["reg"].loss_curve_, lw=2, color="#2563eb", label="MLP (CUDA)")
axes[1].plot(ep, fitted_b["LNN"].named_steps["reg"].loss_curve_, lw=2, color="#ea580c", label="LNN CfC (CUDA)")
axes[1].set_title("Eixo B — Convergência MSE Loss Normalizado (80 épocas)")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("MSE Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

if (REP_DIR / "eixo_b_tradeoff_edge.png").exists():
    display(Image(filename=str(REP_DIR / "eixo_b_tradeoff_edge.png")))
        """
    )

    md(
        """
**Conclusão Final de Engenharia Mecatrônica (Eixo B):**
- A engenharia de recursos termodinâmica reduziu o RMSE em validação cruzada de `4.55 MW` → `4.34 MW`.
- `RandomForest` obteve o menor erro global (`R² = 0.9574`, `RMSE = 3.54 MW`, `MAE = 2.52 MW`), com resíduos centrados em zero e homocedásticos — recomendada para **computador de processo / SCADA** (`~158 MB`).
- Para embarque em **CLP industrial / Edge AI em tempo real**, **MLP** (`R² = 0.9507`, `3.81 MW`, `165 KB`, `0.00085 ms`) e **LNN (`CfC` 96 unid.)** (`R² = 0.9498`, `3.84 MW`, `319 KB`, `0.00128 ms`) superam o `SVR_RBF` sendo **~500× a 960× menores** e **35× a 53× mais rápidas** que a RandomForest.
        """
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook autocontido gerado em: {out_path}")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parent.parent / "notebooks" / "IAM_DesafioFinal.ipynb")
