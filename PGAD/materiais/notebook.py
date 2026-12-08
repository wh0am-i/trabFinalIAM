"""Build the self-contained academic notebook from the PGAD run artifacts."""

import nbformat as nb

from .resultados import NOTEBOOKS


def write_notebook(release5=False, final_release=False):
    cells = []

    def md(source):
        cells.append(nb.v4.new_markdown_cell(source.strip()))

    def code(source):
        cells.append(nb.v4.new_code_cell(source.strip()))

    md("""
# Physics-Guided Adaptive Distillation

**Desafio Final de Introdução ao Aprendizado de Máquina · Engenharia Mecatrônica**  
Matheus Covre de Queiroz e Pedro Dias Sartorio

O notebook treina controles pareados com os dados locais. As rodadas intensivas e os testes congelados são reconstruídos a partir dos artefatos medidos. A validação orienta a seleção. As tabelas finais registram o desempenho dos modelos congelados e dos baselines históricos reajustados.
""" + ("\n\n**Entrega final · Etapa 6**" if final_release else ""))
    md("""
## 1. Contextualização física e formulação do problema

**Occupancy (UCI 357).** Classificar cada leitura como sala vazia (0) ou ocupada (1) para orientar luz e HVAC. Medições por minuto: temperatura (°C), umidade relativa (%), iluminância (lux), CO₂ (ppm) e razão de umidade (kg de água/kg de ar seco). Luz responde à iluminação e ao uso do ambiente. A concentração de CO₂ também responde à ventilação e pode persistir após a saída. Data ordena leituras e reinicia janelas após lacunas.

**CCPP (UCI 294).** Estimar potência elétrica líquida horária em MW a plena carga. A usina integra turbinas a gás e a vapor. Sensores medem temperatura ambiente AT (°C), vácuo de exaustão V (cm Hg), pressão atmosférica AP (mbar) e umidade relativa RH (%). O alvo PE está em MW. Temperatura, pressão e umidade influenciam a densidade do ar na admissão. O vácuo informa condições de condensação. As leituras de uma planta e de um regime de carga delimitam a conclusão.

Dados CC BY 4.0 dos autores Candanedo e Feldheim e Tüfekci e Kaya. As origens e hashes arquivados estão em `recursos/fontes.json`. [Occupancy · DOI 10.24432/C5X01N](https://doi.org/10.24432/C5X01N) · [CCPP · DOI 10.24432/C5002N](https://doi.org/10.24432/C5002N)
""")
    code("""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
get_ipython().run_line_magic("matplotlib", "inline")
from matplotlib import pyplot as plt
from IPython.display import display
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_squared_error, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RES = Path("recursos").resolve()
sys.path.insert(0, str(RES))
from pgad import data
from pgad.features import features

data.DATA = RES / "dados"
measured = json.loads((RES / "resultados.json").read_text())
axes_names = {"occupancy": "Occupancy", "ccpp": "CCPP"}
part_names = {"academic_blocks": "Blocos reservados", "official_earlier": "Oficial anterior",
              "official_later": "Oficial posterior", "ccpp": "Holdout 80/20"}
tasks = measured["tasks"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.right": False, "axes.spines.top": False,
                     "axes.labelcolor": "#24334c", "font.size": 10})

def study(axis):
    item = tasks[axis]
    return item["studies"][item["run"]]

development = {}
for axis in tasks:
    m = study(axis)["manifest"]
    development[axis] = data.partition(axis, gap=m["config"]["gap"])
    assert data.digest(development[axis]) == m["partition"]
""")
    md("""
## 2. Análise exploratória de dados orientada à física

As estatísticas, dispersões e correlações usam as partições de desenvolvimento. A dispersão luz–CO₂ permite observar iluminação com o ambiente vazio e a persistência do CO₂. A relação AT–PE é avaliada com a interpretação esperada da admissão de ar mais quente. Correlação linear descreve a associação observada. Estimar o efeito de uma intervenção exigiria um desenho causal.
""")
    code("""
for axis, dev in development.items():
    cols = data.COLS[axis] + [data.TARGET[axis]]
    display(dev[cols].describe().round(4).rename_axis(axes_names[axis]))
    display(pd.DataFrame({"Ausentes": dev[cols].isna().sum(),
                          "Únicos": dev[cols].nunique()}))
    corr = dev[cols].corr()
    fig, (heat, scatter) = plt.subplots(1, 2, figsize=(12.2, 4.3), layout="constrained")
    img = heat.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    heat.set(title="Pearson • " + axes_names[axis],
             yticks=range(len(cols)), yticklabels=cols)
    heat.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    for i, j in np.ndindex(corr.shape):
        r = corr.iloc[i, j]
        heat.text(j, i, f"{r:.2f}", va="center", ha="center",
                  color="white" if abs(r) > .6 else "#0f172a")
    fig.colorbar(img, ax=heat, fraction=.05)
    if axis == "occupancy":
        for cls, color, label in [(0, "#526984", "Vazia"), (1, "#0e7490", "Ocupada")]:
            loc = dev[dev.Occupancy == cls]
            scatter.scatter(loc.Light, loc.CO2, s=7, alpha=.23, label=label, color=color)
        scatter.set(xlabel="Iluminância (lux)", ylabel="CO₂ (ppm)")
        scatter.legend()
        print(f"Pearson da ocupação com luz = {corr.loc['Light', 'Occupancy']:.3f} "
              f"e com CO₂ = {corr.loc['CO2', 'Occupancy']:.3f}. "
              "A iluminância distingue mais os estados nesta série. "
              "Iluminação diurna e CO₂ residual motivam avaliar FP e generalização.")
    else:
        scatter.scatter(dev.AT, dev.PE, s=6, alpha=.25, color="#2563eb")
        scatter.set(xlabel="Temperatura de admissão (°C)", ylabel="Potência líquida (MW)")
        print(f"Pearson AT–PE = {corr.loc['AT', 'PE']:.3f} e V–PE = {corr.loc['V', 'PE']:.3f}. "
              "O declínio de PE com AT é compatível com menor densidade do ar quente. "
              "A dispersão em cada faixa de AT motiva um modelo multivariado.")
    plt.show()
""")
    md("""
## 3. Pré-processamento e blindagem contra vazamento

**Occupancy.** Dos 8.143 minutos, blocos de 120 linhas são estratificados pela fração de presença. O sorteio com seed 42 separa 20% dos blocos. Há exclusão de pelo menos 30 observações em volta deles. A CV é progressiva, com embargo entre treino e validação. As janelas são causais, reiniciadas em cada partição ou após mais de 90 s de lacuna. A primeira leitura disponível preenche o início de uma janela.

**CCPP.** Uma aba da planilha representa as 9.568 medições. A remoção de 41 duplicatas precede a divisão 80/20 (seed 42). A seleção usa cinco folds sobre o desenvolvimento (seed 84, embaralhado). A ausência de cronologia limita a validação de drift real.

Em cada fold, atributos escalonados, sintetizadores e estimadores aprendem com o treino do fold. Os professores da destilação ajustam-se internamente e predizem apenas as linhas reais reservadas para os rótulos suaves. No primeiro fold, o prefixo nominal de 65% continha apenas sala vazia. O corte interno avança pelo treino até o professor receber as duas classes, mantendo o embargo e um trecho real futuro. O escalador é ajustado pelo pipeline de cada treino. O teste por blocos, os dois arquivos oficiais e o holdout CCPP ficaram fora das decisões desta etapa. Houve exposição anterior no trabalho original, inclusive para CCPP e para os arquivos oficiais de ocupação. A comparação com o legado conserva essa limitação.
""")
    code("""
cv = {}
for axis, dev in development.items():
    m = study(axis)["manifest"]
    gap = m["config"]["gap"]
    cv[axis] = list(data.folds(axis, dev, m["config"]["folds"], gap))
    rows = []
    for fold, (tr, va) in enumerate(cv[axis], 1):
        train, valid = dev.iloc[tr], dev.iloc[va]
        ref = m["folds"][fold - 1]
        assert data.digest(train) == ref["train"] and data.digest(valid) == ref["validation"]
        assert not set(tr).intersection(va)
        row = {"fold": fold, "treino": len(tr), "validação": len(va)}
        if axis == "occupancy":
            assert va[0] - tr[-1] - 1 >= gap
            row.update(embargo=va[0] - tr[-1] - 1, ocupados_validação=int(valid.Occupancy.sum()))
        rows.append(row)
    display(pd.DataFrame(rows).rename_axis(axes_names[axis]))
""")
    md("""
## 4. Engenharia de recursos fundamentada

A visão física preserva os sensores e acrescenta derivadas. Para Occupancy, usa entalpia do ar úmido, $h = 1{,}006T + w(2501+1{,}86T)$ em kJ/kg de ar seco, pressão de vapor estimada, ponto de orvalho aproximado e interação lux–CO₂. Para CCPP, soma às medições a densidade $\\rho = p_d/(287{,}05 T_K)+p_v/(461{,}495 T_K)$ (kg/m³), pressões parciais, entalpia, temperatura absoluta e interações. $p_d = 100 AP - p_v$ em Pa. O modelo utiliza essas aproximações como atributos. A cabeça auxiliar de PGAD recebe entalpia (sala) ou densidade (usina).

O controle abaixo treina logística ou ridge nas mesmas partições, com o mesmo hiperparâmetro e escalador. Em seguida, as ablações da busca mostram o efeito das duas visões em receitas confirmadas, com dados reais.
""")
    code("""
paired = []
for axis, dev in development.items():
    for view in ["raw", "physical"]:
        y, p = [], []
        for tr, va in cv[axis]:
            train, valid = dev.iloc[tr], dev.iloc[va]
            fit_x = features(axis, train, view, 4)
            val_x = features(axis, valid, view, 4)
            cls = axis == "occupancy"
            estimator = LogisticRegression(C=2, max_iter=1000) if cls else Ridge(alpha=1)
            model = make_pipeline(StandardScaler(), estimator).fit(fit_x, train[data.TARGET[axis]])
            assert np.allclose(model[0].mean_, fit_x.mean(0))
            y.extend(valid[data.TARGET[axis]])
            p.extend(model.predict_proba(val_x)[:, 1] if cls else model.predict(val_x))
        value = f1_score(y, np.asarray(p) >= 0.5) if cls else np.sqrt(mean_squared_error(y, p))
        paired.append({"Eixo": axes_names[axis], "Visão": view, "Atributos": fit_x.shape[1],
                       "Métrica": "F1 a 0,5" if cls else "RMSE (MW)", "OOF": value})
display(pd.DataFrame(paired).round(5))

for axis in tasks:
    item = tasks[axis]
    phase = item["studies"]["etapa2-base"]
    rows = []
    for family, state in phase["confirmation"].items():
        variants = state["variants"]
        if {"raw_control", "physical_control"} <= variants.keys():
            sign = 1 if axis == "occupancy" else -1
            raw, phys = [sign * variants[v]["score_mean"] for v in ["raw_control", "physical_control"]]
            rows.append({"Família": family, "Sensores": raw, "+ atributos físicos": phys,
                         "Ganho na métrica primária": sign * (phys - raw)})
    display(pd.DataFrame(rows).set_index("Família").round(5).rename_axis(axes_names[axis]))
""")
    md("""
## 5. Modelagem concorrente

Logística ou ridge, k-NN, Random Forest e MLP de scikit-learn formam a comparação acadêmica. O laboratório também executa árvores extremamente aleatórias, boosting, SVM, TabM, especialistas e comitês. GRU e resumos em janelas são opções de Occupancy. O híbrido CCPP ajusta uma tendência ridge física e aprende o resíduo.

O aluno PGAD soma perda supervisionada, destilação e erro auxiliar de reconstrução física. Os professores são reajustados dentro de cada fold e a versão para implantação mantém apenas o aluno. As ablações examinam aluno com rótulo real, aluno sem perda física e comitê de professores. O comitê de professores é ajustado no treino completo do fold e serve como referência de capacidade. Ele tem mais dados de ajuste que o comitê que produz alvos suaves. As variantes sintéticas usam somente as linhas do treino, com métodos e proporções em cada receita. A extrapolação para outros prédios ou usinas permanece em aberto.
""")
    code("""
import warnings
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

def academic_estimator(axis, family, spec, seed):
    cls = axis == "occupancy"
    if family == "knn":
        model = KNeighborsClassifier if cls else KNeighborsRegressor
        return model(n_neighbors=spec["neighbors"], weights="distance")
    if family == "rf":
        model = RandomForestClassifier if cls else RandomForestRegressor
        return model(n_estimators=spec["trees"], max_depth=spec["depth"],
                     min_samples_leaf=spec["leaf"], n_jobs=2, random_state=seed)
    params = dict(hidden_layer_sizes=(spec["width"], spec["width"]), random_state=seed,
                  learning_rate_init=spec["lr"], alpha=spec["decay"],
                  max_iter=spec["epochs"], batch_size=64)
    if cls:
        return MLPClassifier(**params)
    return TransformedTargetRegressor(regressor=MLPRegressor(**params), transformer=StandardScaler())

replicated = []
with threadpool_limits(limits=1):
    for axis, item in tasks.items():
        dev = development[axis]
        cls = axis == "occupancy"
        phase = item["studies"]["etapa2-base"]
        for family in ["knn", "rf", "skmlp"]:
            archived = phase["confirmation"][family]["variants"]["raw_control"]
            spec, initial = archived["spec"], archived["seeds"][0]
            y, predicted, limits = [], [], 0
            for number, (tr, va) in enumerate(cv[axis]):
                train, valid = dev.iloc[tr], dev.iloc[va]
                model = academic_estimator(axis, family, spec, initial["seed"] + number)
                scaler = RobustScaler() if spec["scaler"] == "robust" else StandardScaler()
                pipeline = make_pipeline(scaler, model)
                with warnings.catch_warnings(record=True) as logged:
                    warnings.simplefilter("always", ConvergenceWarning)
                    pipeline.fit(train[data.COLS[axis]], train[data.TARGET[axis]])
                limits += sum(issubclass(w.category, ConvergenceWarning) for w in logged)
                x = valid[data.COLS[axis]]
                p = pipeline.predict_proba(x)[:, 1] if cls else pipeline.predict(x)
                y.extend(valid[data.TARGET[axis]])
                predicted.extend(p)
            score = f1_score(y, np.asarray(predicted) >= .5) if cls else np.sqrt(mean_squared_error(y, predicted))
            replicated.append({"Eixo": axes_names[axis], "Família": family,
                               "Métrica": "F1 (0,5)" if cls else "RMSE (MW)",
                               "OOF reexecutado": score, "OOF arquivado": initial["score"] * (1 if cls else -1),
                               "Avisos de convergência": limits})
display(pd.DataFrame(replicated).round(6))
""")
    md("""
O quadro anterior reexecuta os controles de dados reais com sensores crus de k-NN, Random Forest e MLP. A comparação de logística e ridge aparece na seção 4. As tabelas a seguir registram as receitas selecionadas na busca ampla e nos refinamentos, que incluem sintetizadores, redes CUDA e benchmarks em processos independentes.
""")
    code("""
for axis, result in tasks.items():
    sign = 1 if axis == "occupancy" else -1
    print(axes_names[axis], "• F1 a 0,5" if sign == 1 else "• RMSE (MW)")
    for name, phase in result["studies"].items():
        board = pd.DataFrame(phase["board"]).assign(**{"Média CV": lambda x: -sign * x.selection_loss})
        display(board[["family", "view", "Média CV", "seed_sd", "latency_p95_ms",
                       "model_bytes", "pareto"]].round(5).rename_axis(name))
    for displayed, fields in [("Ablação PGAD", ["search_winner", "student_only", "no_physics_loss", "teacher_only"]),
                              ("Controle pareado de síntese", ["search_winner", "no_synthesis", "best_real_trial"])]:
        rows = []
        origin = result["run"]
        if displayed == "Ablação PGAD":
            origin = next(name for name, run in reversed(list(result["studies"].items()))
                          if "pgad" in run["confirmation"])
        if displayed == "Controle pareado de síntese":
            origin = "etapa2-refino"
        for family, entry in result["studies"][origin]["confirmation"].items():
            variants = entry["variants"]
            if (displayed == "Ablação PGAD" and family != "pgad") or (
                displayed != "Ablação PGAD" and "no_synthesis" not in variants
            ):
                continue
            for v in fields:
                if v in variants:
                    r = variants[v]
                    rows.append([family, v, sign * r["score_mean"], r["score_std"],
                                 r["spec"]["method"] if r["spec"]["ratio"] else "real", r["spec"]["ratio"]])
        if rows:
            display(pd.DataFrame(rows, columns=["Família", "Variante", "Média", "DP", "Dados", "Sintético/real"])
                    .round(5).rename_axis(displayed + " · " + origin))
""")
    md("""
## 6. Validação cruzada e calibração de hiperparâmetros

A métrica primária reúne as previsões fora do fold (OOF). Até a Etapa 3, Occupancy usa F1 no limiar 0,5, incluindo o período monoclasse. Quando presente, a Etapa 4 usa F1 ponderado em cenários internos, com ajuste do corte em outros folds e verificação em quatro cortes cronológicos. Para CCPP, usa RMSE em MW. A busca ampla combinou propostas explícitas, amostragem TPE e redução sucessiva. A Etapa 3 aplicou grades e amostragem de vizinhança dirigidas pelas rodadas precedentes, sempre sobre o desenvolvimento. A confirmação compara seeds nos mesmos folds. Seu desvio padrão registra variabilidade do ajuste e da síntese. A avaliação do modelo congelado vem nas partições reservadas.

Cada ponto da calibração pode combinar mudanças de visão, escalador, síntese e outros hiperparâmetros. Os pontos mostram a busca conjunta. As ablações pareadas acima sustentam as atribuições específicas.
""" + ("""

Na Etapa 5A, F1 nominal de Occupancy usa um limiar ajustado nas previsões dos demais folds. A nota soma 80% da média dos cinco folds em três seeds e 20% de quatro cortes cronológicos adicionais, com embargo de 45 leituras. O teste prequencial aprende o corte somente em folds precedentes. CCPP usa RMSE no protocolo de cinco folds embaralhados e mede extrapolação por grupos de vácuo disjuntos. Dentro de 0,001 MW do menor RMSE, o p95 medido no congelamento desempata os candidatos que passam pelo controle de transferência. A busca em folds reaproveitados limita a interpretação dos ganhos OOF.

**Receitas da Etapa 5A.** Occupancy combina dois modelos aditivos logísticos com B-splines quadráticas. O primeiro usa cinco sensores crus e +10% de exemplos com deriva simulada. O segundo usa somente dados reais, luz e CO₂ em janela causal de 12 leituras. Cada ramo calcula um escore logístico e o comitê usa pesos 0,65 e 0,35. CCPP combina dois modelos residuais em sensores crus padronizados e dados reais, com pesos 0,65 e 0,35. Splines cúbicas ridge descrevem a tendência. O primeiro ramo usa um kernel por nível de vácuo quando há apoio local. O segundo corrige resíduos por ridge local com distância ponderada.
""" if release5 else ""))
    code("""
for axis, result in tasks.items():
    phase = result["studies"]["etapa2-base"]
    trial = pd.json_normalize(phase["trials"], sep=".")
    display(trial.groupby(["family", "state"]).size().unstack(fill_value=0).rename_axis(axes_names[axis]))
    fig, panels = plt.subplots(1, 3, figsize=(12,3.6), layout="constrained")
    sign = 1 if axis == "occupancy" else -1
    for ax, family, field, label in zip(panels, ["knn", "rf", "skmlp"],
                                      ["neighbors", "depth", "width"],
                                      ["Vizinhos", "Profundidade", "Largura por camada"]):
        sample = trial[(trial.family == family) & (trial.state == "COMPLETE")]
        for view, rows in sample.groupby("spec.view"):
            ax.scatter(rows["spec." + field], sign * rows.value, label=view, s=36, alpha=.8)
        ax.set(title=family, xlabel=label, ylabel="F1 (0,5)" if sign == 1 else "RMSE (MW)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Calibração conjunta • {axes_names[axis]}")
    plt.show()

    for name, phase in result["studies"].items():
        if name in {"etapa5a","etapa6"}:
            continue
        trials = pd.json_normalize(phase["trials"], sep=".")
        complete = trials[trials.state == "COMPLETE"].copy()
        complete["versão"] = np.where(complete["spec.ratio"] == 0, "real",
                                      complete["spec.method"] + " × " + complete["spec.ratio"].astype(str))
        complete["valor"] = complete.value * sign
        synthesis = complete.groupby("versão").valor.agg(concluídos="size",
                      melhor="max" if sign == 1 else "min")
        display(synthesis.round(5).rename_axis(f"{name} • triagem por versão"))
print(measured["decision"]["rationale"])
if "stage5b" in measured:
    stage = measured["stage5b"]
    print("Fila da Etapa 5A", stage["queue"], "• Reuso de OOF", stage["reused"])
    for axis, item in tasks.items():
        finalists = pd.DataFrame(item["stage5"]["candidates"])
        finalists["p95 (ms) na seleção"] = finalists.bench.map(
            lambda b: b["latency_p95_ms"] if b else np.nan)
        display(finalists[["id", "name", "primary", "alternate", "score", "selected",
                           "p95 (ms) na seleção"]].round(6).rename_axis(axes_names[axis] + " • Etapa 5A"))
for axis, item in tasks.items():
    phase = item["studies"].get("etapa3")
    if phase is None:
        continue
    sign = 1 if axis == "occupancy" else -1
    candidates = pd.DataFrame(phase["trials"])
    summary = candidates.groupby("round").value.agg(["size", "max"])
    summary["max"] *= sign
    summary.columns = ["Receitas registradas", "Melhor F1 a 0,5" if sign == 1 else "Menor RMSE (MW)"]
    display(summary.round(6).rename_axis(f"{axes_names[axis]} • Etapa 3"))
    selected_phase = item["studies"][item["run"]]
    conf = selected_phase["confirmation"][item["winner"]]
    print("Receita congelada", conf["variants"][conf["selected"]]["spec"])
    if "etapa4" in item["studies"]:
        fresh = pd.DataFrame(item["studies"]["etapa4"]["trials"])
        display(fresh.groupby(["round", "state"]).size().rename("Propostas no resumo").to_frame())
if "legacy_logit_diagnostic" in measured:
    diagnostic = measured["legacy_logit_diagnostic"]
    print("Logística histórica, reprodução do split original e reajuste PGAD")
    display(pd.DataFrame([
        {"Partição":name, "F1 histórico reproduzido":r["archived_fit_reproduced"]["f1"],
         "F1 PGAD a 0,5":r["pgad_splits_fixed"]["f1"], "F1 PGAD no corte OOF":r["pgad_splits_oof"]["f1"]}
        for name,r in diagnostic["results"].items()
    ]).round(5))
""")
    md("""
Em Occupancy, a regra simbólica combina a iluminância atual com a média causal, a taxa de variação e o CO₂. O corte da regra é ajustado no treino de cada fold. A regra simples, a árvore causal e suas misturas foram comparadas pela mesma métrica. Para CCPP, a regressão local usa distância anisotrópica e aprende resíduos sobre uma tendência global; especialistas por valor de vácuo recebem peso conforme a proximidade do segundo vizinho. O teste de grupos de vácuo no desenvolvimento mede a sensibilidade à indisponibilidade do especialista.
""")
    code("""
grouped = tasks["ccpp"].get("grouped_validation")
if grouped:
    print(grouped["method"], f'• {grouped["distinct_levels"]} níveis • seed de ajuste {grouped["seeds"][0]}')
    display(pd.DataFrame(grouped["results"]).T[["rmse", "mae", "r2"]].round(5))
    print("Diagnóstico de extrapolação por nível de vácuo. A seleção usa a validação primária.")
""")
    md("""
## 7. Avaliação multimétrica e implantação mecatrônica

**Occupancy.** Peso 1 para FP, quando a carga é acionada sem necessidade, e 3 para FN, quando pessoas perdem o serviço. Até a Etapa 3, o corte operacional minimiza $(FP + 3 FN)/n$ sobre a validação do seed de implantação. Na Etapa 4, o corte maximiza o F1 ponderado dos cenários internos e o custo permanece reportado. Esse corte é aplicado a todos os testes. O caso padrão é uma política de custo relativo definida antes da busca. A economia de energia depende do atuador e dos custos reais.

**CCPP.** MAE indica magnitude típica em MW, RMSE penaliza erros maiores e R² mede a fração explicada da variância. A dispersão de resíduos por decil permite examinar dependência da variância e viés por regime. A estimativa de potência serve como apoio à supervisão. São medições de plena carga de uma planta.
""" + ("""

O classificador da Etapa 5A usa o limiar que maximiza F1 nominal no OOF da seed 42. O custo FP + 3 FN permanece um diagnóstico. O modelo, a receita e o limiar foram selados antes da avaliação da Etapa 5B. O projeto original e as Etapas 3 e 4 já consultaram os testes oficiais. A avaliação desta etapa fornece uma nova leitura dos mesmos dados reservados para o ajuste atual. As métricas oficiais ficaram fora da seleção da Etapa 5A.
""" if release5 else ""))
    code("""
occ = tasks["occupancy"]
oof = pd.read_csv(RES / "occupancy/winner_validation.csv", float_precision="round_trip")
y, prob = oof.target.to_numpy(), oof.prediction.to_numpy()
grid = np.unique(np.r_[np.linspace(0,1,151), occ["threshold"]])
cost, f1_by_cut = [], []
for t in grid:
    d = prob >= t
    cost.append((np.count_nonzero(d & (y == 0)) + 3*np.count_nonzero(~d & (y == 1))) / len(y))
    f1_by_cut.append(f1_score(y, d))
fig, ax = plt.subplots(figsize=(8,3.2), layout="constrained")
ax.plot(grid, cost, color="#2563eb", label="Custo por leitura")
ax.plot(grid, f1_by_cut, color="#0f766e", label="F1 nominal")
ax.axvline(occ["threshold"], color="#0f766e", linestyle="--", label=f"Corte OOF {occ['threshold']:.4f}")
ax.set(xlabel="Limiar", ylabel="Métrica OOF", title="Calibração OOF (seed 42)")
ax.legend()
plt.show()
operation = []
for mode, cut in [("Referência a 0,5", 0.5), ("Operação", occ["threshold"])]:
    d = prob >= cut
    fp, fn = int(np.count_nonzero(d & (y == 0))), int(np.count_nonzero(~d & (y == 1)))
    operation.append({"Regra OOF": mode, "Limiar": cut, "FP": fp, "FN": fn,
                      "F1": f1_score(y,d), "Custo por linha": (fp + 3*fn) / len(y)})
display(pd.DataFrame(operation).round(5))

rows = []
events = []
fig, panels = plt.subplots(2, 3, figsize=(12,6.7), layout="constrained")
for i, (subset, new) in enumerate(occ["final"].items()):
    old = occ["baseline"]["results"][subset]
    raw = pd.read_csv(RES / "occupancy" / (subset + ".csv"))
    baseline = pd.read_csv(RES / "occupancy" / ("original_" + subset + ".csv"))
    assert raw.row.equals(baseline.row) and raw.target.equals(baseline.target)
    if "stage5b" in measured:
        assert np.isclose(f1_score(raw.target, raw.prediction >= occ["threshold"]), new["f1"], atol=1e-12)
    for label, pred, metrics in [(occ["winner"], raw, new), (occ["baseline"]["name"] + " original", baseline, old)]:
        fpr, tpr, _ = roc_curve(pred.target, pred.prediction)
        panels[0,i].plot(fpr, tpr, label=f"{label} · {metrics['roc_auc']:.3f}")
        rows.append({"Regime": part_names[subset], "Modelo": label, "n": len(raw), **{
            key: metrics[key] for key in ("precision", "recall", "f1", "roc_auc", "pr_auc", "fp", "fn", "cost_per_row")
        }})
        for event, data_event in metrics["events"].items():
            events.append(dict(Regime=part_names[subset], Modelo=label,
                               Transição="entrada" if event == "1" else "saída", **data_event))
    panels[0,i].plot([0,1],[0,1], color="#888", ls=":")
    panels[0,i].set(title=part_names[subset], xlabel="Taxa de FP", ylabel="Sensibilidade")
    panels[0,i].legend(fontsize=7, loc="lower right")
    cm = np.array(new["confusion_normalized"])
    panels[1,i].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for j,k in np.ndindex(2,2):
        panels[1,i].text(k,j,f"{cm[j,k]:.1%}", ha="center", va="center",
                         color="white" if cm[j,k] > .65 else "#0f172a")
    panels[1,i].set(xlabel="Previsto", ylabel="Real", xticks=[0,1], yticks=[0,1])
plt.show()
display(pd.DataFrame(rows).round(5))
display(pd.DataFrame(events))
for subset, newer in occ["final"].items():
    prior = occ["baseline"]["results"][subset]
    print(f"{part_names[subset]} · Δ F1 {newer['f1']-prior['f1']:+.4f} e "
          f"Δ custo por linha {newer['cost_per_row']-prior['cost_per_row']:+.4f} frente à MLP reajustada.")
later = occ["final"]["official_later"]
print(f"No período oficial posterior, AUC {later['roc_auc']:.4f} coexistiu com recall de {later['recall']:.2%} "
      f"e {later['fn']} falsos negativos no corte congelado. A discriminação e o desempenho do ponto de "
      "operação devem ser acompanhados em separado. Uma recalibração exigiria novos dados rotulados.")
""")
    code("""
plant = tasks["ccpp"]
cur = pd.read_csv(RES / "ccpp/ccpp.csv")
old = pd.read_csv(RES / "ccpp/original_ccpp.csv")
assert cur.row.equals(old.row) and cur.target.equals(old.target)
holdout = pd.DataFrame([plant["final"]["ccpp"], plant["baseline"]["results"]["ccpp"]],
                       index=[plant["winner"], plant["baseline"]["name"] + " original"])
display(holdout.round(5).rename_axis("Holdout CCPP • " + str(len(cur)) + " linhas"))
delta = holdout.rmse.iloc[0] - holdout.rmse.iloc[1]
if "stage5b" in measured:
    assert np.isclose(np.sqrt(mean_squared_error(cur.target, cur.prediction)), holdout.rmse.iloc[0], atol=1e-12)
print(f"Δ RMSE frente ao RF reajustado de {delta:+.3f} MW nas mesmas linhas.")
fig, panels = plt.subplots(2, 2, figsize=(10,7.2), layout="constrained")
for (predict, residual), (df, label) in zip(panels, [(cur, plant["winner"]), (old, "RF original reajustada")]):
    p, y = df.prediction, df.target
    limits = [min(p.min(), y.min()), max(p.max(), y.max())]
    predict.scatter(y,p, s=9, alpha=.3, color="#2563eb")
    predict.plot(limits, limits, color="#334155", ls="--")
    predict.set(xlabel="PE real (MW)", ylabel="PE predita (MW)", title=label, aspect="equal")
    residual.scatter(p,y-p, s=9, alpha=.3, color="#0e7490")
    residual.axhline(0, color="#334155", ls="--")
    residual.set(xlabel="PE predita (MW)", ylabel="Resíduo real − predito (MW)", title=label)
plt.show()
cur["residuo_mw"] = cur.target - cur.prediction
bins = cur.groupby(pd.qcut(cur.prediction, 10, duplicates="drop"), observed=True).residuo_mw.agg(["size","mean","std"])
display(bins.round(4))
print(f"Desvio residual por decil varia de {bins['std'].min():.2f} a {bins['std'].max():.2f} MW. "
      "A amplitude e as médias por faixa devem acompanhar o RMSE global na supervisão do processo. "
      "A leitura é descritiva para uma única usina.")
""")
    code("""
for axis, item in tasks.items():
    print(axes_names[axis], "• Legado publicado e reavaliação nos mesmos folds")
    display(pd.DataFrame(item["legacy"]).round(5))
    selected = study(axis)["confirmation"][item["winner"]]
    outcome = selected["variants"][selected["selected"]]
    rows = []
    for seed in outcome["seeds"]:
        for label, metric in seed["metrics"].items():
            rows.append(dict(seed=seed["seed"], condição=label,
                             valor=metric["cost_per_row" if axis == "occupancy" else "rmse"]))
    display(pd.DataFrame(rows).pivot(index="seed", columns="condição", values="valor").round(5))
    output_name = item["winner"] + (" · exportação equivalente" if "stage5b" in measured else "")
    measures = {output_name: item["deployment"],
                item["baseline"]["name"] + " original": item["baseline"]["benchmark"]}
    for k, b in measures.items():
        print(f"{k} · p50 {b['latency_p50_ms']:.3f} ms, p95 {b['latency_p95_ms']:.3f} ms, "
              f"p99 {b['latency_p99_ms']:.3f} ms, lote {b['throughput_rows_s']:.0f} linhas/s, "
              f"bundle {b['model_bytes']/1024:.1f} KiB, RSS {b['rss_peak_bytes']/2**20:.0f} MiB "
              f"(incremento {b['rss_load_and_inference_delta_bytes']/2**20:.1f} MiB).")
    if "stage6" in measured:
        current = measured["stage6"]
        selected = current["winners"][axis]
        measured_candidates = [r for r in current["finalists"][axis] if r.get("benchmark")]
        signed = 1 if axis == "occupancy" else -1
        fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
        ax.scatter([r["benchmark"]["latency_p95_ms"] for r in measured_candidates],
                   [signed*r["decision"] for r in measured_candidates], c="#54718a", label="Finalistas medidos")
        ax.scatter(item["deployment"]["latency_p95_ms"], signed*selected["decision"], c="#0f766e",
                   marker="D", label="Versão final")
        ax.axvline(1, color="#895830", ls="--", label="Referência de 1 ms")
        ax.set(xlabel="p95 CPU, uma leitura (ms)",
               ylabel="F1 robusto OOF · nota 80/20" if axis == "occupancy" else "RMSE OOF (MW)")
        ax.legend()
        plt.show()
        continue
    if "stage5b" in measured:
        finalists = [r for r in item["stage5"]["candidates"] if r["bench"]]
        fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
        ax.scatter([r["bench"]["latency_p95_ms"] for r in finalists],
                   [r["score"] for r in finalists], c="#54718a", label="Seleção")
        selected = next(r for r in finalists if r["selected"])
        ax.scatter(item["deployment"]["latency_p95_ms"], selected["score"], c="#0f766e",
                   marker="D", label="Modelo escolhido, exportação equivalente")
        ax.axvline(1, color="#895830", ls="--", label="Referência de 1 ms")
        ax.set(xscale="log", xlabel="p95 CPU, uma leitura (ms)",
               ylabel="F1 nominal · nota 80/20 OOF" if axis == "occupancy" else "RMSE OOF (MW)")
        ax.legend()
        plt.show()
        continue
    front = pd.DataFrame(study(axis)["board"])
    fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
    scores = -front.selection_loss if axis == "occupancy" else front.selection_loss
    ax.scatter(front.latency_p95_ms, scores, c=np.where(front.pareto, "#0369a1", "#a8b4c9"))
    for i, row in front.iterrows():
        if row.pareto or row.family == item["winner"]:
            ax.annotate(row.family, (row.latency_p95_ms, scores[i]), xytext=(4,5),
                        textcoords="offset points", fontsize=8)
    ax.set(xscale="log", xlabel="p95 CPU, uma leitura (ms)",
           ylabel=("F1 OOF ponderado" if item["run"] == "etapa4" else "F1 OOF a 0,5") if axis == "occupancy" else "RMSE OOF (MW)")
    plt.show()

gpu = pd.DataFrame(measured["gpu"]).T
display(gpu[["wall_seconds", "peak_pipeline_mib_sampled", "peak_device_mib_sampled", "exit_code"]])
print(measured["gpu_kernel"])
""")
    if release5:
        md("""
### Histórico e paridade da implantação

O histórico preserva as comparações nos mesmos arquivos UCI e no mesmo holdout CCPP. O teste original de Occupancy estratificava por linha e difere da reserva por blocos. Na Etapa 5B, a logística original superou a receita PGAD nos dois arquivos UCI, e o CCPP superou o Random Forest original no holdout. A Etapa 4 obteve RMSE de holdout ligeiramente menor que a 5B. A decisão de 5B veio da validação e foi preservada após a avaliação.

Na exportação equivalente, a combinação linear das splines foi convertida em polinômios por trecho calculados por Horner. Occupancy calcula somente os atributos causais utilizados. O escalonamento compartilhado do CCPP foi preservado. A tabela usa a medição de p95 mediana em três processos limpos, com 512 consultas individuais por processo e uma thread. A paridade foi conferida em desenvolvimento e nas partições de avaliação, com zero classes diferentes em Occupancy.
""")
        code("""
stage = measured["stage5b"]
print("Congelamento em Brasília", stage["sealed_at"])
print("Avaliação por eixo", stage["evaluated_at"])
display(pd.DataFrame(stage["timeline"]).round(6).fillna("—"))
rows = []
for axis, export in stage["exports"].items():
    for label, records in [("Congelado", export["frozen_runs"]), ("Exportação equivalente", export["benchmark_runs"])]:
        p95 = [r["latency_p95_ms"] for r in records]
        rows.append([axes_names[axis], label, *p95, np.median(p95)])
    print(axes_names[axis], "• maior erro de paridade", max(export["max_error"].values()))
display(pd.DataFrame(rows, columns=["Eixo", "Versão", "p95 1 (ms)", "p95 2 (ms)", "p95 3 (ms)",
                                   "p95 mediano (ms)"]).round(6))
print("OOF seed 42 dos dois ramos de Occupancy",
      [round(r["score"], 6) for r in stage["occupancy_branches"]])
""")
    if final_release:
        md("""
### Etapa 6 · decisão, generalização e implantação

O reuso cobre OOF das etapas anteriores e controles novos. Occupancy mede o F1 nominal com ajuste de limiar excluindo o fold avaliado. Uma avaliação prequencial ajusta o limiar somente no passado. A medida robusta soma 62% de F1 nominal, 13% de F1 prequencial, 15% da média em cinco estresses e 10% do menor F1 nesses estresses. A confirmação agrega 80% dos cinco folds com três seeds e 20% dos quatro cortes alternativos. A estimativa para a política de limiar sensível a estresse usa apenas OOF. A receita candidata precisa preservar o F1 nominal dentro de 0,004 na média principal e no corte alternativo e ganhar ao menos 0,001 na nota robusta.

CCPP exige uma melhora de pelo menos 0,001 MW no RMSE de desenvolvimento e limita a perda em grupos de vácuo disjuntos a 0,10 MW. Ambos os eixos condicionam elegibilidade a p95 mediano de até 2 ms no computador avaliado. 1 ms é a referência de engenharia. Medidas próximas usam p95 no desempate. O fallback da 5B foi avaliado sob o mesmo protocolo de comparação. Os arquivos oficiais e o holdout já foram consultados no histórico. As partições ficaram fora do ajuste, do desempate e da calibração da Etapa 6.

A densidade, a temperatura e o vácuo são fisicamente interpretáveis. As medianas de sensores por classe em diferentes períodos são diagnósticos pós-congelamento. Mudanças de uso, iluminação e ventilação são hipóteses para a transferência entre dias.
""")
        code("""
six = measured["stage6"]
print("Decisão selada", six["decision"]["sealed_at"])
print("Avaliações oficiais novas", six["evaluated_at"])
display(pd.DataFrame(six["timeline"]).round(6).fillna("—"))

for axis, winner in six["winners"].items():
    label = axes_names[axis]
    print(label, "•", "Etapa 5B preservada" if winner.get("retained") else "Receita nova confirmada")
    print("Receita", winner["spec"])
    sign = 1 if axis == "occupancy" else -1
    rows = [{
        "ID": r["id"],
        "Política": r["policy"],
        "Principal": sign*r["primary"],
        "Adicional": sign*r["alternate"],
        "Nota": sign*r["decision"],
        "p95 (ms)": r.get("benchmark", {}).get("latency_p95_ms"),
        "Escolhido": r["id"] == winner["id"] and r["policy"] == winner["policy"],
    } for r in six["finalists"][axis]]
    display(pd.DataFrame(rows).round(6).rename_axis(label))
    bench = winner["benchmark"]
    runs = winner.get("runs", measured["stage5b"]["exports"][axis]["benchmark_runs"])
    print("p95 em três processos", [round(r["latency_p95_ms"], 4) for r in runs])
    print("Mediana CPU", {k: bench[k] for k in ("latency_p50_ms", "latency_p95_ms",
          "latency_p99_ms", "model_bytes", "rss_peak_bytes", "rss_load_and_inference_delta_bytes")})

profiles = six["distribution"]
display(pd.DataFrame([{
    "Partição": name, "Leituras": row["n"], "Ocupadas": row["positive"],
    "Prevalência": row["prevalence"], "Mediana luz vazia (lux)": row["medians"]["0"]["Light"],
    "Mediana luz ocupada (lux)": row["medians"]["1"]["Light"],
    "Mediana CO₂ vazio (ppm)": row["medians"]["0"]["CO2"],
    "Mediana CO₂ ocupado (ppm)": row["medians"]["1"]["CO2"],
} for name, row in profiles.items()]).round(4))
display(pd.DataFrame([
    dict(Partição=part, Versão=version, **row)
    for part, versions in six["probability_profile"].items() for version, row in versions.items()
]).round(5).rename_axis("Brier e ECE descritivos após congelamento"))
""")
    md("""
### Recomendação de implantação e reprodução

O destino avaliado é um computador de processo com CPU x86-64 e uma thread. O benchmark carrega o bundle em um processo novo, aquece o runtime e mede uma leitura desde os sensores até a decisão. Throughput é medido em lote de até 256. O RSS inclui Python e bibliotecas, enquanto o tamanho do bundle mede a serialização. A cadência de leituras é de cerca de um minuto em Occupancy e de uma hora em CCPP. A recomendação vale para monitoramento e controle supervisório e deve ser verificada com aquisição, comunicação e atuadores no equipamento de destino. CLP e Cortex-M exigem uma medição depois de portar e validar o modelo.

Na árvore PGAD, `python medir_execucao.py <rótulo> develop --task <eixo> --profile standard --config config/etapa2-base.json --run etapa2-base` reproduz a primeira rodada. Os refinamentos, comparações com legado e comandos de congelamento estão em `README.md` no projeto. Os dados sintéticos são gerados em cada treino a partir de dados locais. A análise de sensibilidade usa perturbações simuladas da validação (10% do desvio de treino), além das medições reais nos arquivos reservados. A ausência de cronologia CCPP e o pequeno número de dias de Occupancy limitam a avaliação de mudança de domínio.
""")
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    path = NOTEBOOKS / "IAM_DesafioFinal_PGAD.ipynb"
    nb.write(book, path)
    return path
