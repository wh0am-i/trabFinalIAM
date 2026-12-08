"""Publication figures for the final academic package."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from pgad.data import COLS, TARGET, partition
from .final_data import PARTS, REPORTS, RESOURCES

INK="#132646"
BLUE="#205d9c"
GREEN="#087d74"
ORANGE="#b45a31"
GREY="#7590a7"
COLORS=(BLUE,GREEN,ORANGE,"#79608c","#74859a")
LABELS=("Blocos PGAD","UCI anterior","UCI posterior")


def save(fig, task, name):
    directory=REPORTS/"figuras"/task
    directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(directory/(name+".png"),dpi=200,facecolor="white")
    plt.close(fig)


def decoration(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)


def eda():
    for task in ("occupancy","ccpp"):
        frame=partition(task)
        corr=frame[COLS[task]+[TARGET[task]]].corr()
        labels=["Temp.","Umidade","Luz","CO₂","Razão umid.","Presença"] if task=="occupancy" else ["AT","V","AP","RH","PE"]
        fig,ax=plt.subplots(figsize=(5.6,4.6),layout="constrained")
        heat=ax.imshow(corr.to_numpy(),cmap="RdBu_r",vmin=-1,vmax=1)
        ax.set_xticks(range(len(labels)),labels,rotation=42,ha="right")
        ax.set_yticks(range(len(labels)),labels)
        for i,j in np.ndindex(corr.shape):
            val=corr.iloc[i,j]
            ax.text(j,i,f"{val:+.2f}".replace(".",","),ha="center",va="center",color="white" if abs(val)>.65 else INK)
        ax.set_title("Correlação de Pearson · desenvolvimento",loc="left",fontweight="bold")
        fig.colorbar(heat,ax=ax,pad=.04,fraction=.055)
        save(fig,task,"pearson_development")
    room=partition("occupancy")
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.6),layout="constrained")
    for state,color in enumerate((BLUE,ORANGE)):
        rows=room[room.Occupancy==state]
        label="Ocupada" if state else "Vazia"
        axes[0].hist(np.log10(rows.Light.clip(lower=0)+1),bins=np.linspace(0,3.25,26),density=True,
                     alpha=.45,color=color,label=label)
        axes[1].hist(rows.CO2,bins=np.linspace(400,2050,26),density=True,alpha=.48,color=color,label=label)
    axes[0].set(xlabel="Iluminância (lux) · escala log₁₀(1 + lux)",ylabel="Densidade",title="Luz")
    axes[0].set_xticks(np.log10(np.array([0,9,99,499,1499])+1),["0","9","99","499","1.499"])
    axes[1].set(xlabel="Concentração (ppm)",title="CO₂")
    axes[1].legend(frameon=False,loc="upper right")
    for ax in axes: decoration(ax)
    save(fig,"occupancy","distribuicoes")

    fig,ax=plt.subplots(figsize=(6.5,4.3),layout="constrained")
    for state,color in enumerate((BLUE,ORANGE)):
        rows=room[room.Occupancy==state]
        ax.scatter(rows.Light,rows.CO2,s=9,c=color,alpha=.30,label="Ocupada" if state else "Vazia")
    ax.set(xlabel="Iluminância (lux)",ylabel="CO₂ (ppm)",title="Luz e CO₂ por estado da sala")
    ax.legend(frameon=False)
    decoration(ax)
    save(fig,"occupancy","sensor_scatter_development")

    plant=partition("ccpp")
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.55),layout="constrained")
    for ax,name,units,color in zip(axes,("AT","V"),("Temperatura de admissão (°C)","Vácuo de exaustão (cm Hg)"),(BLUE,GREEN),strict=True):
        ax.scatter(plant[name],plant.PE,s=7,alpha=.28,color=color,rasterized=True)
        ax.set(xlabel=units,ylabel="Potência líquida (MW)",title=f"{name} × PE")
        decoration(ax)
    save(fig,"ccpp","sensor_scatter_development")
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
    for ax,name,label,color in zip(axes,("AT","PE"),("Temperatura (°C)","Potência líquida (MW)"),(BLUE,GREEN),strict=True):
        ax.hist(plant[name],bins=28,color=color,alpha=.86)
        ax.set(xlabel=label,ylabel="Observações")
        decoration(ax)
    save(fig,"ccpp","distribuicoes")


def test_figures(results):
    a,b=(results["tasks"][key] for key in ("occupancy","ccpp"))
    for part,title in zip(PARTS,LABELS,strict=True):
        csv=pd.read_csv(RESOURCES/"occupancy"/(part+".csv"),float_precision="round_trip")
        summary=a["final"][part]
        curve=roc_curve(csv.target,csv.prediction)
        m=np.asarray(summary["confusion_normalized"])
        count=np.array([[summary["tn"],summary["fp"]],[summary["fn"],summary["tp"]]])
        fig,axes=plt.subplots(1,2,figsize=(8.0,3.3),layout="constrained")
        roc, confusion = axes
        roc.plot(curve[0],curve[1],c=BLUE,lw=2.7,label=f"AUC {summary['roc_auc']:.4f}".replace(".",","))
        roc.plot([0,1],[0,1],c=GREY,lw=1,ls=":")
        roc.set(xlabel="Taxa de falsos positivos",ylabel="Sensibilidade",xlim=(-.02,1.03),ylim=(0,1.04),title="Curva ROC")
        roc.legend(frameon=False,loc="lower right")
        decoration(roc)
        confusion.imshow(m,cmap="Blues",vmin=0,vmax=1)
        for i,j in np.ndindex(2,2):
            confusion.text(j,i,f"{100*m[i,j]:.1f}%".replace(".",",")+f"\n{count[i,j]:,}".replace(","," "),
                           ha="center",va="center",fontweight="bold",color="white" if m[i,j]>.61 else INK)
        confusion.set(xticks=(0,1),xticklabels=("Vazia","Ocupada"),yticks=(0,1),yticklabels=("Vazia","Ocupada"),
                      xlabel="Previsto",ylabel="Real",title="Confusão por classe real")
        fig.suptitle(title,fontsize=14,fontweight="bold",x=.095,ha="left")
        save(fig,"occupancy",part+"_diagnostic")
    cur=pd.read_csv(RESOURCES/"ccpp/ccpp.csv",float_precision="round_trip")
    older=pd.read_csv(RESOURCES/"ccpp/original_ccpp.csv",float_precision="round_trip")
    line=np.array([min(cur.target.min(),cur.prediction.min()),max(cur.target.max(),cur.prediction.max())])
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.45),layout="constrained")
    for ax,frame,label,color in zip(axes,(cur,older),("Modelo final","Random Forest reajustada"),(GREEN,GREY),strict=True):
        ax.scatter(frame.target,frame.prediction,c=color,s=8,alpha=.38)
        ax.plot(line,line,color=INK,ls="--",lw=1)
        ax.set(xlabel="Real (MW)",ylabel="Predito (MW)",title=label,xlim=line,ylim=line)
        ax.set_aspect("equal",adjustable="box")
        decoration(ax)
    save(fig,"ccpp","ccpp_diagnostic")

    residual=cur.target-cur.prediction
    bins=pd.DataFrame({"p":cur.prediction,"e":residual}).groupby(pd.qcut(cur.prediction,10,duplicates="drop"),observed=True)
    descriptor=bins.agg(x=("p","median"),bias=("e","mean"),sd=("e","std"),n=("e","size"))
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.65),layout="constrained")
    axes[0].scatter(cur.prediction,residual,c=BLUE,s=7,alpha=.26,label="Leituras")
    axes[0].errorbar(descriptor.x,descriptor.bias,yerr=descriptor.sd,c=ORANGE,fmt="o",ms=4,lw=1.5,
                     capsize=3,label="Média ± DP por decil")
    axes[0].axhline(0,c=INK,lw=1,ls="--")
    axes[0].set(xlabel="Predito (MW)",ylabel="Real − predito (MW)",title="Resíduo por faixa de potência")
    axes[0].legend(loc="upper left",fontsize=8,frameon=False)
    axes[1].hist(residual,bins=40,color=GREEN,alpha=.82)
    axes[1].axvline(0,c=INK,lw=1,ls="--")
    axes[1].set(xlabel="Resíduo (MW)",ylabel="Observações",title="Distribuição dos resíduos")
    for ax in axes: decoration(ax)
    save(fig,"ccpp","residuos")
    descriptor.to_csv(REPORTS/"figuras/ccpp/residuos-por-decil.csv",index=False)


def threshold(results):
    task=results["tasks"]["occupancy"]
    pred=pd.read_csv(RESOURCES/"occupancy/winner_validation.csv",float_precision="round_trip")
    y=pred.target.to_numpy().astype(bool)
    score=pred.prediction.to_numpy()
    t=task["threshold"]
    grid=np.unique(np.r_[np.linspace(0,1,181),t])
    decisions=score[None,:]>=grid[:,None]
    tp=(decisions&y).sum(axis=1)
    fp=(decisions&~y).sum(axis=1)
    fn=(~decisions&y).sum(axis=1)
    f1=2*tp/np.maximum(1,2*tp+fp+fn)
    recall=tp/np.maximum(1,tp+fn)
    cost=(fp+3*fn)/len(y)
    fig,axes=plt.subplots(2,1,figsize=(7.45,4.3),sharex=True,layout="constrained",height_ratios=(1.4,1))
    axes[0].plot(grid,f1,label="F1 nominal",c=GREEN,lw=2.6)
    axes[0].plot(grid,recall,label="Recall",c=BLUE,lw=1.55,ls="--")
    axes[0].legend(frameon=False,loc="lower center",ncols=2)
    axes[0].set(ylabel="Métrica",title="Ponto de operação · desenvolvimento OOF, seed 42")
    axes[1].plot(grid,cost,c=ORANGE,lw=2,label="(FP + 3 FN) / n")
    axes[1].set(xlabel="Limiar do escore",ylabel="Custo por leitura")
    axes[1].legend(frameon=False,loc="upper left")
    for ax in axes:
        ax.axvline(t,c=INK,lw=1.3,ls=":")
        decoration(ax)
    axes[1].annotate(f"Limiar {t:.5f}".replace(".",","),(t,.01),xytext=(7,9),textcoords="offset points",
                     bbox=dict(facecolor="white",edgecolor="#dde5ee",pad=4))
    save(fig,"occupancy","threshold_validation")


def distribution(results):
    info=results["stage6"]["distribution"]
    names=("development","official_earlier","official_later")
    labels=("Desenvolvimento","UCI anterior","UCI posterior")
    fig,axes=plt.subplots(1,2,figsize=(8.1,3.65),layout="constrained")
    for i,ax in enumerate(axes):
        variable,units=("Light","lux") if i==0 else ("CO2","ppm")
        for state in ("0","1"):
            values=[info[k]["medians"][state][variable] for k in names]
            x=np.arange(len(names))+(-.18 if state=="0" else .18)
            bars=ax.bar(x,values,width=.35,label="Vazia" if state=="0" else "Ocupada",color=BLUE if state=="0" else ORANGE)
            ax.bar_label(bars,fmt="%.0f",padding=4,fontsize=9)
        ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel=f"Mediana ({units})",title="Iluminância" if i==0 else "CO₂")
        ax.margins(y=.26)
        decoration(ax)
    axes[1].legend(frameon=False,ncols=2,loc="upper left",fontsize=8)
    save(fig,"occupancy","mudanca_distribuicao")


def comparative(results):
    stage=results["stage6"]
    prev=results["stage5b"]["comparison"]
    old_order=("Original","etapa3","etapa4","etapa5a")
    labels=("Original","Etapa 3","Etapa 4","Etapa 5B","Etapa 6")
    series=[prev[k] for k in old_order]+[stage["official"]]
    fig,ax=plt.subplots(figsize=(8.5,3.75),layout="constrained")
    for i,record in enumerate(series):
        x=np.arange(2)+(i-2)*.145
        bars=ax.bar(x,[record["occupancy"][p]["f1"] for p in PARTS[1:]],
                    width=.134,color=COLORS[i],label=labels[i])
        ax.bar_label(bars,labels=[f"{b.get_height():.3f}".replace(".",",") for b in bars],padding=3,fontsize=8)
    ax.set(xticks=range(2),xticklabels=LABELS[1:],ylim=(0,1.18),ylabel="F1 oficial")
    ax.legend(frameon=False,ncols=5,loc="upper center",fontsize=8)
    decoration(ax)
    save(fig,"occupancy","comparativo_oficial")
    fig,ax=plt.subplots(figsize=(8.5,3.55),layout="constrained")
    values=[r["ccpp"]["ccpp"]["rmse"] for r in series]
    bars=ax.bar(labels,values,color=COLORS,width=.62)
    ax.bar_label(bars,labels=[f"{x:.5f}".replace(".",",") for x in values],padding=5)
    ax.set(ylabel="RMSE no holdout (MW)",ylim=(0,4))
    decoration(ax)
    save(fig,"ccpp","comparativo_oficial")


def selection(results):
    for axis in ("occupancy","ccpp"):
        stage=results["stage6"]
        rows=stage["finalists"][axis]
        chosen=stage["winners"][axis]
        cls=axis=="occupancy"
        fig,ax=plt.subplots(figsize=(6.5,4.0),layout="constrained")
        signed=1 if cls else -1
        measured=[r for r in rows if r.get("benchmark")]
        coordinates=[(r["benchmark"]["latency_p95_ms"],signed*r["decision"]) for r in measured]
        if coordinates:
            ax.scatter(*np.array(coordinates).T,s=55,c=GREY,label="Finalistas com benchmark")
            ordered=sorted(measured,key=lambda r:r["benchmark"]["latency_p95_ms"])
            front=[]
            for r in ordered:
                if not front or r["decision"]>front[-1]["decision"]:
                    front.append(r)
            if len(front)>1:
                ax.step([r["benchmark"]["latency_p95_ms"] for r in front],[signed*r["decision"] for r in front],
                        where="post",color=GREY,ls="--",lw=1,label="Fronteira estimada")
        ax.scatter(chosen["benchmark"]["latency_p95_ms"],signed*chosen["decision"],
                   marker="D",color=GREEN,s=85,label="Entrega selecionada",zorder=4)
        ax.axvline(1,c=ORANGE,lw=1.1,ls=":",label="Referência de 1 ms")
        if any(x>2 for x,_ in coordinates):
            ax.axvline(2,c="#927080",lw=1.05,ls="--",label="Teto de elegibilidade")
        ax.set(xlabel="p95 CPU, uma leitura (ms)",ylabel="F1 robusto · nota 80/20" if cls else "RMSE OOF (MW)")
        ax.legend(frameon=False,fontsize=8,loc="best")
        ax.margins(x=.20,y=.27)
        if ax.get_xlim()[0]<0:
            ax.set_xlim(left=0)
        decoration(ax)
        save(fig,axis,"tradeoff_finalistas")

        if cls:
            base=rows[0]["parts"]["42"]
            final=chosen["parts"]["42"]
            names=["Nominal","Prequencial","Luz ↓","Luz ↑","CO₂ ↓","Ruído","Deriva"]
            conds=("light_low","light_high","co2","noise","drift")
            fig,ax=plt.subplots(figsize=(8.5,3.2),layout="constrained")
            x=np.arange(len(names))
            for item,label,color,offset in [(base,"5B reavaliada",GREY,-.18),(final,"Entrega final",GREEN,.18)]:
                y=[item["score"],item["prequential_f1"],*[item["stress_cv"][k] for k in conds]]
                ax.bar(x+offset,y,width=.34,label=label,color=color)
            ax.set(xticks=x,xticklabels=names,ylabel="F1 OOF · seed 42",ylim=(0,1.13))
            ax.legend(loc="upper center",frameon=False,ncols=2)
            decoration(ax)
            save(fig,axis,"estresse_validacao")
        else:
            labels=list(results["tasks"][axis]["grouped_validation"]["results"])
            grouped=[r["rmse"] for r in results["tasks"][axis]["grouped_validation"]["results"].values()]
            board={r["family"]:r["selection_loss"] for trial in
                   results["tasks"][axis]["studies"].values() for r in trial["board"]}
            nominal=[board.get(label.split()[0],np.nan) for label in labels]
            fig,ax=plt.subplots(figsize=(7.4,3.9),layout="constrained")
            x=np.arange(len(labels))
            for values,shift,color,legend in [(nominal,-.18,BLUE,"Cinco folds embaralhados"),
                                                (grouped,.18,GREEN,"Níveis disjuntos de vácuo")]:
                bars=ax.bar(x+shift,values,width=.34,color=color,label=legend)
                ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
            ax.set(xticks=x,xticklabels=labels,ylabel="RMSE OOF (MW)",ylim=(0,max(grouped)*1.25))
            ax.tick_params(axis="x",labelrotation=12)
            ax.legend(frameon=False,loc="upper center",ncols=2,fontsize=9)
            decoration(ax)
            save(fig,axis,"vacuo_validacao_agrupada")


def write_figures(results):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelcolor":INK,
                         "axes.titlecolor":INK,"xtick.color":INK,"ytick.color":INK})
    eda()
    test_figures(results)
    threshold(results)
    distribution(results)
    comparative(results)
    selection(results)
