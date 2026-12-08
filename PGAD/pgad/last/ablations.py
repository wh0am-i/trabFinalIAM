"""Compare matched dataset treatments using completed development trials."""

import json
from collections import Counter, defaultdict

import numpy as np

from ..io import key


def read_pairs(queue,task):
    records=queue.db.execute("""SELECT spec,score FROM trials WHERE task=? AND phase IN ('A','B','C')
        AND seed=42 AND protocol='primary' AND state='complete'""",(task,)).fetchall()
    real, views, augmented = {}, defaultdict(dict), []
    for row in records:
        s=json.loads(row["spec"])
        if s["model"] in {"archive","legacy-LogisticRegression"}:
            continue
        standard={k:v for k,v in s.items() if k not in {"ratio","method","synthetic_weight","synth_name","noise"}}
        recipe=key(standard)
        if not s.get("ratio"):
            real[recipe]=row["score"]
        else:
            augmented.append((recipe,s,row["score"]))
        if s["view"] in {"raw","physical"}:
            shape={k:v for k,v in s.items() if k not in {"view","synth_name"}}
            if not s.get("ratio"):
                shape.pop("method",None)
            views[(s["model"],key(shape))][s["view"]]=row["score"]
    synth=defaultdict(list)
    for recipe,s,score in augmented:
        if recipe in real:
            synth[(s["method"],s["ratio"])].append(score-real[recipe])
    physics=defaultdict(list)
    for (model,_),variants in views.items():
        if {"raw","physical"} <= variants.keys():
            physics[model].append(variants["physical"]-variants["raw"])
    return synth,physics


def table(title,rows):
    out=[title,"","| Tratamento | Pares | Δ mediano favorável | Pares com ganho |",
         "|---|---:|---:|---:|"]
    for label,values in rows:
        out.append(f"| {label} | {len(values)} | {np.median(values):+.6f} | {sum(v>0 for v in values)} |")
    if not rows:
        out.append("| Sem pares completos | 0 | — | — |")
    return out+[""]


def render(queue):
    lines=["## Ablações pareadas observadas","",
           "Só entram combinações com ambos os tratamentos completos, mesma seed e receita equivalente. "
           "Delta positivo favorece a intervenção. Ele representa F1 ponderado em Occupancy e redução do RMSE em MW em CCPP.",""]
    for task in ("occupancy","ccpp"):
        synth,physics=read_pairs(queue,task)
        lines += [f"### {task.upper()}",""]
        lines += table("Síntese frente ao controle real", sorted(
            ((f"{k[0]} × {k[1]:g}",v) for k,v in synth.items())))
        lines += table("Atributos físicos frente aos sensores crus", sorted(physics.items()))
    causes=Counter(row[0].splitlines()[0][:200] for row in queue.db.execute(
        "SELECT error FROM trials WHERE state='failed' AND error IS NOT NULL"))
    lines += ["## Falhas individuais registradas",""]
    for cause,count in causes.most_common(16):
        lines.append(f"- {count} × {cause}")
    if not causes:
        lines.append("Nenhuma falha individual persistente no momento da consolidação.")
    return "\n".join(lines)+"\n"
