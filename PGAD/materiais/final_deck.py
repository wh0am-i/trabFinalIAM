"""Technical defense with the original project's visual identity and final evidence."""

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from .final_data import HOME, PARTS, REPORTS
from .resultados import num, pgad_ablation

NAVY="0F172A"
INK="1A2D49"
MUTED="465B73"
PAPER="F6F8FC"
WHITE="FFFFFF"
LINE="DCE5EF"
BLUE="215DA4"
TEAL="087C70"
RUST="A84B2D"
PALE="E9F2FA"
PALE_GREEN="E7F3EF"
GRAY="74849A"
AUTHOR="Matheus Covre de Queiroz  ·  Pedro Dias Sartorio"
SLIDES="IAM_DesafioFinal_Apresentacao_PGAD.pptx"


def rgb(hex_color):
    return RGBColor.from_string(hex_color)


def shape(slide,x,y,w,h,fill,line=None,rounded=False):
    kind=MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    box=slide.shapes.add_shape(kind,*map(Inches,(x,y,w,h)))
    if rounded:
        box.adjustments[0]=.095
    box.fill.solid()
    box.fill.fore_color.rgb=rgb(fill)
    if line:
        box.line.color.rgb=rgb(line)
        box.line.width=Pt(.7)
    else:
        box.line.fill.background()
    return box


def text(slide,x,y,w,h,value,size=15,color=INK,bold=False,align=PP_ALIGN.LEFT,middle=False):
    box=slide.shapes.add_textbox(*map(Inches,(x,y,w,h)))
    frame=box.text_frame
    frame.word_wrap=True
    frame.margin_left=frame.margin_right=frame.margin_top=frame.margin_bottom=0
    if middle:
        frame.vertical_anchor=MSO_ANCHOR.MIDDLE
    for i,line in enumerate(str(value).split("\n")):
        paragraph=frame.paragraphs[0] if i==0 else frame.add_paragraph()
        paragraph.alignment=align
        paragraph.space_after=Pt(3)
        run=paragraph.add_run()
        run.text=line
        run.font.name="Arial"
        run.font.size=Pt(size)
        run.font.color.rgb=rgb(color)
        run.font.bold=bold
    return box


def card(slide,x,y,w,h,title,lines,accent=BLUE):
    shape(slide,x,y,w,h,WHITE,LINE,True)
    shape(slide,x+.15,y+.19,.055,h-.38,accent)
    text(slide,x+.32,y+.22,w-.56,.43,title,17,accent,True)
    text(slide,x+.32,y+.78,w-.62,h-.98,"\n".join(lines),14.5)


def callout(slide,heading,detail,top=6.34,accent=TEAL):
    shape(slide,.62,top,12.09,.62,PALE_GREEN if accent==TEAL else PALE,None,True)
    text(slide,.82,top+.12,2.25,.38,heading,14.5,accent,True)
    text(slide,3.03,top+.10,9.45,.42,detail,13.4,INK,middle=True)


def picture(slide,path,x,y,w,h):
    with Image.open(path) as img:
        scale=min(w/img.width,h/img.height)
        a,b=img.width*scale,img.height*scale
    slide.shapes.add_picture(str(path),Inches(x+(w-a)/2),Inches(y+(h-b)/2),
                            width=Inches(a),height=Inches(b))


def plot(slide,task,name,x=.66,y=1.50,w=12.0,h=4.78):
    picture(slide,REPORTS/"figuras"/task/(name+".png"),x,y,w,h)


def table(slide,x,y,widths,height,headers,rows,accent=TEAL,highlight=None,size=14):
    w=sum(widths)
    item=slide.shapes.add_table(len(rows)+1,len(headers),Inches(x),Inches(y),Inches(w),Inches(height)).table
    for i,span in enumerate(widths):
        item.columns[i].width=Inches(span)
    row_h=height/(len(rows)+1)
    for i, values in enumerate([headers,*rows]):
        item.rows[i].height=Inches(row_h)
        for j,value in enumerate(values):
            cell=item.cell(i,j)
            cell.margin_top=Inches(.025)
            cell.margin_bottom=Inches(.025)
            cell.margin_left=Inches(.14)
            cell.margin_right=Inches(.08)
            cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb=rgb(NAVY if i==0 else PALE_GREEN if highlight==i-1 else WHITE if i%2 else PAPER)
            p=cell.text_frame.paragraphs[0]
            p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
            r=p.add_run()
            r.text=str(value)
            r.font.name="Arial"
            r.font.size=Pt(size if i else min(size,13.5))
            r.font.bold=i==0 or highlight==i-1
            r.font.color.rgb=rgb(WHITE if i==0 else accent if highlight==i-1 else INK)


def step(slide,x,y,w,h,label,value,detail,color):
    shape(slide,x,y,w,h,WHITE,LINE,True)
    text(slide,x+.22,y+.20,w-.44,.34,label.upper(),10,color,True)
    text(slide,x+.22,y+.63,w-.44,.78,value,22,INK,True)
    text(slide,x+.22,y+1.55,w-.44,h-1.67,detail,13.5,MUTED)


def name(spec):
    return {"additive":"Logística aditiva", "logit":"Regressão logística", "vacuum-kernel":"Kernel por nível de vácuo",
            "local-linear":"Ridge local", "exact-vacuum":"Especialista local por vácuo",
            "lgbm":"LightGBM", "extra":"Extra Trees", "knn":"k-NN", "xgb":"XGBoost",
            "embed":"Rede com embeddings", "tabm":"TabM", "blend":"Mistura de árvore e regra",
            "archive":"Modelo arquivado", "mix":"Comitê ponderado", "cat":"CatBoost"}.get(spec["model"],spec["model"])


def spec_info(spec,task):
    take=spec.get("take")
    if task=="occupancy":
        if not take:
            features={"raw":"Cinco sensores crus","physical":"Sensores + atributos físicos",
                      "temporal":f"Janela causal de {spec.get('window',1)} leituras",
                      "legacy":"Sensores + interações originais","poly":"Sensores + interações polinomiais"}.get(
                          spec["view"],spec["view"])
        else:
            sensors=["temperatura","umidade","luz","CO₂","razão de umidade"]
            features=", ".join(label for i,label in enumerate(sensors) if i in take)
            if spec["view"]=="temporal":
                features += f" em {spec['window']} leituras"
            if any(i>=5 for i in take) and spec["view"]!="temporal":
                features += " + derivados"
            features=features[:1].upper()+features[1:]
        source=f"+{spec['ratio']*100:g}% de {spec['method']}" if spec.get("ratio") else "Dados reais"
        fitting=f"{spec.get('spline')} nós quadráticos · C {num(spec['C'],3)}" if spec["model"]=="additive" else (
            f"Regularização {spec.get('penalty_type','L2')} · C {num(spec['C'],3)}" if spec["model"]=="logit"
            else f"Ajuste {spec.get('scale','standard')}")
        return features,source,fitting
    return "AT, V, AP e RH padronizados","Dados reais",f"{spec.get('spline','—')} nós cúbicos · {spec.get('neighbors','—')} vizinhos"


def arch(slide,task,recipe,item):
    branches=recipe.get("members",[recipe])
    weights=recipe.get("weights",[1.])
    for i,(recipe,weight) in enumerate(zip(branches,weights,strict=True)):
        left=.72+i*6.15 if len(branches)>1 else 2.25
        width=5.72 if len(branches)>1 else 8.83
        card(slide,left,1.64,width,2.62,f"{num(weight*100,0)}%  ·  {name(recipe)}",
             list(spec_info(recipe,task)),TEAL if i==0 else BLUE)
    for i in range(len(branches)):
        centre=3.55+i*6.15 if len(branches)>1 else 6.65
        text(slide,centre-.22,4.44,.44,.40,"↓",22,TEAL,True,PP_ALIGN.CENTER)
    shape(slide,2.62,5.04,8.08,.80,NAVY,None,True)
    message=(f"Presença quando o escore combinado ≥ {num(item['threshold'],6)}" if task=="occupancy"
             else "Potência líquida prevista = tendência + correção residual")
    text(slide,2.83,5.20,7.66,.44,message,18,WHITE,True,PP_ALIGN.CENTER)


def helpers(deck):
    def slide(section,title,who,seconds,notes,kicker=None):
        s=deck.slides.add_slide(deck.slide_layouts[6])
        shape(s,0,0,13.333,7.5,PAPER)
        color=TEAL if section.startswith(("OCCUPANCY","IMPLANTAÇÃO")) else BLUE
        shape(s,0,0,13.333,.10,color)
        text(s,.63,.25,12,.30,section,10.8,color,True)
        text(s,.63,.62,12.1,.58,title,28,INK,True)
        if kicker:
            text(s,.66,1.22,12,.30,kicker,12,MUTED)
        shape(s,.62,7.12,12.08,.013,LINE)
        text(s,.64,7.22,11.05,.18,"DESAFIO FINAL IAM  ·  ENGENHARIA MECATRÔNICA  ·  PGAD",8.5,MUTED)
        text(s,12.0,7.20,.68,.23,f"{len(deck.slides):02}",9.5,MUTED,True,PP_ALIGN.RIGHT)
        timing=f"{seconds//60}:{seconds%60:02}" if seconds is not None else "Reserva"
        s.notes_slide.notes_text_frame.text=f"{who} · {timing}\n{notes}"
        return s
    return slide


def write_deck(results):
    deck=Presentation()
    deck.slide_width,deck.slide_height=Inches(13.333),Inches(7.5)
    deck.core_properties.title="Modelagem preditiva e implantação mecatrônica"
    deck.core_properties.author=AUTHOR
    s6=results["stage6"]
    a,b=(results["tasks"][t] for t in ("occupancy","ccpp"))
    wa,wb=(s6["winners"][t] for t in ("occupancy","ccpp"))
    fa,fb=a["final"],b["final"]["ccpp"]
    orig=results["stage5b"]["comparison"]["Original"]
    rf=orig["ccpp"]["ccpp"]
    archived=s6["inherited"]
    earlier,later=(fa[k]["f1"] for k in PARTS[1:])
    logit=[orig["occupancy"][k]["f1"] for k in PARTS[1:]]
    gain=100*(1-fb["rmse"]/rf["rmse"])
    supported=sum(x>=y for x,y in zip((earlier,later),logit,strict=True))
    message=("Logística original lidera nos dois arquivos UCI." if supported==0
             else "Comparação com a logística original depende do período." if supported==1
             else "Modelo final iguala ou supera a logística original nos dois UCI.")
    slide=helpers(deck)

    s=deck.slides.add_slide(deck.slide_layouts[6])
    shape(s,0,0,13.333,7.5,NAVY)
    shape(s,0,0,.16,7.5,"32A49A")
    text(s,.74,.60,11.8,.34,"DESAFIO FINAL  /  INTRODUÇÃO AO APRENDIZADO DE MÁQUINA",12,"9DCEF6",True)
    text(s,.74,1.26,11.9,1.68,"Modelagem preditiva em\nsistemas mecatrônicos",38,WHITE,True)
    text(s,.78,3.17,11.65,.77,"Ocupação para HVAC e iluminação  ·  Potência líquida em ciclo combinado",19,"CBDBEB")
    for x,title,value,unit,accent in [( .78,"OCCUPANCY",num(later,5),"F1 no UCI posterior","58CFB1"),
                                      ( 6.88,"CCPP",num(fb["rmse"],5),"MW de RMSE no holdout","83BBFA")]:
        shape(s,x,4.31,5.64,1.48,"1C2C46",None,True)
        text(s,x+.20,4.50,2.1,.25,title,10.5,accent,True)
        text(s,x+.20,4.83,2.50,.58,value,27,WHITE,True)
        text(s,x+2.76,5.06,2.65,.34,unit,13,"C8DCEE")
    text(s,.78,6.55,12,.34,AUTHOR,14,"DDE9F5")
    s.notes_slide.notes_text_frame.text="Matheus · 0:25\nApresentar a dupla. Os números da capa referem-se à avaliação congelada. O trabalho compara automação predial e supervisão de uma planta, com dados reais da UCI."

    s=slide("CONTEXTO INDUSTRIAL","Sensores para decisões de sala e de usina","Matheus",45,
            "Occupancy prediz presença e dá apoio a HVAC e iluminação. CCPP estima PE à plena carga para um computador de processo. Explicar grandezas dos sensores e cadências. Rótulo humano e potência medida são os alvos.")
    table(s,.65,1.63,[2.22,1.83,1.78],3.97,["Occupancy · 357","Unidade","Função"],[
        ["Temperatura","°C","Conforto térmico"],["Umidade relativa","%","Umidade do ar"],["Iluminância","lux","Luz e uso"],
        ["CO₂","ppm","Respiração e ventilação"],["Razão de umidade","kg/kg ar seco","Vapor de água"],
        ["Presença","0 / 1","Alvo"]],highlight=5,size=13)
    table(s,6.92,1.63,[2.18,1.58,1.95],3.97,["CCPP · 294","Unidade","Função"],[
        ["AT · temperatura","°C","Admissão"],["V · vácuo","cm Hg","Condensação"],["AP · pressão","mbar","Densidade"],
        ["RH · umidade relativa","%","Mistura do ar"],["PE · potência","MW","Alvo"]],highlight=4,size=13)
    callout(s,"Bases fornecidas","8.143 leituras de treino + 2 arquivos UCI para sala. 9.568 medições originais para usina.")

    s=slide("METODOLOGIA","A seleção termina antes da avaliação oficial","Matheus",50,
            "Em classificação, a estratificação é por prevalência dos blocos, com purga e treino sempre anterior ao fold. CCPP remove duplicatas primeiro. A padronização, a síntese e as splines são ajustadas no treino de cada fold. Usamos partições oficiais historicamente conhecidas, com decisão registrada antes da avaliação atual.")
    for x,label,value,detail,color in [
        (.64,"1 · Desenvolvimento","Splits protegidos","Occupancy · blocos de 120 e embargos de 30/45 leituras. CCPP · 41 duplicatas fora antes do split.",BLUE),
        (4.77,"2 · Validação","OOF e robustez","Cinco folds e três seeds. Cortes de tempo adicionais na sala. Grupos de vácuo disjuntos na planta.",TEAL),
        (8.90,"3 · Avaliação","Modelos selados","Receita, limiar e hash precedem o teste. As partições oficiais já foram expostas no histórico.",RUST),
    ]:
        step(s,x,1.68,3.81,3.95,label,value,detail,color)
    for x in (4.49,8.62):
        text(s,x,3.18,.26,.42,"→",15,BLUE,True,PP_ALIGN.CENTER)
    callout(s,"UCI e holdout","Sala · 1.680 em blocos + 2.665 e 9.752 nos UCI. Usina · 7.621 em CV e 1.906 no holdout.")

    s=slide("OCCUPANCY  /  DADOS","Luz reage rápido, CO₂ depende da ventilação","Matheus",50,
            "Comparar distribuições condicionadas à classe. Zero lux domina a sala vazia no desenvolvimento. Light × CO₂ evidencia sobreposição, especialmente luz sem pessoa ou CO₂ persistente. Pearson descreve associação, sem estabelecer causa.")
    plot(s,"occupancy","distribuicoes",.66,1.57,7.65,3.93)
    plot(s,"occupancy","pearson_development",8.35,1.56,4.33,4.55)
    callout(s,"Interpretação","Luz pode subir sem ocupação. CO₂ pode ficar elevado depois da saída.")

    s=slide("OCCUPANCY  /  FÍSICA","Atributos físicos têm efeito dependente do modelo","Matheus",45,
            "Explicar h do ar úmido, vapor e a interação Light × CO₂ já experimentada pelo original. A tabela é uma ablação acadêmica em desenvolvimento, com treino e folds pareados. Atributos complementares podem facilitar uma família e atrapalhar outra.")
    raw=a["studies"]["etapa2-base"]["confirmation"]
    rows=[[f,num(raw[f]["variants"]["raw_control"]["score_mean"],4),
           num(raw[f]["variants"]["physical_control"]["score_mean"],4),
           num(raw[f]["variants"]["physical_control"]["score_mean"]-raw[f]["variants"]["raw_control"]["score_mean"],4)]
          for f in ("linear","knn","rf","cat")]
    table(s,.68,1.64,[1.77,1.50,1.50,1.45],3.62,["Família","F1 cru","F1 físico","Δ F1"],rows,size=14)
    card(s,7.20,1.65,5.46,3.62,"Grandezas derivadas",[
        "Entalpia do ar úmido · kJ por kg de ar seco.",
        "Pressão de vapor e ponto de orvalho.",
        "Luz × CO₂ · interação empírica."
    ],TEAL)
    callout(s,"Controle","Mesmos folds e família. A leitura da tabela vale para as receitas comparadas na Etapa 2.")

    s=slide("OCCUPANCY  /  GENERALIZAÇÃO","Os períodos mudam a distribuição dos sensores","Matheus",55,
            "Mostrar as medianas por classe, em escala física. Identificar as hipóteses de luz natural, ventilação ou tempo desde a entrada sem lhes atribuir causalidade. Os diagnósticos reais foram feitos após o congelamento. Os cenários de estresse internos prepararam o modelo antes.")
    plot(s,"occupancy","mudanca_distribuicao",.67,1.51,12.0,4.63)
    callout(s,"Separação","Desenvolvimento orienta escolha. Os dois UCI documentam transferência temporal observada.")

    s=slide("OCCUPANCY  /  MODELO","Como o modelo estima a presença","Matheus",50,
            "Explicar a composição exata do congelado. Um modelo aditivo soma funções univariadas na escala do logito, aplica a sigmoide e, em comitê, combina escores. O limiar vem de OOF. Consultar o guia para índices de atributos e pesos de ajuste.")
    arch(s,"occupancy",wa["spec"],a)
    callout(s,"Confirmação",f"F1 nominal principal {num(wa['primary'],5)} · quatro cortes temporais {num(wa['alternate'],5)}.")

    s=slide("OCCUPANCY  /  CALIBRAÇÃO","F1 e custo de erro no ponto de operação","Matheus",50,
            "Ler primeiro F1 e recall. Explicar que AUC resume ordenação e não escolhe limiar. O custo relativo dá peso 3 a FN e 1 a FP. A versão final usa o ponto congelado OOF; a curva ajuda a decidir implantação com uma futura coleta de validação.")
    plot(s,"occupancy","threshold_validation",.63,1.51,7.90,4.77)
    card(s,8.65,1.73,4.02,4.19,f"Corte {num(a['threshold'],5)}",[
        "FP · carga acionada na sala vazia.",
        "FN · perda de serviço com pessoas presentes.",
        "F1 orienta a decisão. Custo relativo orienta a discussão industrial."
    ],RUST)
    callout(s,"Pré-requisito","Recalibrar limiar ou histerese exige uma nova validação rotulada no ambiente-alvo.")

    s=slide("OCCUPANCY  /  TESTE","Resultados externos por período e tipo de erro","Matheus",70,
            "Mostrar o F1, precision e recall no corte congelado. Apontar a célula FN da matriz normalizada no UCI posterior e citar os absolutos. Comparar com a logística original nos mesmos arquivos externos. Os blocos são uma reserva PGAD com protocolo diferente do teste original por leitura.")
    table(s,.66,1.51,[2.15,1.52,1.52,1.66,1.48,1.45,1.05,1.19],1.81,
          ["Partição","F1 final","F1 5B","F1 log. orig.","Precision","Recall","FP","FN"],[
              [label,num(fa[k]["f1"],5),num(archived["occupancy"][k]["f1"],5),
               num(orig["occupancy"][k]["f1"],5) if k in orig["occupancy"] else "—",
               num(fa[k]["precision"],4),num(fa[k]["recall"],4),fa[k]["fp"],fa[k]["fn"]]
              for label,k in zip(("Blocos PGAD","UCI anterior","UCI posterior"),PARTS,strict=True)],highlight=2,size=12)
    plot(s,"occupancy","official_later_diagnostic",.69,3.39,11.91,2.87)
    callout(s,"Comparação",message,accent=RUST)

    s=slide("OCCUPANCY  /  ROBUSTEZ","F1 nominal e sob perturbações de sensores","Matheus",40,
            "Apontar o efeito das perturbações sobre F1, sem interpretar simulação como medição física. A validação prequencial usa apenas folds anteriores para a calibração. Passar para Pedro em oito minutos.")
    plot(s,"occupancy","estresse_validacao",.68,1.48,12.0,4.81)
    callout(s,"Cortes adicionais","Variedade de cenários e validação externa descrevem aspectos distintos da generalização.")

    s=slide("CCPP  /  TERMOFLUIDOS","Calor de exaustão também produz potência","Pedro",50,
            "Explicar Brayton, recuperação térmica e Rankine. A temperatura altera densidade e vazão mássica no compressor. O vácuo informa a condição de condensação. A base registra potência líquida à plena carga em uma planta.")
    for x,label,value,detail,color in [
        (.65,"Ciclo Brayton","Turbina a gás","AT, AP e RH influenciam a massa de ar admitida e a potência.",BLUE),
        (4.78,"Acoplamento térmico","Recuperação","O calor do escape alimenta a geração de vapor.",TEAL),
        (8.90,"Ciclo Rankine","Turbina a vapor","O condensador afeta as condições de expansão do vapor.",BLUE),
    ]:
        step(s,x,1.72,3.81,3.74,label,value,detail,color)
    for x in (4.50,8.63):
        text(s,x,3.18,.26,.42,"→",15,BLUE,True,PP_ALIGN.CENTER)
    callout(s,"Variável prevista","PE em MW é potência elétrica líquida. A aplicação avaliada é supervisão de desempenho.")

    s=slide("CCPP  /  DADOS E FÍSICA","Temperatura, vácuo e densidade na base real","Pedro",55,
            "Discutir AT × PE e V × PE. Na ablação, mostrar que o ganho da densidade varia com o estimador. Densidade do ar úmido soma as parcelas seca e de vapor. A proxy original AP/TK tem interpretação física com hipóteses adicionais.")
    plot(s,"ccpp","sensor_scatter_development",.68,1.55,8.33,4.52)
    control=b["studies"]["etapa2-base"]["confirmation"]
    crows=[[f,num(-control[f]["variants"]["raw_control"]["score_mean"],3),
            num(-control[f]["variants"]["physical_control"]["score_mean"],3)] for f in ("linear","rf","extra","cat")]
    table(s,9.02,1.94,[1.34,1.10,1.15],3.27,["Modelo","Cru","Físico"],crows,size=11.5)
    text(s,9.10,5.38,3.34,.53,"RMSE OOF (MW) · ablação pareada",12,MUTED)
    callout(s,"Hipótese física","Em pressão comparável, ar mais quente tende a reduzir densidade e vazão mássica.")

    s=slide("CCPP  /  MODELO","Tendência global e correção nos regimes locais","Pedro",60,
            "Descrever splines cúbicas com ridge, vizinhos em coordenadas escaladas e correção residual. O kernel aprende correções por nível de V quando existe suporte e usa o vizinho local geral nas demais situações. Os pesos anisotrópicos são parâmetros preditivos, sem interpretação causal.")
    arch(s,"ccpp",wb["spec"],b)
    group5=-s6["finalists"]["ccpp"][0]["alternate"]
    callout(s,"Separação por V",f"RMSE em níveis de vácuo disjuntos {num(-wb['alternate'],5)} MW · 5B {num(group5,5)} MW.")

    s=slide("CCPP  /  TESTE","Aderência no holdout de 1.906 medições","Pedro",60,
            "Comparar versão final e original no mesmo holdout. O gráfico usa a Random Forest reajustada e a tabela usa a métrica publicada do original. R² é global. MW de MAE indica o erro absoluto típico e RMSE dá peso maior a erros grandes.")
    old=results["stage5b"]["comparison"]["etapa4"]["ccpp"]["ccpp"]
    table(s,.65,1.54,[4.15,2.63,2.63,2.63],2.18,["Referência","RMSE (MW)","MAE (MW)","R²"],
          [[label,num(d["rmse"],5),num(d["mae"],5),num(d["r2"],5)]
           for label,d in [("Modelo final",fb),("Etapa 5B",archived["ccpp"]["ccpp"]),
                           ("Etapa 4",old),("Original · Random Forest",rf)]],
          highlight=0,size=14)
    plot(s,"ccpp","ccpp_diagnostic",.69,3.77,12.0,2.53)
    delta=fb["rmse"]-archived["ccpp"]["ccpp"]["rmse"]
    sign="maior" if delta>0 else "menor" if delta<0 else "igual"
    callout(s,"Ganho e limite",f"RMSE {num(gain,2)}% abaixo do original e {num(abs(delta),5)} MW {sign} frente à 5B.")

    s=slide("CCPP  /  RESÍDUOS","Erros variam com a faixa de potência","Pedro",45,
            "Explicar a convenção real menos predito. Mostrar a distribuição e os desvios padrão por decil de potência prevista. Dispersão variável pede cautela com uma única margem de erro operacional. Nenhuma causa de outliers foi observada diretamente.")
    plot(s,"ccpp","residuos",.66,1.48,12.0,4.86)
    callout(s,"No holdout",f"Viés residual {num(fb['bias'],4)} MW · p95 do erro absoluto {num(fb['abs_error_p95'],3)} MW.")

    s=slide("COMPARAÇÃO DE MÉTODOS","Clássicos, redes e ablações de síntese","Pedro",55,
            "O roteiro exige três clássicos e MLP. Comparar controles clássicos, MLP e CfC no mesmo desenvolvimento quando especificado. Acrescentar que o PGAD começou como destilação com perda física, mas a busca comparativa permite selecionar qualquer família. A síntese e atributos físicos tiveram efeitos heterogêneos.")
    classics=[]
    for label,model in [("Logística / Ridge","LogisticRegression"),("k-NN","KNN"),("Random Forest","RandomForest"),
                        ("MLP","MLP"),("LNN CfC","LNN")]:
        l=next(r for r in a["legacy"] if r["model"]==model)
        r=next(x for x in b["legacy"] if x["model"]==("RidgeLinear" if model=="LogisticRegression" else model))
        classics.append([label,num(l["pgad_validation"],4),num(r["pgad_validation"],4)])
    table(s,.66,1.63,[2.55,2.15,2.11],4.29,["Família original reajustada","F1 a 0,5","RMSE (MW)"],classics,size=13)
    card(s,7.77,1.63,4.93,4.29,"Controles de síntese",[
        "Occupancy · XGBoost 0,98872 real e 0,97997 com Mixup +10%, em três seeds.",
        "CCPP · síntese local +25% teve redução mediana de −0,00091 MW em 53 pares na Etapa 4."
    ],TEAL)
    callout(s,"Escopo","As comparações OOF dos clássicos usam o ponto 0,5 para Occupancy. A busca final avalia robustez.")

    s=slide("IMPLANTAÇÃO  /  CPU","A melhor previsão precisa caber no ciclo de decisão","Pedro",55,
            "Os benchmarks rodam em processos limpos, uma thread CPU, 512 leituras incluindo pré-processamento. A mediana é de repetições. Explicar diferença entre bundle e RSS e por que a média em lote original não é comparável ao p95 individual. Apontar fronteira e alvo de um milissegundo.")
    plot(s,"occupancy","tradeoff_finalistas",.70,1.49,5.98,3.29)
    plot(s,"ccpp","tradeoff_finalistas",6.68,1.49,5.98,3.29)
    lat=[]
    for label,item in [("Occupancy",a),("CCPP",b)]:
        val=item["deployment"]
        lat.append([label,*[num(val[f"latency_p{k}_ms"]) for k in (50,95,99)],
                    num(val["model_bytes"]/1024,1),num(val["rss_peak_bytes"]/2**20,0)])
    table(s,.68,4.92,[2.44,1.91,1.91,1.91,1.91,1.92],1.22,
          ["Eixo","p50 (ms)","p95 (ms)","p99 (ms)","Bundle (KiB)","RSS (MiB)"],lat,size=13)
    callout(s,"Medição","CPU Xeon E5-2697 v3. O custo de aquisição, rede e atuadores é adicional.")

    s=slide("CONCLUSÕES","Evidência útil com limites de transferência","Pedro",40,
            "Concluir com a força e a limitação de cada eixo. Falar das diferenças nos dois UCI e do ganho real em CCPP. Uma sala e uma planta não bastam para extrapolar. A escolha foi preservada após abrir o teste. Encerrar em quinze minutos e aguardar perguntas.")
    card(s,.66,1.68,5.85,3.95,"Sala · Occupancy",[
        f"F1 {num(earlier,5)} e {num(later,5)} nos arquivos UCI.",
        message,
        "Em campo, medir mudanças de luz e ventilação, transições, consumo e conforto."
    ],TEAL)
    card(s,6.81,1.68,5.85,3.95,"Usina · CCPP",[
        f"RMSE {num(fb['rmse'],5)} MW no holdout.",
        f"Redução de {num(gain,2)}% ante o original.",
        "A transferência para níveis de vácuo ausentes aumenta o erro. Uso avaliado à plena carga."
    ],BLUE)
    callout(s,"Implantação","Computador de processo como alvo medido. Controle em CLP ou Cortex-M requer portabilidade e aferição.")

    appendix(deck,slide,results)
    path=REPORTS/SLIDES
    deck.save(path)
    return path


def appendix(deck,slide,results):
    stage=results["stage6"]
    a,b=(results["tasks"][k] for k in ("occupancy","ccpp"))
    fa=a["final"]
    orig=stage["original"]
    s=slide("ARGUIÇÃO  /  OCCUPANCY","Benchmark original preservado","Dupla",None,
            "Todos os valores deste slide foram publicados pelo projeto original. O teste interno estratificou por linha e difere dos blocos reservados pelo PGAD.")
    table(s,.66,1.60,[2.65,1.75,1.85,1.87,1.87,2.03],4.54,
          ["Modelo original","CV F1","F1 interno","AUC interna","F1 UCI ant.","F1 UCI post."],
          [[r["model"],*[num(r[k],5) for k in ("cv_f1","test_f1","test_roc_auc","oot1_f1","oot2_f1")]]
           for r in orig["occupancy"]],highlight=5,size=13)
    callout(s,"Leitura","MLP liderou no teste interno original. A logística liderou nos dois arquivos UCI.")

    s=slide("ARGUIÇÃO  /  CCPP","Seis regressores no projeto original","Dupla",None,
            "As colunas de erro vêm do benchmark arquivado. A latência publicada na época foi média por amostra de inferência em lote.")
    table(s,.66,1.58,[2.58,2.34,2.36,2.36,2.36],4.53,["Modelo","CV RMSE (MW)","Holdout RMSE","MAE (MW)","R²"],
          [[r["model"],*[num(r[k],5) for k in ("cv_rmse_mw","test_rmse_mw","test_mae_mw","test_r2")]]
           for r in orig["ccpp"]],highlight=0)
    callout(s,"Leitura","O holdout foi mantido após deduplicação. A comparação de RMSE é na mesma partição.")

    for axis,title,metric in (("occupancy","Occupancy","F1 OOF a 0,5"),("ccpp","CCPP","RMSE OOF em MW")):
        s=slide("ARGUIÇÃO  /  TREINAMENTO",f"Calibração de hiperparâmetros · {title}","Dupla",None,
                "Curvas preservadas da rodada acadêmica. São pontos da busca conjunta, com variantes e outros hiperparâmetros além do exibido.")
        plot(s,axis,"calibracao_academica",.66,1.51,12.01,4.75)
        callout(s,"Métrica da curva",metric+" · vizinhos do k-NN, profundidade da RF e largura da MLP.")

    s=slide("ARGUIÇÃO  /  DEEP LEARNING","MLP e CfC no histórico experimental","Dupla",None,
            "Curvas originais da GTX 1650. O decaimento das perdas ilustra ajuste e saturação. Para generalização, consultar validação e testes conforme cada protocolo.")
    picture(s,HOME.parent/"data/08_reporting/neural_training_curves.png",.67,1.49,12.0,4.79)
    callout(s,"Interpretação","CfC modela estado oculto contínuo em forma fechada. A avaliação comparativa incluiu MLP e CfC.")

    s=slide("ARGUIÇÃO  /  DESTILAÇÃO","Por que a hipótese de destilação foi avaliada","Dupla",None,
            "Explicar que a cabeça auxiliar aproxima uma grandeza física determinística. Os professores treinam "
            "em trecho interno anterior e geram alvos suaves no trecho interno reservado. O comitê da ablação "
            "aprende no treino completo do fold. A seleção da entrega favoreceu outras famílias.")
    va,vb=(pgad_ablation(item)[1] for item in (a,b))
    options=(("search_winner","Aluno PGAD"),("student_only","Aluno supervisionado"),
             ("no_physics_loss","Sem reconstrução física"),("teacher_only","Comitê no treino completo"))
    rows=[[label,num(va[k]["score_mean"],5),num(-vb[k]["score_mean"],5)] for k,label in options]
    table(s,.69,1.64,[3.00,1.80,1.82],3.81,["Ablação histórica","F1 a 0,5","RMSE (MW)"],rows,highlight=0,size=12.5)
    card(s,7.58,1.64,5.09,3.81,"Três termos da perda",[
        "Supervisão com rótulos reais.",
        "Aprendizado dos escores dos professores.",
        "Reconstrução de entalpia ou densidade."
    ],TEAL)
    callout(s,"Hipótese testada","PGAD designa o experimento. O modelo final de cada eixo tem sua própria receita.")

    s=slide("ARGUIÇÃO  /  FÍSICA","Luz, CO₂ e a faixa operacional da usina","Dupla",None,
            "A dispersão da sala separa estados por cor. O histograma da usina descreve a amostra a plena carga. Citar que a magnitude de mudança varia por dia.")
    plot(s,"occupancy","sensor_scatter_development",.65,1.53,5.95,4.46)
    plot(s,"ccpp","distribuicoes",6.62,1.55,6.07,4.46)
    callout(s,"Fonte","Gráficos de exploração usam as partições de desenvolvimento.")

    s=slide("ARGUIÇÃO  /  TRANSIÇÕES","Entradas e saídas detectadas na sala","Dupla",None,
            "A mediana do atraso é condicionada à detecção. As perdas contam separadamente. A contagem reinicia nos cortes e lacunas da série.")
    events=[]
    for label,k in zip(("Blocos PGAD","UCI anterior","UCI posterior"),PARTS,strict=True):
        for kind,d in fa[k]["events"].items():
            ev=d["median_delay_seconds"]
            events.append([label,"Entrada" if kind=="1" else "Saída",d["detected"],d["missed"],num(ev,1) if ev is not None else "—"])
    table(s,.68,1.60,[3.10,2.06,2.29,2.29,2.27],4.53,
          ["Partição","Transição","Detectadas","Perdidas","Atraso mediano (s)"],events,size=13)
    callout(s,"Controle","Uma histerese altera atrasos e incidência de erros. A calibração pede dados da instalação.")

    s=slide("ARGUIÇÃO  /  CLASSIFICAÇÃO","ROC e confusão nas partições adicionais","Dupla",None,
            "Comentar as diferenças nas proporções por classe. Os blocos internos são um teste distinto "
            "do UCI anterior. O UCI posterior aparece no slide principal de resultados.")
    plot(s,"occupancy","academic_blocks_diagnostic",.65,1.56,6.04,4.55)
    plot(s,"occupancy","official_earlier_diagnostic",6.70,1.56,5.98,4.55)
    callout(s,"Mesma decisão","O limiar congelado vale nos blocos PGAD e nos dois arquivos UCI.")

    s=slide("ARGUIÇÃO  /  PROTOCOLO","Evolução nas mesmas partições de avaliação","Dupla",None,
            "Distinguir o histórico oficial da seleção interna. Chamamos a atenção para perdas e exposições anteriores. A cronologia completa está no roadmap.")
    plot(s,"occupancy","comparativo_oficial",.62,1.57,6.12,4.51)
    plot(s,"ccpp","comparativo_oficial",6.75,1.57,5.92,4.51)
    callout(s,"Rastreabilidade","As receitas congeladas foram mantidas após medir os testes oficiais.")

    s=slide("ARGUIÇÃO  /  ROBUSTEZ","Testar transferência sem especialistas de vácuo","Dupla",None,
            "Separar todo valor de vácuo por fold remove o especialista daquele nível. Aumenta a dificuldade. Comparar somente condições e modelos medidos.")
    records=b["grouped_validation"]["results"]
    rows=[[k,num(v["rmse"],5),num(v["mae"],5),num(v["r2"],5)] for k,v in records.items()]
    table(s,.69,1.60,[4.09,2.66,2.66,2.62],4.39,["Receita","RMSE (MW)","MAE (MW)","R²"],rows,size=13)
    callout(s,"Teste de regime","GroupKFold agrupa medições pelo valor de V e usa o desenvolvimento.")

    s=slide("ARGUIÇÃO  /  GOVERNANÇA","O que foi medido e o que requer nova coleta","Dupla",None,
            "Explicar os hashes, os perfis CPU e a exposição histórica. Nomear o ZIP, a documentação e a reserva de 5B. O pacote acadêmico reexecuta os controles e recompõe resultados arquivados.")
    card(s,.67,1.61,5.89,4.35,"Procedimento reprodutível",[
        "Manifesto, seeds e posições de fold.",
        "Previsões OOF e métricas oficiais persistidas.",
        "Bundles congelados e exportação equivalente.",
        "Notebook executado com recursos relativos."
    ],TEAL)
    card(s,6.79,1.61,5.87,4.35,"Limites",[
        "Uma sala e uma usina em plena carga.",
        "UCI e holdout conhecidos historicamente.",
        "RSS inclui Python e bibliotecas.",
        "Aquisição e atuadores exigem teste próprio."
    ],BLUE)
