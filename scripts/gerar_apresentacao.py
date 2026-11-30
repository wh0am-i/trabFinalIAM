"""Gera apresentação executiva de 20 slides (.pptx) focada em treinamento e resultados."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "data" / "08_reporting"
OUT = ROOT / "reports" / "IAM_DesafioFinal_Apresentacao.pptx"

# Paleta moderna de engenharia
NAVY = RGBColor(15, 23, 42)        # #0F172A
SLATE = RGBColor(51, 65, 85)       # #334155
MUTED = RGBColor(100, 116, 139)    # #64748B
BG = RGBColor(248, 250, 252)       # #F8FAFC
WHITE = RGBColor(255, 255, 255)
BLUE = RGBColor(37, 99, 235)       # #2563EB
EMERALD = RGBColor(5, 150, 105)    # #059669
ORANGE = RGBColor(234, 88, 12)     # #EA580C
BORDER = RGBColor(226, 232, 240)   # #E2E8F0
ROW_ALT = RGBColor(241, 245, 249)  # #F1F5F9
HIGHLIGHT = RGBColor(219, 234, 254)# #DBEAFE

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


TOTAL_SLIDES = 23


def add_header(slide, section: str, title: str, page_num: int) -> None:
    set_bg(slide, BG)
    # Faixa superior fina
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Tag da seção
    tb_sec = slide.shapes.add_textbox(Inches(0.6), Inches(0.22), Inches(8.0), Inches(0.3))
    p = tb_sec.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = section.upper()
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = BLUE

    # Título principal
    tb_title = slide.shapes.add_textbox(Inches(0.6), Inches(0.48), Inches(11.8), Inches(0.6))
    p2 = tb_title.text_frame.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.size = Pt(24)
    r2.font.bold = True
    r2.font.color.rgb = NAVY

    # Linha divisória
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.12), Inches(12.13), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Rodapé
    tb_foot = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(10.0), Inches(0.28))
    pf = tb_foot.text_frame.paragraphs[0]
    rf = pf.add_run()
    rf.text = "Desafio Final IAM — Engenharia Mecatrônica | Kedro • Optuna • MLflow • PyTorch (MLP + LNN)"
    rf.font.size = Pt(9.5)
    rf.font.color.rgb = MUTED

    tb_pg = slide.shapes.add_textbox(Inches(11.6), Inches(7.12), Inches(1.13), Inches(0.28))
    pp = tb_pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    rp = pp.add_run()
    rp.text = f"{page_num} / {TOTAL_SLIDES}"
    rp.font.size = Pt(9.5)
    rp.font.bold = True
    rp.font.color.rgb = MUTED


def add_card(slide, left, top, width, height, title: str, bullets: list[str], accent: RGBColor = BLUE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)

    # Barra lateral de destaque
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.08), height)
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.14), width - Inches(0.32), height - Inches(0.24))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.size = Pt(14)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    for b in bullets:
        p = tf.add_paragraph()
        p.space_before = Pt(6)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.size = Pt(12)
        r.font.color.rgb = SLATE


def add_kpi(slide, left, top, width, height, label: str, value: str, sub: str, accent: RGBColor):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.adjustments[0] = 0.06
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)

    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Inches(0.08))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = accent
    top_bar.line.fill.background()

    tb = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.2), width - Inches(0.4), height - Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True

    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label.upper()
    r1.font.size = Pt(10.5)
    r1.font.bold = True
    r1.font.color.rgb = MUTED

    p2 = tf.add_paragraph()
    p2.space_before = Pt(8)
    r2 = p2.add_run()
    r2.text = value
    r2.font.size = Pt(30)
    r2.font.bold = True
    r2.font.color.rgb = accent

    p3 = tf.add_paragraph()
    p3.space_before = Pt(8)
    r3 = p3.add_run()
    r3.text = sub
    r3.font.size = Pt(11.5)
    r3.font.color.rgb = SLATE


def add_image_fit(slide, img_path: Path, left, top, max_w, max_h):
    from PIL import Image as PILImage

    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), x, y, width=w, height=h)


def add_styled_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], highlight_rows: set[int] | None = None):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = shape.table
    highlight_rows = highlight_rows or set()

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        bg = HIGHLIGHT if r_idx in highlight_rows else (ROW_ALT if r_idx % 2 == 1 else WHITE)
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.size = Pt(11)
            r.font.bold = (c == 0) or (r_idx in highlight_rows)
            r.font.color.rgb = NAVY


def build_deck() -> None:
    prs = new_prs()
    blank = prs.slide_layouts[6]

    df_a = pd.read_csv(REP / "eixo_a_metrics.csv")
    df_b = pd.read_csv(REP / "eixo_b_metrics.csv")
    sum_a = json.loads((REP / "eixo_a_summary.json").read_text())
    sum_b = json.loads((REP / "eixo_b_summary.json").read_text())

    # SLIDE 1 — CAPA
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), SLIDE_H)
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.95), Inches(1.45), Inches(11.4), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "DESAFIO FINAL — INTRODUÇÃO AO APRENDIZADO DE MÁQUINA"
    r0.font.size = Pt(14)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(96, 165, 250)

    p1 = tf.add_paragraph()
    p1.space_before = Pt(16)
    r1 = p1.add_run()
    r1.text = "Modelagem Preditiva e Embarque Mecatrônico:\nClássicos, MLP e Liquid Neural Networks (LNN)"
    r1.font.size = Pt(36)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(22)
    r2 = p2.add_run()
    r2.text = "Eixo A: Detecção de Ocupação IoT (UCI #357)  •  Eixo B: Usina Termelétrica CCPP (UCI #294)\nOrquestração Reprodutível com Kedro + Optuna (TPE) + MLflow + PyTorch CUDA"
    r2.font.size = Pt(16)
    r2.font.color.rgb = RGBColor(203, 213, 225)

    p3 = tf.add_paragraph()
    p3.space_before = Pt(36)
    r3 = p3.add_run()
    r3.text = "Dupla: Matheus Covre de Queiroz  &  Pedro Dias Sartorio\nEngenharia Mecatrônica  |  Apresentação Técnica de Resultados (23 Slides)"
    r3.font.size = Pt(14.5)
    r3.font.bold = True
    r3.font.color.rgb = RGBColor(226, 232, 240)

    # SLIDE 2 — ARQUITETURA MLOPS
    s = prs.slides.add_slide(blank)
    add_header(s, "Arquitetura & Metodologia", "Pipeline Automatizado: Kedro + Optuna + MLflow + GPU", 2)
    add_card(s, Inches(0.6), Inches(1.4), Inches(3.85), Inches(2.5), "1. Orquestração (Kedro)", [
        "6 nós desacoplados: Prepare → Optuna Tune → Train & Eval.",
        "Execução completa em 1 comando (./run_pipeline.sh).",
        "Catálogo versionado: CSVs, JSONs de hiperparâmetros e modelos .pkl."
    ], BLUE)
    add_card(s, Inches(4.74), Inches(1.4), Inches(3.85), Inches(2.5), "2. Busca Avançada (Optuna)", [
        "TPESampler multivariado + MedianPruner (poda precoce).",
        "40 trials (Lineares/KNN), 25 (RF/SVM), 20 (MLP/LNN).",
        "Otimização conjunta de scaler (Standard vs Robust) e arquitetura."
    ], ORANGE)
    add_card(s, Inches(8.88), Inches(1.4), Inches(3.85), Inches(2.5), "3. Rastreamento (MLflow) & GPU", [
        "Registro automático em SQLite + artefatos no servidor local.",
        "MLP e LNN (ncps.torch.CfC) aceleradas em PyTorch CUDA (GTX 1650).",
        "Zero data leakage: scaler encapsulado no sklearn Pipeline."
    ], EMERALD)
    add_card(s, Inches(0.6), Inches(4.2), Inches(12.13), Inches(2.6), "Diferencial Técnico: Por que incluir Liquid Neural Networks (LNN)?", [
        "Além dos 4 algoritmos clássicos e da MLP exigidos no roteiro, avaliamos Redes Neurais Líquidas (Closed-form Continuous-time — CfC).",
        "Modeladas por equações diferenciais contínuas em forma fechada, oferecem alta expressividade com poucos neurônios e inferência ultrarrápida (~0,001 ms/amostra).",
        "Permite comparar diretamente paradigmas clássicos, redes feed-forward (MLP) e redes contínuas (LNN) sob critérios reais de embarque industrial."
    ], NAVY)

    # SLIDE 3 — RESUMO EXECUTIVO DE KPIs
    s = prs.slides.add_slide(blank)
    add_header(s, "Visão Executiva", "Principais Resultados Alcançados nos Dois Eixos", 3)
    add_kpi(s, Inches(0.6), Inches(1.5), Inches(2.85), Inches(2.4), "Eixo A • Melhor Modelo", "F1 = 0.9857", "MLP (PyTorch CUDA)\nAUC 0.9993 • 73.4 KB", BLUE)
    add_kpi(s, Inches(3.7), Inches(1.5), Inches(2.85), Inches(2.4), "Eixo A • Destaque LNN", "F1 = 0.9829", "LNN CfC empata com RF\n57× mais rápida na inferência", ORANGE)
    add_kpi(s, Inches(6.8), Inches(1.5), Inches(2.85), Inches(2.4), "Eixo B • Menor Erro", "3.54 MW", "RandomForest (R² = 0.9574)\nMAE = 2.52 MW • SCADA", EMERALD)
    add_kpi(s, Inches(9.9), Inches(1.5), Inches(2.85), Inches(2.4), "Eixo B • Salto Neural", "R² = 0.9507", "MLP (3.81 MW) e LNN (3.84 MW)\nSuperaram SVR em 960× menos RAM", BLUE)
    add_card(s, Inches(0.6), Inches(4.25), Inches(12.13), Inches(2.5), "Impacto da Busca Avançada com Optuna + PyTorch CUDA", [
        "No Eixo A, a MLP saltou de F1 0.9704 → 0.9857 (+1,53 p.p.) e a LNN saltou de F1 0.9706 → 0.9829 (+1,23 p.p.), superando modelos clássicos em latência e compactação.",
        "No Eixo B, a LNN reduziu o RMSE de 5.90 MW → 3.84 MW (-35% de erro!), subindo de R² 0.8815 → 0.9498 e batendo o SVR_RBF (3.92 MW).",
        "A engenharia de recursos baseada em física melhorou quantitativamente ambos os eixos antes mesmo da otimização de hiperparâmetros."
    ], NAVY)

    # SLIDE 4 — DESCRIÇÃO DOS DATASETS E SENSORES FÍSICOS
    s = prs.slides.add_slide(blank)
    add_header(s, "Contextualização Mecatrônica", "Datasets Reais e Sensores Físicos dos Dois Eixos", 4)
    add_styled_table(
        s,
        Inches(0.6),
        Inches(1.4),
        Inches(5.9),
        Inches(4.1),
        ["Eixo A — Sensor IoT", "Grandeza / Unidade", "Papel Físico"],
        [
            ["Temperature", "Temperatura (°C)", "Carga térmica metabólica"],
            ["Humidity", "Umidade Relativa (%)", "Conforto e vapor d'água"],
            ["Light", "Iluminância (Lux)", "Acionamento de luminárias"],
            ["CO2", "Dióxido de Carbono (ppm)", "Respiração humana (inercial)"],
            ["HumidityRatio", "Razão de Mistura (kg/kg)", "Umidade absoluta do ar"],
            ["Occupancy (Alvo)", "Binário {0, 1}", "0 = Vazia | 1 = Ocupada"],
        ],
        highlight_rows={5},
    )
    add_styled_table(
        s,
        Inches(6.83),
        Inches(1.4),
        Inches(5.9),
        Inches(4.1),
        ["Eixo B — Sensor CCPP", "Grandeza / Unidade", "Papel Termodinâmico"],
        [
            ["AT", "Temp. Ambiente (°C)", "Densidade do ar (Brayton)"],
            ["V", "Vácuo Exaustão (cm Hg)", "Contrapressão (Rankine)"],
            ["AP", "Pressão Atmosf. (mbar)", "Massa específica na sucção"],
            ["RH", "Umidade Relativa (%)", "Entalpia do ar admitido"],
            ["PE (Alvo)", "Potência Líquida (MW)", "Saída elétrica horária (420–495)"],
        ],
        highlight_rows={4},
    )
    add_card(s, Inches(0.6), Inches(5.72), Inches(12.13), Inches(1.2), "Volume de Dados e Protocolo de Validação", [
        "Eixo A (UCI #357): 8.143 amostras de treino (split estratificado 80/20) + 2 arquivos independentes temporais (datatest: 2.665 e datatest2: 9.752) para validação Out-of-Time.",
        "Eixo B (UCI #294): 9.568 medições originais → 9.527 registros únicos após remoção de 41 duplicatas exatas antes do split 80/20."
    ], NAVY)

    # SLIDE 5 — EIXO A: EDA CORRELAÇÃO
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Classificação (Occupancy)", "Análise Exploratória Física: Mapa de Correlação de Pearson", 5)
    add_image_fit(s, REP / "eixo_a_eda_corr.png", Inches(0.55), Inches(1.3), Inches(6.8), Inches(5.6))
    add_card(s, Inches(7.55), Inches(1.45), Inches(5.18), Inches(5.2), "Interpretação dos Fenômenos Físicos", [
        "Light (r = +0,91): preditor mais forte e instantâneo — luminárias são ligadas assim que ocupantes entram na sala.",
        "CO₂ (r = +0,71): forte correlação metabólica (respiração), mas com inércia temporal (sobe gradualmente e demora a dissipar após saída).",
        "Temperature (r = +0,54): dissipação térmica humana e equipamentos elevam a temperatura ambiente.",
        "Humidity & HumidityRatio: correlação mais fraca isoladamente, mas essenciais quando combinadas com temperatura (ponto de orvalho).",
        "Conclusão EDA: o problema combina um sinal rápido (Light) e sinais inerciais (CO₂/Temp) — ideal para modelos não lineares."
    ], BLUE)

    # SLIDE 6 — EIXO A: DISPERSÃO E ANTI-LEAKAGE
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Classificação (Occupancy)", "Dispersão Física (Light × CO₂) e Blindagem contra Data Leakage", 6)
    add_image_fit(s, REP / "eixo_a_eda_scatter.png", Inches(0.55), Inches(1.3), Inches(6.9), Inches(5.6))
    add_card(s, Inches(7.65), Inches(1.45), Inches(5.08), Inches(5.2), "Separação de Regimes & Pré-processamento", [
        "Regime Vazio (azul): concentrado próximo a Light ≈ 0 Lux e CO₂ basal (~400–600 ppm).",
        "Regime Ocupado (vermelho): Light > 350 Lux combinado com CO₂ elevado (600–2000 ppm).",
        "Zona de ambiguidade: dias com luz natural (Light > 0 sem ocupantes) ou sala recém-esvaziada (CO₂ ainda alto) — exige fronteira não linear.",
        "Blindagem Anti-Leakage: remoção de registro_original e date; divisão estratificada 80/20 (6.514 treino / 1.629 teste).",
        "Escalonamento ajustado exclusivamente no treino dentro do Pipeline em cada fold da validação cruzada."
    ], EMERALD)

    # SLIDE 7 — EIXO A: FEATURE ENGINEERING
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Engenharia de Recursos", "Features Físicas Derivadas e Prova Quantitativa (Ablation)", 7)
    add_card(s, Inches(0.6), Inches(1.45), Inches(5.8), Inches(2.55), "Feature 1: Light_x_CO2 = (Light × CO₂) / 1000", [
        "Captura o acoplamento simultâneo entre iluminação ativa e carga metabólica humana.",
        "Ajuda a separar luz solar em sala vazia (Light alto, CO₂ baixo) de ocupação real (ambos altos)."
    ], BLUE)
    add_card(s, Inches(6.9), Inches(1.45), Inches(5.8), Inches(2.55), "Feature 2: DewPoint_Approx = T − (100 − RH) / 5", [
        "Aproximação psicrométrica do ponto de orvalho ambiente.",
        "Resume temperatura e umidade relativa em um índice direto de carga térmica/latente para controle de HVAC."
    ], ORANGE)
    add_kpi(s, Inches(0.6), Inches(4.35), Inches(3.8), Inches(2.3), "Baseline (5 Sensores)", f"{sum_a['fe_ablation_cv_f1_base']:.5f}", "CV 5-Fold F1-Score (Reg. Logística)", MUTED)
    add_kpi(s, Inches(4.75), Inches(4.35), Inches(3.8), Inches(2.3), "Com Features Físicas (7)", f"{sum_a['fe_ablation_cv_f1_physical']:.5f}", "CV 5-Fold F1-Score (+0.00034)", EMERALD)
    add_card(s, Inches(8.9), Inches(4.35), Inches(3.83), Inches(2.3), "Validação do Ganho", [
        "Ganho consistente em validação cruzada estratificada.",
        "Mantida em todos os 6 modelos concorrentes."
    ], NAVY)

    # SLIDE 8 — EIXO A: OPTUNA CALIBRAÇÃO
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Otimização de Hiperparâmetros", "Calibração Gráfica com Optuna (TPE Multivariado + Pruner)", 8)
    add_image_fit(s, REP / "eixo_a_optuna_history.png", Inches(0.5), Inches(1.25), Inches(12.3), Inches(4.55))
    add_card(s, Inches(0.6), Inches(5.9), Inches(12.13), Inches(1.08), "Leitura da Convergência do Optuna", [
        "Todos os modelos convergiram rapidamente: RandomForest atingiu CV F1=0.9856, KNN=0.9850 (Manhattan, k=23), SVM=0.9838, MLP=0.9838 (64-256 ReLU) e LNN=0.9832 (CfC 64 unid.)."
    ], ORANGE)

    # SLIDE 9 — EIXO A: TABELA COMPARATIVA
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Resultados Comparativos", "Benchmark Completo dos 6 Modelos (Clássicos + MLP + LNN)", 9)
    headers_a = ["Modelo", "CV F1", "Test Acc", "Precision", "Recall", "Test F1", "ROC-AUC", "OOT1 F1", "OOT2 F1", "ms/am.", "KB"]
    rows_a = [
        [
            str(r["model"]),
            f"{r['cv_f1']:.4f}",
            f"{r['test_accuracy']:.4f}",
            f"{r['test_precision']:.4f}",
            f"{r['test_recall']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['test_roc_auc']:.4f}",
            f"{r['oot1_f1']:.4f}",
            f"{r['oot2_f1']:.4f}",
            f"{r['inference_ms_per_sample']:.5f}",
            f"{r['model_size_kb']:.1f}",
        ]
        for _, r in df_a.iterrows()
    ]
    add_styled_table(s, Inches(0.55), Inches(1.4), Inches(12.23), Inches(3.7), headers_a, rows_a, highlight_rows={0, 2})
    add_card(s, Inches(0.6), Inches(5.35), Inches(12.13), Inches(1.55), "Principais Insights da Tabela (Eixo A)", [
        "MLP (PyTorch CUDA) lidera no teste interno (F1=0.9857, Acc=99.39%) com apenas 73.4 KB e inferência de 0.00084 ms — 70× mais rápida que RandomForest.",
        "LNN (CfC 64 unid.) empata em Test F1 (0.9829) e Recall (99.71%) com a RandomForest, ocupando 6,8× menos memória e generalizando melhor nos testes temporais (OOT1/OOT2)."
    ], BLUE)

    # SLIDE 10 — EIXO A: CURVAS ROC
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Avaliação Probabilística", "Curvas ROC Comparativas e Poder de Discriminação (AUC)", 10)
    add_image_fit(s, REP / "eixo_a_roc_curves.png", Inches(0.55), Inches(1.3), Inches(7.1), Inches(5.6))
    add_card(s, Inches(7.85), Inches(1.45), Inches(4.88), Inches(5.2), "O que as Curvas ROC Revelam?", [
        "Quatro modelos superam AUC = 0.999 (RF 0.9995, MLP 0.9993, LNN 0.9993, KNN 0.9992), indicando separação quase perfeita entre sala vazia e ocupada.",
        "A curva sobe verticalmente para TPR > 0.99 com FPR < 0.02, permitindo operar em alta sensibilidade sem disparar falsos alarmes excessivos.",
        "A LogisticRegression (AUC = 0.9921) tem leve queda de separação não linear no teste interno, mas mantém fronteira simples e robusta a drift temporal.",
        "Alta qualidade de ranking probabilístico viabiliza o ajuste fino de limiar (Threshold Tuning) no próximo passo."
    ], BLUE)

    # SLIDE 11 — EIXO A: MATRIZES DE CONFUSÃO
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Análise de Erros", "Matrizes de Confusão Normalizadas: MLP vs LNN", 11)
    add_image_fit(s, REP / "eixo_a_confusion_matrices.png", Inches(0.55), Inches(1.35), Inches(12.2), Inches(4.35))
    add_card(s, Inches(0.6), Inches(5.82), Inches(12.13), Inches(1.15), "Diagnóstico dos Erros de Classificação", [
        "Tanto MLP quanto LNN alcançam 99,7% de Recall (apenas 0,3% de Falsos Negativos), garantindo conforto contínuo aos ocupantes. A diferença está nos Falsos Positivos: MLP reduz FP para ~0,7%, minimizando desperdício energético."
    ], EMERALD)

    # SLIDE 12 — EIXO A: THRESHOLD TUNING
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Engenharia de Custos", "Análise de Custo FP vs FN e Ajuste de Limiar (Threshold Tuning)", 12)
    add_image_fit(s, REP / "eixo_a_threshold_tuning.png", Inches(0.55), Inches(1.3), Inches(7.4), Inches(5.5))
    add_card(s, Inches(8.1), Inches(1.45), Inches(4.63), Inches(5.2), "Decisão Mecatrônica de Operação", [
        "Falso Positivo (FP, peso 1): HVAC/luz ligados em sala vazia → custo financeiro marginal de energia.",
        "Falso Negativo (FN, peso 3): apagar luz e desligar ar com pessoas trabalhando → desconforto crítico e perda de produtividade.",
        f"Função de Custo: C(θ) = 1·FP + 3·FN aplicada sobre as probabilidades da MLP.",
        f"Limiar Ótimo encontrado: θ* = {sum_a['optimal_threshold']:.2f} (abaixo do padrão 0.50), priorizando segurança operacional contra desligamentos indevidos.",
        "Na prática predial, recomenda-se ainda histerese temporal de 3–5 min antes de desligar o HVAC."
    ], ORANGE)

    # SLIDE 13 — EIXO A: GENERALIZAÇÃO TEMPORAL & EDGE AI
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo A • Generalização & Embarque", "Teste Interno vs Drift Temporal (OOT) e Trade-off Edge AI", 13)
    add_image_fit(s, REP / "eixo_a_tradeoff_edge.png", Inches(0.5), Inches(1.25), Inches(12.3), Inches(4.5))
    add_card(s, Inches(0.6), Inches(5.85), Inches(12.13), Inches(1.1), "Por que avaliar Out-of-Time (datatest e datatest2)?", [
        "Modelos baseados em árvores (RF) superajustam padrões locais de temperatura/CO₂ (OOT2 cai para 0.878). Já MLP (0.922), LNN (0.907) e Reg. Logística (0.979) mantêm alta robustez sob mudança de dias e ocupação, rodando em < 1 microsegundo/amostra."
    ], BLUE)

    # SLIDE 14 — EIXO B: EDA TERMODINÂMICA
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo B • Regressão (CCPP)", "Análise Exploratória Termodinâmica: Ciclos Brayton e Rankine", 14)
    add_image_fit(s, REP / "eixo_b_eda_corr.png", Inches(0.5), Inches(1.3), Inches(4.8), Inches(4.4))
    add_image_fit(s, REP / "eixo_b_eda_scatter.png", Inches(5.4), Inches(1.3), Inches(7.4), Inches(4.4))
    add_card(s, Inches(0.6), Inches(5.82), Inches(12.13), Inches(1.15), "Interpretação Física dos Sensores da Usina (9.527 amostras únicas)", [
        "AT vs PE (r = −0,95): ar ambiente mais quente reduz a densidade na sucção, diminuindo a vazão mássica e a potência da turbina a gás (Ciclo Brayton). V vs PE (r = −0,87): menor vácuo no condensador eleva a contrapressão na turbina a vapor (Ciclo Rankine)."
    ], EMERALD)

    # SLIDE 15 — EIXO B: ANTI-LEAKAGE E FEATURE ENGINEERING
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo B • Engenharia de Recursos", "Remoção de Duplicatas e Features Termodinâmicas", 15)
    add_card(s, Inches(0.6), Inches(1.45), Inches(3.85), Inches(2.6), "Blindagem Anti-Leakage", [
        f"Identificadas e removidas {sum_b['duplicates_removed']} linhas duplicadas exatas ANTES do split 80/20.",
        "Evita que medições idênticas apareçam simultaneamente no treino e no teste (vazamento oculto)."
    ], ORANGE)
    add_card(s, Inches(4.74), Inches(1.45), Inches(3.85), Inches(2.6), "AirDensity_Proxy = AP / (AT + 273.15)", [
        "Derivada da Lei dos Gases Ideais (ρ = P / R·T_K).",
        "Representa diretamente a densidade do ar admitido no compressor da turbina a gás."
    ], BLUE)
    add_card(s, Inches(8.88), Inches(1.45), Inches(3.85), Inches(2.6), "AT_x_V = AT × V", [
        "Captura o acoplamento não linear entre a turbina a gás (AT) e o condensador a vapor (V).",
        "Essencial pois os gases de exaustão da turbina a gás alimentam a caldeira de recuperação."
    ], EMERALD)
    add_kpi(s, Inches(0.6), Inches(4.4), Inches(3.85), Inches(2.25), "Baseline (4 Sensores)", f"{sum_b['fe_ablation_cv_rmse_base']:.3f} MW", "CV 5-Fold RMSE (Ridge Linear)", MUTED)
    add_kpi(s, Inches(4.74), Inches(4.4), Inches(3.85), Inches(2.25), "Com Features Termod. (6)", f"{sum_b['fe_ablation_cv_rmse_thermo']:.3f} MW", "CV 5-Fold RMSE (−0.214 MW de ganho!)", EMERALD)
    add_card(s, Inches(8.88), Inches(4.4), Inches(3.85), Inches(2.25), "Ganho Comprovado", [
        "Redução imediata de ~4,7% no erro RMSE apenas com física básica.",
        "Beneficia modelos lineares, kernel e redes neurais."
    ], NAVY)

    # SLIDE 16 — EIXO B: OPTUNA CALIBRAÇÃO
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo B • Otimização de Hiperparâmetros", "Calibração Gráfica com Optuna (Minimização de RMSE em MW)", 16)
    add_image_fit(s, REP / "eixo_b_optuna_history.png", Inches(0.5), Inches(1.25), Inches(12.3), Inches(4.55))
    add_card(s, Inches(0.6), Inches(5.9), Inches(12.13), Inches(1.08), "Evolução da Busca Avançada (Eixo B)", [
        "O TPE multivariado encontrou KNN Manhattan k=9 (3.63 MW), RF 350 árvores depth=23 (3.51 MW), MLP 3 camadas+BatchNorm (3.85 MW) e LNN CfC 96 unid. (3.83 MW — queda drástica frente aos 5.95 MW iniciais)."
    ], ORANGE)

    # SLIDE 17 — EIXO B: TABELA COMPARATIVA
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo B • Resultados Comparativos", "Benchmark Completo dos 6 Regressores (Métricas em MW)", 17)
    headers_b = ["Modelo", "CV RMSE (MW)", "Test R²", "Test MAE (MW)", "Test RMSE (MW)", "Treino (s)", "Inferência (ms)", "Tamanho (KB)"]
    rows_b = [
        [
            str(r["model"]),
            f"{r['cv_rmse_mw']:.4f}",
            f"{r['test_r2']:.5f}",
            f"{r['test_mae_mw']:.4f}",
            f"{r['test_rmse_mw']:.4f}",
            f"{r['fit_time_s']:.2f}",
            f"{r['inference_ms_per_sample']:.5f}",
            f"{r['model_size_kb']:.1f}",
        ]
        for _, r in df_b.iterrows()
    ]
    add_styled_table(s, Inches(0.55), Inches(1.4), Inches(12.23), Inches(3.7), headers_b, rows_b, highlight_rows={0, 2, 3})
    add_card(s, Inches(0.6), Inches(5.35), Inches(12.13), Inches(1.55), "Principais Insights da Tabela (Eixo B)", [
        "RandomForest atinge o menor erro absoluto (RMSE = 3.54 MW, R² = 95,74%, erro médio < 0,55% da potência nominal de ~455 MW), mas pesa 158 MB.",
        "MLP (3.81 MW, 165 KB) e LNN (3.84 MW, 319 KB) superam o SVR_RBF (3.92 MW) com inferência de ~0,001 ms/amostra — viáveis para controle em tempo real."
    ], EMERALD)

    # SLIDE 18 — EIXO B: REAL VS PREDITO
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo B • Aderência Física", "Dispersão Real vs Predito (Reta 45°): RF, MLP e LNN", 18)
    add_image_fit(s, REP / "eixo_b_real_vs_pred.png", Inches(0.5), Inches(1.3), Inches(12.3), Inches(4.45))
    add_card(s, Inches(0.6), Inches(5.85), Inches(12.13), Inches(1.1), "Análise de Aderência em Toda a Faixa de Carga (420–495 MW)", [
        "Os três modelos acompanham fielmente a reta de 45° sem saturação nos extremos de baixa ou alta carga. A nuvem da RandomForest é ligeiramente mais estreita (~0,27 MW menos RMSE que MLP/LNN), enquanto MLP e LNN produzem superfícies mais suaves."
    ], BLUE)

    # SLIDE 19 — EIXO B: RESÍDUOS E HOMOCEDASTICIDADE
    s = prs.slides.add_slide(blank)
    add_header(s, "Eixo B • Diagnóstico Estatístico", "Análise de Resíduos e Homocedasticidade (RandomForest)", 19)
    add_image_fit(s, REP / "eixo_b_residuals.png", Inches(0.5), Inches(1.3), Inches(12.3), Inches(4.45))
    add_card(s, Inches(0.6), Inches(5.85), Inches(12.13), Inches(1.1), "Validação das Premissas de Regressão", [
        "Resíduos centrados em 0 MW, com distribuição simétrica quase gaussiana e dispersão homogênea ao longo de toda a faixa predita (homocedasticidade). Pequenos outliers isolados (> 15 MW) refletem transientes operacionais não medidos pelos 4 sensores ambientais."
    ], EMERALD)

    # SLIDE 20 — CURVAS DE TREINO NEURAL (MLP VS LNN NA GPU)
    s = prs.slides.add_slide(blank)
    add_header(s, "Deep Learning na GPU", "Dinâmica de Treinamento: MLP vs Liquid Neural Network (CfC)", 20)
    add_image_fit(s, REP / "neural_training_curves.png", Inches(0.5), Inches(1.25), Inches(12.3), Inches(4.45))
    add_card(s, Inches(0.6), Inches(5.8), Inches(12.13), Inches(1.18), "Como foi o Treinamento das Redes Neurais (80 Épocas • AdamW + CosineAnnealingLR)?", [
        "Ambas convergiram suavemente na GTX 1650 sem oscilações. No Eixo A, a LNN desce rápido já nas primeiras 15 épocas; no Eixo B, MLP (BatchNorm + 3 camadas) e LNN (CfC 96 unid.) atingem platô estável após a época 50, confirmando excelente generalização sem overfitting."
    ], ORANGE)

    # SLIDE 21 — APROFUNDAMENTO EM LIQUID NEURAL NETWORKS (LNN CfC)
    s = prs.slides.add_slide(blank)
    add_header(s, "Deep Learning Contínuo", "Liquid Neural Networks (CfC): Arquitetura e Salto com Optuna", 21)
    add_card(s, Inches(0.6), Inches(1.42), Inches(5.9), Inches(2.85), "Como Funciona a LNN (Closed-form Continuous-time)?", [
        "Inspirada em redes neurais biológicas (C. elegans), modela o estado oculto por EDO contínua com constante de tempo dinâmica: dx/dt = −[1/τ + f(x, I)]·x + f(x, I)·A.",
        "A formulação CfC (Hasani et al., Nature Machine Intelligence) resolve essa EDO em forma fechada, eliminando solvers numéricos lentos e acelerando o treino em GPU."
    ], ORANGE)
    add_card(s, Inches(6.83), Inches(1.42), Inches(5.9), Inches(2.85), "Por que o Optuna Transformou o Resultado da LNN?", [
        "Configuração inicial (AutoNCP 1 saída, 25 épocas): F1 = 0.9706 no Eixo A e RMSE = 5.90 MW (R² = 0.8815) no Eixo B.",
        "Após busca avançada (FullyConnected 64–96 unid., 2 camadas de backbone, AdamW + CosineAnnealingLR, 80 épocas): F1 = 0.9829 no Eixo A e RMSE = 3.84 MW (R² = 0.9498) no Eixo B!"
    ], BLUE)
    add_kpi(s, Inches(0.6), Inches(4.55), Inches(3.85), Inches(2.2), "Ganho LNN — Eixo A", "+1,23 p.p.", "F1: 0.9706 → 0.9829\nEmpata com RandomForest", BLUE)
    add_kpi(s, Inches(4.74), Inches(4.55), Inches(3.85), Inches(2.2), "Ganho LNN — Eixo B", "−35,0% Erro", "RMSE: 5.90 → 3.84 MW\nSuperou SVR_RBF (3.92 MW)", EMERALD)
    add_kpi(s, Inches(8.88), Inches(4.55), Inches(3.85), Inches(2.2), "Velocidade Edge", "~0.001 ms", "57× mais rápida que RF (A)\n35× mais rápida que RF (B)", ORANGE)

    # SLIDE 22 — TRADE-OFF FINAL & RECOMENDAÇÃO DE EMBARQUE
    s = prs.slides.add_slide(blank)
    add_header(s, "Conclusão de Engenharia", "Trade-off Embarque (CCPP) e Recomendação Final de Hardware", 22)
    add_image_fit(s, REP / "eixo_b_tradeoff_edge.png", Inches(0.5), Inches(1.25), Inches(12.3), Inches(3.85))
    add_card(s, Inches(0.6), Inches(5.22), Inches(5.9), Inches(1.75), "Recomendação — Eixo A (Smart Building IoT)", [
        "Microcontrolador Cortex-M / ESP32: MLP (73 KB, F1=0.9857, 0.84 µs) com limiar θ=0.43 ou Reg. Logística (1.4 KB) para máxima estabilidade sob drift.",
        "Edge Gateway com dinâmica temporal: LNN CfC (239 KB, F1=0.9829)."
    ], BLUE)
    add_card(s, Inches(6.8), Inches(5.22), Inches(5.93), Inches(1.75), "Recomendação — Eixo B (Usina Termelétrica CCPP)", [
        "SCADA / PC de Processo: RandomForest (RMSE 3.54 MW, R² 95.7%, 158 MB).",
        "CLP Industrial / Edge em Tempo Real: MLP (165 KB, 3.81 MW, 0.85 µs) ou LNN (319 KB, 3.84 MW, 1.28 µs) — até 960× menores que a RF."
    ], EMERALD)

    # SLIDE 23 — RASTREABILIDADE MLOPS, LIMITAÇÕES E PRÓXIMOS PASSOS
    s = prs.slides.add_slide(blank)
    add_header(s, "Engenharia de Produção & Futuro", "Rastreabilidade MLOps (MLflow), Limitações e Próximos Passos", 23)
    add_card(s, Inches(0.6), Inches(1.45), Inches(5.9), Inches(5.25), "Reprodutibilidade & Governança (MLOps)", [
        "Kedro: 1 único comando (./run_pipeline.sh) executa preparação, busca Optuna, treino final e geração de relatórios.",
        "Optuna SQLite: todos os ~340 trials (clássicos + MLP + LNN) ficam persistidos para auditoria e continuação incremental.",
        "MLflow Local: registra métricas, hiperparâmetros, gráficos de calibração/avaliação e artefatos .pkl nos experimentos Eixo A e Eixo B.",
        "Notebook SIGAA autocontido: sincronizado com os mesmos artefatos e executável de ponta a ponta sem erros."
    ], BLUE)
    add_card(s, Inches(6.83), Inches(1.45), Inches(5.9), Inches(5.25), "Limitações & Próximos Passos Industriais", [
        "Quantização INT8 / ONNX / TFLite Micro: reduzir MLP (73 KB) e LNN para execução nativa em microcontroladores ARM Cortex-M4/M7.",
        "Janelas Temporais Sequenciais na LNN: explorar o dataset Occupancy como série temporal contínua (seq_len > 1), onde redes líquidas expressam todo seu potencial de memória de CO₂.",
        "Filtro de Histerese no Atuador HVAC: exigir 3–5 min consecutivos de predição 'Vazia' antes de desligar o ar-condicionado.",
        "Monitoramento de Data Drift em produção via MLflow para retreinamento periódico quando mudar a estação do ano."
    ], EMERALD)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"Apresentação de {TOTAL_SLIDES} slides salva em: {OUT}")


if __name__ == "__main__":
    build_deck()

