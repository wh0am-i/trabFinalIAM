"""Render sheets of every slide for visual inspection."""

from pathlib import Path
import subprocess

from PIL import Image, ImageOps, ImageDraw

base=Path(__file__).resolve().parent
pdf=base/"render-final/IAM_DesafioFinal_Apresentacao_PGAD.pdf"
directory=base/"provas-visuais"
directory.mkdir(exist_ok=True)
subprocess.run(["pdftoppm","-r","77","-png",str(pdf),str(directory/"slide")],check=True)
slides=sorted(directory.glob("slide-*.png"))
for offset in range(0,len(slides),6):
    sheet=Image.new("RGB",(1390,1218),"#dce6ee")
    draw=ImageDraw.Draw(sheet)
    for i,path in enumerate(slides[offset:offset+6]):
        x=(i%2)*695+6
        y=(i//2)*406+7
        with Image.open(path) as source:
            picture=ImageOps.contain(source,(680,383))
            sheet.paste(picture,(x,y))
        draw.text((x,y+383),f"Slide {i+offset+1:02d}",fill="#0f172a")
    sheet.save(directory/f"fotogramas-{offset//6+1:02d}.png")
print(f"{len(slides)} slides renderizados")
