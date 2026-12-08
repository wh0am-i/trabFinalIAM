"""Organize disposable files, archive smoke outputs and deduplicate verified checkpoints."""

import argparse
from collections import defaultdict
import csv
import hashlib
import os
import re
import shutil
from pathlib import Path

from pgad.data import HOME
from pgad.io import save_json

CHECKS=HOME/"validation/etapa6"
ARCHIVE=HOME/"arquivo/validacao-historica"


def relative(path):
    return path.relative_to(HOME).as_posix()


def entries(path):
    return [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def removable():
    for path in (HOME/".pytest_cache",HOME/"__pycache__",HOME/"validation/pytest-work"):
        if path.exists():
            yield path
    for root in ("pgad","materiais","tests"):
        yield from sorted((HOME/root).rglob("__pycache__"))
    for location in (
        "etapa3-render/profile","etapa3-browser/profile","etapa4-auditoria/browser/profile",
        "etapa5b/browser/profile",
    ):
        path=HOME/"validation"/location
        if path.is_dir():
            yield path
    yield from sorted((HOME/"validation/etapa5b/browser").glob("execucao-*/profile"))
    for path in sorted((HOME/"validation").glob("tmp*")):
        if path.is_dir() and not path.is_symlink():
            names=[p.name for p in entries(path)]
            if names and all(re.fullmatch(r"_remote_module_non_scriptable\.(py|cpython-312\.pyc)",name) for name in names):
                yield path


def archive_candidates():
    for name in ("etapa4-materiais-smoke","etapa4-fases-smoke","etapa5a-consolidacao-smoke"):
        path=HOME/"validation"/name
        if path.is_dir() and not path.is_symlink():
            yield path


def allocated(path):
    blocks=0
    seen=set()
    for p in entries(path):
        s=p.stat()
        if s.st_ino not in seen and s.st_nlink==1:
            blocks+=s.st_blocks
        seen.add(s.st_ino)
    return blocks*512


def immutable():
    """Only completed-archive OOF files. Active queues and fallbacks are out of scope."""
    groups=defaultdict(list)
    names=("etapa2-base","etapa2-refino","etapa2-refino2","etapa3","etapa4","etapa5a")
    for name in names:
        for path in (HOME/"runs"/name).glob("*/folds/*/fold-*.npz"):
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                continue
            s=path.stat()
            if s.st_nlink==1:
                groups[(s.st_dev,s.st_size,s.st_mode,s.st_uid,s.st_gid)].append(path)
    return groups


def duplicates(groups):
    for paths in groups.values():
        if len(paths)<2:
            continue
        known={}
        for path in paths:
            content=path.read_bytes()
            digest=hashlib.sha256(content).hexdigest()
            previous=known.get(digest)
            if previous is None:
                known[digest]=path
            elif content==previous.read_bytes():
                yield path,previous,digest


def references():
    cmd=["rg","-n","-g","*.md","-g","*.py","-g","*.mjs",
         "-g","!validation/etapa6/**","-g","!**/.venv-2070/**",
         "etapa4-materiais-smoke|etapa4-fases-smoke|etapa5a-consolidacao-smoke|"
         "pytest-work|_remote_module_non_scriptable"]
    import subprocess
    return subprocess.run(cmd,cwd=HOME,text=True,stdout=subprocess.PIPE,check=False).stdout


def organize(apply):
    disposable=list(removable())
    historical=list(archive_candidates())
    groups=immutable()
    reference=references()
    (CHECKS/"referencias-limpeza.txt").write_text(reference)
    if not apply:
        return dict(caches=[relative(x) for x in disposable],archive=[relative(x) for x in historical],
                    allocated_cache_bytes=sum(allocated(x) for x in disposable),
                    reviewed_checkpoints=sum(len(v) for v in groups.values()))
    output=CHECKS/"inventario-limpeza.csv"
    if (CHECKS/"limpeza.json").exists():
        raise RuntimeError("A auditoria aplicada já existe")
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    cleared=[]
    archived=[]
    removed_files=0
    data_bytes=0
    identical=0
    with output.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("acao","origem","preservado_em","bytes_alocados_recuperados","sha256"))
        for path in disposable:
            if path.is_symlink():
                continue
            freed=allocated(path)
            files=entries(path)
            for item in files:
                writer.writerow(("cache_temporario",relative(item),"",item.stat().st_blocks*512,""))
            removed_files+=len(files)
            cleared.append(dict(path=relative(path),files=len(files),bytes=freed))
            data_bytes+=freed
            shutil.rmtree(path)
        for path in historical:
            dst=ARCHIVE/path.name
            members=entries(path)
            for item in members:
                writer.writerow(("arquivado",relative(item),relative(dst/item.relative_to(path)),0,""))
            path.rename(dst)
            path.symlink_to(os.path.relpath(dst,path.parent),target_is_directory=True)
            archived.append(dict(source=relative(path),destination=relative(dst),files=len(members)))
        for path,candidate,digest in duplicates(groups):
            if path.stat().st_ino==candidate.stat().st_ino:
                continue
            freed=path.stat().st_blocks*512 if path.stat().st_nlink==1 else 0
            temporary=path.with_name("."+path.name+".dedup")
            os.link(candidate,temporary)
            os.replace(temporary,path)
            assert path.samefile(candidate)
            data_bytes+=freed
            identical+=1
            writer.writerow(("duplicata_identica",relative(path),relative(candidate),freed,digest))
    result=dict(removed_files=removed_files,recovered_bytes=data_bytes,deduplicated_checkpoints=identical,
                checked_checkpoint_paths=sum(len(x) for x in groups.values()),removed_roots=cleared,archives=archived)
    save_json(CHECKS/"limpeza.json",result)
    return result


def docs(result):
    size=result["recovered_bytes"]/2**20
    lines=["# Auditoria de organização do PGAD","",
           f"Foram recuperados **{size:,.2f} MiB** em blocos alocados de arquivos. "
           f"Foram removidos {result['removed_files']:,} itens de cache e teste e deduplicados "
           f"{result['deduplicated_checkpoints']:,} checkpoints com conteúdo idêntico. "
           f"O inventário encontrou {result['checked_checkpoint_paths']:,} checkpoints elegíveis para verificação. "
           "As contagens de armazenamento correspondem aos inodes de arquivo, medidos antes da liberação.",
           "",
           "## Remoções verificadas","",
           "| Caminho | Arquivos | MiB | Motivo |","| --- | ---: | ---: | --- |"]
    lines += [f"| `{r['path']}` | {r['files']} | {r['bytes']/2**20:.3f} | Cache de execução, compilação ou testes regenerável |"
              for r in result["removed_roots"]]
    lines += ["","Os temporários tmp* removidos continham apenas módulos de transporte gerados pelo PyTorch. "
              "Nos navegadores, foram removidos os perfis transitórios. Capturas, CSVs, scripts de auditoria e "
              "logs de validação permaneceram. Os registros de testes continuam em validation/.",
              "",
              "## Arquivo histórico","",
              "| Local compatível | Arquivo preservado | Arquivos |","| --- | --- | ---: |"]
    lines += [f"| `{a['source']}` | `{a['destination']}` | {a['files']} |" for a in result["archives"]]
    lines += ["","Os caminhos anteriores continuam resolvendo por links relativos. As saídas de smoke "
        "foram arquivadas para separar evidência prévia de materiais ativos. Os conteúdos permaneceram "
        "acessíveis para reprodução e comparação.",
        "",
        "## Checkpoints e dependências","",
        "A deduplicação se restringiu a NPZ de folds encerrados das Etapas 2 a 5A, em arquivos sem links prévios. "
        "Foi conferida a igualdade de tamanho, modo, proprietário, SHA-256 e bytes antes da substituição "
        "atômica por hardlink no mesmo volume. Os dois nomes e a leitura por hash permanecem. Os gravadores "
        "de checkpoint usam substituição atômica. SQLite, fontes, configurações, seeds, manifestos, "
        "modelos, rankings, análises negativas, datasets e OOF de conteúdo distinto permanecem nos locais "
        "originais. Os diretórios de entrega anteriores e a venv foram excluídos desse procedimento.",
        "",
        "O ZIP SIGAA contém o notebook, o PPTX e os recursos necessários à reexecução. A árvore de pesquisa "
        "continua fora do pacote. A conferência posterior compara hashes da raiz e fallbacks, verifica links "
        "de datasets e folds, executa os testes e reabre o pacote acadêmico extraído.",
        "",
        "- [Inventário de remoções, arquivamentos e checkpoints idênticos](validation/etapa6/inventario-limpeza.csv)",
        "- [Busca de referências no código e na documentação](validation/etapa6/referencias-limpeza.txt)",
        "- [Contagens e espaço em bytes](validation/etapa6/limpeza.json)",
        "- [Reprodução](entrega-final/REPRODUCAO.md)",
    ]
    (HOME/"LIMPEZA.md").write_text("\n".join(lines)+"\n")


def remove_review_caches():
    """Remove temporary profiles after the renderer, browser and test suite have exited."""
    result_path=CHECKS/"limpeza.json"
    import json
    data=json.loads(result_path.read_text())
    paths=[CHECKS/"testes-temporarios",CHECKS/"__pycache__",CHECKS/"render-final/profile",
           CHECKS/"original/profile",*(CHECKS/"browser").glob("execucao-*/profile")]
    with (CHECKS/"inventario-limpeza.csv").open("a",newline="") as stream:
        writer=csv.writer(stream)
        for path in paths:
            if not path.is_dir() or path.is_symlink():
                continue
            reclaimed=allocated(path)
            files=entries(path)
            for item in files:
                writer.writerow(("cache_validacao_final",relative(item),"",item.stat().st_blocks*512,""))
            shutil.rmtree(path)
            data["removed_roots"].append(dict(path=relative(path),files=len(files),bytes=reclaimed))
            data["removed_files"]+=len(files)
            data["recovered_bytes"]+=reclaimed
    save_json(result_path,data)
    docs(data)
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--apply",action="store_true")
    mode.add_argument("--final-check-caches",action="store_true")
    options=parser.parse_args()
    result=remove_review_caches() if options.final_check_caches else organize(options.apply)
    if options.apply:
        docs(result)
    print(result)
