"""Linha de comando.

    python -m ferramenta.cli <entrada> --modelo <nome> --saida <pasta> [--mpp X] [--max-campos N | --teste-rapido]
                             [--codigo AMOSTRA] [--manter-placas] [--sem-na | --com-na] [--sem-pdf]
    python -m ferramenta.cli --relatorio <pasta da análise> [--revisao revisao.csv]
    python -m ferramenta.cli --listar-modelos
"""

import argparse
import sys

from . import apresentacao as A
from . import config as K
from . import mensagens as MSG
from . import pipeline


def refazer_relatorio(pasta, arq_revisao=None):
    """Refaz o PDF (e o resumo.html e a galeria) de uma análise já feita, sem reler a lâmina."""
    from . import relatorio
    from . import revisao as RV
    from . import saidas as S
    if arq_revisao:
        rev = RV.importar_csv(pasta, arq_revisao) if str(arq_revisao).lower().endswith(".csv") else None
        if rev is None:
            import json
            from pathlib import Path
            dados = json.loads(Path(arq_revisao).read_text(encoding="utf-8"))
            rev = RV.gravar(pasta, dados, concluir=True)
        print(f"revisão importada: {len(rev['marcas'])} marcações de {rev['revisor'] or '(sem nome)'}")
    S.refazer_paginas(pasta)
    pdf = relatorio.gerar(pasta)
    print(f"relatório: {pdf}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ferramenta.cli",
                                 description="Conta e classifica núcleos numa lâmina digitalizada ou imagem.")
    ap.add_argument("entrada", nargs="?", help="lâmina (.svs e outros formatos do OpenSlide) ou imagem (png/jpg/tif)")
    ap.add_argument("--modelo", help="nome do modelo (veja --listar-modelos)")
    ap.add_argument("--saida", help="pasta de resultados desta análise")
    ap.add_argument("--mpp", type=float, help="µm por pixel; obrigatório para imagem isolada")
    parcial = ap.add_mutually_exclusive_group()
    parcial.add_argument("--max-campos", type=int, help="analisa só N regiões, espalhadas pela lâmina (teste)")
    parcial.add_argument("--teste-rapido", action="store_true",
                         help="teste rápido: o número de regiões de teste_rapido.regioes no config.yaml")
    ap.add_argument("--codigo", help="código da amostra (nunca o nome do paciente)")
    ap.add_argument("--manter-placas", action="store_true", help="não exclui as regiões com aglomerados de células")
    na = ap.add_mutually_exclusive_group()
    na.add_argument("--sem-na", dest="sem_na", action="store_true", default=None,
                    help="não usa a categoria NA: cada núcleo recebe a mais provável fora fundo e NA")
    na.add_argument("--com-na", dest="sem_na", action="store_false",
                    help="usa a categoria NA mesmo que o meta.json do modelo diga sem_na")
    ap.add_argument("--sem-pdf", action="store_true", help="não gera o relatório em PDF")
    ap.add_argument("--relatorio", metavar="PASTA", help="refaz o relatório (PDF) de uma análise já feita")
    ap.add_argument("--revisao", metavar="ARQUIVO", help="com --relatorio: revisão da galeria (CSV exportado ou revisao.json)")
    ap.add_argument("--config", help="config.yaml alternativo")
    ap.add_argument("--listar-modelos", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.relatorio:
            return refazer_relatorio(args.relatorio, args.revisao)
        cfg = K.carregar_config(args.config)
        if args.listar_modelos:
            for nome, m in K.listar_modelos(cfg).items():
                estado = "" if m["disponivel"] else "  [não instalado: checkpoint ou repositório não encontrado]"
                extra = (" (padrão: sem NA)" if m.get("sem_na_padrao") else "") + (" [teste]" if m["avancado"] else "")
                print(f"{nome:28s} {m['familia']:8s} {m['nome_exibicao']}{extra}{estado}")
            return 0
        if not (args.entrada and args.modelo and args.saida):
            ap.error("informe a entrada, --modelo e --saida")

        def progresso(etapa, feitos=0, total=0):
            if total:
                print(f"\r{etapa}: {feitos}/{total}", end="\n" if feitos == total else "", flush=True)
            else:
                print(f"{etapa}...", flush=True)

        max_campos = cfg["teste_rapido"]["regioes"] if args.teste_rapido else args.max_campos
        resumo = pipeline.executar(args.entrada, args.modelo, args.saida, mpp=args.mpp, max_campos=max_campos,
                                   excluir_placas=False if args.manter_placas else None, sem_na=args.sem_na,
                                   cfg=cfg, progresso=progresso, codigo=args.codigo, gerar_pdf=not args.sem_pdf)
    except MSG.ErroFerramenta as e:
        print(f"\n{e.titulo}. {e.texto}", file=sys.stderr)
        if isinstance(e, MSG.SemTamanhoPixel):
            print("Na linha de comando, informe o tamanho do pixel com --mpp (µm por pixel).", file=sys.stderr)
        return 2
    t = A.tabela_categorias(resumo)
    print(f"\n{A.plural(t['total'], 'núcleo detectado', 'núcleos detectados')}. {resumo['aviso']}")
    for a in A.alertas(resumo):
        print(f"  ATENÇÃO: {a['titulo']}. {a['texto']}")
    for a in t["anomalias"]:
        freq = A.fmt_dec(a["por_mil"], 1) if a["por_mil"] is not None else "—"
        print(f"  {a['codigo']:3s} {a['n']:6d}  ({freq} {t['rotulo_freq'].lower()})")
    print(f"resultados: {args.saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
