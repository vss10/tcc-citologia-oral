"""Erros conhecidos e a tradução de cada exceção em título e orientação em português.

A página, o relatório e a CLI mostram `titulo` e `texto`; a exceção original e o
traceback ficam só em "Detalhes técnicos".
"""

import errno
from pathlib import Path


# ------------------------------------------------------------------ exceções da ferramenta
class ErroFerramenta(ValueError):
    """Erro já explicado em linguagem simples (titulo + texto)."""

    titulo = "Não foi possível continuar"

    def __init__(self, texto, titulo=None, tecnico=None):
        super().__init__(texto)
        self.texto = texto
        self.tecnico = tecnico
        if titulo:
            self.titulo = titulo


class FormatoNaoSuportado(ErroFerramenta):
    titulo = "Formato não suportado"


class ArquivoIlegivel(ErroFerramenta):
    titulo = "Não foi possível abrir o arquivo"


class SemTamanhoPixel(ErroFerramenta):
    titulo = "Falta o tamanho do pixel"

    def __init__(self, texto, e_lamina=False):
        super().__init__(texto)
        self.e_lamina = e_lamina


class ModeloIndisponivel(ErroFerramenta):
    titulo = "Modelo indisponível neste computador"

    def __init__(self, tecnico):
        super().__init__("Este modelo não pode ser usado neste computador: faltam arquivos ou a instalação "
                         "está incompleta. Escolha outro modelo ou avise o responsável técnico.",
                         tecnico=tecnico)


class SemGPU(ErroFerramenta):
    titulo = "Este modelo precisa de placa de vídeo"

    def __init__(self, tecnico):
        super().__init__("Este modelo precisa de uma placa de vídeo NVIDIA compatível, que não foi encontrada "
                         "neste computador. Use outro modelo ou outro computador, ou avise o responsável "
                         "técnico.", tecnico=tecnico)


class RevisaoDeOutraAnalise(ErroFerramenta):
    titulo = "Revisão de outra análise"


# ------------------------------------------------------------------ textos fixos
FORMATOS = ("Lâminas: .svs, .ndpi, .mrxs, .scn, .tif. Imagens: .png, .jpg, .bmp, .tif. "
            "Arquivos .mrxs precisam da pasta de mesmo nome ao lado.")

INTERROMPIDA = ("A análise foi interrompida porque o programa foi fechado (ou o computador desligou) "
                "antes do fim. Nada foi salvo; inicie a análise de novo. Ela recomeça do início.")
CANCELADA = "Análise cancelada. Nada foi salvo."
SERVIDOR_FECHADO = ("A ferramenta foi fechada. Abra-a de novo pelo ícone “Contagem de núcleos” "
                    "na Área de Trabalho e recarregue esta página.")


def arquivo_nao_encontrado(caminho):
    return ErroFerramenta(
        f"Arquivo não encontrado: {Path(str(caminho)).name}. Confira se o endereço está completo, com a "
        "extensão (.svs, .png…), e se o disco ou a pasta de rede está acessível. "
        "Use o botão “Procurar…” para escolher o arquivo.", "Arquivo não encontrado")


def formato_nao_suportado(ext):
    return FormatoNaoSuportado(f"O formato {ext or '(sem extensão)'} não é suportado. {FORMATOS}")


def sem_pixel_lamina():
    return SemTamanhoPixel("Este arquivo não informa o tamanho do pixel. Escolha o scanner na lista "
                           "“Microscópio/objetiva ou scanner” (ou pergunte a quem digitalizou a lâmina).",
                           e_lamina=True)


def sem_pixel_imagem():
    return SemTamanhoPixel("Informe o tamanho do pixel da imagem: escolha o microscópio/objetiva ou o "
                           "scanner na lista. Sem ele a ferramenta não consegue ajustar a escala da imagem "
                           "à do modelo.")


# ------------------------------------------------------------------ tradução
def _e_falta_memoria_gpu(e):
    nome = type(e).__name__
    return nome == "OutOfMemoryError" or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def traduzir(e):
    """{"titulo", "texto", "tecnico"} para uma exceção qualquer."""
    tecnico = f"{type(e).__name__}: {e}"
    if isinstance(e, ErroFerramenta):
        return {"titulo": e.titulo, "texto": e.texto, "tecnico": e.tecnico or tecnico}
    if isinstance(e, InterruptedError):
        return {"titulo": "Análise cancelada", "texto": CANCELADA, "tecnico": tecnico}
    if _e_falta_memoria_gpu(e):
        return {"titulo": "A placa de vídeo ficou sem memória",
                "texto": "A placa de vídeo ficou sem memória durante a análise (outro programa pode estar "
                         "usando). Feche os outros programas que usam a placa de vídeo e clique em "
                         "“Tentar de novo”. Se persistir, avise o responsável técnico.",
                "tecnico": tecnico}
    if isinstance(e, MemoryError):
        return {"titulo": "O computador ficou sem memória",
                "texto": "O computador ficou sem memória durante a análise. Feche outros programas e "
                         "tente de novo.", "tecnico": tecnico}
    if isinstance(e, FileNotFoundError):
        alvo = getattr(e, "filename", None) or str(e)
        return {"titulo": "Arquivo não encontrado", "texto": arquivo_nao_encontrado(alvo).texto,
                "tecnico": tecnico}
    if isinstance(e, PermissionError) or (isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EACCES)):
        return {"titulo": "Não foi possível salvar os resultados",
                "texto": "Não foi possível salvar os resultados: o disco está cheio ou a pasta não "
                         "permite gravação. Libere espaço ou avise o responsável técnico.",
                "tecnico": tecnico}
    return {"titulo": "A análise parou por um erro inesperado",
            "texto": "A análise parou por um erro inesperado. Abra “Detalhes técnicos” e envie o "
                     "conteúdo ao responsável técnico.", "tecnico": tecnico}
