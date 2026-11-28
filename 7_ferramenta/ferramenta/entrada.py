"""Leitura da entrada: lâmina digitalizada (OpenSlide) ou imagem isolada.

As duas classes têm a mesma interface: `mpp`, `largura`, `altura`, `ler(x, y, l, a)`
(RGB uint8 no nível 0, com branco fora da imagem) e `miniatura(fator)`.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from . import mensagens as MSG

EXT_IMAGEM = {".png", ".jpg", ".jpeg", ".bmp"}
EXT_TIFF = {".tif", ".tiff"}                     # lâmina piramidal ou imagem comum
EXT_LAMINA = {".svs", ".ndpi", ".mrxs", ".scn", ".vms", ".vmu", ".bif", ".svslide"} | EXT_TIFF
EXT_SUPORTADAS = EXT_IMAGEM | EXT_LAMINA
FABRICANTES = {"aperio": "Aperio", "hamamatsu": "Hamamatsu", "mirax": "3DHistech", "leica": "Leica",
               "ventana": "Ventana", "philips": "Philips", "sakura": "Sakura", "trestle": "Trestle",
               "generic-tiff": "TIFF"}


def limpar_caminho(texto):
    """Caminho colado do Explorador ("Copiar como caminho" põe aspas)."""
    return Path(str(texto).strip().strip('"').strip("'").strip())


def verificar_formato(caminho):
    """Recusa extensões que nem o OpenSlide nem o OpenCV leem (.czi, .vsi...)."""
    ext = Path(caminho).suffix.lower()
    if ext not in EXT_SUPORTADAS:
        raise MSG.formato_nao_suportado(ext)
    return ext


def abrir(caminho, mpp=None):
    """Lâmina se o OpenSlide reconhece o arquivo; imagem isolada caso contrário."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise MSG.arquivo_nao_encontrado(caminho)
    ext = verificar_formato(caminho)
    if ext in EXT_LAMINA:
        import openslide
        try:
            formato = openslide.OpenSlide.detect_format(str(caminho))
        except Exception:
            formato = None
        if formato:
            try:
                return Lamina(caminho, mpp)
            except MSG.ErroFerramenta:
                raise
            except Exception as e:
                raise MSG.ArquivoIlegivel(f"Não foi possível abrir {caminho.name}. O arquivo pode estar "
                                          "incompleto, corrompido ou em uso por outro programa.") from e
        if ext not in EXT_TIFF:
            raise MSG.ArquivoIlegivel(f"Não foi possível abrir {caminho.name}. O arquivo pode estar "
                                      "incompleto, corrompido ou em uso por outro programa.")
    return Imagem(caminho, mpp)


def _sem_alfa(rgba):
    """RGBA do OpenSlide (transparente fora da área digitalizada) sobre fundo branco."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a)
    return rgb.round().astype(np.uint8)


class Lamina:
    e_lamina = True

    def __init__(self, caminho, mpp=None):
        import openslide
        self.caminho = Path(caminho)
        self.slide = openslide.OpenSlide(str(caminho))
        p = self.slide.properties
        mpp_meta = p.get(openslide.PROPERTY_NAME_MPP_X)
        mpp_meta = float(mpp_meta) if mpp_meta else None
        if mpp:
            self.mpp, self.origem_mpp = float(mpp), "informado pelo usuário"
            if mpp_meta and abs(mpp_meta - mpp) > 1e-4:
                self.origem_mpp += f" (os metadados dizem {mpp_meta})"
        elif mpp_meta:
            self.mpp, self.origem_mpp = mpp_meta, "metadados da lâmina"
        else:
            self.slide.close()
            raise MSG.sem_pixel_lamina()
        self.largura, self.altura = self.slide.dimensions
        self.metadados = {
            "arquivo": str(self.caminho), "nome": self.caminho.name, "tipo": "lâmina",
            "formato": p.get(openslide.PROPERTY_NAME_VENDOR) or "?",
            "largura_px": self.largura, "altura_px": self.altura,
            "mpp": self.mpp, "origem_mpp": self.origem_mpp, "mpp_arquivo": mpp_meta,
            "aumento_objetiva": p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER),
            "niveis": self.slide.level_count,
            "tamanho_arquivo_mb": round(self.caminho.stat().st_size / 1e6, 1),
        }

    def ler(self, x, y, largura, altura):
        reg = self.slide.read_region((int(x), int(y)), 0, (int(largura), int(altura)))
        return _sem_alfa(np.asarray(reg))

    def miniatura(self, fator):
        """Imagem reduzida por `fator` (nível 0 / miniatura), lida em faixas para caber
        na memória mesmo em lâminas de dezenas de gigapixels."""
        larg, alt = max(1, round(self.largura / fator)), max(1, round(self.altura / fator))
        # folga de 5 %: pedir 15,97x numa lâmina cujo nível 2 é 16,0007x leria o nível 1,
        # com 16 vezes mais pixels
        nivel = self.slide.get_best_level_for_downsample(fator * 1.05)
        ds = self.slide.level_downsamples[nivel]
        larg_nivel = math.ceil(self.largura / ds)
        out = np.empty((alt, larg, 3), np.uint8)
        for y0 in range(0, alt, 256):
            y1 = min(alt, y0 + 256)
            Y0, Y1 = int(y0 * fator), min(self.altura, math.ceil(y1 * fator))
            reg = self.slide.read_region((0, Y0), nivel, (larg_nivel, max(1, math.ceil((Y1 - Y0) / ds))))
            out[y0:y1] = cv2.resize(_sem_alfa(np.asarray(reg)), (larg, y1 - y0),
                                    interpolation=cv2.INTER_AREA)
        return out

    def fechar(self):
        self.slide.close()


class Imagem:
    e_lamina = False

    def __init__(self, caminho, mpp=None):
        if not mpp:
            raise MSG.sem_pixel_imagem()
        self.caminho = Path(caminho)
        # np.fromfile + imdecode: o cv2.imread falha em caminho com acento no Windows
        dados = np.fromfile(str(caminho), np.uint8)
        img = cv2.imdecode(dados, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise MSG.ArquivoIlegivel(f"Não foi possível abrir {self.caminho.name}. Este arquivo não é uma "
                                      "imagem que o programa reconheça, ou está incompleto ou corrompido.")
        if img.dtype != np.uint8:                     # tif de 16 bits
            img = (img / max(1, img.max()) * 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = _sem_alfa(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.rgb = img
        self.mpp, self.origem_mpp = float(mpp), "informado pelo usuário"
        self.altura, self.largura = img.shape[:2]
        self.metadados = {
            "arquivo": str(self.caminho), "nome": self.caminho.name, "tipo": "imagem isolada",
            "formato": self.caminho.suffix.lower().lstrip("."),
            "largura_px": self.largura, "altura_px": self.altura,
            "mpp": self.mpp, "origem_mpp": self.origem_mpp,
        }

    def ler(self, x, y, largura, altura):
        out = np.full((altura, largura, 3), 255, np.uint8)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.largura, x + largura), min(self.altura, y + altura)
        if x1 > x0 and y1 > y0:
            out[y0 - y:y1 - y, x0 - x:x1 - x] = self.rgb[y0:y1, x0:x1]
        return out

    def miniatura(self, fator):
        larg, alt = max(1, round(self.largura / fator)), max(1, round(self.altura / fator))
        interp = cv2.INTER_AREA if fator >= 1 else cv2.INTER_LINEAR
        return cv2.resize(self.rgb, (larg, alt), interpolation=interp)

    def fechar(self):
        pass
