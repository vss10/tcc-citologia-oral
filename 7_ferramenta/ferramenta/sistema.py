"""Integração com o Windows: diálogo de abrir arquivo, suspensão, pasta no Explorer, porta.

Tudo aqui é local e opcional: fora do Windows as funções viram operações vazias.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

# O diálogo roda num processo separado: o Tk não gosta de ser criado e destruído em
# threads diferentes do servidor, e assim uma falha no diálogo não derruba a ferramenta.
_DIALOGO = r"""
import sys, tkinter as tk
from tkinter import filedialog
raiz = tk.Tk(); raiz.withdraw(); raiz.attributes("-topmost", True); raiz.lift(); raiz.focus_force()
tipos = {"lamina": [("Lâminas e imagens", "*.svs *.ndpi *.mrxs *.scn *.tif *.tiff *.vms *.vmu *.bif *.svslide *.png *.jpg *.jpeg *.bmp"),
                    ("Todos os arquivos", "*.*")],
         "imagem": [("Imagens", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Todos os arquivos", "*.*")]}
p = filedialog.askopenfilename(parent=raiz, title=sys.argv[1], initialdir=sys.argv[2] or None,
                               filetypes=tipos.get(sys.argv[3], tipos["lamina"]))
raiz.destroy()
sys.stdout.buffer.write((p or "").encode("utf-8"))
"""


def procurar_arquivo(titulo="Escolha a lâmina ou a imagem", pasta_inicial="", tipo="lamina"):
    """Abre o diálogo nativo de abrir arquivo e devolve o caminho escolhido (ou None)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    r = subprocess.run([sys.executable, "-c", _DIALOGO, titulo, str(pasta_inicial or ""), tipo],
                       capture_output=True, timeout=3600, creationflags=flags)
    caminho = r.stdout.decode("utf-8", "replace").strip()
    return str(Path(caminho)) if caminho else None


def impedir_suspensao(ligar):
    """Impede (ou volta a permitir) a suspensão do Windows. Vale para a thread que chama."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        estado = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if ligar else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(estado))
    except Exception:
        return False


def abrir_pasta(pasta):
    if os.name == "nt":
        os.startfile(str(pasta))                     # noqa: S606 (pasta local da execução)
    else:
        subprocess.Popen(["xdg-open", str(pasta)])


def reservar_porta(porta, host="127.0.0.1"):
    """Socket já ligado à porta, ou None se ela estiver em uso. Ligar antes de tudo garante
    que uma segunda instância não mexe no estado das análises da primeira."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        s.bind((host, porta))
    except OSError:
        s.close()
        return None
    return s


def e_a_ferramenta(porta, host="127.0.0.1"):
    """True se quem ocupa a porta é esta ferramenta (responde em /api/ping)."""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://{host}:{porta}/api/ping", timeout=3) as r:
            return json.loads(r.read().decode("utf-8")).get("app") == "contagem-nucleos"
    except Exception:
        return False
