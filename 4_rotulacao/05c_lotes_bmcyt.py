"""
05c_lotes_bmcyt.py — gera os lotes HTML de classificacao a partir do dataset
consolidado (pares png + geojson corrigido).

Cada nucleo anotado vira um item. A citopatologista classifica segundo os
criterios do ensaio de micronucleo bucal (Bolognesi et al., 2013, Mutat Res
753:100-113). Cariolise (CL) entrou depois da 9L: o segmentador acha o contorno
palido do nucleo fantasma, e a revisora escreveu "CL" a mao em 65 nucleos. Ela
vem por ultimo na lista para nao mudar as teclas das outras classes (1 a 7),
que a revisora ja tem decoradas.

O contorno do nucleo e desenhado por cima da imagem em SVG, nao impresso nela.
Assim a avaliadora oculta e mostra o contorno instantaneamente (barra de
espaco) para ver a borda e a textura do nucleo sem nada por cima, e o arquivo
fica com a metade do tamanho que teria com duas versoes de cada imagem.

Uso:
    python 05c_lotes_bmcyt.py --dataset ../../dados/dataset_13NF/patches_13NF \\
        --lamina 13NF --out ../../revisao/revisao_13NF --por-lote 100

Saidas:
    revisao_13NF/lote_01.html ... lote_NN.html   -> mandar para ela
    revisao_13NF/gabarito_01.json ...            -> FICA COM VOCE
    revisao_13NF/codigos.json                    -> codigo anonimo -> patch real
"""

import argparse
import base64
import json
import random
from pathlib import Path

import cv2
import numpy as np

CLASSES = [
    {"cod": "MN", "nome": "Micronúcleo",
     "crit": "Corpo arredondado ou oval, com a mesma textura e intensidade de "
             "coloração do núcleo principal, medindo entre um terço e um dezesseis "
             "avos do seu diâmetro, sem conexão com ele e com limite claramente "
             "distinguível."},
    {"cod": "BR", "nome": "Broto nuclear",
     "crit": "Corpo de material nuclear conectado ao núcleo principal por uma ponte "
             "nucleoplasmática estreita ou larga, com intensidade de coloração "
             "semelhante à do núcleo."},
    {"cod": "PN", "nome": "Picnose",
     "crit": "Núcleo pequeno e retraído, com diâmetro entre um terço e dois terços do "
             "observado em células diferenciadas viáveis, corado de forma uniforme e "
             "intensa."},
    {"cod": "CR", "nome": "Cariorrexe",
     "crit": "Núcleo com cromatina densamente agregada, apresentando padrão pontilhado "
             "indicativo de desintegração nuclear, podendo exibir fragmentação extensa."},
    {"cod": "BN", "nome": "Binucleada",
     "crit": "Célula contendo dois núcleos de tamanho, morfologia, textura e "
             "intensidade de coloração semelhantes, separados ou em contato."},
    {"cod": "OA", "nome": "Outras / normal",
     "crit": "Célula normal (núcleo único, íntegro, uniformemente corado) ou com "
             "alteração que não se enquadra nas categorias acima. Para descrever qual "
             "alteração, use \"Outras com descrição\"."},
    {"cod": "NA", "nome": "Não analisar",
     "crit": "Pular: núcleo cortado na borda, desfocado, sobreposto, imagem "
             "inadequada, ou objeto que não é núcleo (detrito, bactéria, grânulo, "
             "cristal)."},
    {"cod": "CL", "nome": "Cariólise",
     "crit": "Núcleo depletado de DNA, visto como uma imagem \"fantasma\" pálida, sem "
             "cromatina corada (Feulgen-negativo); o contorno nuclear pode ser apenas "
             "sugerido."},
]

JANELA_UM = 80.0      # celula inteira ao redor do nucleo
CONTEXTO_UM = 260.0   # vizinhanca
LADO = 440            # lado das imagens embutidas, em px


def poligonos(feat):
    """Aneis externos do objeto, em coordenadas de pixel do patch."""
    g = feat.get("geometry") or {}
    if g.get("type") == "Polygon":
        polys = [g["coordinates"]]
    elif g.get("type") == "MultiPolygon":
        polys = g["coordinates"]
    else:
        return []
    return [np.array(p[0], np.float64) for p in polys if p and len(p[0]) >= 3]


def recorte(rgb, aneis, janela_px):
    """Recorta ao redor do nucleo e devolve (jpeg_base64, aneis_em_coord_de_tela)."""
    todos = np.vstack(aneis)
    cx, cy = todos[:, 0].mean(), todos[:, 1].mean()
    r = janela_px // 2
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    x1, y1 = x0 + 2 * r, y0 + 2 * r
    H, W = rgb.shape[:2]

    # Padding NEUTRO cor de fundo de lamina, nunca reflexivo: espelhar fabricaria
    # uma celula falsa ao lado da verdadeira e induziria a avaliadora a erro.
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    img = rgb
    if pad:
        img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                 value=(250, 252, 252))
    crop = img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    crop = cv2.resize(crop, (LADO, LADO), interpolation=cv2.INTER_AREA)

    esc = LADO / (2 * r)
    tela = [[[round((x - x0) * esc, 1), round((y - y0) * esc, 1)] for x, y in a]
            for a in aneis]
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 84])
    return (base64.b64encode(buf).decode("ascii") if ok else None), tela


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="pasta com pares png+geojson")
    ap.add_argument("--lamina", required=True,
                    help="nome da lamina (ex.: 13NF); vai no titulo, no CSV baixado e "
                         "na chave do progresso salvo")
    ap.add_argument("--out", default="revisao_9L")
    ap.add_argument("--por-lote", type=int, default=100)
    ap.add_argument("--mpp", type=float, default=0.136905)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--anonimizar", action="store_true",
                    help="troca o nome do patch por um codigo (P-0001...). So faz "
                         "sentido quando um mesmo lote mistura laminas de grupos "
                         "clinicos diferentes, porque o nome do patch revela a "
                         "lamina. Com uma lamina so, nao ha o que esconder")
    args = ap.parse_args()

    d = Path(args.dataset)
    jan_px = int(round(JANELA_UM / args.mpp))
    ctx_px = int(round(CONTEXTO_UM / args.mpp))

    # ---- 1. todos os nucleos, abrindo cada imagem uma unica vez ----
    pares = sorted(g for g in d.glob("*.geojson") if (d / f"{g.stem}.png").exists())
    codigos, itens = {}, []
    print(f"lendo {len(pares)} patches...")
    for k, g in enumerate(pares, 1):
        feats = json.load(open(g, encoding="utf-8")).get("features", [])
        if not feats:
            continue                      # negativo puro: nao ha o que classificar
        rgb = cv2.cvtColor(cv2.imread(str(d / f"{g.stem}.png")), cv2.COLOR_BGR2RGB)
        codigos.setdefault(g.stem, f"P-{len(codigos) + 1:04d}")
        for idx, f in enumerate(feats):
            aneis = poligonos(f)
            if not aneis:
                continue
            c_img, c_pol = recorte(rgb, aneis, jan_px)
            x_img, x_pol = recorte(rgb, aneis, ctx_px)
            if not c_img:
                continue
            itens.append({"patch": g.stem, "feat": idx,
                          "html": {"c": c_img, "cp": c_pol, "x": x_img, "xp": x_pol,
                                   "cod": codigos[g.stem] if args.anonimizar else g.stem}})
        if k % 100 == 0:
            print(f"  {k}/{len(pares)}  ({len(itens)} nucleos)")
    print(f"{len(itens)} nucleos de {len(codigos)} patches")

    # ---- 2. embaralha e divide em lotes; o ultimo fica com a sobra ----
    # round, nao //: com 2176 itens, // daria um ultimo lote de 176; round da 22
    # lotes e o ultimo com 76. O ultimo fica sempre entre 50 e 150.
    random.Random(args.semente).shuffle(itens)
    n_lotes = max(1, round(len(itens) / args.por_lote))
    lotes = [itens[i * args.por_lote:(i + 1) * args.por_lote] for i in range(n_lotes - 1)]
    lotes.append(itens[(n_lotes - 1) * args.por_lote:])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tam = []
    for n, lote in enumerate(lotes, 1):
        html = (TEMPLATE
                .replace("__ITENS__", json.dumps([it["html"] for it in lote]))
                .replace("__CLASSES__", json.dumps(CLASSES, ensure_ascii=False))
                .replace("__LOTE__", f"{n:02d}")
                .replace("__LAMINA__", args.lamina)
                .replace("__NTECLAS__", str(len(CLASSES) + 1))
                .replace("__TOTAL_LOTES__", str(len(lotes)))
                .replace("__LADO__", str(LADO))
                .replace("__JANELA__", f"{JANELA_UM:.0f}")
                .replace("__CONTEXTO__", f"{CONTEXTO_UM:.0f}"))
        p = out / f"lote_{n:02d}.html"
        p.write_text(html, encoding="utf-8")
        (out / f"gabarito_{n:02d}.json").write_text(json.dumps(
            [{"item": i + 1, "patch": it["patch"], "indice_no_geojson": it["feat"],
              "codigo": codigos[it["patch"]]} for i, it in enumerate(lote)],
            indent=1), encoding="utf-8")
        tam.append(p.stat().st_size / 1e6)

    (out / "codigos.json").write_text(json.dumps(
        {v: k for k, v in codigos.items()}, indent=1), encoding="utf-8")

    print(f"\n{len(lotes)} lotes em {out}/")
    for n, (lote, mb) in enumerate(zip(lotes, tam), 1):
        print(f"  lote_{n:02d}.html  {len(lote):>4} nucleos  {mb:>5.1f} MB")
    print(f"total: {sum(len(l) for l in lotes)} nucleos")
    print("gabarito_*.json e codigos.json FICAM COM VOCE — nao mandar junto")


TEMPLATE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Classificação nuclear — __LAMINA__ · Lote __LOTE__</title>
<style>
  :root{
    --bg:#0f1416; --panel:#161e21; --line:#263236; --ink:#e9f1f1; --dim:#93a6aa;
    --accent:#3fb8c4; --ok:#5cc08c; --contorno:#ff2d9b;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
    font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
    display:flex;flex-direction:column;min-height:100vh}
  header{display:flex;align-items:center;gap:16px;padding:12px 22px;
    border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
  h1{font-size:15px;font-weight:600;margin:0}
  .meta{font-size:13px;color:var(--dim)}
  .bar{flex:1;min-width:140px;height:6px;background:var(--line);border-radius:3px;overflow:hidden}
  .fill{height:100%;background:var(--accent);width:0;transition:width .18s}
  .salvo{font-size:12px;color:var(--ok);opacity:0;transition:opacity .3s}
  .salvo.on{opacity:1}
  main{flex:1;display:flex;flex-direction:column;align-items:center;
    justify-content:center;gap:16px;padding:22px 18px}
  #tela{display:flex;flex-direction:column;align-items:center;gap:14px}
  .imgbox{position:relative;width:min(__LADO__px,88vw);aspect-ratio:1/1;background:#fff;
    border-radius:6px;overflow:hidden;box-shadow:0 6px 30px rgba(0,0,0,.45)}
  .imgbox img,.imgbox svg{position:absolute;inset:0;width:100%;height:100%;display:block}
  .imgbox svg{pointer-events:none}
  .imgbox polygon{fill:none;stroke:var(--contorno);stroke-width:2;
    vector-effect:non-scaling-stroke;stroke-linejoin:round}
  .imgbox.sem-contorno svg{display:none}
  .info{font-size:12.5px;color:var(--dim);display:flex;gap:8px;align-items:center;
    justify-content:center;flex-wrap:wrap;text-align:center}
  .info b{color:var(--ink);font-weight:600;font-family:ui-monospace,Consolas,monospace}
  button.ctl{font-size:12.5px;cursor:pointer;background:transparent;color:var(--accent);
    border:1px solid var(--line);border-radius:5px;padding:5px 11px}
  button.ctl:hover{border-color:var(--accent)}
  button.ctl.ativo{background:#1d3438;border-color:var(--accent)}
  .btns{display:grid;grid-template-columns:repeat(2,minmax(190px,1fr));gap:9px;
    width:min(580px,94vw)}
  button.cls{padding:13px 10px;font-size:15px;font-weight:600;cursor:pointer;
    background:var(--panel);color:var(--ink);border:1px solid var(--line);
    border-radius:6px;text-align:center;transition:.12s}
  button.cls:hover{border-color:var(--accent);background:#1c272b}
  button.cls:active{transform:translateY(1px)}
  button.cls .k{display:block;font-size:11px;color:var(--dim);
    font-family:ui-monospace,Consolas,monospace;margin-top:2px}
  button.cls .c{color:var(--accent);font-family:ui-monospace,Consolas,monospace;
    font-size:12px;margin-right:6px}
  .na{background:#1b1417;border-color:#3d2a2a}
  .obs{background:#141a22;border-color:#26364a}
  button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  #crit{display:none;width:min(720px,94vw);background:var(--panel);
    border:1px solid var(--line);border-radius:6px;padding:16px 20px;font-size:13.5px}
  #crit dl{margin:0} #crit dt{font-weight:600;color:var(--accent);margin-top:10px}
  #crit dt:first-child{margin-top:0} #crit dd{margin:3px 0 0;color:var(--dim);line-height:1.45}
  footer{display:flex;gap:10px;align-items:center;justify-content:center;
    padding:11px 18px;border-top:1px solid var(--line);background:var(--panel);
    flex-wrap:wrap;font-size:12.5px;color:var(--dim)}
  button.sec{padding:7px 14px;font-size:13px;cursor:pointer;background:transparent;
    color:var(--dim);border:1px solid var(--line);border-radius:5px}
  button.sec:hover{color:var(--ink);border-color:var(--accent)}
  #fim{display:none;text-align:center;max-width:480px}
  #fim h2{font-size:22px;font-weight:600;margin:0 0 12px;color:var(--ok)}
  #fim p{color:var(--dim);margin:0 0 22px}
  button.dl{padding:15px 34px;font-size:16px;font-weight:600;cursor:pointer;
    background:var(--ok);color:#08140d;border:0;border-radius:6px}
  #overlay{position:fixed;inset:0;background:rgba(8,12,14,.92);display:none;
    align-items:center;justify-content:center;padding:20px;z-index:10}
  #overlay .box{background:var(--panel);border:1px solid var(--line);border-radius:8px;
    padding:28px 32px;max-width:460px;text-align:center}
  #overlay h2{font-size:19px;margin:0 0 10px;font-weight:600}
  #overlay p{color:var(--dim);margin:0 0 20px;font-size:14.5px}
  #overlay .row{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
  button.pri{padding:12px 24px;font-size:15px;font-weight:600;cursor:pointer;
    background:var(--accent);color:#06181b;border:0;border-radius:6px}
  input.txt{padding:12px 14px;font-size:15px;background:#0f1618;color:var(--ink);
    border:1px solid var(--line);border-radius:6px;min-width:230px;font-family:inherit}
  input.txt:focus{outline:none;border-color:var(--accent)}
  #aviso{display:none;background:#3a2a10;color:#f0d9a8;font-size:13px;
    padding:9px 22px;border-bottom:1px solid #55401a;text-align:center}
</style>
</head>
<body>

<div id="overlay"><div class="box">
  <h2 id="ov-tit"></h2><p id="ov-txt"></p><div class="row" id="ov-btn"></div>
</div></div>

<div id="aviso">Este navegador não guarda o progresso sozinho. Use
  <b>Pausar e baixar parcial</b> de vez em quando para não perder o trabalho.</div>

<header>
  <h1>Classificação nuclear · Lâmina __LAMINA__ · Lote __LOTE__ de __TOTAL_LOTES__</h1>
  <span class="meta" id="rev"></span>
  <div class="bar"><div class="fill" id="fill"></div></div>
  <span class="meta" id="cnt">0 / 0</span>
  <span class="salvo" id="salvo">salvo</span>
</header>

<main>
  <div id="tela">
    <div class="imgbox" id="imgbox">
      <img id="img" alt="Célula a classificar">
      <svg id="svg" viewBox="0 0 __LADO__ __LADO__" preserveAspectRatio="none"></svg>
    </div>
    <div class="info">
      <span id="escala"></span> · campo <b id="cod"></b>
      <button class="ctl" id="b-cont" onclick="alternarContorno()">ocultar contorno (espaço)</button>
      <button class="ctl" id="b-ctx" onclick="alternarContexto()">ver vizinhança (C)</button>
    </div>
    <div class="btns" id="btns"></div>
    <div id="crit"><dl id="crit-dl"></dl></div>
  </div>
  <div id="fim">
    <h2>Lote concluído</h2>
    <p>Clique abaixo para baixar o arquivo de respostas e envie por e-mail.
       Nada foi enviado automaticamente.</p>
    <button class="dl" onclick="baixar(false)">Baixar respostas (CSV)</button>
  </div>
</main>

<footer>
  <button class="sec" onclick="voltar()">← Voltar (Backspace)</button>
  <button class="sec" onclick="baixar(true)">Pausar e baixar parcial</button>
  <button class="sec" onclick="verCriterios()">Critérios (H)</button>
  <span>Teclas 1 a __NTECLAS__ · o progresso é salvo sozinho</span>
</footer>

<script>
const ITENS = __ITENS__;
const CLASSES = __CLASSES__;
const LAMINA = "__LAMINA__";
const LOTE = "__LOTE__";
// a lamina entra na chave: em file:// o Chrome compartilha o localStorage entre
// todos os arquivos locais, e o lote 01 de uma lamina retomaria o de outra
const KEY = 'bmcyt_' + LAMINA + '_lote_' + LOTE;
const KEY_NOME = 'bmcyt_nome';
const JANELA = "__JANELA__", CONTEXTO = "__CONTEXTO__";

let i = 0, respostas = [], revisor = '', t0 = performance.now();
let verContexto = false, mostraContorno = true;

/* ---------- armazenamento ---------- */
let temStorage = true;
try { localStorage.setItem('__t', '1'); localStorage.removeItem('__t'); }
catch (e) { temStorage = false; document.getElementById('aviso').style.display = 'block'; }

function salvar() {
  if (!temStorage) return;
  try {
    localStorage.setItem(KEY, JSON.stringify({ i: i, respostas: respostas }));
    const s = document.getElementById('salvo'); s.classList.add('on');
    clearTimeout(salvar._t); salvar._t = setTimeout(() => s.classList.remove('on'), 900);
  } catch (e) {}
}
function lido() {
  if (!temStorage) return null;
  try { return JSON.parse(localStorage.getItem(KEY)); } catch (e) { return null; }
}

/* ---------- overlay generico ---------- */
function overlay(tit, txt, botoes, campo) {
  document.getElementById('ov-tit').textContent = tit;
  document.getElementById('ov-txt').textContent = txt;
  const box = document.getElementById('ov-btn'); box.innerHTML = '';
  let inp = null;
  if (campo) {
    inp = document.createElement('input'); inp.className = 'txt';
    inp.placeholder = campo.placeholder; inp.value = campo.valor || '';
    inp.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.key === 'Enter') botoes[0].fn(inp.value.trim());
      if (e.key === 'Escape') fecharOverlay();
    });
    box.appendChild(inp);
  }
  botoes.forEach(b => {
    const el = document.createElement('button');
    el.className = b.pri ? 'pri' : 'sec'; el.textContent = b.txt;
    el.onclick = () => b.fn(inp ? inp.value.trim() : undefined);
    box.appendChild(el);
  });
  document.getElementById('overlay').style.display = 'flex';
  if (inp) setTimeout(() => { inp.focus(); inp.select(); }, 60);
}
function fecharOverlay() { document.getElementById('overlay').style.display = 'none'; }
function overlayAberto() { return document.getElementById('overlay').style.display === 'flex'; }

/* ---------- botoes de classe ---------- */
const btns = document.getElementById('btns');
CLASSES.forEach((c, k) => {
  const b = document.createElement('button');
  b.className = 'cls' + (c.cod === 'NA' ? ' na' : '');
  b.innerHTML = '<span class="c">' + c.cod + '</span>' + c.nome +
                '<span class="k">tecla ' + (k + 1) + '</span>';
  b.title = c.crit;
  b.onclick = () => responder(c.cod, c.nome, '');
  btns.appendChild(b);
});
const bObs = document.createElement('button');
bObs.className = 'cls obs';
bObs.innerHTML = '<span class="c">OA</span>Outras com descrição<span class="k">tecla ' +
                 (CLASSES.length + 1) + '</span>';
bObs.onclick = pedirDescricao;
btns.appendChild(bObs);

const dl = document.getElementById('crit-dl');
CLASSES.forEach(c => {
  const dt = document.createElement('dt'); dt.textContent = c.cod + ' — ' + c.nome;
  const dd = document.createElement('dd'); dd.textContent = c.crit;
  dl.appendChild(dt); dl.appendChild(dd);
});
function verCriterios() {
  const e = document.getElementById('crit');
  e.style.display = e.style.display === 'block' ? 'none' : 'block';
}

function pedirDescricao() {
  overlay('Outras — descreva', 'Descreva a alteração observada. O texto vai para o arquivo de respostas.',
    [{ txt: 'Registrar', pri: true, fn: v => {
        if (!v) return;
        fecharOverlay(); responder('OA', 'Outras / normal', v);
      } },
     { txt: 'Cancelar', fn: () => fecharOverlay() }],
    { placeholder: 'ex.: cromatina condensada' });
}

/* ---------- imagem e contorno ---------- */
function desenharContorno(aneis) {
  const svg = document.getElementById('svg');
  svg.innerHTML = '';
  aneis.forEach(a => {
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    p.setAttribute('points', a.map(q => q[0] + ',' + q[1]).join(' '));
    svg.appendChild(p);
  });
}
function pintar() {
  const it = ITENS[i];
  const ctx = verContexto && it.x;
  document.getElementById('img').src = 'data:image/jpeg;base64,' + (ctx ? it.x : it.c);
  desenharContorno(ctx ? it.xp : it.cp);
  document.getElementById('imgbox').classList.toggle('sem-contorno', !mostraContorno);
  document.getElementById('escala').textContent = 'campo de ' + (ctx ? CONTEXTO : JANELA) + ' µm';
  document.getElementById('cod').textContent = it.cod;
  const bc = document.getElementById('b-cont');
  bc.textContent = (mostraContorno ? 'ocultar' : 'mostrar') + ' contorno (espaço)';
  bc.classList.toggle('ativo', !mostraContorno);
  const bx = document.getElementById('b-ctx');
  bx.textContent = (ctx ? 'ver a célula' : 'ver vizinhança') + ' (C)';
  bx.classList.toggle('ativo', ctx);
}
function alternarContorno() { if (i < ITENS.length) { mostraContorno = !mostraContorno; pintar(); } }
function alternarContexto() { if (i < ITENS.length) { verContexto = !verContexto; pintar(); } }

function mostrar() {
  if (i >= ITENS.length) {
    document.getElementById('tela').style.display = 'none';
    document.getElementById('fim').style.display = 'block';
    atualizar(); return;
  }
  document.getElementById('tela').style.display = '';
  document.getElementById('fim').style.display = 'none';
  // a cada nucleo novo volta para a celula com contorno: sem ele nao se sabe
  // QUAL nucleo e o alvo
  verContexto = false; mostraContorno = true;
  pintar(); t0 = performance.now(); atualizar();
}
function atualizar() {
  const n = ITENS.length, k = Math.min(i, n);
  document.getElementById('cnt').textContent = k + ' / ' + n;
  document.getElementById('fill').style.width = (100 * k / n) + '%';
}

/* ---------- respostas ---------- */
function responder(cod, nome, txt) {
  if (i >= ITENS.length) return;
  respostas[i] = { item: i + 1, cod: cod, classe: nome, obs: txt || '',
                   ms: Math.round(performance.now() - t0) };
  i++; salvar(); mostrar();
}
function voltar() { if (i > 0) { i--; salvar(); mostrar(); } }

document.addEventListener('keydown', e => {
  if (overlayAberto()) return;
  if (e.key === 'Backspace') { e.preventDefault(); voltar(); return; }
  if (e.key === ' ') { e.preventDefault(); alternarContorno(); return; }
  if (e.key === 'c' || e.key === 'C') { alternarContexto(); return; }
  if (e.key === 'h' || e.key === 'H') { verCriterios(); return; }
  const k = parseInt(e.key, 10);
  if (k >= 1 && k <= CLASSES.length) responder(CLASSES[k - 1].cod, CLASSES[k - 1].nome, '');
  else if (k === CLASSES.length + 1) pedirDescricao();
});

function baixar(parcial) {
  const feitas = respostas.filter(r => r);
  if (parcial && !feitas.length) {
    overlay('Nada para salvar ainda', 'Classifique ao menos um núcleo antes.',
            [{ txt: 'Voltar', pri: true, fn: fecharOverlay }]);
    return;
  }
  const esc = t => '"' + String(t || '').replace(/"/g, '""') + '"';
  let csv = 'lote,item,codigo,classe,observacao,ms,revisor\n';
  feitas.forEach(r => {
    csv += [LOTE, r.item, r.cod, esc(r.classe), esc(r.obs), r.ms, esc(revisor)].join(',') + '\n';
  });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' }));
  a.download = 'respostas_' + LAMINA + '_lote_' + LOTE + (parcial ? '_parcial_' + feitas.length : '') + '.csv';
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
  if (parcial)
    overlay('Parcial salvo', feitas.length + ' de ' + ITENS.length +
            ' núcleos no arquivo. Ao reabrir este mesmo arquivo você continua de onde parou.',
            [{ txt: 'Continuar classificando', pri: true, fn: fecharOverlay }]);
}

/* ---------- inicio ---------- */
try { revisor = localStorage.getItem(KEY_NOME) || ''; } catch (e) {}

function retomar() {
  document.getElementById('rev').textContent = revisor;
  const s = lido();
  if (s && s.i > 0 && s.respostas) {
    const n = s.respostas.filter(r => r).length;
    const acabou = s.i >= ITENS.length;
    overlay(acabou ? 'Você já concluiu este lote' : 'Retomar de onde parou?',
            acabou ? 'As ' + n + ' respostas continuam guardadas.'
                   : 'Você classificou ' + n + ' de ' + ITENS.length + ' núcleos neste lote.',
            [{ txt: acabou ? 'Ir para o download' : 'Continuar do item ' + (s.i + 1), pri: true,
               fn: () => { fecharOverlay(); i = s.i; respostas = s.respostas; mostrar(); } },
             { txt: 'Recomeçar do zero',
               fn: () => { fecharOverlay(); i = 0; respostas = [];
                           try { localStorage.removeItem(KEY); } catch (e) {} mostrar(); } }]);
    atualizar();
  } else {
    mostrar();
  }
}

const salvoInicio = lido();
if (salvoInicio && salvoInicio.i > 0 && revisor) {
  retomar();
} else {
  overlay('Antes de começar',
          'Digite seu nome. Ele fica registrado no arquivo de respostas.',
          [{ txt: 'Começar', pri: true, fn: v => {
              if (!v) return;
              revisor = v;
              try { localStorage.setItem(KEY_NOME, v); } catch (e) {}
              fecharOverlay(); retomar();
            } }],
          { placeholder: 'Seu nome', valor: revisor });
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
