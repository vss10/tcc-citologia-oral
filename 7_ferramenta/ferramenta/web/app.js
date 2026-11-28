/* Páginas da interface web: index.html (nova análise e lista) e execucao.html (andamento e resultado). */

const ESTADOS = { na_fila: 'aguardando', executando: 'em andamento', concluida: 'concluída', erro: 'falhou',
                  cancelada: 'cancelada', interrompida: 'interrompida' };
const ICONE_ESTADO = { na_fila: 'relogio', executando: 'relogio', concluida: 'check', erro: 'x', cancelada: 'x',
                       interrompida: 'alerta' };
const SERVIDOR_FECHADO = 'A ferramenta foi fechada. Abra-a de novo pelo ícone “Contagem de núcleos” na Área de ' +
                         'Trabalho e recarregue esta página.';
const $ = id => document.getElementById(id);

function esc(t) {
  return String(t === null || t === undefined ? '' : t)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function ic(nome) { return '<svg class="icone" aria-hidden="true"><use href="#i-' + nome + '"/></svg>'; }
function num(v, casas) {
  if (v === null || v === undefined || v === '') return '—';
  return Number(v).toLocaleString('pt-BR', { minimumFractionDigits: casas || 0, maximumFractionDigits: casas || 0 });
}
function mpp(v) { return Number(v).toLocaleString('pt-BR', { maximumFractionDigits: 6 }); }
function duracao(s) {
  if (s === null || s === undefined) return '';
  s = Math.round(s);
  if (s < 60) return s + ' s';
  if (s < 3600) return Math.floor(s / 60) + ' min' + (s % 60 ? ' ' + (s % 60) + ' s' : '');
  let h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
  if (m === 60) { h++; m = 0; }
  return h + ' h' + (m ? ' ' + String(m).padStart(2, '0') + ' min' : '');
}
function aproximado(s) {
  if (s < 90) return 'menos de 2 min';
  if (s < 3600) return 'cerca de ' + Math.round(s / 60) + ' min';
  return 'cerca de ' + duracao(Math.round(s / 600) * 600);
}
function horaTermino(segundos) {
  const fim = new Date(Date.now() + segundos * 1000), hoje = new Date();
  const hh = String(fim.getHours()).padStart(2, '0') + ':' + String(fim.getMinutes()).padStart(2, '0');
  const dias = Math.round((new Date(fim.toDateString()) - new Date(hoje.toDateString())) / 864e5);
  if (dias === 0) return 'hoje por volta das ' + hh;
  if (dias === 1) return 'amanhã por volta das ' + hh;
  return 'em ' + fim.toLocaleDateString('pt-BR') + ' por volta das ' + hh;
}
function toast(t, ms) {
  const e = $('toast'); if (!e) return;
  e.textContent = t; e.classList.add('on');
  clearTimeout(toast._t); toast._t = setTimeout(() => e.classList.remove('on'), ms || 2500);
}
function lembrar(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
function lido(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

/* servidor fechado: aviso fixo em vez de "Failed to fetch" */
function offline(sim) {
  const alvo = $('offline'); if (!alvo) return;
  alvo.innerHTML = sim ? '<div class="alerta alerta-erro offline">' + ic('alerta') + '<div><b>A ferramenta foi fechada.</b> ' +
    'Abra-a de novo pelo ícone “Contagem de núcleos” na Área de Trabalho; esta página volta sozinha.</div></div>' : '';
}
async function api(url, opcoes) {
  let r;
  try { r = await fetch(url, opcoes); }
  catch (e) { offline(true); const x = new Error(SERVIDOR_FECHADO); x.titulo = 'A ferramenta foi fechada'; x.rede = true; throw x; }
  offline(false);
  const corpo = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = corpo.detail;
    const x = new Error(d && typeof d === 'object' ? d.texto : (d || 'Erro ' + r.status));
    x.titulo = d && typeof d === 'object' ? d.titulo : null; x.status = r.status;
    throw x;
  }
  return corpo;
}
function alerta(nivel, titulo, texto, extra) {
  const cls = nivel === 'erro' ? 'alerta-erro' : nivel === 'aviso' ? 'alerta-aviso' : nivel === 'ok' ? 'alerta-ok' : '';
  return '<div class="alerta ' + cls + '">' + ic(nivel === 'ok' ? 'check' : nivel === 'info' ? 'info' : 'alerta') +
    '<div>' + (titulo ? '<b>' + esc(titulo) + '.</b> ' : '') + esc(texto || '') + (extra || '') + '</div></div>';
}

/* ======================================================================== página inicial */
let MODELOS = [], CFG = { calibracoes: [], teste_rapido: 20 }, ABA = 'caminho', VERIFICADO = null, ARQ = null;
let seqVerif = 0, seqEstim = 0, ultimaLista = '', LISTA = [];

function modeloAtual() { return MODELOS.find(x => x.nome === $('modelo').value); }

function aba(qual) {
  ABA = qual;
  [['caminho', 'aba-caminho', 'bloco-caminho'], ['envio', 'aba-envio', 'bloco-envio']].forEach(([q, a, b]) => {
    $(a).setAttribute('aria-selected', String(q === qual)); $(a).tabIndex = q === qual ? 0 : -1; $(b).hidden = q !== qual;
  });
  $('erro').hidden = true;
  atualizarCampos();
}

/* -------------------------------------------------- arquivo: procurar, verificar, recentes */
async function procurar() {
  const b = $('procurar'); b.setAttribute('aria-busy', 'true');
  toast('Abrindo a janela de escolha do arquivo…', 2000);
  try {
    const r = await api('/api/procurar', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    if (r.caminho) { $('caminho').value = r.caminho; verificar(); }
  } catch (e) { mostrarInfo('erro', e.titulo || 'Não foi possível abrir a janela', e.message); }
  finally { b.removeAttribute('aria-busy'); }
}
function mostrarInfo(estado, titulo, texto, fichas) {
  const icone = estado === 'ok' ? 'check' : estado === 'verificando' ? 'relogio' : 'alerta';
  $('info').innerHTML = '<div class="lamina ' + (estado === 'ok' ? '' : estado) + '">' + ic(icone) + '<div style="min-width:0"><b>' +
    esc(titulo) + '</b>' + (fichas ? '<div class="fichas">' + fichas.map(f => '<span class="ficha">' + f + '</span>').join('') + '</div>' : '') +
    (texto ? '<div class="texto">' + esc(texto) + '</div>' : '') + '</div></div>';
}
async function verificar() {
  const caminho = $('caminho').value.trim();
  VERIFICADO = null; atualizarCampos();
  if (!caminho) { $('info').innerHTML = ''; return; }
  const seq = ++seqVerif;
  mostrarInfo('verificando', 'Verificando o arquivo…');
  try {
    const m = await api('/api/inspecionar?caminho=' + encodeURIComponent(caminho));
    if (seq !== seqVerif) return;
    VERIFICADO = m;
    const fichas = [esc(m.tipo), num(m.largura) + ' × ' + num(m.altura) + ' px'];
    if (m.e_lamina && m.mpp) fichas.push('pixel de ' + mpp(m.mpp) + ' µm, lido do arquivo');
    if (m.aumento) fichas.push(esc(m.aumento) + '×');
    if (m.tamanho_mb) fichas.push(m.tamanho_mb >= 1000 ? num(m.tamanho_mb / 1000, 1) + ' GB' : num(m.tamanho_mb, 1) + ' MB');
    let texto = '';
    if (m.e_lamina && !m.mpp) texto = 'O arquivo não informa o tamanho do pixel: escolha o scanner na lista abaixo.';
    if (!m.e_lamina) texto = 'Imagem isolada: escolha abaixo o microscópio/objetiva ou o scanner que a gerou.';
    mostrarInfo(texto && m.e_lamina ? 'aviso' : 'ok', m.nome, texto, fichas);
  } catch (e) {
    if (seq !== seqVerif) return;
    mostrarInfo('erro', e.titulo || 'Não foi possível usar este arquivo', e.message);
  }
  atualizarCampos();
}
async function carregarRecentes() {
  try {
    const itens = await api('/api/recentes');
    $('recentes').hidden = !itens.length;
    $('lista-recentes').innerHTML = itens.map((r, k) => '<li><button type="button" data-k="' + k + '" title="' + esc(r.caminho) + '">' +
      ic(r.e_lamina ? 'lamina' : 'imagem') + '<span class="nome-arq">' + esc(r.nome) + '</span><span class="data">' + esc(r.data) + '</span></button></li>').join('');
    $('lista-recentes').querySelectorAll('button').forEach(b => b.onclick = () => {
      $('caminho').value = itens[+b.dataset.k].caminho; verificar();
    });
  } catch (e) {}
}

/* -------------------------------------------------- carregar imagem */
function escolherArquivo(f) {
  ARQ = f || null;
  if (!ARQ) { $('escolhido').innerHTML = ''; atualizarCampos(); return; }
  const ext = (ARQ.name.split('.').pop() || '').toLowerCase();
  if (['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'].indexOf(ext) < 0) {
    $('escolhido').innerHTML = '<div class="campo-erro">' + ic('alerta') + '<span>Só imagens (.png, .jpg, .bmp, .tif) podem ser ' +
      'carregadas. Para uma lâmina digitalizada, use “Arquivo no computador”.</span></div>';
    ARQ = null; atualizarCampos(); return;
  }
  if (ARQ.size > 300e6) {
    $('escolhido').innerHTML = '<div class="campo-erro">' + ic('alerta') + '<span>Arquivo grande demais para carregar (' +
      num(ARQ.size / 1e6) + ' MB). Se for uma lâmina, use “Arquivo no computador” e “Procurar…”.</span></div>';
    ARQ = null; atualizarCampos(); return;
  }
  $('escolhido').innerHTML = '<div class="escolhido">' + ic('check') + '<b>' + esc(ARQ.name) + '</b><span class="terciario pequeno">' +
    num(ARQ.size / 1e6, 1) + ' MB</span><button type="button" class="botao fantasma pequeno" id="trocar">Trocar</button></div>';
  $('trocar').onclick = () => $('arquivo').click();
  atualizarCampos();
}

/* -------------------------------------------------- campos que dependem da entrada */
function eLamina() { return ABA === 'caminho' && VERIFICADO && VERIFICADO.e_lamina; }
function precisaPixel() {
  if (ABA === 'envio') return true;
  return !!(VERIFICADO && (!VERIFICADO.e_lamina || !VERIFICADO.mpp));
}
function atualizarCampos() {
  $('campo-pixel').hidden = !precisaPixel();
  $('bloco-mpp').hidden = $('calibracao').value !== 'outro';
  $('campo-escopo').hidden = !eLamina();
  $('opcao-placas').hidden = !(eLamina() || (ABA === 'caminho' && !VERIFICADO));
  const imagemPronta = (ABA === 'envio' && ARQ) || (ABA === 'caminho' && VERIFICADO && !VERIFICADO.e_lamina);
  $('estimativa-imagem').hidden = !imagemPronta;
  resumoAvancadas();
  if (eLamina() || imagemPronta) estimar(); else { $('est-inteira').textContent = ''; $('est-teste').textContent = ''; }
}
function resumoAvancadas() {
  const m = modeloAtual();
  const partes = [];
  if (!$('opcao-placas').hidden) partes.push($('excluir_placas').checked ? 'aglomerados ignorados' : 'aglomerados incluídos');
  if (m && m.classifica) partes.push($('sem_na').checked ? 'sem “Não analisar”' : 'com “Não analisar”');
  $('resumo-avancadas').textContent = partes.length ? '· ' + partes.join(' · ') : '';
}
async function estimar() {
  const m = modeloAtual(); if (!m) return;
  const seq = ++seqEstim;
  const caminho = ABA === 'caminho' && VERIFICADO ? VERIFICADO.caminho : '';
  if (eLamina()) {
    $('est-inteira').textContent = 'Contando as regiões com células… (pode levar até 1 minuto)';
    $('est-teste').textContent = '';
    $('estimativa').textContent = '';
  }
  let r;
  try {
    r = await api('/api/estimar?caminho=' + encodeURIComponent(caminho) + '&modelo=' + encodeURIComponent(m.nome) +
                  '&excluir_placas=' + ($('excluir_placas').checked ? '1' : '0'));
  } catch (e) { if (seq === seqEstim) $('est-inteira').textContent = ''; return; }
  if (seq !== seqEstim) return;
  const h = r.historico || {};
  if (eLamina() && r.elegiveis !== undefined) {
    const nTeste = Math.min(r.regioes_teste, r.elegiveis);
    if (h.por_regiao_s) {
      const tot = r.elegiveis * h.por_regiao_s, tt = nTeste * h.por_regiao_s;
      $('est-inteira').textContent = num(r.elegiveis) + ' regiões com células · ' + aproximado(tot) + ' · termina ' + horaTermino(tot);
      $('est-teste').textContent = num(nTeste) + ' regiões · ' + aproximado(tt);
      $('estimativa').innerHTML = 'Tempo estimado com base em ' + h.n_regioes + ' análise' + (h.n_regioes > 1 ? 's' : '') +
        ' anterior' + (h.n_regioes > 1 ? 'es' : '') + ' com este modelo neste computador (' + num(h.por_regiao_s, 1) +
        ' s por região). A preparação da lâmina leva mais alguns minutos.';
    } else {
      $('est-inteira').textContent = num(r.elegiveis) + ' regiões com células';
      $('est-teste').textContent = num(nTeste) + ' regiões espalhadas pela lâmina';
      $('estimativa').innerHTML = 'Ainda não há análise anterior com este modelo neste computador para estimar o tempo. ' +
        'Faça primeiro um <b>teste rápido</b>: ele mede o tempo por região.';
    }
    if (r.elegiveis === 0) $('estimativa').innerHTML = '<span style="color:var(--erro-texto)">Nenhuma região com células soltas ' +
      'foi encontrada nesta lâmina. Confira se é o arquivo certo.</span>';
  } else if (!eLamina()) {
    $('estimativa-imagem').innerHTML = h.por_imagem_s ? 'Tempo estimado: <b>' + aproximado(h.por_imagem_s) + '</b> (com base em ' +
      h.n_imagens + ' imagem' + (h.n_imagens > 1 ? 'ns' : '') + ' analisada' + (h.n_imagens > 1 ? 's' : '') + ' com este modelo).' :
      'Ainda não há imagem analisada com este modelo neste computador para estimar o tempo.';
  }
}

/* -------------------------------------------------- modelos e tamanho do pixel */
function montarModelos() {
  const sel = $('modelo'), mostrar = $('mostrar-teste').checked, antes = sel.value;
  const lista = MODELOS.filter(m => mostrar || !m.avancado);
  sel.innerHTML = lista.map(m => '<option value="' + esc(m.nome) + '"' + (m.disponivel ? '' : ' disabled') + '>' +
    esc(m.nome_exibicao) + (m.recomendado ? ' · recomendado' : '') + (m.avancado ? ' (teste técnico — não usar em casos)' : '') +
    (m.disponivel ? '' : ' — não instalado neste computador') + '</option>').join('');
  const ok = n => lista.find(m => m.nome === n && m.disponivel);
  const escolha = ok(antes) || ok(lido('ultimo_modelo')) || lista.find(m => m.recomendado && m.disponivel) ||
    lista.find(m => m.disponivel && m.classifica && !m.avancado) || lista.find(m => m.disponivel);
  if (escolha) sel.value = escolha.nome;
  atualizarModelo();
}
function atualizarModelo() {
  const m = modeloAtual();
  const desc = $('modelo-desc');
  if (!m) {
    desc.innerHTML = MODELOS.length ? 'Nenhum modelo disponível nesta lista. Marque “Mostrar modelos de teste” ou chame o responsável técnico.' :
      'Nenhum modelo instalado neste computador. Chame o responsável técnico.';
    return;
  }
  desc.innerHTML = esc(m.descricao) + (m.avancado ? ' <b>Teste técnico: não usar em casos.</b>' : '') +
    ' <span class="terciario">(nome técnico: <span class="mono">' + esc(m.nome) + '</span>)</span>';
  const indisp = MODELOS.filter(x => !x.disponivel && ($('mostrar-teste').checked || !x.avancado));
  if (indisp.length) desc.innerHTML += '<br><span class="terciario">Modelos marcados “não instalado neste computador” precisam ' +
    'de arquivos que faltam aqui; chame o responsável técnico.</span>';
  const cx = $('sem_na');
  cx.disabled = !m.classifica; cx.checked = m.classifica && m.sem_na_padrao;
  $('sem-na-ajuda').textContent = !m.classifica ? 'Não se aplica: este modelo só localiza e conta os núcleos.' :
    'Cada núcleo recebe a categoria mais provável entre as demais, mesmo os que seriam “Não analisar”. As frequências ' +
    'passam a ser por 1.000 núcleos detectados e deixam de seguir o protocolo. Configuração recomendada para este modelo: ' +
    (m.sem_na_padrao ? 'sem “Não analisar”.' : 'usar “Não analisar”.');
  resumoAvancadas();
  if (eLamina() || ABA === 'envio' || VERIFICADO) estimar();
}
function montarCalibracoes() {
  const sel = $('calibracao');
  sel.innerHTML = '<option value="">Escolha o equipamento…</option>' +
    CFG.calibracoes.map((c, k) => '<option value="' + k + '">' + esc(c.nome) + ' (' + mpp(c.um_por_pixel) + ' µm por pixel)</option>').join('') +
    '<option value="outro">Outro (informar µm por pixel)</option>';
  const ult = lido('ultima_calibracao');
  if (ult === 'outro') { sel.value = 'outro'; $('mpp').value = lido('ultimo_mpp') || ''; }
  else if (ult) { const k = CFG.calibracoes.findIndex(c => c.nome === ult); if (k >= 0) sel.value = String(k); }
  sel.onchange = () => { atualizarCampos(); if (sel.value === 'outro') $('mpp').focus(); };
}

/* -------------------------------------------------- lista de análises */
function linhaAnalise(e) {
  const nome = (e.codigo ? '<span class="codigo">' + esc(e.codigo) + ' · </span>' : '') + esc(e.nome);
  const meta = [esc(e.data)];
  if (e.parcial) meta.push('teste rápido (' + num(e.parametros.max_campos) + ' regiões)');
  meta.push(esc(e.modelo));
  let lado = '';
  if (e.nucleos !== undefined && e.nucleos !== null)
    lado += '<span class="num">' + num(e.nucleos) + '<small>' + (e.nucleos === 1 ? 'núcleo' : 'núcleos') + '</small></span>';
  let selo = ESTADOS[e.estado] || e.estado;
  if (e.estado === 'executando' && e.pct !== undefined) selo += ' · ' + e.pct + '%';
  const cls = e.estado === 'na_fila' ? 'aguardando' : e.estado;
  lado += '<span class="selo ' + cls + '">' + ic(ICONE_ESTADO[e.estado] || 'info') + esc(selo) + '</span>';
  if (e.parcial && e.estado === 'concluida') lado += '<span class="selo parcial">' + ic('alerta') + 'parcial</span>';
  return '<li><a href="/execucao/' + encodeURIComponent(e.id) + '"><span class="tipo">' + ic(e.e_lamina === false ? 'imagem' : 'lamina') +
    '</span><span class="nome" title="' + esc((e.codigo ? e.codigo + ' · ' : '') + e.nome) + '">' + nome + '</span><span class="lado">' + lado +
    '</span><span class="meta" title="' + esc(meta.join(' · ')) + '">' + meta.join(' · ') + '</span>' +
    (e.motivo ? '<span class="motivo">' + esc(e.motivo) + '</span>' : '') + '</a>' +
    (e.pode_apagar ? '<button type="button" class="botao fantasma icone-so apagar" data-id="' + esc(e.id) + '" aria-label="Apagar esta análise" title="Apagar esta análise">' + ic('lixeira') + '</button>' : '') +
    '</li>';
}
async function carregarLista() {
  const alvo = $('lista');
  let itens;
  try { itens = await api('/api/execucoes'); }
  catch (e) { if (!ultimaLista) alvo.innerHTML = '<div style="padding:0 24px 16px">' + alerta('erro', e.titulo, e.message) + '</div>'; return; }
  const termo = ($('busca') ? $('busca').value : '').trim().toLowerCase();
  const json = JSON.stringify(itens) + '|' + termo;
  if (json === ultimaLista) return;                       // só redesenha se mudou (não tira o foco)
  ultimaLista = json;
  LISTA = itens;
  $('n-analises').textContent = itens.length ? itens.length : '';
  if (!itens.length) {
    alvo.innerHTML = '<div class="vazio"><svg aria-hidden="true"><use href="#i-vazio"/></svg><b>Nenhuma análise feita até agora</b>' +
      '<span>As análises que você iniciar aparecem aqui.</span></div>';
    return;
  }
  const filtrados = termo ? itens.filter(e => ((e.codigo || '') + ' ' + e.nome).toLowerCase().indexOf(termo) >= 0) : itens;
  if (!filtrados.length) {
    alvo.innerHTML = '<div class="vazio"><b>Nenhuma análise com “' + esc(termo) + '”</b><span>Procure pelo código da amostra ou pelo nome do arquivo.</span></div>';
    return;
  }
  alvo.innerHTML = '<ul class="lista-analises">' + filtrados.map(linhaAnalise).join('') + '</ul>';
  alvo.querySelectorAll('.apagar').forEach(b => b.onclick = async () => {
    if (!confirm('Apagar esta análise? A pasta com os resultados dela será apagada. Não é possível desfazer.')) return;
    try { await api('/api/execucoes/' + encodeURIComponent(b.dataset.id), { method: 'DELETE' }); toast('Análise apagada.'); carregarLista(); }
    catch (e) { toast(e.message, 5000); }
  });
}

/* -------------------------------------------------- envio */
function erroForm(titulo, texto) { const e = $('erro'); e.innerHTML = alerta('erro', titulo, texto); e.hidden = false; e.scrollIntoView({ block: 'nearest' }); }
async function iniciar(ev) {
  ev.preventDefault();
  $('erro').hidden = true;
  const m = modeloAtual();
  if (!m) return erroForm('Escolha o modelo', 'Nenhum modelo disponível foi escolhido.');
  const fd = new FormData();
  fd.append('modelo', m.nome);
  if (ABA === 'caminho') {
    const c = $('caminho').value.trim();
    if (!c) return erroForm('Escolha o arquivo', 'Clique em “Procurar…” para escolher a lâmina ou a imagem.');
    fd.append('caminho', c);
  } else {
    if (!ARQ) return erroForm('Escolha a imagem', 'Escolha a imagem a analisar (arraste para o quadro ou clique nele).');
    fd.append('arquivo', ARQ);
  }
  if (precisaPixel()) {
    const cal = $('calibracao').value;
    if (cal === '') { $('calibracao').focus(); return erroForm('Falta o tamanho do pixel', 'Escolha na lista o microscópio/objetiva ou o scanner que gerou a imagem.'); }
    if (cal === 'outro') {
      if (!$('mpp').value.trim()) { $('mpp').focus(); return erroForm('Falta o tamanho do pixel', 'Digite o tamanho do pixel em µm, conforme a calibração do equipamento.'); }
      fd.append('mpp', $('mpp').value.trim());
    } else fd.append('calibracao', cal);
  }
  if (eLamina()) fd.append('escopo', document.querySelector('input[name=escopo]:checked').value);
  fd.append('excluir_placas', $('excluir_placas').checked ? '1' : '0');
  // só manda a opção quando difere do padrão do modelo; assim o resumo registra a origem certa
  if (m.classifica && $('sem_na').checked !== m.sem_na_padrao) fd.append('sem_na', $('sem_na').checked ? '1' : '0');
  fd.append('codigo', $('codigo').value.trim());
  const bt = $('iniciar'); bt.setAttribute('aria-busy', 'true'); bt.disabled = true;
  bt.innerHTML = ic('relogio') + 'Iniciando…';
  try {
    const est = await api('/api/execucoes', { method: 'POST', body: fd });
    lembrar('ultimo_modelo', m.nome);
    if (precisaPixel()) {
      const cal = $('calibracao').value;
      lembrar('ultima_calibracao', cal === 'outro' ? 'outro' : CFG.calibracoes[+cal].nome);
      if (cal === 'outro') lembrar('ultimo_mpp', $('mpp').value.trim());
    }
    location.href = '/execucao/' + encodeURIComponent(est.id);
  } catch (e) {
    erroForm(e.titulo || 'Não foi possível iniciar', e.message);
    bt.removeAttribute('aria-busy'); bt.disabled = false; bt.innerHTML = ic('play') + 'Iniciar análise';
  }
}

async function paginaInicial() {
  try { CFG = await api('/api/config'); } catch (e) {}
  $('n-teste').textContent = CFG.teste_rapido;
  try { MODELOS = await api('/api/modelos'); } catch (e) { MODELOS = []; }
  const ult = MODELOS.find(m => m.nome === lido('ultimo_modelo'));
  if (ult && ult.avancado) $('mostrar-teste').checked = true;
  montarModelos(); montarCalibracoes();
  $('modelo').addEventListener('change', atualizarModelo);
  $('mostrar-teste').addEventListener('change', montarModelos);
  $('excluir_placas').addEventListener('change', () => { resumoAvancadas(); if (eLamina()) estimar(); });
  $('sem_na').addEventListener('change', resumoAvancadas);
  $('aba-caminho').onclick = () => aba('caminho');
  $('aba-envio').onclick = () => aba('envio');
  document.querySelector('.segmentado').addEventListener('keydown', e => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { aba(ABA === 'caminho' ? 'envio' : 'caminho'); $(ABA === 'caminho' ? 'aba-caminho' : 'aba-envio').focus(); }
  });
  $('procurar').onclick = procurar;
  const cam = $('caminho');
  cam.addEventListener('paste', () => setTimeout(verificar, 0));
  cam.addEventListener('change', verificar);
  cam.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); verificar(); } });
  $('arquivo').addEventListener('change', e => escolherArquivo(e.target.files[0]));
  const solt = $('soltar');
  ['dragenter', 'dragover'].forEach(t => solt.addEventListener(t, e => { e.preventDefault(); solt.classList.add('sobre'); }));
  ['dragleave', 'drop'].forEach(t => solt.addEventListener(t, () => solt.classList.remove('sobre')));
  solt.addEventListener('drop', e => { e.preventDefault(); if (e.dataTransfer.files[0]) escolherArquivo(e.dataTransfer.files[0]); });
  $('form').addEventListener('submit', iniciar);
  atualizarCampos();
  carregarRecentes();
  carregarLista();
  setInterval(carregarLista, 5000);
  $('busca').addEventListener('input', carregarLista);
}

/* ======================================================================== página da análise */
const ID = decodeURIComponent(location.pathname.split('/').pop());
const PASSOS = ['Abrir o arquivo', 'Localizar as células', 'Analisar as regiões', 'Salvar os resultados'];
let estadoAnterior = null, cancelando = false;

function desenharPassos(est) {
  const atual = est.estado === 'concluida' ? 5 : est.passo || 0;
  const falhou = ['erro', 'cancelada', 'interrompida'].indexOf(est.estado) >= 0;
  $('passos').innerHTML = PASSOS.map((t, k) => {
    const n = k + 1;
    let cls = n < atual ? 'feito' : n === atual ? (falhou ? 'falhou' : 'atual') : '';
    let marca = n < atual ? ic('check') : (n === atual && falhou) ? ic('x') : String(n);
    let rot = t;
    if (n === 2 && est.e_lamina === false) { cls = (n < atual ? 'feito ' : '') + 'nao-se-aplica'; rot = t + ' (não se aplica a imagem)'; if (n < atual) marca = '–'; }
    return '<li class="' + cls + '"><span class="marca-passo">' + marca + '</span>' + esc(rot) + '</li>';
  }).join('');
}
function acoesFalha() {
  return '<button type="button" class="botao primario" id="repetir">' + ic('repetir') + 'Tentar de novo com as mesmas opções</button>' +
    '<a class="botao secundario" href="/">Nova análise</a><a class="botao fantasma" href="/#analises">Voltar às análises</a>';
}
async function repetir() {
  const b = $('repetir'); b.setAttribute('aria-busy', 'true'); b.disabled = true;
  try {
    const est = await api('/api/execucoes/' + encodeURIComponent(ID) + '/repetir', { method: 'POST' });
    location.href = '/execucao/' + encodeURIComponent(est.id);
  } catch (e) { $('erro').innerHTML += alerta('erro', e.titulo, e.message); b.removeAttribute('aria-busy'); b.disabled = false; }
}
async function cancelar() {
  if (!confirm('Cancelar esta análise? Nada do que foi processado até agora será salvo.')) return;
  cancelando = true;
  const b = $('cancelar'); if (b) { b.disabled = true; b.innerHTML = ic('relogio') + 'Cancelando…'; }
  try { await api('/api/execucoes/' + encodeURIComponent(ID) + '/cancelar', { method: 'POST' }); }
  catch (e) { toast(e.message, 5000); }
}
async function mostrarResultado(est) {
  let html;
  try {
    const r = await fetch('/api/execucoes/' + encodeURIComponent(ID) + '/resultado');
    if (!r.ok) throw new Error('erro ' + r.status);
    html = await r.text();
  } catch (e) { offline(true); setTimeout(() => mostrarResultado(est), 5000); return; }
  offline(false);
  $('andamento').hidden = true;
  const alvo = $('resultado'); alvo.innerHTML = html; alvo.hidden = false;
  document.title = '✓ ' + (est.codigo ? est.codigo + ' · ' : '') + est.nome + ' · Resultado';
  alvo.querySelectorAll('[data-acao="abrir-pasta"]').forEach(b => b.onclick = async () => {
    try { await api('/api/execucoes/' + encodeURIComponent(ID) + '/abrir-pasta', { method: 'POST' }); toast('Pasta aberta no Explorador de Arquivos.'); }
    catch (e) { toast(e.message, 5000); }
  });
  alvo.querySelectorAll('[data-copiar]').forEach(b => b.onclick = () => {
    try { navigator.clipboard.writeText(b.dataset.copiar); toast('Copiado.'); } catch (e) {}
  });
  document.addEventListener('click', e => {
    document.querySelectorAll('details.menu[open]').forEach(d => { if (!d.contains(e.target)) d.open = false; });
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') document.querySelectorAll('details.menu[open]').forEach(d => d.open = false); });
}

async function paginaExecucao() {
  let est;
  try { est = await api('/api/execucoes/' + encodeURIComponent(ID)); }
  catch (e) {
    if (e.rede) { setTimeout(paginaExecucao, 5000); return; }
    $('andamento').hidden = false;
    $('titulo').textContent = 'Análise não encontrada';
    $('passos').innerHTML = ''; $('aviso-fechar').hidden = true; $('barra-trilho').hidden = true;
    $('erro').innerHTML = alerta('erro', e.titulo, e.message);
    $('acoes').innerHTML = '<a class="botao primario" href="/">Nova análise</a>';
    return;
  }
  const ativo = est.estado === 'executando' || est.estado === 'na_fila';
  if (est.estado === 'concluida') {
    if (estadoAnterior && estadoAnterior !== 'concluida') {
      setTimeout(() => toast('Análise concluída.', 5000), 300);
      document.title = '✓ Concluída · ' + (est.codigo || est.nome);
    }
    estadoAnterior = 'concluida';
    return mostrarResultado(est);
  }
  estadoAnterior = est.estado;
  $('andamento').hidden = false;
  $('titulo').innerHTML = esc(est.codigo ? 'Amostra ' + est.codigo : est.nome);
  const cls = est.estado === 'na_fila' ? 'aguardando' : est.estado;
  $('metas').innerHTML = '<span class="selo ' + cls + '">' + ic(ICONE_ESTADO[est.estado] || 'info') + esc(ESTADOS[est.estado] || est.estado) + '</span>' +
    (est.codigo ? '<span>' + ic(est.e_lamina === false ? 'imagem' : 'lamina') + esc(est.nome) + '</span>' : '') +
    (est.parcial ? '<span class="selo parcial">' + ic('alerta') + 'teste rápido</span>' : '') +
    '<span>' + ic('relogio') + 'criada em ' + esc(new Date(est.criado).toLocaleString('pt-BR', { dateStyle: 'short', timeStyle: 'short' })) + '</span>';
  desenharPassos(est);

  // fila
  $('fila').hidden = est.estado !== 'na_fila';
  if (est.estado === 'na_fila') {
    $('fila').innerHTML = ic('relogio') + '<span>Na fila' + (est.posicao ? ' (posição ' + est.posicao + ')' : '') +
      (est.antes_de ? ': começa depois de <b>' + esc(est.antes_de) + '</b>.' : ': começa em instantes.') + '</span>';
  }
  // números e barra
  const pct = est.total ? Math.floor(100 * est.feitos / est.total) : null;
  const trilho = $('barra-trilho');
  trilho.hidden = !ativo;
  trilho.classList.toggle('indeterminada', ativo && pct === null);
  $('barra').style.width = (pct || 0) + '%';
  if (pct !== null) trilho.setAttribute('aria-valuenow', String(pct)); else trilho.removeAttribute('aria-valuenow');
  $('pct').textContent = ativo && pct !== null ? pct + '%' : '';
  let nums = '';
  if (ativo && est.total) nums = num(est.feitos) + ' de ' + num(est.total) + (est.e_lamina === false ? ' imagem' : ' regiões');
  if (est.restante_s !== undefined) nums += ' · cerca de ' + duracao(est.restante_s) + ' restantes';
  $('numeros').textContent = nums;
  $('etapa').textContent = ativo ? est.etapa + (ativo && !est.total && est.estado === 'executando' ? ' (pode levar até 1 minuto)' : '') : '';
  $('decorrido').textContent = est.decorrido_s ? duracao(est.decorrido_s) + ' decorridos' : '';
  $('termino').textContent = est.restante_s ? 'término previsto ' + horaTermino(est.restante_s) : '';
  $('aviso-fechar').hidden = !ativo;
  document.title = (ativo ? (pct !== null ? pct + '% · ' : '') : '') + (est.codigo || est.nome) + ' · Contagem de núcleos';
  $('log').textContent = (est.log || []).join('\n');

  // erro, cancelada, interrompida
  const e = est.erro || {};
  if (est.estado === 'erro') {
    $('erro').innerHTML = alerta('erro', e.titulo, e.texto, e.tecnico ? '<details><summary class="pequeno">Detalhes técnicos</summary><pre>' +
      esc(e.tecnico) + '</pre></details>' : '');
  } else if (est.estado === 'interrompida') {
    $('erro').innerHTML = alerta('aviso', e.titulo || 'Análise interrompida', e.texto);
  } else if (est.estado === 'cancelada') {
    $('erro').innerHTML = alerta('info', 'Análise cancelada', 'Nada foi salvo.');
  } else $('erro').innerHTML = '';
  if (ativo) {
    if (!$('cancelar')) $('acoes').innerHTML = '<button type="button" class="botao perigo" id="cancelar">' + ic('x') + 'Cancelar análise</button>';
    if (est.cancelando || cancelando) { const b = $('cancelar'); b.disabled = true; b.innerHTML = ic('relogio') + 'Cancelando… (termina a região atual)'; }
    else $('cancelar').onclick = cancelar;
    setTimeout(paginaExecucao, 1000);
  } else {
    $('acoes').innerHTML = acoesFalha();
    $('repetir').onclick = repetir;
  }
}
