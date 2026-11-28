# Ferramenta de apoio: contagem e classificação de núcleos

Recebe uma lâmina digitalizada de citologia oral (ou uma imagem isolada), conta os núcleos,
classifica cada um nas categorias do ensaio de micronúcleo bucal e entrega um resumo, um
relatório em PDF, uma tabela por núcleo, os contornos para o QuPath e uma galeria para a
especialista conferir os candidatos a anomalia.

> **Ferramenta de apoio.** As contagens e categorias são estimativas automáticas e precisam
> ser conferidas por especialista antes de qualquer uso clínico ou científico.

Tudo roda localmente, no próprio computador; nenhuma imagem sai da máquina. A interface
web atende só em `127.0.0.1` e não usa nada da internet.

## Instalação

1. Python 3.9 ou 3.10 com PyTorch já instalado para a sua GPU (veja pytorch.org). O
   CellViT e o NuLite precisam de GPU com CUDA; a U-Net++ roda também em CPU, devagar.
2. Nesta pasta (`7_ferramenta/`):
   ```
   pip install -r requirements.txt
   ```
3. Para os modelos CellViT e NuLite, clone o repositório de cada um e instale as
   dependências de inferência dele (o `requirements.txt` de cada repositório; o
   `pandarallel` não é necessário, a ferramenta o substitui):
   - CellViT: `github.com/TIO-IKIM/CellViT`
   - NuLite: `github.com/CosmoIknosLab/NuLite` (commit 665188b)
4. Copie `ferramenta/config.yaml` para `ferramenta/config_local.yaml` e ajuste a cópia:
   pasta das execuções, caminho de cada repositório, pasta dos modelos ajustados,
   checkpoints e as calibrações do microscópio (`calibracoes:`). As linhas marcadas com
   `(LAB)` são as que mudam de uma máquina para outra. O `config_local.yaml` fica fora do
   git e, quando existe, é ele que a ferramenta lê.
5. Crie, nesta pasta, um arquivo `python_local.txt` com uma linha: o caminho do
   `python.exe` do ambiente em que a ferramenta foi instalada (por exemplo
   `C:\miniconda3\envs\cellvit\python.exe`). Sem ele, o `Iniciar ferramenta.bat` usa o
   `python` do PATH.
6. Atalho na Área de Trabalho: clique com o botão direito em `Iniciar ferramenta.bat` >
   *Mostrar mais opções* > *Enviar para* > *Área de trabalho (criar atalho)*. Renomeie o
   atalho para "Contagem de núcleos". Para trocar o ícone: botão direito no atalho >
   *Propriedades* > *Alterar ícone…*.

## Como usar

**Pelo atalho** (sem terminal): duplo clique em "Contagem de núcleos" na Área de Trabalho
(ou em `Iniciar ferramenta.bat`). Abre uma janela preta, que deve ficar aberta enquanto houver
análise, e o navegador em `http://127.0.0.1:8765/`. Se a ferramenta já estiver aberta, o
atalho só traz o navegador (não mexe na análise em andamento).

Na página:

1. **Lâmina ou imagem**: "Procurar…" abre a janela de escolha de arquivo do Windows; também
   dá para colar o endereço ou escolher em "Usados recentemente". O arquivo é verificado na
   hora (formato, dimensões, tamanho do pixel). Imagens pequenas também podem ser arrastadas
   para "Carregar imagem".
2. **Microscópio/objetiva ou scanner** (só para imagem isolada, ou lâmina cujo arquivo não
   informa o tamanho do pixel): a lista vem de `calibracoes:` no `config.yaml`; "Outro"
   permite digitar o valor em µm por pixel. A última escolha é lembrada.
3. **Código da amostra** (opcional; nunca o nome do paciente): aparece na lista, no
   resultado, no PDF e no nome da pasta.
4. **Modelo de análise**: nomes para o médico; modelos de teste ficam em "Mostrar modelos de
   teste".
5. **O que analisar** (lâmina): "Lâmina inteira" ou "Teste rápido (20 regiões)", com o número
   de regiões com células e o tempo estimado (mediana do tempo por região das análises
   anteriores com o mesmo modelo neste computador; sem histórico, a página diz isso).
6. **Iniciar análise**. Tudo é conferido antes de entrar na fila. Durante a análise o
   Windows não entra em suspensão; a página mostra os passos, o percentual (também no
   título da aba), o tempo restante e a hora prevista de término. Pode ser fechada; a
   análise continua.

No resultado: números principais, alertas quando se aplicam (análise parcial, poucos
núcleos, nenhum núcleo, categoria "Não analisar" desligada, modelo que não classifica,
tamanho do pixel diferente do arquivo, modelo de teste), contagem por categoria, regiões
analisadas, situação da revisão, visão geral e "Detalhes técnicos" (caminhos, placa de vídeo,
parâmetros, `meta.json`). Botões: "Revisar candidatos" (galeria), "Baixar relatório (PDF)",
"Abrir pasta dos resultados" e "Arquivos" (planilhas, QuPath, página completa). Em caso de
erro, a mensagem explica o que fazer e há "Tentar de novo com as mesmas opções". Testes
rápidos e análises que não terminaram podem ser apagados pela lista.

Sem o atalho, a interface web abre assim (comandos a partir da pasta `7_ferramenta/`):

```
python -m ferramenta.app [--porta 8765] [--config outro.yaml] [--execucoes PASTA] [--sem-navegador]
```

Linha de comando (mesma função `pipeline.executar` da interface web):

```
python -m ferramenta.cli <entrada> --modelo <nome> --saida <pasta> [--mpp X] [--max-campos N | --teste-rapido]
                         [--codigo AMOSTRA] [--manter-placas] [--sem-na | --com-na] [--sem-pdf]
                         [--config outro.yaml]
python -m ferramenta.cli --relatorio <pasta da análise> [--revisao revisao.csv]
python -m ferramenta.cli --listar-modelos
```

Exemplos:

```
python -m ferramenta.cli D:\laminas\25N.svs --modelo cellvit_c1 --saida D:\resultados\25N --codigo 25N
python -m ferramenta.cli patch.png --modelo unet --mpp 0.25 --saida D:\resultados\patch
python -m ferramenta.cli --relatorio D:\resultados\25N --revisao revisao_25N.csv
```

`--relatorio` refaz o PDF, o `resumo.html` e a galeria só com os arquivos da pasta (sem
reler a lâmina); com `--revisao`, importa antes a revisão exportada pela galeria, conferindo
que ela é desta análise (identificador, categoria e posição de cada núcleo).

## Entradas

- **Lâmina inteira**: qualquer formato que o OpenSlide abre (.svs, .ndpi, .mrxs, .scn,
  .tif piramidal...). O arquivo tem vários GB, então é informado pelo caminho, não enviado.
  O tamanho do pixel (µm/pixel) vem dos metadados; se a lâmina não o tiver, informe-o.
- **Imagem isolada**: png, jpg, bmp ou tif comum (uma foto do microscópio, um recorte).
  Não há metadado de tamanho do pixel: o valor é obrigatório. A imagem inteira é um patch
  só, sem triagem de fundo e placas.

## O que a ferramenta faz

1. **Grade de patches.** A lâmina é dividida em patches de 240 µm de lado. Cada patch é lido
   com uma margem de 8 µm em volta (240 + 2 × 8 µm = 1024 pixels a 0,25 µm/pixel, uma
   janela do CellViT por patch).
2. **Patches de fundo.** Numa miniatura de 4 µm/pixel, a cor do fundo da lâmina é estimada
   (a cor mais frequente) e cada pixel é "corado" quando a densidade óptica relativa a esse
   fundo, `log10(fundo / pixel)`, passa de 0,10 em algum canal. O patch com menos de
   100 µm² corados é fundo. Medir em relação ao fundo da própria lâmina faz o critério
   funcionar com fundo branco e com o fundo azulado do scanner da 5L, que o critério da
   extração da base (saturação e distância do branco) marcava como corado por inteiro.
3. **Placas de células** (ligado por padrão). Na mesma miniatura, a massa celular é a DO
   relativa do vermelho acima de 0,15, com fechamento e preenchimento de buracos;
   componentes com mais de 6.000 µm² são placas, e todo patch que toca uma placa sai,
   porque núcleos amontoados não são classificáveis. É o critério usado na seleção dos
   patches da 5L, com a DO medida em relação ao fundo.
4. **Modelo.** Cada patch é levado à resolução do modelo (0,25 µm/pixel no CellViT e no
   NuLite; 0,136905 na U-Net++) e processado em janelas com sobreposição. Dentro do
   patch, um núcleo na emenda entre janelas é resolvido pelo método do próprio modelo
   (fusão de borda do repositório no CellViT/NuLite; média das probabilidades na U-Net++).
   Entre patches, o núcleo pertence ao patch em que cai o seu centroide, de modo que cada
   núcleo é contado uma vez.
5. **Medidas e classe.** Para cada núcleo: posição (centroide, em pixel do nível 0 e em
   µm), área (µm²), circularidade (4πA/P²), densidade óptica média do canal vermelho e a
   classe com a sua probabilidade.

### Classe de cada núcleo e a opção "sem NA"

Nos modelos ajustados (CellViT/NuLite com `meta.json`), o ramo de classificação dá, em cada
pixel, uma probabilidade para cada classe (softmax). A ferramenta calcula, para cada
núcleo, a média dessas probabilidades nos pixels do núcleo (vetor completo, uma coluna
`p_<CLASSE>` na tabela) e atribui:

- **com NA** (padrão): a classe mais provável, excluído o fundo. NA ("não analisar") é uma
  classe como as outras. As frequências de anomalia são por mil núcleos **analisáveis**
  (total menos os classificados como NA), como no protocolo.
- **sem NA** (`--sem-na` na CLI; "Não usar a classe NA" na página): a classe mais provável,
  excluídos o fundo e a NA. Serve para quando a classe NA se mostrar pouco confiável, sem
  retreinar o modelo. As frequências passam a ser por mil **núcleos detectados**, e o
  resumo diz isso explicitamente.

O padrão de cada modelo vem da chave `"modo_classificacao"` do seu `meta.json`
(`"com_na"` ou `"sem_na"`, escolhido na validação; sem a chave, `com_na`). A opção da CLI
(`--sem-na` ou `--com-na`) e a caixa da página sobrepõem esse padrão; o resumo registra o
modo usado e de onde ele veio.

Como no `process_wsi` do repositório, o núcleo cujo tipo pelo voto dos pixels é "fundo"
é descartado (`cellvit.descartar_tipo_fundo` no `config.yaml`). A classe atribuída usa a
média das probabilidades, e não o voto por pixel do repositório; os dois só diferem em
casos de empate próximo.

Modelos sem classificação (a U-Net++ e os CellViT/NuLite com pesos da PanNuke, cujas
classes de histopatologia não se aplicam) deixam todos os núcleos como "sem classe":
o resumo traz só o total.

## Saídas (uma pasta por execução)

| Arquivo | Conteúdo |
|---|---|
| `relatorio_<amostra>_<AAAAMMDD-HHMM>.pdf` | Relatório da análise (A4, 1 a 2 páginas): identificação, alertas, contagem por categoria, regiões, visão geral com legenda, exemplos por categoria, revisão da galeria (quando concluída), modelo, "Como ler este relatório" e espaço para assinatura em branco. Gerado ao fim de toda análise e refeito ao concluir a revisão. |
| `resumo.html` | O mesmo resultado da página, autocontido (estilo, ícones e imagens embutidos), com estilo de impressão. |
| `resumo.json` | Os dados do resumo, para leitura por programa (inclui `versao` da ferramenta). |
| `nucleos.csv` | Uma linha por núcleo, para R/Python: `id`, região (`campo_linha`, `campo_coluna`), centroide (`x_px`, `y_px` no nível 0; `x_um`, `y_um`), `area_um2`, `circularidade`, `od_media`, `classe`, `classe_nome`, `classe_id`, `prob` (pontuação do modelo) e, nos modelos que classificam, `p_<CLASSE>`. UTF-8, vírgula como separador e ponto decimal. |
| `nucleos_excel.csv` | A mesma tabela para o Excel em português: cabeçalhos em português, `;` como separador, vírgula decimal, UTF-8 com BOM. |
| `contornos.geojson` | Contornos para o QuPath, em coordenadas do nível 0 da lâmina original. |
| `campos.geojson` | Regiões analisadas e regiões excluídas por aglomerado, como anotações do QuPath (só lâmina). |
| `galeria.html`, `galeria_itens.json` | Galeria de revisão autocontida; os itens (recortes e contornos) também em JSON, para refazer o PDF sem reler a lâmina. |
| `revisao.json` | A revisão da galeria (revisora, marcações, datas, se foi concluída). |
| `contagem.json` | A contagem pela especialista: ordem sorteada das regiões (e a semente), respostas (categoria, descrição, tempo, data), regiões descartadas e histórico para "Voltar". |
| `contagem_respostas.csv` | As respostas da contagem, na ordem em que foram dadas, com região, posição, área, a categoria da especialista, `regiao_completa` (todos os núcleos da região classificados) e, só para comparação, a classe e a pontuação do modelo. |
| `contagem_especialista_<amostra>_<AAAAMMDD-HHMM>.pdf` | Relatório da contagem pela especialista (A4, uma página), gerado ao concluí-la. |
| `miniatura.jpg`, `exemplos.jpg` | Visão geral (regiões analisadas, aglomerados acinzentados, núcleos na cor da categoria; na imagem isolada, a própria imagem com os contornos); mosaico das seis regiões com mais núcleos, com os contornos, para conferir se as detecções caem sobre os núcleos (só lâmina). |
| `entrada/` | Só para imagem carregada pela página: a cópia da imagem. |
| `estado.json` | Só na interface web: andamento e registro da análise. |

Cores das categorias (as mesmas na página, na galeria, nas imagens, no QuPath e no PDF;
paleta conferida para daltonismo): OA `#475569`, NA `#8B95A3`, PN `#2E1A6E`, CL `#E8B400`,
CR `#9E2228`, BN `#2F63E1`, BR `#3D9B67`, MN `#E44919`; núcleo sem categoria `#FFD400` (amarelo, visível
sobre núcleo azul e magenta; nunca convive com as categorias). Sobre
imagem, o contorno tem sempre um halo branco.

Na página e no PDF, "região" é o quadrado de 240 µm da grade (nos outros README, "patch"; no texto do TCC, "patch"); a
frequência só é mostrada com ao menos `frequencias.minimo` núcleos analisáveis (100) e
aparece como "só indicativa" abaixo de `frequencias.indicativo` (1.000), valores do
`config.yaml` a confirmar com o protocolo do ensaio. Abaixo do mínimo, o `resumo.json` também
grava `por_mil: null`, com o motivo em `nucleos.frequencias`.

O PDF é gravado como `relatorio_<amostra>_<AAAAMMDD-HHMM>.pdf`; depois de "Concluir revisão",
como `..._revisado.pdf` (se esse nome estiver aberto num leitor de PDF, `..._revisado_2.pdf`). A
página e o `resumo.html` apontam sempre para o mais recente.

### Abrir no QuPath

Abra a lâmina original no QuPath e arraste `contornos.geojson` para a janela (ou
*File > Import objects from file*). Cada núcleo vira uma detecção com nome (`n000123`, o
mesmo `id` da tabela), classe com cor (`classification`) e medidas (`measurements`: área,
circularidade, DO média, probabilidade). Para uma imagem isolada, abra a própria imagem.

### Contagem pela especialista

Para quando a classificação do modelo não basta (nas lâminas do estudo, ele não previu
cariorrexe, binucleada, broto nem micronúcleo): o modelo só localiza e contorna os núcleos, e a
especialista classifica cada um. Na página da análise, **Iniciar contagem** abre a tela, que
mostra um núcleo por vez (recorte de 80 µm lido da lâmina, contorno amarelo por cima, cores
originais) com as categorias e as teclas dos lotes de rotulação: `1` MN, `2` BR, `3` PN, `4` CR,
`5` BN, `6` OA, `7` NA, `8` CL, `9` "Outras com descrição" (OA com texto), `0` "Não é núcleo"
(objeto que o modelo detectou e não é núcleo) e `M` "Mesma célula" (o segundo núcleo de uma
binucleada já marcada BN, ou um micronúcleo delimitado à parte do núcleo já marcado MN: fica fora
da base, para que a célula conte uma vez, como no ensaio). `Espaço` oculta o contorno, `C` mostra a
vizinhança (260 µm, com os núcleos já classificados na cor da categoria), `H` os critérios,
`Backspace` desfaz a última ação e `D` descarta a região inteira (detrito, grumo, foco ruim).
A categoria sugerida pelo modelo não aparece.

As regiões analisadas são apresentadas em ordem sorteada (semente gravada em
`contagem.json`) e, dentro de cada região, de cima para baixo. Cada resposta é gravada na hora;
a contagem pode ser interrompida e retomada. Ela para ao reunir `contagem.alvo` núcleos
analisáveis (2.000; "Não analisar", "Não é núcleo" e "Mesma célula" ficam fora da base) ou quando acabam os
núcleos. **Concluir** grava `contagem_respostas.csv` e o PDF da contagem, com a frequência de
cada anomalia por 1.000 núcleos analisáveis, o tempo de classificação e o espaço para assinatura.
As regiões concluídas têm todos os núcleos classificados e podem virar patches de treino (os
contornos são os do modelo, sem correção).

### Galeria de revisão

Recortes de 80 µm dos núcleos previstos como anomalia, agrupados por categoria na ordem PN,
CL, CR, BN, BR, MN (maior pontuação primeiro, até 300 por categoria), e por último uma
amostra de controle de 40 "Não analisar". Nos modelos sem classe, uma amostra de 60 núcleos,
para conferir os contornos. Cada recorte tem a pergunta ("É picnose?", "Contorno correto?")
e os botões **Sim** / **Não**; clicar na imagem amplia, com os mesmos botões, "Anterior",
"Próximo" e "Fechar". Teclado: setas navegam, `1`/`S` = Sim, `2`/`N` = Não, `0` desmarca,
`Espaço` oculta os contornos, `Enter` amplia, `?` mostra os atalhos.

Aberta pela ferramenta, a galeria grava cada marcação em `revisao.json` na pasta da análise
(o navegador guarda só uma cópia). O nome da revisora é pedido uma vez. **Concluir revisão**
leva a revisão ao relatório: o PDF e o `resumo.html` são refeitos com a tabela de candidatos,
revisados, confirmados e não confirmados por categoria. Aberta direto do Explorador, a
galeria avisa que as marcações ficam só no navegador; o menu "⋯" salva a revisão em CSV,
que a CLI importa (`--relatorio PASTA --revisao arquivo.csv`). Na ampliação, "Para o QuPath"
copia um comando que, colado no editor de scripts do QuPath (*Automate > Script editor*,
*Run*), centraliza a vista no núcleo: `getCurrentViewer().setCenterPixelLocation(x, y)`.

## Modelos

`python -m ferramenta.cli --listar-modelos` mostra o catálogo. Há dois tipos:

- **Fixos**, declarados em `config.yaml` (`modelos:`): a U-Net++ do pré-anotador
  (`unet`, só segmenta, ajustada a 0,136905 µm/pixel; numa lâmina de 0,2505 µm/pixel o
  patch é ampliado 1,83 vez antes da inferência, como na pré-anotação da 5L) e os
  CellViT com os pesos da PanNuke, sem ajuste (só para testar o caminho de código).
- **Ajustados**, achados pela varredura de `pasta_modelos` (com subpastas): cada pasta com
  um `meta.json` vira um modelo com o nome da pasta.

Na página, cada modelo aparece com um nome para o médico. As chaves opcionais
`nome_exibicao`, `descricao_clinica`, `recomendado: true` (vem escolhido) e `avancado: true`
(teste técnico, escondido em "Mostrar modelos de teste") valem no `config.yaml` e no
`meta.json`. Sem elas, o nome é derivado da configuração ("Classificador c1 (treinado nas
lâminas 9L e 13NF)"). Se `metricas_validacao` do `meta.json` tiver `revocacao`, `precisao`,
`f1_det`, `f1_macro_analisaveis` e `n_gt_<SIGLA>`, o resultado e o PDF mostram esses números
em palavras e marcam como pouco confiáveis as categorias com menos de 10 exemplos na
validação; sem métricas, dizem "Desempenho de validação não registrado".

### Como acrescentar um modelo ajustado

Copie para uma subpasta de `pasta_modelos` o checkpoint no formato nativo do repositório
(o arquivo que o treino do CellViT/NuLite grava, com `arch`, `config` e
`model_state_dict`) e um `meta.json` (docs/DESENHO.md):

```json
{"familia": "cellvit", "checkpoint": "model_best.pth", "config": "c1",
 "classes": {"0": {"codigo": "fundo", "nome": "Fundo"}, "1": {"codigo": "OA", "nome": "..."}, "...": {}},
 "mpp_entrada": 0.25, "melhor_epoca": 37, "metricas_validacao": {},
 "modo_classificacao": "com_na"}
```

- `familia`: `cellvit` ou `nulite`; o código de inferência vem do repositório indicado em
  `repos:` no `config.yaml`.
- `checkpoint`: caminho relativo à pasta do `meta.json` (ou absoluto).
- `classes`: o conteúdo de `comum/classes.json["classes"]`; o número de classes precisa
  ser igual ao de saídas do ramo de classificação do checkpoint (a ferramenta confere).
- `mpp_entrada`: resolução em que o modelo foi treinado.
- `modo_classificacao` (opcional): padrão da opção "sem NA" para este modelo.
- `nome_exibicao`, `descricao_clinica`, `recomendado`, `avancado` (opcionais): como aparece
  na página (acima).

Recarregue a página (ou rode `--listar-modelos`): o modelo aparece na lista.

## Ajustes de desempenho (`config.yaml`)

- `cellvit.janelas_por_lote`: janelas por passada na GPU (1 cabe em 4 GB).
- `cellvit.janela_px`: 1024 é a janela do repositório e a única que o CellViT-SAM-H aceita.
  Numa GPU de 4 GB, o CellViT-256 em fp32 só cabe com 512 (mais janelas por patch, mesma
  fusão de borda); no config deste notebook ele está assim. O NuLite com 512 não foi testado.
- Precisão mista: segue o checkpoint, como o repositório. Nas GTX 16xx o fp16 produz NaN;
  a ferramenta detecta, refaz a passada em fp32 e registra o aviso no resumo.
- `unet.janela` e `unet.passo` (256 e 128, os da pré-anotação): a U-Net++ é lenta numa
  lâmina de 0,2505 µm/pixel, porque o patch é ampliado 1,83 vez.

Tempos medidos no notebook do autor (GTX 1650, 4 GB), lâmina 25N (Aperio, 0,2505 µm/pixel,
14.160 patches na grade, 11.548 analisáveis): miniatura e triagem, 15 a 30 s; U-Net++,
cerca de 4,2 s por patch; CellViT-256 em fp32 com janela de 512, cerca de 8,6 s por patch.
Uma lâmina inteira nessa máquina levaria, portanto, de 13 a 27 horas; a GPU do laboratório
decide o tempo real.

## Limitações

- O resultado é uma triagem. A anomalia é evento raro: mesmo uma taxa baixa de falso
  positivo por núcleo dá, numa lâmina com milhares de células, um número de falsos alarmes
  comparável ao de anomalias verdadeiras. Por isso a galeria.
- Os limiares de fundo e de placa foram calibrados em poucas lâminas (9L, 5L e 25N, de dois
  scanners). Em lâmina de outro equipamento, confira `miniatura.jpg` antes de confiar na
  contagem de patches.
- Patches que tocam uma placa saem inteiros, inclusive as células soltas que eles tenham.
- A U-Net++ e os modelos da PanNuke não classificam. Os modelos zero-shot da PanNuke quase
  não detectam núcleos nesta coloração (Feulgen + Fast Green).
- Os filtros da U-Net++ são os da pré-anotação, calibrados na 9L. O de densidade óptica
  mínima (0,40 no canal vermelho) elimina núcleos mais pálidos de outras lâminas: na 25N,
  a U-Net++ encontra os núcleos, mas o filtro descarta a maioria (em três patches, 43 de 49).
  `unet.od_min` pode ser baixado no `config.yaml`, ciente de que isso deixa passar detrito.
- O modelo só de contagem (U-Net++) foi calibrado nas lâminas do estudo e pode deixar de
  contar núcleos pálidos em outras lâminas (filtro `unet.od_min`). O alerta "Poucos núcleos
  para a área analisada" aparece quando a média de núcleos por região analisada fica abaixo de
  `alertas.min_nucleos_por_regiao` (0,2; heurística a calibrar): confira então a visão geral, as
  regiões com mais núcleos e o tamanho do pixel.
- O teste rápido (`--max-campos`, `--teste-rapido`) analisa regiões espaçadas na lâmina:
  serve para conferir o funcionamento e medir o tempo, não para contagem. O resultado traz
  o alerta "Análise parcial" na página, no `resumo.html`, na lista e no PDF.
- Uma análise que cai no meio (falta de energia, por exemplo) recomeça do início; a página
  oferece "Tentar de novo com as mesmas opções".
- A estimativa de tempo usa as análises anteriores do mesmo modelo neste computador; antes da
  primeira, a página recomenda um teste rápido.

## Mensagens de erro

`ferramenta/mensagens.py` traduz cada erro conhecido (arquivo não encontrado, formato não
suportado, arquivo ilegível, falta do tamanho do pixel, modelo indisponível, sem placa de
vídeo, placa de vídeo ou computador sem memória, disco cheio, análise interrompida) num
título e numa orientação em português. A exceção original e o traceback ficam em
"Detalhes técnicos" e no "Registro técnico" da página.
