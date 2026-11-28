# 3. Seleção dos patches e correção no QuPath

Nem todo patch pré-anotado é corrigido. Esta etapa escolhe os patches de cada lâmina, monta uma
pasta pronta para o QuPath e traz os scripts Groovy usados na correção. A correção é só
geométrica: ajustar contornos, apagar falsos positivos e desenhar os núcleos que a
pré-anotação perdeu; as classes vêm na etapa 4. O resultado, por lâmina, é um
`<patch>.geojson` corrigido para cada patch revisado.

| Script | O que faz | Entrada | Saída |
|---|---|---|---|
| `04b_montar_anotacao.py` | escolhe os patches com mais núcleos previstos, até `--teto` por patch, até somar `--alvo`; monta a pasta de anotação e confere o que o QuPath vai ler | `<extracao>/<L>/patches/`, `<extracao>/<L>/pool_ft2/geojson/`, `patch_metadata.json`; lista de permitidos (opcional) | `<out>/imagens/`, `pre_anotacao/`, `corrigido/` (vazia), `scripts_qupath/`, `selecao.csv`, `LEIA.txt` |
| `seleciona_alvo.py` | sorteia patches dentro de uma faixa de núcleos previstos até somar `--alvo` | `medidas.csv`, patches e GeoJSON da pré-anotação | `--out-patches/`, `--out-geojson/`, `selecao_alvo.txt` (na pasta atual) |
| `verificar_mpp.py` | reconstrói um patch a partir da WSI com várias hipóteses de extração e informa o µm/pixel efetivo | `.svs` e um patch | relatório no terminal, `comparacao_mpp.jpg` (na pasta atual) |
| `qupath/0_pixelsize.groovy` | define o tamanho do pixel em todas as imagens do projeto | | |
| `qupath/1_importar.groovy` | carrega o GeoJSON de cada imagem (`DIR_ENTRA/<imagem>.geojson`) | pré-anotação | objetos no projeto |
| `qupath/2_exportar.groovy` | converte o que foi desenhado à mão em detecção, renumera `nuc_1..N` em ordem de leitura e exporta | projeto | `DIR_SAI/<imagem>.geojson` (FeatureCollection) |
| `qupath/3_progresso.groovy` | conta as imagens revisadas e diz qual abrir em seguida | `DIR_SAI` | terminal |
| `qupath/4_selecionar.groovy` | seleção ou remoção em lote na imagem aberta (descomente a linha desejada) | | |

Os `.groovy` de `qupath/` são modelos, com os caminhos marcados `EDITE_AQUI`. O `04b` copia
todos para `<out>/scripts_qupath/`, preenche `DIR_ENTRA` (`pre_anotacao/`) e `DIR_SAI`
(`corrigido/`) e troca o pixel do `0_pixelsize.groovy` pelo `--mpp` dado.

Requisitos: `numpy`, `pillow` e `shapely` (`04b`); `numpy` (`seleciona_alvo.py`);
`opencv-python`, `numpy` e `openslide-python`, com a biblioteca do OpenSlide
(`verificar_mpp.py`); QuPath para a correção.

## Como foi usado neste trabalho

`<extracao>` é a pasta de saída da etapa 1, `<trabalho>` a da pré-anotação da 9L (etapa 2) e
`<anotacao>` a pasta onde cada lâmina é montada.

### 1. Conferir a escala dos patches (opcional)

```
python verificar_mpp.py --wsi <laminas>/9L.svs --patch <extracao>/9L/patches/<patch>.png
```

O µm/pixel da WSI só vale para o patch se ele foi extraído no nível 0 sem redimensionar; um
erro de escala entra ao quadrado nas áreas em µm² sem que nada falhe no caminho.

### 2. 9L, primeira leva: sorteio dentro de uma faixa

```
python seleciona_alvo.py --medidas <trabalho>/pool_9L/medidas.csv \
    --patches <extracao>/9L/patches --geojson <trabalho>/pool_9L/geojson \
    --out-patches <anotacao>/9L_leva1/imagens --out-geojson <anotacao>/9L_leva1/pre_anotacao
```

Padrões: `--alvo 2050`, `--min-nuc 4`, `--max-nuc 25`, `--semente 42`. Abaixo do piso, o custo
de abrir e navegar o patch não se paga; acima do teto, na 9L, estão os patches de material
cristalino, cheios de falso positivo. Sortear dentro da faixa, em vez de pegar só os mais
cheios, evita enviesar a amostra para esses patches. Aqui os scripts do QuPath não são
preenchidos: copie `qupath/*.groovy`, troque `EDITE_AQUI` em `DIR_ENTRA` pela pasta da
pré-anotação e em `DIR_SAI` pela pasta das correções (o pixel padrão, 0,136905, já é o da 9L).

### 3. 13NF e 5L: os patches mais produtivos, até um teto

```
python 04b_montar_anotacao.py --lamina 13NF --extracao <extracao>/13NF \
    --out <anotacao>/13NF --teto 25
python 04b_montar_anotacao.py --lamina 5L --extracao <extracao>/5L --out <anotacao>/5L \
    --teto 20 --mpp 0.2505 --permitidos <trabalho>/triagem_5L/permitidos_5L.txt
```

O teto tira os patches de grumo e detrito, em que o modelo acha dezenas de "núcleos" e a
correção é lenta. `--alvo 3100` (padrão) é o total de objetos pré-anotados, ≈ 2000 / 0,65: deixa
margem para apagar até cerca de 35% e ainda chegar a 2.000 núcleos. Na 5L, `--permitidos` é a
lista de 1496 patches sem placa de `1_extracao_de_patches/triagem_placas.py`. `--modelo` só vai
para o `LEIA.txt`.

O `04b` para sem mexer em nada se algum patch (ou permitido) ainda não tiver pré-anotação em
`pool_ft2/geojson/`, ou se `<out>/corrigido/` já tiver correções. Depois de copiar, confere o
que o `1_importar.groovy` vai ler: todo PNG com GeoJSON, GeoJSON em lista e polígonos dentro
do patch. Polígono inválido (contorno que se toca num ponto) não bloqueia: o QuPath o importa
e a correção refaz o contorno.

`--apagar-resto` apaga os PNG da extração depois que tudo foi copiado e conferido sem
problema; a pré-anotação e os metadados ficam, para escolher mais patches depois e reextraí-los
do `.svs`. **Não rode o `04b` de novo depois disso:** não há mais PNG para copiar.

### 4. Correção no QuPath (o passo a passo do `LEIA.txt`)

1. File > Project > Create project → uma pasta vazia nova.
2. Add images → arraste a pasta `imagens/` → Brightfield (other) → Import.
3. Automate > Script editor > File > Open:
   - `scripts_qupath/0_pixelsize.groovy` → Run > Run for project (todas as imagens);
   - `scripts_qupath/1_importar.groovy` → Run > Run for project (todas as imagens).
4. Corrija. Imagem ruim (desfocada, com bolha, com sobreposição): remova do projeto. Imagem boa
   sem nenhum núcleo: apague os objetos e exporte vazia.
5. No fim de cada sessão: `scripts_qupath/2_exportar.groovy` → Run > Run for project (só as
   imagens da sessão).
6. Para saber onde parou: `scripts_qupath/3_progresso.groovy` → Ctrl+R.

Abra os scripts sempre por File > Open, a partir de `scripts_qupath/`, que já têm os caminhos
da pasta. A anotação de cada lâmina foi encerrada com pelo menos 2.000 núcleos corrigidos.

## Notas

- **`0_pixelsize.groovy` antes de tudo.** Sem ele o QuPath assume pixel = 1 unidade e as
  medidas não saem em micrômetros.
- **`1_importar.groovy` roda uma vez só**, no começo: ele apaga os objetos da imagem antes de
  carregar, então rodar de novo descarta as correções.
- **`2_exportar.groovy` pode rodar quantas vezes for preciso** (sobrescreve). Núcleo desenhado
  à mão nasce como annotation e é convertido em detection, para não sumir do treino. Imagem
  em que tudo foi apagado gera uma FeatureCollection vazia, que significa "revisado, zero
  núcleos" e é um exemplo negativo; a ausência do arquivo significa "não revisado".
- **Exporte só as imagens revisadas:** o `3_progresso.groovy` considera revisada toda imagem
  que tem arquivo em `corrigido/`.
- **Dois formatos.** A pré-anotação é uma lista pura de Features (o que o `1_importar` lê); a
  exportação é uma FeatureCollection, em coordenadas de pixel do PNG.
- **`selecao_alvo.txt` e `comparacao_mpp.jpg`** são gravados na pasta de onde o script é
  chamado.

## Saída e próxima etapa

Para cada lâmina, os pares `<patch>.png` (de `imagens/`) + `<patch>.geojson` (de
`corrigido/`); patch sem arquivo em `corrigido/` fica de fora. Esses pares voltam ao
`../2_preanotador/07_finetune_unet.py` (ajuste fino com a 9L) e seguem para a classificação
dos núcleos: [`../4_rotulacao/`](../4_rotulacao/).
