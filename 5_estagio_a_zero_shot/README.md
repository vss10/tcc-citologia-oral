# 5_estagio_a_zero_shot — Estágio A: modelos da PanNuke sem treino

O Estágio A mede o que modelos pré-treinados na PanNuke (histopatologia corada por H&E, a
0,25 µm/pixel) entregam nos patches de citologia oral corados por Feulgen + Fast Green, sem
nenhum treino. CellViT e NuLite são aplicados com os pesos e o pós-processamento de fábrica;
a única adaptação é reamostrar os patches para 0,25 µm/pixel. A classe prevista (tipos da
PanNuke) é ignorada: avalia-se só a segmentação, contra os contornos corrigidos no QuPath.

O avaliador desta pasta (`09_avaliar_segmentacao.py`) é o mesmo do Estágio B e também foi
usado para avaliar as pré-anotações da U-Net++.

## Scripts

| Script | O que faz | Entrada | Saída |
|---|---|---|---|
| `08_preparar_zero_shot.py` | Reamostra os patches para 0,25 µm/pixel (`cv2.INTER_AREA`; 2048 → 1122 px na 9L e na 13NF) | pastas `patches_<L>` (`--gt`, repetível), lista opcional de patches | `<out>/<patch>.png` e `escala.json` (fator de volta ao quadro original) |
| `10_inferir_cellvit.py` | Inferência zero-shot com CellViT ou NuLite; o repositório passado em `--repo` decide qual | pasta do `08`, repositório oficial, pesos da PanNuke | `geojson_0p25/<patch>.geojson`, `tempo.csv`, `contagens.csv`, `INFO.txt`, `inferencia.log` |
| `12_inferir_hovernet.py` | Inferência zero-shot com HoVer-Net (PanNuke, modo *fast*) | idem, com o repositório do HoVer-Net | idem |
| `11_sobreposicoes.py` | Desenha verdade (verde) e previsão (vermelho) sobre o patch original, para conferir escala e contorno a olho | pasta `patches_<L>`, pasta de geojson previstos | `<out>/<patch>.png` |
| `09_avaliar_segmentacao.py` | Compara a segmentação de um ou mais modelos com a anotação manual | pastas `patches_<L>`, `--pred nome=pasta` por modelo | `por_patch.csv` e `resumo.csv` |

O HoVer-Net (`12`) foi rodado numa fase inicial, mas ficou fora dos experimentos finais do
trabalho.

## Como foi usado neste trabalho

O Estágio A rodou nos 500 patches da lâmina 9L com mais núcleos anotados (`<lista>`: um
arquivo de texto com um nome de patch por linha) e foi repetido nos patches de teste da 5L e
da 13NF. Os comandos abaixo são os da 9L, executados nesta pasta. `<campos_9L>` é a pasta
`patches_9L` com os pares png + geojson corrigidos.

```bash
# 1. reamostrar para 0,25 µm/pixel (todos os modelos leem esta mesma pasta)
python 08_preparar_zero_shot.py --gt <campos_9L> --lista <lista> --out <trabalho>/dados/zero_shot_0p25

# 2. CellViT e NuLite (acrescente --max 5 para um teste rápido)
python 10_inferir_cellvit.py --repo "<repo CellViT>" --pesos <pesos>/CellViT-SAM-H-x40.pth \
    --entrada <trabalho>/dados/zero_shot_0p25 --lista <lista> --out <trabalho>/resultados/zero_shot/cellvit
python 10_inferir_cellvit.py --repo "<repo NuLite>" --pesos <pesos>/NuLite-H-Weights.pth \
    --entrada <trabalho>/dados/zero_shot_0p25 --lista <lista> --out <trabalho>/resultados/zero_shot/nulite

# 3. conferência visual em alguns patches
python 11_sobreposicoes.py --gt <campos_9L> --pred <trabalho>/resultados/zero_shot/cellvit/geojson_0p25 \
    --escala-pred 2048/1122 --lista <lista> --max 5 --out <trabalho>/resultados/zero_shot/cellvit/sobreposicoes

# 4. métricas
python 09_avaliar_segmentacao.py --gt <campos_9L> --lista <lista> \
    --pred CellViT=<trabalho>/resultados/zero_shot/cellvit/geojson_0p25 \
    --pred NuLite=<trabalho>/resultados/zero_shot/nulite/geojson_0p25 \
    --escala-pred 2048/1122 --out <trabalho>/resultados/zero_shot/avaliacao
```

O HoVer-Net, na fase inicial, entrava entre os passos 2 e 4:

```bash
python 12_inferir_hovernet.py --repo "<repo HoVer-Net>" --pesos <pesos>/hovernet_fast_pannuke_type_tf2pytorch.tar \
    --entrada <trabalho>/dados/zero_shot_0p25 --lista <lista> --out <trabalho>/resultados/zero_shot/hovernet
# e no 09: --pred HoVerNet=<trabalho>/resultados/zero_shot/hovernet/geojson_0p25
```

Na 5L e na 13NF, a mesma inferência foi feita pelo `inferir_teste.py --zero-shot` de
`6_estagio_b_ajuste_fino` (ver o README de lá), que já grava as previsões no quadro do png
original; por isso o `09` roda nessas lâminas **sem** `--escala-pred`. A 5L (0,2505
µm/pixel) entra nos modelos sem reamostragem.

**Repositórios e pesos (não incluídos).** CellViT: github.com/TIO-IKIM/CellViT. NuLite:
github.com/CosmoIknosLab/NuLite, commit 665188b. HoVer-Net, só para o `12`:
github.com/vqdang/hover_net. Os pesos da PanNuke são os distribuídos por cada repositório.
Nenhum arquivo dos repositórios é alterado: os scripts importam as funções deles.

## Escala e formato das previsões

- O `08` grava em `escala.json` o fator de volta (`"escala_pred": "2048/1122"`) e a fórmula,
  que alinha centro de pixel com centro de pixel: `x_orig = (x + 0.5) * 2048/1122 - 0.5`.
  O `09` e o `11` aplicam essa conversão com `--escala-pred`.
- `10` e `12` gravam um geojson por patch no quadro de 1122 px: lista de Features Polygon,
  `properties` vazias, contorno do `cv2.findContours` como saiu do modelo.
- O `09` lê um geojson por patch, com o mesmo nome do png: lista de Features ou
  FeatureCollection, Polygon ou MultiPolygon; patch sem detecção = lista vazia. Arquivo
  faltando é erro (quase sempre inferência interrompida).

## Métricas do `09`

- Detecção: pares verdade × previsão com IoU > 0,5 (acima de 0,5 o par é único) → TP, FP,
  FN, precisão, revocação e F1.
- PQ = DQ × SQ (Kirillov et al., 2019), com DQ = F1 e SQ = IoU médio dos pares; Dice
  binário, pixel a pixel; AJI (Kumar et al., 2017).
- Tudo agregado no conjunto (soma de TP, FP, FN, interseções e uniões de todos os patches),
  por lâmina (prefixo do nome do patch) e no total quando há mais de uma. Sai também o PQ
  médio por patch (bPQ, a forma dos artigos da PanNuke), só nos patches com núcleo, para
  comparação com a literatura.
- Patches sem núcleo na verdade: quantos receberam alguma previsão (`neg_com_fp`) e FP por
  patch negativo (`fp_por_neg`).
- `--ignorar-tipo` descarta previsões cujo `properties.tipo` (ou `classification.name`)
  seja o valor dado.
- Na rasterização, onde dois polígonos se sobrepõem, o último vence.

## Notas da inferência (`10` e `12`)

- `10` reproduz a inferência de WSI do repositório usando as funções dele: tiles de 1024 px,
  passo 960 (sobreposição de 64), primeiro tile em −32 e falta preenchida com branco, como
  a extração de patches do repositório; 1122 px → 2 × 2 tiles. Pós-processamento
  `calculate_instance_map(magnification=40)` e fusão dos núcleos de borda entre tiles
  (`post_process_edge_cells`), com limiares de fábrica. Normalização da config do
  checkpoint; mixed precision da config do checkpoint no CellViT e sempre fp16 no NuLite.
- Diferenças em relação ao repositório, registradas no `INFO.txt`: nenhuma instância é
  descartada pela classe (o repositório pula o tipo Background; `contagens.csv` diz quantas
  seriam puladas); `torch.load` com `weights_only=False` (padrão mudou no torch 2.6);
  `pandarallel`, que não roda no Windows nativo, é trocado por `apply`, com o mesmo resultado.
- `12` reproduz o modo *tile* do HoVer-Net: janelas de entrada 256 e saída 164, passo 164,
  borda refletida (padrão do modo tile); 1122 px → 7 × 7 janelas; fp32; uma imagem por vez,
  `DataLoader` sem workers. O script muda o diretório para a raiz do repositório, por isso
  converte antes todos os caminhos para absolutos.
- Ambos são retomáveis (pulam o patch cujo geojson já existe), fazem uma passada de
  aquecimento da GPU antes de medir e gravam em `tempo.csv` os segundos por patch, da leitura
  do png à gravação do geojson. O `INFO.txt` registra comando, commit do repositório, SHA256
  dos pesos, versões de Python, torch, CUDA e bibliotecas, e a GPU.
- O `08` para se os patches tiverem tamanhos diferentes (o fator de volta deixaria de ser um
  só) e pula os que já existem na saída. Para redimensionar máscaras, nunca use
  `cv2.INTER_NEAREST` (desloca meio pixel); use `cv2.INTER_NEAREST_EXACT`.

## Requisitos

| Script | Pacotes | GPU |
|---|---|---|
| `08` | `opencv-python` | não |
| `09` | `opencv-python`, `numpy`, `Pillow` | não |
| `11` | `opencv-python`, `numpy` | não |
| `10` | `torch`, `opencv-python`, `numpy`, `pandas` + dependências do repositório CellViT ou NuLite | CUDA |
| `12` | `torch`, `opencv-python`, `numpy` + dependências do repositório HoVer-Net | CUDA |

Use o ambiente de cada repositório conforme o `requirements` dele; o `INFO.txt` de cada
rodada guarda as versões efetivamente usadas.
