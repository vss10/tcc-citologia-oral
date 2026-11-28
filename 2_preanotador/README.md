# 2. Pré-anotação com U-Net++

O pré-anotador propõe o contorno de cada núcleo nos patches extraídos na etapa 1, para que a
correção no QuPath (etapa 3) parta de uma proposta em vez de um desenho do zero. É uma
U-Net++ com codificador EfficientNet-B1 (biblioteca `segmentation-models-pytorch`) que separa
núcleo de fundo. As instâncias saem dos componentes conexos da máscara, depois de filtros de
área, de citoplasma em volta, de circularidade e de densidade óptica. O modelo foi treinado
primeiro numa base pública de citologia oral (Jain et al., 2025) e depois ajustado com os
patches corrigidos da própria lâmina 9L.

| Script | O que faz | Entrada | Saída |
|---|---|---|---|
| `train_seg.py` | treino inicial: recortes de 256 × 256, perda 0,5 BCE + 0,5 Dice, divisão 80/20 por imagem, parada antecipada pelo Dice de validação | pasta com pares `<imagem>.png` + `<imagem>.geojson` (FeatureCollection) | `<saida>/unet_best.pth`, `history.json` |
| `02b_preanotar_unet.py` | inferência em janela deslizante (média nas sobreposições), instâncias por componentes conexos, filtros | patches `.png`, checkpoint, `patch_metadata.json` (opcional) | `labels/<patch>_nuc.png`, `geojson/<patch>.geojson`, `qc/<patch>.jpg`, `medidas.csv`, `params.json`; com `--para-treino`, também `treino/` |
| `inferencia_continua.sh` | roda o `02b` em rodadas enquanto a extração ainda grava patches (GPU de um lado, CPU e disco do outro) | pasta dos patches, pasta de saída, log da extração, checkpoint, `permitidos.txt` (opcional) | as saídas do `02b` na pasta de saída |
| `07_finetune_unet.py` | ajuste fino com os patches corrigidos no QuPath, mantendo os recortes vazios como negativos | pasta com pares `<patch>.png` + `<patch>.geojson` corrigido, checkpoint de partida | checkpoint ajustado (`--out`) |
| `masklib.py` | funções comuns: densidade óptica, máscara de instâncias → GeoJSON do QuPath, morfometria nuclear, imagem de conferência | | |

Requisitos: PyTorch (usa a GPU se houver), `segmentation-models-pytorch`, `opencv-python`,
`numpy`, `scikit-image`, `scipy`; o `train_seg.py` usa também `shapely`, `scikit-learn` e
`tqdm`. O `inferencia_continua.sh` precisa de bash com `stat -c` (GNU coreutils).

Nos comandos, `<laminas>` guarda os `.svs`, `<extracao>` é a pasta de saída da etapa 1
(`<extracao>/<L>/patches/`, `<extracao>/<L>/patch_metadata.json`), `<modelos>` guarda os
checkpoints e `<trabalho>` é uma pasta de trabalho.

## Como foi usado neste trabalho

### 1. Treino inicial na base pública

```
python train_seg.py --data_dir <base_publica> --output_dir <modelos>/unet_base
```

Padrões do script: 40 épocas, lote 8, `--lr 1e-3`, `--patch_size 256`, `--stride 256`,
`--val_size 0.2`, `--patience 10`. No trabalho, o melhor modelo saiu na época 25, com Dice
de 0,833 na validação. O codificador parte dos pesos ImageNet, e recortes com
menos de 50 pixels de núcleo são descartados. O checkpoint guarda a arquitetura, o codificador
e o `patch_size`, que o `02b` e o `07` leem. O script grava `unet_best.pth`; no trabalho, esse
arquivo foi renomeado para `unet_plus_best.pth`, o nome usado daqui em diante.

### 2. Lâmina 9L: pré-anotar, corrigir e ajustar, em três levas

```
python 02b_preanotar_unet.py --patches <extracao>/9L/patches --out <trabalho>/pool_9L \
    --modelo <modelos>/unet_plus_best.pth --mpp 0.136905 \
    --metadata <extracao>/9L/patch_metadata.json
```

A primeira leva foi escolhida com `3_correcao_qupath/seleciona_alvo.py`, que lê o
`medidas.csv` e os GeoJSON desta saída, e corrigida no QuPath. Com os patches corrigidos, a
U-Net++ foi ajustada:

```
python 07_finetune_unet.py --dados <trabalho>/ft_9L --ckpt <modelos>/unet_plus_best.pth \
    --out <modelos>/unet_ft.pth --epocas 40 --lote 2 --acum 4 --pos-weight 5 --frac-neg 0.5
```

`--dados` é uma pasta com o `<patch>.png` de cada patch revisado ao lado do
`<patch>.geojson` que o `2_exportar.groovy` gravou em `corrigido/`; patch sem GeoJSON não
entra. A versão ajustada pré-anota a leva seguinte (o mesmo `02b`, com o novo `--modelo`) e o
ciclo se repete. Cada ajuste partiu do checkpoint original, com todos os patches corrigidos até
então: 302 patches no primeiro ajuste (`unet_ft.pth`) e 789 no segundo (`unet_ft2.pth`, o
mesmo comando com `--out <modelos>/unet_ft2.pth`). A versão final, ft2, pré-anotou a 13NF e
a 5L.

No comando acima estão os valores usados no trabalho: até 40 épocas, lote efetivo de 8
recortes (2 × 4) e peso 5 para a classe núcleo na BCE. Os demais
ficaram no padrão do `07`: `--lr 3e-5`, `--w-dice 0.7`, recortes de 256 com `--passo 128`,
`--val 0.2`, semente 42 e parada após 8 épocas sem melhora. Sem essas opções, o script usa
30 épocas, lote 8 × 4 e peso 10.

### 3. 13NF e 5L: pré-anotação com o ft2

O `04b_montar_anotacao.py` (etapa 3) procura a pré-anotação em `<extracao>/<L>/pool_ft2/geojson/`.
Na 13NF, a pré-anotação pode rodar junto com a extração:

```
# terminal 1, em 1_extracao_de_patches/: a extração, com a saída padrão num log
python -m preprocessing_cytology.main --config configs/config_13NF.yaml \
    --wsi <laminas>/13NF.svs --output <extracao> > <trabalho>/extracao_13NF.log
# terminal 2, depois que a extração já criou <extracao>/13NF/
bash inferencia_continua.sh <extracao>/13NF/patches <extracao>/13NF/pool_ft2 \
    <trabalho>/extracao_13NF.log <modelos>/unet_ft2.pth
```

O script chama o `02b` com `--mpp 0.136905 --escala 1.0 --min-nuc-px 670 --circ-min 0.70
--od-min 0.40` (670 px ≈ 12,55 µm²). Na 5L, de outro scanner, o `02b` rodou com
`--mpp 0.2505 --escala 1.8297 --min-nuc-px 200`, só nos 1496 patches sem placa listados pela
triagem (`1_extracao_de_patches/triagem_placas.py`). Como esses valores estão fixos dentro do
`inferencia_continua.sh`, numa lâmina de outra resolução edite essa linha ou chame o `02b`
diretamente:

```
python 02b_preanotar_unet.py --patches <extracao>/5L/patches \
    --lista <trabalho>/triagem_5L/permitidos_5L.txt --out <extracao>/5L/pool_ft2 \
    --modelo <modelos>/unet_ft2.pth --mpp 0.2505 --escala 1.8297 --min-nuc-px 200 \
    --circ-min 0.70 --od-min 0.40
```

`--escala` é a razão entre o µm/pixel do patch e 0,136905 (0,2505 / 0,136905 = 1,8297): o
patch é ampliado para a escala em que a rede trabalha, e o mapa de probabilidade volta ao
tamanho original. Por isso `--min-nuc-px` é dado em pixels do patch: 200 px a 0,2505 µm/pixel
e 670 px a 0,136905 µm/pixel dão a mesma área, ≈ 12,55 µm².

## Notas

- **Resolução nativa.** A U-Net++ só funciona na escala em que foi treinada (núcleos de cerca
  de 41 px, segundo o `02b`); por isso os patches são extraídos sem reamostragem e a
  diferença de scanner é compensada com `--escala`. `--janela` tem de ser igual ao
  `patch_size` do treino (256); o `02b` avisa se não for.
- **Filtros do `02b`.** `--exigir-citoplasma 0.30` descarta objetos sem material corado num
  anel ao redor (ponto escuro solto no fundo era o falso positivo mais comum na 9L); objetos
  com diâmetro a partir de `--desnudo-um 5` µm passam mesmo assim, porque núcleo desnudo é
  achado legítimo, e essa isenção só vale com `--mpp`. `--circ-min 0.70` e `--od-min 0.40`
  saíram das correções dos primeiros patches da 9L. Cada filtro desliga com 0.
- **`--separar-colados`** (watershed) fica desligado: na 9L ele partiu cerca de 13% dos
  núcleos em vez de separar vizinhos.
- **Confira `qc/` antes de corrigir.** Se o erro for sistemático, ajuste `--limiar` ou
  `--escala` em vez de corrigir centenas de patches à mão.
- **Dois formatos de GeoJSON.** `geojson/` é uma lista pura de Features (`objectType`
  `detection`, nome `nuc_<id>`), que é o que o `1_importar.groovy` lê. `--para-treino` grava
  em `treino/` a FeatureCollection que o `train_seg.py` lê.
- **`medidas.csv` e `params.json` são reescritos a cada execução do `02b`.** Com o
  `inferencia_continua.sh` eles refletem só a última rodada; a contagem por patch confiável é
  a dos GeoJSON, que é a que o `04b` usa.
- **`inferencia_continua.sh`** só lê patches parados há 30 s (PNG ainda em gravação viria
  truncado), pula os que já têm GeoJSON (pode ser reiniciado) e termina quando o log da
  extração contém `Finished`; se a extração falhar, ele não termina sozinho. Inicie a extração
  antes: ela recusa uma pasta de lâmina que já existe, e o script cria `pool_ft2/` dentro dela.
  Com `--overwrite`, a extração apaga a pasta da lâmina, incluindo a pré-anotação.
- **Negativos no ajuste fino.** O `train_seg.py` descarta recortes sem núcleo; o `07` os
  mantém (`--frac-neg` por positivo, os mais corados primeiro), porque o falso positivo
  dominante na 9L era cristal e detrito, e um patch que o anotador limpou por inteiro é o
  exemplo do que não é núcleo. Suba `--frac-neg` se o modelo continuar marcando cristal;
  baixe se ele parar de achar núcleo.
- **Perda do `07`.** BCE em todos os recortes, com `--pos-weight` porque o núcleo ocupa 0,1 a
  0,3% dos pixels; Dice só nos recortes com núcleo, porque em recorte vazio o Dice empurra a
  rede a não prever nada (a primeira tentativa colapsou assim). O checkpoint só é salvo
  quando o escore (Dice nos recortes com núcleo − 0,10 × objetos espúrios por recorte vazio)
  supera o do modelo de partida; o script para antes de treinar se o Dice inicial for menor
  que 0,3, sinal de máscara errada.

## Próxima etapa

Seleção dos patches e correção no QuPath: [`../3_correcao_qupath/`](../3_correcao_qupath/).
