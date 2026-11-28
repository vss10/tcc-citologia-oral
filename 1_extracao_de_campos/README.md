# 1. Triagem das lâminas e extração dos campos

Primeira etapa: decidir se uma lâmina vale a anotação, recortá-la em campos sem
sobreposição na resolução nativa do scanner e, quando ela tem placas de células, separar
os campos que podem ser anotados.

| Script | O que faz | Entrada | Saída |
|---|---|---|---|
| `celularidade.py` | indicador de celularidade da lâmina inteira (área com cor de núcleo, em mm²) | `.svs` | uma linha por lâmina no terminal |
| `preprocessing_cytology/` | extração dos campos (pacote Python, `python -m preprocessing_cytology.main`) | `.svs` + `configs/config_<L>.yaml` | `<saida>/<L>/patches/*.png`, `patch_metadata.json`, `patches.csv`, `metadata/`, `qc/` |
| `triagem_placas.py` | acha as placas de células e mede cada campo da grade; opcionalmente gera a lista de campos a pré-anotar | `.svs` | `placas_<L>.csv`, `placas_<L>.jpg`, `permitidos_<L>.txt` |
| `configs/` | parâmetros de extração usados nas três lâminas (9L, 13NF, 5L) | | |

Requisitos: Python 3.9+, `openslide-python` (com os binários do OpenSlide, por exemplo
`openslide-bin`), `numpy`, `opencv-python`, `pillow`, `pyyaml`, `scipy`.

## Como foi usado neste trabalho

### 1. Celularidade: vale extrair esta lâmina?

```
python celularidade.py <laminas>/9L.svs <laminas>/13NF.svs <laminas>/1L.svs ...
```

Mede, no nível 2 da pirâmide (cerca de 2,2 µm/pixel nas lâminas de 0,136905 µm/pixel), a
área dos pixels em que `OD_G − 0,25·OD_R > 0,15` (OD = densidade óptica). Leva menos de um
minuto por lâmina. Entre as seis lâminas medidas no trabalho, o indicador variou de 0,12 a
2,97 mm²; as três de menor valor foram descartadas por baixa celularidade. É um indicador
aproximado, não calibrado contra contagens, e **não mede qualidade**: a lâmina de maior
valor foi descartada na inspeção visual. Abra alguns campos em resolução plena antes de
extrair.

### 2. Extração dos campos

A partir desta pasta (`1_extracao_de_campos/`):

```
python -m preprocessing_cytology.main --config configs/config_9L.yaml  --wsi <laminas>/9L.svs   --output <saida>
python -m preprocessing_cytology.main --config configs/config_13NF.yaml --wsi <laminas>/13NF.svs --output <saida>
python -m preprocessing_cytology.main --config configs/config_5L.yaml  --wsi <laminas>/5L.svs   --output <saida>
```

`--dry-run` faz só a pré-seleção e grava as imagens de conferência, sem extrair os campos.

| Lâmina | µm/pixel | Campo | Lado do campo |
|---|---|---|---|
| 9L, 13NF | 0,136905 | 2048 × 2048 px | ≈ 280 µm |
| 5L | 0,2505 | 1120 × 1120 px | ≈ 280 µm |

Os campos são extraídos **na resolução nativa** (`target_mpp` igual a `slide_mpp`, sem
reamostragem), porque é a escala em que o pré-anotador foi treinado: com 0,25 µm/pixel os
núcleos da 9L ficavam com cerca de 17 px e quase não eram detectados.

Como a extração funciona:

1. Uma miniatura de alta resolução faz uma busca permissiva por qualquer pixel colorido
   ou escuro, o que evita ler os campos totalmente brancos.
2. Cada candidato é lido na resolução final e avaliado de novo; só então o PNG é gravado.
   Células isoladas passam pelo critério de pixels escuros mesmo ocupando uma fração
   pequena do campo.

Não há Otsu global, remoção de objetos pequenos, detector de tecido histológico nem
normalização de cor: esses métodos podem apagar células isoladas ou alterar a coloração.

Saída em `<saida>/<L>/`:
- `patches/<L>_<linha>_<coluna>.png`: o nome é a posição na grade, e `(linha, coluna)`
  identifica um lugar único da lâmina. **Nunca renomeie um campo.**
- `patch_metadata.json`, `patches.csv` e `metadata/`: coordenadas no nível 0 (`x_level0`,
  `y_level0`) e medidas de cada campo.
- `metadata.yaml`: geometria e contagens.
- `qc/thumbnail.png`, `qc/candidate_grid.png`, `qc/kept_grid.png`: conferência visual.

Os campos de borda são completados com branco e registram `valid_width` e `valid_height`.

Ajuste dos filtros, se necessário:
- muitos campos vazios: aumente aos poucos `min_foreground_fraction`;
- células isoladas perdidas: reduza `min_dark_fraction` ou `thumbnail_min_color_fraction`;
- ruído claro aceito: reduza `white_threshold` ou aumente `saturation_threshold`.

Na 5L, o fundo levemente azulado (RGB em torno de 225, 235, 237) fica abaixo do
`white_threshold` 245, e quase todo campo conta como candidato. Isso só custa tempo.

### 3. Triagem de placas (5L)

```
python triagem_placas.py --wsi <laminas>/5L.svs --nome 5L --mpp 0.2505 --patch 1120 \
    --saida <trabalho>/triagem_5L --n-permitidos 1500
```

Placa é um aglomerado de muitas células. As avaliadoras não conseguem classificar núcleos
amontoados, e deixar a placa sem anotar dentro de um campo ensinaria o modelo de
segmentação que aqueles núcleos são fundo. Por isso o **campo inteiro** que toca uma placa
sai da anotação. A análise é feita no nível 2 (4 µm/pixel na 5L):

- massa celular: `OD_R > 0,20`, com fechamento e preenchimento de buracos;
- placa: componente maior que 6000 µm² (15000 deixou passar placas médias);
- célula solta: componente entre 300 e 6000 µm².

`permitidos_5L.txt` traz os campos sem placa, ordenados por número de células soltas e
depois por sinal nuclear fora de placa: os 1500 primeiros, menos os de borda incompleta.
Na 5L foram 1496 campos. Essa lista vai para o `02b_preanotar_unet.py --lista`
(pré-anotação só desses campos) e para o `04b_montar_anotacao.py --permitidos`. Grave a
triagem fora da pasta da extração: a extração recusa uma pasta de lâmina que já existe. A miniatura
`placas_5L.jpg` mostra as placas em vermelho, só para conferência.

A 9L e a 13NF não passaram por essa triagem. Nelas, o teto de núcleos previstos por campo
na seleção (etapa 3) afastou os campos de grumo e detrito.

## Próxima etapa

Pré-anotação dos campos com a U-Net++: [`../2_preanotador/`](../2_preanotador/).
