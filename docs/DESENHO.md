# Decisões comuns (treino, avaliação e ferramenta)

Este arquivo fixa o que o treino, a avaliação e a ferramenta precisam ter em comum. O
código de cada parte lê `comum/classes.json`; não repita esses valores em outro lugar.

## Dados

Cada lâmina tem uma pasta com pares `<patch>.png` + `<patch>.geojson`, de mesmo nome:

| Lâmina | Pasta (layout de trabalho) | Patches | Núcleos | Tamanho do png | µm/pixel |
|---|---|---|---|---|---|
| 9L   | `dados/dataset_9L/patches_9L`     | 1.050 | 2.009 | 2048 × 2048 | 0,136905 |
| 13NF | `dados/dataset_13NF/patches_13NF` | 323   | 2.176 | 2048 × 2048 | 0,136905 |
| 5L   | `dados/dataset_5L/patches_5L`     | 183   | 2.580 | 1120 × 1120 | 0,2505 |

- O geojson é uma FeatureCollection; cada Feature é um Polygon de um núcleo, em
  coordenadas de pixel do próprio png. Patch sem núcleo = FeatureCollection vazia (dado
  válido: mede falso positivo).
- A classe de cada núcleo vem de `rotulos_<L>.csv` (pacote `dados/rotulos_para_kaggle`,
  gerado por `4_rotulacao/06c_rotulos_para_kaggle.py`). A chave é
  `(patch, indice_no_geojson)`: a posição da Feature na lista `features`, começando em 0.
  Cada núcleo tem exatamente uma classe. Todo núcleo do geojson tem rótulo.
- Nunca renomeie um patch: o nome (`9L_100_13`) é a posição na lâmina.
- Não há dado de paciente no repositório. Dados, pesos e resultados ficam fora do git.

## Resolução

Todos os modelos recebem 0,25 µm/pixel, a resolução da PanNuke. Na 9L e na 13NF o patch é
reduzido de 2048 para 1122 px com `cv2.INTER_AREA`; a 5L (0,2505) entra sem
reamostragem. Máscaras: rasterize os polígonos já na escala de destino (coordenadas
multiplicadas pelo fator), em vez de redimensionar uma máscara pronta; se precisar
redimensionar máscara, use `cv2.INTER_NEAREST_EXACT`, nunca `cv2.INTER_NEAREST` (desloca
meio pixel e derruba a SQ de um modelo perfeito de 0,957 para ~0,9).

A avaliação compara contra o GT na resolução nativa de cada lâmina: as previsões voltam
ao quadro do png original (fator 2048/1122 na 9L e na 13NF; 1 na 5L).

## Classes

`comum/classes.json`: 0 fundo, 1 OA, 2 NA, 3 PN, 4 CL, 5 CR, 6 BN, 7 BR, 8 MN.

- NA é classe prevista. Motivo: a ferramenta precisa dizer quais núcleos não são
  analisáveis (38,5 % da base); se o NA fosse só ignorado na perda, o modelo daria uma
  classe a todo núcleo. Na avaliação das anomalias, os núcleos que a especialista marcou
  como NA ficam de fora, como no protocolo.
- BR (22 núcleos na base) e MN (5) ficam no ramo para não mudar o espaço de classes, mas
  não têm exemplos suficientes; a avaliação só reporta métricas por classe com ao menos
  10 exemplos na lâmina de teste e, para as demais, apenas as contagens.
- Na 9L a cariólise foi registrada como OA com "CL" na observação; o pacote do 06c já
  converte para CL. Use sempre o pacote, nunca o `rotulos_9L.csv` bruto de `revisao/`.

## Configurações (divisão por lâmina)

| Config. | Treino | Teste | O que o teste mede |
|---|---|---|---|
| c1 | 9L + 13NF | 5L   | lâmina nova, de outro scanner |
| c2 | 9L + 5L   | 13NF | lâmina nova, do mesmo scanner da 9L |

- A 9L fica sempre no treino (o pré-anotador foi ajustado nela; ver o texto do TCC).
- Validação: 20 % dos patches de cada lâmina de treino, sorteados por lâmina com semente
  42; usada só para parada antecipada e escolha da época. A lâmina de teste não entra em
  nenhuma decisão.
- Ordem de prioridade se o tempo de GPU acabar: c1 antes de c2; NuLite antes de CellViT
  dentro de cada configuração só se o CellViT não couber.

## Modelos

| Família | Repositório | Pesos de partida (PanNuke, 40×) |
|---|---|---|
| CellViT | github.com/TIO-IKIM/CellViT | CellViT-SAM-H-x40.pth |
| NuLite  | github.com/CosmoIknosLab/NuLite (commit 665188b) | NuLite-H-Weights.pth |

O ajuste fino parte dos pesos da PanNuke. A última camada do ramo de classificação de
núcleos (NC, de 6 para 9 saídas) e a cabeça de tecido são reinicializadas (as classes da
PanNuke não existem no esfregaço); todo o resto é aproveitado. No CellViT-SAM-H o
codificador fica congelado a rodada inteira; o NuLite-H é ajustado por inteiro
(`6_estagio_b_ajuste_fino/configs/`).

## Regra de classe (avaliação e ferramenta, iguais)

Para cada instância, calcula-se a média do softmax do ramo NC sobre os pixels dela. A
classe é a de maior média, excluído o fundo; a instância cuja maior média, incluído o
fundo, é o fundo é descartada, como no repositório. No modo sem NA, a classe é a de maior
média excluídos o fundo e o NA. As probabilidades médias de todas as classes ficam
guardadas, para que os dois modos saiam da mesma inferência.

A escolha entre os modos é feita nos patches de validação (F1 médio das classes
analisáveis com ao menos 10 exemplos) e gravada no `meta.json` da execução como
`"modo_classificacao": "com_na" | "sem_na"`; a ferramenta usa esse valor como padrão.

## Formato das previsões (avaliação e ferramenta)

Um geojson por patch: FeatureCollection de Polygons no quadro do png original, com
`properties`: `{"classe": "OA", "classe_id": 1, "prob": 0.93, "probs": {"OA": 0.93, ...}}`.
O avaliador de segmentação (`09_avaliar_segmentacao.py`) e o de classificação leem esse
formato.

## Ponto de verificação de um modelo treinado

Cada execução grava, na pasta da execução, o checkpoint no formato nativo do repositório
e um `meta.json`:

```json
{"familia": "cellvit" | "nulite", "checkpoint": "<arquivo>", "config": "c1" | "c2",
 "classes": "<conteúdo de comum/classes.json['classes']>", "mpp_entrada": 0.25,
 "melhor_epoca": 0, "metricas_validacao": {}}
```

A ferramenta carrega qualquer modelo a partir desse `meta.json`. Chaves opcionais, só
para a página da ferramenta: `nome_exibicao`, `descricao_clinica`, `recomendado`, `avancado`
(ver `7_ferramenta/README.md`). A ferramenta sempre exibe os nomes das categorias de
`comum/classes.json`; do `meta.json` usa só os códigos.
