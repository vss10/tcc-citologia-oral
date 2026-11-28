# 6. Estágio B: ajuste fino do CellViT e do NuLite

Ajuste fino do CellViT-SAM-H e do NuLite-H, a partir dos pesos da PanNuke, nas duas
configurações de divisão por lâmina; escolha do modo de classificação (com ou sem NA) na
validação; avaliação na lâmina de teste; e o Estágio A (zero-shot) nas lâminas de teste,
para a comparação. As decisões comuns (classes, resolução, regra de classe, formato das
previsões, `meta.json`) estão em [`../docs/DESENHO.md`](../docs/DESENHO.md).

| Config. | Treino | Teste |
|---|---|---|
| c1 | 9L + 13NF | 5L (outro scanner) |
| c2 | 9L + 5L | 13NF |

A validação são 20 % dos patches de cada lâmina de treino, sorteados com semente 42, e serve
só para a parada antecipada, a escolha da época e a escolha do modo. A lâmina de teste não
entra em nenhuma decisão.

| Arquivo | O que faz |
|---|---|
| `preparar_dados.py` | converte os patches anotados para o formato de treino dos repositórios (0,25 µm/pixel, recortes de 256 px, mapas de instância, de tipo e de distância), faz a divisão e confere as contagens |
| `verificar_ambiente.py` | confere se o ambiente tem o que o treino precisa e imprime o `pip install` exato do que faltar |
| `verificar_carga.py` | confere que os pesos da PanNuke carregam no modelo com 9 classes (só a última camada do ramo de classificação e a cabeça de tecido nascem do zero) |
| `treinar.py` | lançador do treino: usa o código de treino do próprio repositório (modelo, perdas, aumentos, otimizador) e troca só o necessário para as nossas classes e para o Windows |
| `inferir_teste.py` | inferência nos patches inteiros de validação ou de teste (também no modo zero-shot) |
| `avaliar_classificacao.py` | métricas de classificação; na validação, compara os modos com e sem NA e grava a escolha no `meta.json` |
| `metricas_inst.py`, `comum_treino.py` | funções comuns |
| `configs/` | hiperparâmetros de cada modelo (`cellvit_sam_h.yaml`, `nulite_h.yaml`; os `*_teste.yaml` são versões pequenas para testar o código numa GPU de 4 GB) |
| `rodar_tudo.ps1` | opcional (Windows): encadeia todas as etapas abaixo, retomável, com log |

Nenhum arquivo dos repositórios do CellViT e do NuLite é alterado. Sem internet durante o
treino: o wandb é substituído por um módulo vazio (o registro vai para arquivo), e o NuLite
não baixa os pesos da ImageNet, porque o checkpoint da PanNuke sobrescreve tudo.

## 1. Preparação

### Layout de trabalho

Os comandos abaixo usam uma pasta de trabalho `$T` fora do repositório:

```
$T\
  repos\CellViT\                 github.com/TIO-IKIM/CellViT
  repos\NuLite\                  github.com/CosmoIknosLab/NuLite (commit 665188b)
  pesos\CellViT-SAM-H-x40.pth    pesos da PanNuke (links no README de cada repositório)
  pesos\NuLite-H-Weights.pth
  dados\patches_9L\  patches_13NF\  patches_5L\      <patch>.png + <patch>.geojson
  dados\rotulos\rotulos_9L.csv  rotulos_13NF.csv  rotulos_5L.csv    (saída do 4_rotulacao/06c)
  resultados\                    criada pelos scripts
```

O `preparar_dados.py` também aceita o layout da construção da base
(`dados\dataset_<L>\patches_<L>\` e `dados\rotulos_para_kaggle\rotulos_<L>.csv`). Use sempre o
pacote de rótulos do `06c`: na 9L ele já converte para CL a cariólise registrada como OA.

Disco: cerca de 9 GB para os dados preparados (c1 4,4 GB, c2 4,8 GB) e 13 GB de checkpoints
(cada execução do SAM-H grava cerca de 6 GB; cada uma do NuLite, menos de 1 GB).

### Ambientes

Um ambiente conda para cada repositório, com as dependências do `requirements.txt` dele. No
trabalho, o do CellViT tinha torch `2.11.0+cu128` e o do NuLite, `2.3.0+cu121`. Em toda
janela nova do PowerShell:

```powershell
$T = "C:\caminho\da\pasta\de\trabalho"
$AMB_CV = "<ambiente do CellViT>"
$AMB_NL = "<ambiente do NuLite>"
$env:PYTHONIOENCODING = "utf-8"
cd <repositório>\6_estagio_b_ajuste_fino
```

Confira cada ambiente. Se faltar algo, o script imprime o `pip install` com versões que não
trocam o que já funciona; rode-o e repita até sair `OK`. O wandb não é usado.

```powershell
conda activate $AMB_CV
python verificar_ambiente.py --familia cellvit --repo $T\repos\CellViT
conda activate $AMB_NL
python verificar_ambiente.py --familia nulite --repo $T\repos\NuLite
```

### Preparar os dados (CPU, 3 a 5 min cada)

```powershell
conda activate $AMB_CV
python preparar_dados.py --config c1 --dados $T\dados --saida $T\dados\treino_pannuke
python preparar_dados.py --config c2 --dados $T\dados --saida $T\dados\treino_pannuke
```

O script confere as contagens e **para** se não baterem. Com os dados deste trabalho:

| | treino: recortes | positivos | negativos | validação: recortes | positivos | negativos |
|---|---|---|---|---|---|---|
| c1 (9L + 13NF) | 5130 | 3420 | 1710 | 1296 | 864 | 432 |
| c2 (9L + 5L) | 5588 | 3726 | 1862 | 1416 | 944 | 472 |

Núcleos no treino da c1: OA 1689, NA 1387, PN 129, CL 76, CR 47, BN 20, BR 8, MN 0. Na c2:
OA 1825, NA 1533, PN 133, CL 98, CR 69, BN 21, BR 10, MN 4.

Os negativos são recortes sem núcleo, até um para cada dois com núcleo, priorizando os de
maior área corada. Se parar no meio, rode de novo: ele pula o que já fez.

### Conferir a carga dos pesos (CPU, cerca de 2 min e 7 GB de RAM)

```powershell
conda activate $AMB_CV
python verificar_carga.py --modelo cellvit_sam_h --repo $T\repos\CellViT --pesos $T\pesos\CellViT-SAM-H-x40.pth
conda activate $AMB_NL
python verificar_carga.py --modelo nulite_h --repo $T\repos\NuLite --pesos $T\pesos\NuLite-H-Weights.pth
```

O esperado:
- no SAM-H: `742 de 746 tensores carregados`, nascendo do zero só
  `nuclei_type_maps_decoder.decoder0_header.2.*` e `classifier_head.*`;
- no NuLite-H: nascendo do zero só `tp_head.1.*` e `classifier_head.*`.

## 2. Treinos

Um treino de cada vez, porque dois na mesma GPU disputam memória. Cada execução grava em
`$T\resultados\treino\<config>_<modelo>\` os arquivos `treino.log`, `epocas.csv`,
`config.yaml`, `meta.json` e a pasta `checkpoints\`.

```powershell
$D = "$T\dados\treino_pannuke"
$R = "$T\resultados\treino"
conda activate $AMB_CV
python treinar.py --modelo cellvit_sam_h --repo $T\repos\CellViT --pesos $T\pesos\CellViT-SAM-H-x40.pth --dados $D\c1 --saida $R --retomar
conda activate $AMB_NL
python treinar.py --modelo nulite_h --repo $T\repos\NuLite --pesos $T\pesos\NuLite-H-Weights.pth --dados $D\c1 --saida $R --retomar
```

Para a c2, os mesmos comandos com `$D\c2`. O `--retomar` pode ficar sempre:
- sem treino anterior, começa do zero;
- com treino interrompido, continua do fim da última época gravada;
- com treino terminado, avisa e sai.

Configuração usada nos dois modelos:
- AdamW, taxa de aprendizado 1e-4 multiplicada por 0,9 a cada época, decaimento de pesos
  1e-4, lote de 16 recortes e precisão mista;
- no máximo 20 épocas, com parada antecipada após 6 sem melhora;
- a época escolhida é a de maior PQ médio por classe na validação, considerando as classes
  com ao menos 10 exemplos;
- na perda de classificação, cada classe recebe peso proporcional à raiz do inverso da sua
  frequência, limitado a 10.

No CellViT-SAM-H o codificador fica congelado a rodada inteira. O NuLite-H é ajustado por
inteiro.

O que conferir no `treino.log` depois da primeira época:
1. `teste de memoria: lote 16 cabe`. Se não couber, o script cai sozinho para 8 × 2, com o
   mesmo lote efetivo.
2. A linha da época 1: perda finita (não `nan`) e `mPQ+` de validação maior que zero.
3. `TEMPO: primeira epoca ... Projecao`: dá a projeção das 20 épocas. Para limitar, use
   `--retomar --epocas N`.

| Mensagem | O que fazer |
|---|---|
| `ja tem treino em andamento` | faltou `--retomar` |
| `GPU sem memoria no meio da epoca` | o comando que o log sugere (`--retomar --lote 8 --acumulacao 2`) |
| `perda nao finita em 20 lotes` | GPU sem fp16 confiável (as GTX 16xx dão NaN em fp16): `--fp32`, que leva cerca de 2× mais |
| `CUDA out of memory` no `inferir_teste.py` | `--tiles-por-lote 1` (mesmo resultado, um tile de 1024 px por vez; retoma do patch onde parou) |

## 3. Escolha do modo na validação e avaliação no teste

O modo **com NA** trata o NA como classe prevista; o modo **sem NA** atribui a maior
probabilidade excluído o NA. A escolha é feita **só nos patches de validação**, e o teste é
avaliado uma vez, no modo escolhido.

A métrica é o F1-macro das classes analisáveis (OA e anomalias com ao menos 10 núcleos na
validação), calculado nos núcleos pareados que a especialista não marcou como NA. Uma
previsão NA num núcleo analisável conta como erro. Em caso de empate, fica "com NA".

Exemplo para a c1 com o CellViT-SAM-H. No NuLite, troque `cellvit_sam_h` por `nulite_h`, o
repositório e o ambiente.

```powershell
$E = "$T\resultados\treino\c1_cellvit_sam_h"
conda activate $AMB_CV
# validacao: inferencia, os dois modos e a escolha (grava "modo_classificacao" no meta.json)
python inferir_teste.py --execucao $E --repo $T\repos\CellViT --dados $D\c1 --conjunto val
python avaliar_classificacao.py --pred $E\inferencia_val\geojson --dados $D\c1 --conjunto val --out $E\avaliacao_val --escolher-modo --meta $E\meta.json
# teste (5L na c1, 13NF na c2), no modo gravado
python inferir_teste.py --execucao $E --repo $T\repos\CellViT --dados $D\c1 --conjunto teste
python avaliar_classificacao.py --pred $E\inferencia_teste\geojson --dados $D\c1 --conjunto teste --out $E\avaliacao_teste --meta $E\meta.json
```

O `avaliar_classificacao.py` do teste recusa rodar se o `meta.json` ainda não tiver o modo.

## 4. Estágio A nas lâminas de teste

São os mesmos checkpoints da PanNuke, sem ajuste, aplicados nos patches já preparados. A
classe da PanNuke é ignorada (`classe: null`).

```powershell
$A = "$T\resultados\estagio_a"
conda activate $AMB_CV
python inferir_teste.py --zero-shot --familia cellvit --pesos $T\pesos\CellViT-SAM-H-x40.pth --repo $T\repos\CellViT --dados $D\c1 --conjunto teste --out $A\cellvit_sam_h_5L
python inferir_teste.py --zero-shot --familia cellvit --pesos $T\pesos\CellViT-SAM-H-x40.pth --repo $T\repos\CellViT --dados $D\c2 --conjunto teste --out $A\cellvit_sam_h_13NF
conda activate $AMB_NL
python inferir_teste.py --zero-shot --familia nulite --pesos $T\pesos\NuLite-H-Weights.pth --repo $T\repos\NuLite --dados $D\c1 --conjunto teste --out $A\nulite_h_5L
python inferir_teste.py --zero-shot --familia nulite --pesos $T\pesos\NuLite-H-Weights.pth --repo $T\repos\NuLite --dados $D\c2 --conjunto teste --out $A\nulite_h_13NF
```

## 5. Segmentação no teste

Use o `09_avaliar_segmentacao.py` da pasta `5_estagio_a_zero_shot`, uma vez por lâmina de
teste, com todos os modelos. As previsões já estão no quadro do PNG original, então **não**
passe `--escala-pred`.

```powershell
$S = "..\5_estagio_a_zero_shot\09_avaliar_segmentacao.py"
$TR = "$T\resultados\treino"
python $S --gt $T\dados\patches_5L --lista $D\c1\teste\lista.txt `
  --pred CellViT_ft=$TR\c1_cellvit_sam_h\inferencia_teste\geojson `
  --pred NuLite_ft=$TR\c1_nulite_h\inferencia_teste\geojson `
  --pred CellViT_zs=$A\cellvit_sam_h_5L\geojson `
  --pred NuLite_zs=$A\nulite_h_5L\geojson `
  --out $T\resultados\avaliacao_5L
python $S --gt $T\dados\patches_13NF --lista $D\c2\teste\lista.txt `
  --pred CellViT_ft=$TR\c2_cellvit_sam_h\inferencia_teste\geojson `
  --pred NuLite_ft=$TR\c2_nulite_h\inferencia_teste\geojson `
  --pred CellViT_zs=$A\cellvit_sam_h_13NF\geojson `
  --pred NuLite_zs=$A\nulite_h_13NF\geojson `
  --out $T\resultados\avaliacao_13NF
```

## Tudo de uma vez: `rodar_tudo.ps1` (opcional)

Feita a preparação dos ambientes, um comando encadeia as seções 1 (dados e carga dos pesos,
se ainda não feitas) a 5. A ordem é: treinos da c1, escolha do modo, teste, Estágio A e
segmentação na 5L; depois o mesmo para a c2, com a 13NF.

```powershell
Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','<repositório>\6_estagio_b_ajuste_fino\rodar_tudo.ps1','-AmbCellViT',$AMB_CV,'-AmbNuLite',$AMB_NL,'-Raiz',$T
```

Como ele se comporta:
- Etapa já feita é pulada ou retomada.
- Etapa que falha fica registrada, e o script segue para a próxima que não dependa dela.
- Os dois casos de falta de memória são refeitos sozinhos, uma vez.
- O log fica em `$T\resultados\rodar_tudo.log`.
- No fim, as métricas e as previsões (sem checkpoint, PNG ou recorte) são empacotadas em
  `$T\resultados_empacotados\`.

Opções:
- `-Simular`: mostra os comandos sem rodar;
- `-SoC1`: para depois da c1;
- `-PyCellViT` e `-PyNuLite <python.exe>`: se o `conda run` falhar;
- `-EpocasCellViT N` e `-EpocasNuLite N`: teto de épocas.

Para interromper tudo, use `taskkill /PID (Get-Content $T\resultados\rodar_tudo.pid) /T /F`.

Na rodada do trabalho, numa RTX 4070 Ti SUPER de 16 GB, o `rodar_tudo.ps1` completo levou
cerca de 5 h 15 min. O pico de memória foi de 10,4 GB no CellViT e 5,6 GB no NuLite.

## Saídas

| Pasta | Conteúdo |
|---|---|
| `resultados\treino\<execução>\` | `meta.json`, `config.yaml`, `treino.log`, `epocas.csv`, `inferencia_val\`, `inferencia_teste\` (geojson, `tempo.csv`, `contagens.csv`), `avaliacao_val\`, `avaliacao_teste\`, `checkpoints\` |
| `resultados\estagio_a\` | previsões zero-shot nas lâminas de teste |
| `resultados\avaliacao_5L\`, `avaliacao_13NF\` | métricas de segmentação (saída do 09) |

O `checkpoints\model_best.pth` é o que a inferência e a ferramenta usam; o
`latest_checkpoint.pth` só serve para retomar o treino. Para usar um modelo na ferramenta,
copie a pasta da execução (com o `meta.json` e o `model_best.pth`) para a `pasta_modelos` do
`config_local.yaml` da ferramenta (ver [`../7_ferramenta/README.md`](../7_ferramenta/README.md)).

A opção `--fracao` do `preparar_dados.py` gera um treino com parte dos patches, para uma curva
de aprendizado. Não foi usada nos resultados do trabalho.
