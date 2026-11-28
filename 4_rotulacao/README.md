# 4_rotulacao — classe de cada núcleo, em lotes HTML

Esta etapa atribui uma classe a cada núcleo já contornado na etapa anterior
(`3_correcao_qupath`). Os núcleos de cada lâmina são divididos em lotes HTML
autocontidos, que a avaliadora abre no navegador sem instalar nada e sem internet. As
respostas voltam como CSV, são ligadas a cada núcleo pelo gabarito do lote e viram o pacote
de rótulos lido pelo treino (`6_estagio_b_ajuste_fino`), no formato descrito em
`docs/DESENHO.md`.

As classes seguem os critérios do ensaio de micronúcleo em células bucais (BMCyt; Bolognesi
et al., 2013, *Mutat. Res.* 753:100–113), na forma operacional usada pelo laboratório que
fez a rotulação.

## Scripts

| Script | O que faz | Entrada | Saída |
|---|---|---|---|
| `05c_lotes_bmcyt.py` | Recorta cada núcleo (janela de 80 µm e vizinhança de 260 µm), embaralha os núcleos e gera os lotes com as imagens embutidas no próprio HTML | pasta `patches_<L>` com pares `<patch>.png` + `<patch>.geojson` | `lote_NN.html`, `gabarito_NN.json` (item → patch e índice no geojson) e `codigos.json` (código → patch) |
| `06b_consolidar_bmcyt.py` | Liga cada resposta ao seu núcleo pelo gabarito e confere os lotes (incompletos, itens repetidos ou faltando, núcleo inexistente) | CSV devolvidos, pasta dos gabaritos, pasta `patches_<L>` | `rotulos_<L>.csv` (uma linha por núcleo) e resumo no terminal |
| `06c_rotulos_para_kaggle.py` | Junta os `rotulos_<L>.csv` das lâminas num pacote único e converte a cariólise registrada na 9L | `<trabalho>/revisao/revisao_<L>/rotulos_<L>.csv` | `<trabalho>/dados/rotulos_para_kaggle/rotulos_<L>.csv` e `LEIAME_rotulos.txt` |

O nome `rotulos_para_kaggle` (da pasta e do script) é histórico: é o pacote de rótulos que o
código de treino lê. As colunas de `rotulos_<L>.csv` são `lamina, patch, indice_no_geojson,
nucleo, classe, classe_nome, observacao, revisor, lote, item, tempo_ms`; a chave do núcleo é
`(patch, indice_no_geojson)`, a posição da Feature na lista `features` do geojson (a partir
de 0).

## Classes e teclas

| Tecla | Código | Classe |
|---|---|---|
| 1 | MN | Micronúcleo |
| 2 | BR | Broto nuclear |
| 3 | PN | Picnose |
| 4 | CR | Cariorrexe |
| 5 | BN | Binucleada |
| 6 | OA | Outras / normal |
| 7 | NA | Não analisar (núcleo cortado na borda, desfocado, sobreposto, imagem inadequada ou objeto que não é núcleo) |
| 8 | CL | Cariólise |
| 9 | OA | Outras com descrição: abre uma caixa de texto, que vai para a coluna `observacao` |

O texto completo de cada critério está na lista `CLASSES` do `05c` e aparece no painel de
critérios do lote. A cariólise foi acrescentada depois dos lotes da 9L e ficou por último
para não mudar as teclas 1 a 7. Os índices numéricos usados pelos modelos estão em
`comum/classes.json`; nesta etapa valem só os códigos.

## O que a avaliadora vê e faz no lote

- Ao abrir o arquivo, o lote pede um nome, gravado na coluna `revisor` das respostas.
- Um núcleo por vez: imagem de 80 µm ao redor do núcleo, com o contorno desenhado por cima
  em SVG (não gravado na imagem). **Espaço** oculta ou mostra o contorno; **C** alterna para
  a vizinhança de 260 µm. A cada núcleo novo a tela volta à janela de 80 µm com contorno,
  para que se saiba qual é o núcleo-alvo. Abaixo da imagem aparecem a largura da janela em µm
  e o nome do patch.
- **1 a 9** (ou clique no botão) registram a classe e avançam; **Backspace** volta um item;
  **H** abre o painel com os critérios de todas as classes (o critério também aparece ao
  passar o mouse sobre o botão).
- O progresso é salvo sozinho no navegador (`localStorage`, uma chave por lâmina e lote); ao
  reabrir o mesmo arquivo, o lote oferece continuar de onde parou ou recomeçar. Se o
  navegador não permitir guardar, um aviso pede que se use **Pausar e baixar parcial**.
- O tempo de cada núcleo (da exibição à resposta, em ms) vai junto com a resposta.
- **Pausar e baixar parcial** baixa o que já foi feito; ao fim, **Baixar respostas (CSV)**.
  Nada é enviado automaticamente. Arquivo: `respostas_<L>_lote_NN.csv` (parcial:
  `respostas_<L>_lote_NN_parcial_<n>.csv`), colunas `lote,item,codigo,classe,observacao,ms,revisor`.

Os tamanhos das janelas estão em micrômetros e são convertidos em pixels pelo `--mpp`, de
modo que lâminas de resoluções diferentes aparecem com o mesmo aumento. Cada recorte é
redimensionado para 440 px e embutido como JPEG (qualidade 84). Quando a janela passa da
borda do patch, a falta é preenchida com cor neutra de fundo, nunca espelhada (o espelho
fabricaria uma célula falsa ao lado da verdadeira).

## Como foi usado neste trabalho

Layout de trabalho (mesmo de `docs/DESENHO.md`):

```
<trabalho>/
  dados/dataset_<L>/patches_<L>/            pares png + geojson corrigidos (etapa 3)
  revisao/revisao_<L>/                      lotes, gabaritos e codigos.json (05c)
  revisao/revisao_<L>/respostas/<avaliadora>/   CSV devolvidos
  revisao/revisao_<L>/rotulos_<L>.csv       saída do 06b
  dados/rotulos_para_kaggle/                pacote final (06c)
```

1. **Gerar os lotes**, um comando por lâmina. A 5L, de outro scanner, usa `--mpp 0.2505`; a
   9L e a 13NF usam o padrão (0,136905 µm/pixel).

   ```bash
   python 05c_lotes_bmcyt.py --dataset <trabalho>/dados/dataset_9L/patches_9L --lamina 9L --out <trabalho>/revisao/revisao_9L
   python 05c_lotes_bmcyt.py --dataset <trabalho>/dados/dataset_13NF/patches_13NF --lamina 13NF --out <trabalho>/revisao/revisao_13NF
   python 05c_lotes_bmcyt.py --dataset <trabalho>/dados/dataset_5L/patches_5L --lamina 5L --out <trabalho>/revisao/revisao_5L --mpp 0.2505
   ```

   Com cerca de 100 núcleos por lote (`--por-lote`, padrão 100), saíram 20 lotes na 9L, 22 na
   13NF e 26 na 5L, 68 no total. Só os `lote_NN.html` vão para a avaliadora;
   `gabarito_NN.json` e `codigos.json` ficam com quem organiza a rotulação.

2. **Recolher as respostas** numa subpasta por avaliadora, com nomes anônimos, por exemplo
   `revisao/revisao_9L/respostas/Avaliadora_A/`. Cada núcleo recebeu a classe de exatamente
   uma avaliadora.

3. **Consolidar** cada lâmina (repetir para 13NF e 5L):

   ```bash
   python 06b_consolidar_bmcyt.py --lotes <trabalho>/revisao/revisao_9L \
       --respostas <trabalho>/revisao/revisao_9L/respostas \
       --dataset <trabalho>/dados/dataset_9L/patches_9L --lamina 9L \
       --out <trabalho>/revisao/revisao_9L/rotulos_9L.csv
   ```

   O terminal lista os problemas encontrados (ou "nenhum problema: todos os lotes
   completos") e a distribuição de classes por avaliadora.

4. **Montar o pacote**:

   ```bash
   python 06c_rotulos_para_kaggle.py --raiz <trabalho>
   ```

   Nos lotes da 9L a cariólise não era opção; ela foi registrada como OA com "CL" na
   observação, e o `06c` passa esses núcleos para a classe CL, preservando a observação
   original. Use sempre o pacote, nunca o `rotulos_9L.csv` bruto de `revisao/`.

## Requisitos

- Python 3. `05c`: `opencv-python` e `numpy`. `06b` e `06c`: só a biblioteca padrão.
- Para a avaliadora: apenas um navegador; o lote não carrega nada de fora do arquivo.

## Observações do código

- Patches sem núcleo (geojson vazio) não geram itens. O número de lotes é
  `round(núcleos / --por-lote)`; o último fica com a sobra.
- `--semente` (padrão 0) fixa o embaralhamento. `--anonimizar` troca o nome do patch exibido
  por um código (`P-0001`, ...); só faz sentido quando um lote mistura lâminas de grupos
  clínicos diferentes, porque o nome do patch revela a lâmina.
- A chave do progresso inclui a lâmina porque, em `file://`, o Chrome compartilha o
  `localStorage` entre todos os arquivos locais.
- `06b` lê `--respostas` recursivamente e aceita `respostas_lote_NN.csv` e
  `respostas_<L>_lote_NN.csv`; outros nomes são ignorados e listados. Para cada lote e
  avaliadora, vale o arquivo com mais respostas (o completo vence o parcial); item repetido
  vale a última resposta.
- `06c` exige exatamente um rótulo por núcleo e só aceita os oito códigos acima. A lista de
  lâminas está fixa no código (`LAMINAS = ("9L", "13NF", "5L")`); para outras lâminas,
  edite essa constante.
- `tempo_ms` inclui pausas.
