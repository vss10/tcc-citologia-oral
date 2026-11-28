# Segmentação, contagem e classificação de núcleos em citologia oral

Código do Projeto de Graduação *Segmentação, Contagem e Classificação de Núcleos Celulares
de Imagens de Citologia Oral Usando Aprendizado Profundo* (Engenharia de Computação, UFES,
2026), de Victor Soares Setubal Wingler Lucas, sob orientação do Prof. Dr.-Ing. Renato A.
Krohling.

O trabalho tem três partes:
- constrói uma base anotada de citologia oral esfoliativa: lâminas coradas por Feulgen e
  Fast Green, com núcleos contornados e classificados segundo o ensaio de micronúcleo em
  células bucais;
- avalia modelos de segmentação por instância treinados em histopatologia (CellViT e
  NuLite), antes e depois do ajuste fino nessa base;
- disponibiliza o modelo escolhido numa ferramenta local que conta e classifica os núcleos
  de uma lâmina e apoia a contagem feita pela especialista.

> **A base de imagens e rótulos não é pública** (imagens de pacientes). Este repositório
> contém apenas código. Nenhuma imagem, rótulo, peso treinado ou resultado está incluído.
> As instruções permitem repetir o procedimento com outras lâminas.

Neste repositório, **patch** é cada imagem quadrada recortada da lâmina, de cerca de 280 µm de
lado (2048 × 2048 px na 9L e na 13NF; 1120 × 1120 px na 5L). No texto do TCC, o mesmo recorte
é chamado de "campo".

## Etapas e pastas

Cada pasta numerada é uma etapa, na ordem em que foram feitas. Cada uma tem um `README.md`
com o que cada script faz, as entradas, as saídas e os comandos usados.

| Pasta | Etapa | O que tem |
|---|---|---|
| [`1_extracao_de_patches/`](1_extracao_de_patches/) | Triagem e extração | indicador de celularidade das lâminas, extração dos patches de 280 µm na resolução nativa, triagem de placas de células |
| [`2_preanotador/`](2_preanotador/) | Pré-anotação | treino da U-Net++ na base pública, pré-anotação dos patches, reajuste com as correções |
| [`3_correcao_qupath/`](3_correcao_qupath/) | Seleção e correção | escolha dos patches a anotar e scripts do QuPath para importar, corrigir e exportar os contornos |
| [`4_rotulacao/`](4_rotulacao/) | Rotulação pelas especialistas | lotes HTML autocontidos para classificar os núcleos, consolidação das respostas e pacote de rótulos |
| [`5_estagio_a_zero_shot/`](5_estagio_a_zero_shot/) | Estágio A | modelos da PanNuke sem ajuste e o avaliador de segmentação (`09`) |
| [`6_estagio_b_ajuste_fino/`](6_estagio_b_ajuste_fino/) | Estágio B | preparação dos dados, ajuste fino, escolha do modo de classificação, teste |
| [`7_ferramenta/`](7_ferramenta/) | Ferramenta | aplicação local (navegador e linha de comando): contagem, classificação, relatório em PDF, galeria de revisão e contagem pela especialista |
| [`comum/`](comum/) | | `classes.json`: classes e configurações usadas por todas as etapas |
| [`docs/`](docs/) | | [`DESENHO.md`](docs/DESENHO.md): decisões comuns (formato dos dados, resolução, regra de classe, formato das previsões) |

```mermaid
flowchart LR
    A[Lâmina .svs] --> B[1. Triagem e extração<br/>patches de 280 µm]
    B --> C[2. Pré-anotação<br/>U-Net++]
    C --> D[3. Correção<br/>no QuPath]
    D -->|correções| C
    D --> E[4. Rotulação<br/>lotes HTML]
    E --> F[Base anotada]
    F --> G[5. Estágio A<br/>zero-shot]
    F --> H[6. Estágio B<br/>ajuste fino]
    H --> I[7. Ferramenta]
```

## Protocolo, em resumo

1. **Triagem e extração.** Lâminas com baixa celularidade são descartadas por um indicador
   medido numa versão de baixa resolução. Os patches de cerca de 280 µm são extraídos sem
   sobreposição e na resolução nativa do scanner. Na 5L, os patches que tocam placas de
   células são excluídos.
2. **Pré-anotação.** Uma U-Net++ (EfficientNet-B1), treinada na base pública de Jain et al.
   (2025), propõe os contornos. Filtros de área, citoplasma, circularidade e densidade óptica
   descartam detritos.
3. **Correção.** Os contornos são corrigidos à mão no QuPath. A U-Net++ é reajustada com as
   correções da 9L, em três levas, e a versão final pré-anota a 13NF e a 5L. Cada lâmina é
   encerrada com ao menos 2.000 núcleos corrigidos.
4. **Rotulação.** As classes são atribuídas por especialistas em lotes HTML que dispensam
   instalação, segundo os critérios do ensaio (Bolognesi et al., 2013). São oito classes:
   MN, BR, PN, CR, BN, CL, OA (normal ou outras alterações) e NA (não analisar). Cada núcleo
   tem a classe de uma avaliadora.
5. **Divisão por lâmina.** A configuração c1 treina em 9L + 13NF e testa na 5L, que é de
   outro scanner. A configuração c2 treina em 9L + 5L e testa na 13NF.
6. **Estágio A:** os modelos da PanNuke sem ajuste. **Estágio B:** ajuste fino. As métricas
   são agregadas sobre o conjunto: precisão, revocação, F1, SQ, PQ, AJI, contagem e
   classificação.
7. **Ferramenta**, com o modelo escolhido: o de maior F1 de detecção ou, em caso de empate
   (diferença menor que 0,02), o mais rápido.

| Lâmina | µm/pixel | Patches anotados | Núcleos |
|---|---|---|---|
| 9L | 0,136905 | 1.050 | 2.009 |
| 13NF | 0,136905 | 323 | 2.176 |
| 5L | 0,2505 | 183 | 2.580 |

## Ambientes

| Uso | Ambiente testado |
|---|---|
| Etapas 1 a 4 e ferramenta | Windows 11, Python 3.9, torch 1.13.1+cu116, GPU GTX 1650 (4 GB); pacotes em [`7_ferramenta/requirements.txt`](7_ferramenta/requirements.txt) e nos README de cada pasta |
| Estágios A e B (CellViT e NuLite) | Windows, GPU RTX 4070 Ti SUPER (16 GB); um ambiente para cada repositório: torch 2.11.0+cu128 no CellViT e 2.3.0+cu121 no NuLite ([`6_estagio_b_ajuste_fino/README.md`](6_estagio_b_ajuste_fino/README.md)) |

Os repositórios oficiais dos modelos não estão incluídos e precisam ser clonados à parte,
com os pesos da PanNuke indicados nos README deles:
- [CellViT](https://github.com/TIO-IKIM/CellViT), checkpoints `CellViT-SAM-H-x40.pth` e
  `CellViT-256-x40.pth`;
- [NuLite](https://github.com/CosmoIknosLab/NuLite) (commit `665188b`), checkpoint
  `NuLite-H-Weights.pth`.

A base pública usada no treino inicial do pré-anotador é a de Jain et al. (2025),
arXiv:2506.09661.

Dados, pesos e resultados ficam **fora** do repositório, numa pasta de trabalho própria. O
`.gitignore` bloqueia imagens, geojson, CSV, PDF, pesos e as pastas de dados e resultados.

## Referências

- BOLOGNESI, C. et al. The HUMNxl scoring criteria for different cell types and nuclear
  anomalies in the buccal micronucleus cytome assay: an update and expanded photogallery.
  *Mutation Research/Reviews in Mutation Research*, v. 753, n. 2, p. 100–113, 2013.
- JAIN, G. et al. A cytology dataset for early detection of oral squamous cell carcinoma.
  arXiv:2506.09661, 2025.
- HÖRST, F. et al. CellViT: Vision Transformers for precise cell segmentation and
  classification. *Medical Image Analysis*, 2024.
- TOMMASINO, C.; RUSSO, C.; RINALDI, A. M. NuLite: lightweight and fast model for nuclei
  instance segmentation and classification. *Biomedical Signal Processing and Control*, 2026.

## Licença

O código está sob a licença MIT (arquivo [`LICENSE`](LICENSE)). A licença vale só para o código:
as lâminas, as imagens e os rótulos não fazem parte do repositório.

## Como citar

LUCAS, V. S. S. W. *Segmentação, Contagem e Classificação de Núcleos Celulares de Imagens
de Citologia Oral Usando Aprendizado Profundo*. Projeto de Graduação (Engenharia de
Computação), Universidade Federal do Espírito Santo, Vitória, 2026.
