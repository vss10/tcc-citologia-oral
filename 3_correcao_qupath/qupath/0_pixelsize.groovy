/*
 * PASSO 0 — define o tamanho do pixel em TODAS as imagens do projeto.
 *
 * Rode com: Run > Run for project  (marque todas as imagens)
 * Faca isto ANTES do 1_importar.groovy.
 *
 * 0.136905 um/px e a resolucao nativa do scanner das primeiras laminas (9L, 13NF). A 5L veio
 * de outro scanner (0.2505): o 04b_montar_anotacao.py --mpp troca o valor na copia da lamina.
 * Sem isto o QuPath assume pixel = 1 unidade e as medidas nao saem em micrometros.
 */

setPixelSizeMicrons(0.136905, 0.136905)
print GeneralTools.stripExtension(getProjectEntry().getImageName()) + ": pixel = 0.136905 um"
