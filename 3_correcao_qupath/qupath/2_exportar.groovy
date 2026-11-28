/*
 * PASSO 2 — salva suas correcoes para fora do QuPath.
 *
 * Rode SO DEPOIS de terminar de corrigir, com:
 *   Run > Run for project
 *
 * Pode rodar quantas vezes quiser; ele sobrescreve. Rode ao final de cada
 * sessao de trabalho, para nao perder nada.
 */

import qupath.lib.objects.PathObjects

// >>> TROQUE PELA PASTA DA LAMINA ATUAL <<<
def DIR_SAI = "EDITE_AQUI"
if (DIR_SAI.contains("EDITE_AQUI")) {
    print "PARE: troque o caminho de DIR_SAI no topo do script antes de rodar"
    return
}


new File(DIR_SAI).mkdirs()
def nome = GeneralTools.stripExtension(getProjectEntry().getImageName())

// Nucleo desenhado a mao nasce como ANNOTATION; os importados sao DETECTION.
// O masklib decide o que e nucleo pelo campo objectType, entao sem esta
// conversao os nucleos que voce acrescentou iriam para a mascara errada e
// sumiriam do treino sem aviso nenhum.
def anns = getAnnotationObjects()
if (!anns.isEmpty()) {
    def novos = anns.collect { PathObjects.createDetectionObject(it.getROI(), it.getPathClass()) }
    removeObjects(anns, true)
    addObjects(novos)
    resolveHierarchy()
    print "${nome}: ${anns.size()} desenhados a mao convertidos para detection"
}

// Renumera TODOS em ordem de leitura (de cima para baixo, da esquerda para a
// direita). Depois de apagar uns e acrescentar outros a numeracao original fica
// cheia de buracos; aqui ela volta a ser nuc_1..nuc_N sem falhas.
def dets = new ArrayList<>(getDetectionObjects())
dets.sort { a, b ->
    def c = a.getROI().getCentroidY() <=> b.getROI().getCentroidY()
    c != 0 ? c : (a.getROI().getCentroidX() <=> b.getROI().getCentroidX())
}
dets.eachWithIndex { o, i -> o.setName("nuc_" + (i + 1)) }
fireHierarchyUpdate()

def objs = getAllObjects().findAll { !it.isRootObject() }
def saida = buildFilePath(DIR_SAI, nome + ".geojson")

// Imagem onde o anotador apagou TUDO nao pode ser pulada. Um campo cristalino
// limpo por inteiro e o exemplo mais puro de "isto nao e nucleo", e e
// exatamente o que o treino precisa para parar de marcar cristal. Grava-se uma
// FeatureCollection vazia, que e um arquivo valido e significa "revisado, zero
// nucleos" — diferente de "nao revisado", que e a ausencia do arquivo.
if (objs.isEmpty()) {
    new File(saida).text = '{"type":"FeatureCollection","features":[]}'
    print "${nome}: 0 nucleos (patch limpo) — exportado como negativo"
    return
}

exportObjectsToGeoJson(objs, saida, "FEATURE_COLLECTION")
print "${nome}: ${objs.size()} nucleos exportados"
