/*
 * Selecionar / apagar em lote na imagem ATUAL.
 *
 * Ctrl+R (Run simples, com a imagem aberta). Descomente a linha que quiser.
 */

// --- selecionar os nucleos importados (detections) ---
selectDetections()

// --- selecionar tudo, inclusive o que voce desenhou a mao ---
// selectObjects(getAllObjects().findAll { !it.isRootObject() })

// --- selecionar so o que voce desenhou a mao (annotations) ---
// selectAnnotations()

// --- APAGAR TUDO desta imagem, para redesenhar do zero ---
// clearAllObjects()

print "selecionados: " + getSelectedObjects().size()
