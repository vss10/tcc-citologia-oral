/*
 * Mostra quanto ja foi revisado e QUAL E A PROXIMA imagem a abrir.
 *
 * Baseia-se na pasta de saida: como voce exporta SO as imagens que corrigiu,
 * quem tem arquivo la ja foi revisado. Nao depende de marcar nada.
 *
 * Como usar: Script editor > Ctrl+R (Run simples). Nao precisa de imagem aberta.
 */

// >>> TROQUE PELA PASTA DA LAMINA ATUAL <<<
def DIR_SAI = "EDITE_AQUI"
if (DIR_SAI.contains("EDITE_AQUI")) {
    print "PARE: troque o caminho de DIR_SAI no topo do script antes de rodar"
    return
}


def feitos = [] as Set
def pasta = new File(DIR_SAI)
if (pasta.exists()) {
    pasta.listFiles().each { f ->
        if (f.getName().endsWith(".geojson"))
            feitos << f.getName().replaceFirst(/\.geojson$/, "")
    }
}

def faltam = []
for (entry in getProject().getImageList()) {
    def nome = GeneralTools.stripExtension(entry.getImageName())
    if (!feitos.contains(nome)) faltam << nome
}

def tot = getProject().getImageList().size()
def n = tot - faltam.size()
def pct = tot > 0 ? (100.0 * n / tot) : 0

print "=".multiply(52)
print "REVISADAS: ${n} de ${tot}   (${String.format('%.1f', pct)}%)"
print "FALTAM:    ${faltam.size()}"
if (!faltam.isEmpty()) {
    print ""
    print "PROXIMA A ABRIR:  ${faltam[0]}"
    if (faltam.size() > 1)
        print "na sequencia:     " + faltam.take(6).drop(1).join(", ")
} else {
    print ""
    print "Tudo revisado."
}
print "=".multiply(52)
