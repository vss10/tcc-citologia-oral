/*
 * PASSO 1 — carrega as marcacoes automaticas em TODAS as imagens do projeto.
 *
 * Como rodar:
 *   QuPath > Automate > Script editor > File > Open > este arquivo
 *   depois: Run > Run for project   (NAO e o "Run" simples)
 *
 * Roda uma vez so, no comeco. Se rodar de novo, APAGA suas correcoes e
 * recarrega o automatico do zero.
 */

import com.google.gson.reflect.TypeToken
import qupath.lib.io.GsonTools
import qupath.lib.objects.PathObject

// >>> TROQUE PELA PASTA DA LAMINA ATUAL <<<
def DIR_ENTRA = "EDITE_AQUI/geojson"
if (DIR_ENTRA.contains("EDITE_AQUI")) {
    print "PARE: troque o caminho de DIR_ENTRA no topo do script antes de rodar"
    return
}



def nome = GeneralTools.stripExtension(getProjectEntry().getImageName())
def f = new File(buildFilePath(DIR_ENTRA, nome + ".geojson"))
if (!f.exists()) {
    print "sem geojson para ${nome} — pulando"
    return
}

clearAllObjects()

def gson = GsonTools.getInstance(true)
def tipo = new TypeToken<List<PathObject>>(){}.getType()
def objs = f.withReader { gson.fromJson(it, tipo) }

addObjects(objs)
resolveHierarchy()
fireHierarchyUpdate()
print "${nome}: ${objs.size()} nucleos carregados"
