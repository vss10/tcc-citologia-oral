#!/usr/bin/env bash
# inferencia_continua.sh — roda a pre-anotacao EM PARALELO com a extracao.
#
# A extracao usa CPU e disco; a inferencia usa GPU. Rodando juntas, o tempo
# total e o da etapa mais lenta, nao a soma das duas.
#
# A cada rodada pega os patches novos que ja estao ESTAVEIS (sem mudar ha 30 s)
# — ler um PNG ainda sendo gravado daria imagem truncada. Quando a extracao
# termina, processa o que sobrou e encerra sozinho.
#
# Uso: inferencia_continua.sh <dir_patches> <dir_saida> <log_da_extracao> <modelo> [permitidos.txt]
#
# permitidos.txt (opcional): um "<nome>.png" por linha; so esses sao pre-anotados.
# Em lamina grande com fundo sujo, pre-anotar so os patches com mais sinal
# nuclear na miniatura poupa horas: na 27L os 40% do topo tinham todos os
# patches com 4+ nucleos e 97% dos com 2+, que sao os que a selecao escolhe.

set -u
PATCHES="$1"; SAIDA="$2"; LOG_EXT="$3"; MODELO="$4"; PERMITIDOS="${5:-}"
PY=${PY:-python}
SCRIPT=${SCRIPT:-$(dirname "$0")/02b_preanotar_unet.py}
LISTA="$SAIDA/_lote.txt"
mkdir -p "$SAIDA/geojson"

rodada=0
while true; do
    terminou=0
    grep -q "Finished" "$LOG_EXT" 2>/dev/null && terminou=1

    agora=$(date +%s)
    : > "$LISTA"
    for f in "$PATCHES"/*.png; do
        [ -e "$f" ] || continue
        nome=$(basename "$f" .png)
        [ -e "$SAIDA/geojson/$nome.geojson" ] && continue
        # depois que a extracao terminou, todo arquivo esta completo
        if [ $terminou -eq 0 ]; then
            idade=$(( agora - $(stat -c %Y "$f") ))
            [ $idade -lt 30 ] && continue
        fi
        echo "$nome.png" >> "$LISTA"
    done
    if [ -n "$PERMITIDOS" ]; then
        grep -Fxf "$PERMITIDOS" "$LISTA" > "$LISTA.tmp"; mv "$LISTA.tmp" "$LISTA"
    fi

    novos=$(wc -l < "$LISTA")
    feitos=$(ls "$SAIDA/geojson" 2>/dev/null | wc -l)
    if [ "$novos" -gt 0 ]; then
        rodada=$((rodada + 1))
        echo "[$(date +%H:%M)] rodada $rodada: $novos patches novos (ja feitos: $feitos)"
        "$PY" -u "$SCRIPT" --patches "$PATCHES" --lista "$LISTA" --out "$SAIDA" \
            --modelo "$MODELO" --mpp 0.136905 --escala 1.0 \
            --min-nuc-px 670 --circ-min 0.70 --od-min 0.40 > "$SAIDA/_ultima_rodada.log" 2>&1
    elif [ $terminou -eq 1 ]; then
        break
    else
        sleep 60
    fi
done

total=$(ls "$SAIDA/geojson" | wc -l)
echo "[$(date +%H:%M)] FIM: extracao concluida e $total patches pre-anotados"
"$PY" - "$SAIDA/geojson" << 'EOF'
import json, sys
from pathlib import Path
c = [len(json.load(open(f, encoding="utf-8"))) for f in Path(sys.argv[1]).glob("*.geojson")]
print(f"  {len(c)} patches, {sum(c)} objetos previstos, {sum(1 for v in c if v > 0)} com algum objeto")
EOF
