# rodar_tudo.ps1 - encadeia o Estagio B e o Estagio A sem precisar de alguem entre as etapas.
#
# Rode DEPOIS da secao 1 do README.md desta pasta (dados no lugar e ambientes conferidos).
# A preparacao dos dados (secao 2) e a conferencia da carga dos pesos (secao 3) o proprio
# script faz no comeco, se ainda nao tiverem sido feitas. Se a carga de um modelo falhar, ele
# segue so com o outro e registra. Enquanto roda, pede ao Windows para nao suspender (o mesmo
# pedido que um player de video faz; nao muda configuracao nenhuma). No fim, empacota as
# metricas e as previsoes em <Raiz>\resultados_empacotados\. Ordem (a do README):
#   c1: treino CellViT-SAM-H, treino NuLite-H, para cada modelo validacao -> escolha do modo
#       -> teste -> classificacao; estagio A na 5L; segmentacao (09) na 5L
#   c2: o mesmo, com teste na 13NF
#
# Pode rodar de novo a qualquer momento: cada etapa ja terminada e pulada ou retomada (o
# treino com --retomar, a inferencia do campo onde parou). Etapa que falha fica registrada e
# o script segue para a proxima que nao dependa dela. Log: C:\TCC\resultados\rodar_tudo.log
#
# Uso (numa janela propria, que continua aberta mesmo se a sessao remota cair):
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File',
#     '<repo>\6_estagio_b_ajuste_fino\rodar_tudo.ps1','-AmbCellViT','<nome>','-AmbNuLite','<nome>'
# Acompanhe pelo log (Get-Content <Raiz>\resultados\rodar_tudo.log -Wait).
# <Raiz> (padrao C:\TCC) tem dados\ e repos\ no layout do README; os resultados vao para
# <Raiz>\resultados\.
# Opcoes: -SoC1 (para depois da c1); -Simular (so mostra os comandos, nao roda nada);
#         -PyCellViT / -PyNuLite <caminho do python.exe> se o "conda run" nao funcionar;
#         -EpocasCellViT N / -EpocasNuLite N: teto de epocas (padrao: o da config, 20), para
#         quando a projecao da primeira epoca passar do orcamento (secao 4 do roteiro).
# Uma rodada por vez: o script grava o PID em C:\TCC\resultados\rodar_tudo.pid e recusa
# comecar se outro rodar_tudo ainda estiver vivo. Para interromper tudo (inclusive o python
# filho): taskkill /PID <pid do arquivo> /T /F

param(
    [Parameter(Mandatory = $true)][string]$AmbCellViT,
    [Parameter(Mandatory = $true)][string]$AmbNuLite,
    [string]$Raiz = "C:\TCC",
    [string]$PyCellViT = "",      # opcional: caminho do python.exe do ambiente (se o "conda run" falhar)
    [string]$PyNuLite = "",
    [int]$EpocasCellViT = 0,      # 0 = o da config (20)
    [int]$EpocasNuLite = 0,
    [switch]$SoC1,
    [switch]$Simular
)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }   # le a saida do python como UTF-8
$Treino = $PSScriptRoot                                                    # esta pasta
$Scripts = Join-Path (Split-Path $PSScriptRoot -Parent) "5_estagio_a_zero_shot"   # 09_avaliar_segmentacao.py
$D = Join-Path $Raiz "dados\treino_pannuke"
$R = Join-Path $Raiz "resultados\treino"
$A = Join-Path $Raiz "resultados\estagio_a"
$Log = Join-Path $Raiz "resultados\rodar_tudo.log"
New-Item -ItemType Directory -Force (Join-Path $Raiz "resultados") | Out-Null
$falhas = New-Object System.Collections.ArrayList

function Registrar([string]$texto) {
    $linha = "{0}  {1}" -f (Get-Date -Format "dd/MM/yyyy HH:mm:ss"), $texto
    Write-Host $linha
    Add-Content -Path $Log -Value $linha -Encoding UTF8
}

function Python-Do([string]$ambiente) {
    # caminho do python.exe do ambiente conda (evita depender do "conda activate" no script)
    $saida = & conda run -n $ambiente python -c "import sys; print(sys.executable)" 2>$null
    $py = ($saida | Select-Object -Last 1)
    if (-not $py -or -not (Test-Path $py)) {
        Registrar "PARE: nao achei o python do ambiente '$ambiente' (confira o nome com 'conda env list')"
        exit 1
    }
    return $py.Trim()
}

function Etapa([string]$nome, [string]$py, [string[]]$argumentos) {
    Registrar "INICIO  $nome"
    Registrar ("        " + $py + " " + ($argumentos -join " "))
    if ($Simular) { Registrar "FIM     $nome (simulado)"; return $true }
    $inicio = Get-Date
    $script:ultimaSaida = New-Object System.Collections.ArrayList
    # linha a linha em UTF-8 (o Tee-Object do PowerShell 5.1 grava UTF-16 no meio do log)
    & $py @argumentos 2>&1 | ForEach-Object {
        $l = "$_"
        Write-Host $l
        Add-Content -Path $Log -Value $l -Encoding UTF8
        [void]$script:ultimaSaida.Add($l)
    }
    $codigo = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $inicio).TotalMinutes, 1)
    if ($codigo -eq 0) { Registrar "FIM     $nome (ok, $min min)"; return $true }
    Registrar "FALHOU  $nome (codigo $codigo, $min min)"
    [void]$falhas.Add($nome)
    return $false
}

function Inferir([string]$nome, [string]$py, [string[]]$argumentos) {
    # inferencia; se faltar memoria na GPU, tenta uma vez com um tile de 1024 por vez
    # (mesmo resultado; retoma do campo onde parou)
    $ok = Etapa $nome $py $argumentos
    if (-not $ok -and -not $Simular -and ($script:ultimaSaida -match "out of memory|CUBLAS_STATUS_ALLOC_FAILED")) {
        Registrar "        GPU sem memoria: de novo, uma vez, com --tiles-por-lote 1"
        $ok = Etapa "$nome (1 tile por vez)" $py ($argumentos + @("--tiles-por-lote", "1"))
        if ($ok) { $falhas.Remove($nome) }
    }
    return $ok
}

function Treino-Concluido([string]$execucao) {
    # so avalia treino terminado (meta.json com concluido=true), nunca um model_best parcial
    $mj = Join-Path $execucao "meta.json"
    if (-not (Test-Path $mj)) { return $false }
    try { return [bool]((Get-Content $mj -Raw -Encoding UTF8 | ConvertFrom-Json).concluido) } catch { return $false }
}

$PY_CV = if ($PyCellViT) { $PyCellViT } elseif ($Simular) { "<python do $AmbCellViT>" } else { Python-Do $AmbCellViT }
$PY_NL = if ($PyNuLite) { $PyNuLite } elseif ($Simular) { "<python do $AmbNuLite>" } else { Python-Do $AmbNuLite }
$modelos = @(
    @{ nome = "cellvit_sam_h"; familia = "cellvit"; py = $PY_CV; repo = "$Raiz\repos\CellViT"; pesos = "$Raiz\pesos\CellViT-SAM-H-x40.pth"; epocas = $EpocasCellViT },
    @{ nome = "nulite_h";      familia = "nulite";  py = $PY_NL; repo = "$Raiz\repos\NuLite";  pesos = "$Raiz\pesos\NuLite-H-Weights.pth"; epocas = $EpocasNuLite }
)
$configs = @(@{ c = "c1"; teste = "5L" }, @{ c = "c2"; teste = "13NF" })
if ($SoC1) { $configs = @($configs[0]) }

$PidArq = Join-Path $Raiz "resultados\rodar_tudo.pid"
function Sair([int]$codigo) {
    # sai do script tirando o PID (so se for o deste processo), para a proxima rodada nao recusar
    if (-not $Simular) {
        $dono = Get-Content $PidArq -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($dono -eq "$PID") { Remove-Item $PidArq -ErrorAction SilentlyContinue }
    }
    exit $codigo
}
if (-not $Simular) {
    if (Test-Path $PidArq) {
        $outro = (Get-Content $PidArq -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($outro -and [int]$outro -ne $PID) {
            $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$outro)" -ErrorAction SilentlyContinue
            if ($proc -and $proc.CommandLine -match "rodar_tudo") {
                Registrar "PARE: ja tem um rodar_tudo.ps1 rodando (PID $outro). Um de cada vez."
                exit 1
            }
        }
    }
    Set-Content -Path $PidArq -Value $PID -Encoding ASCII
}

Set-Location $Treino
Registrar "===== rodar_tudo.ps1: inicio (ambientes $AmbCellViT / $AmbNuLite) ====="

# ---- manter o computador acordado enquanto o script roda (sem mudar configuracao)
if (-not $Simular) {
    Add-Type -Namespace TccEnergia -Name Estado -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    [void][TccEnergia.Estado]::SetThreadExecutionState([uint32]"0x80000001")   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    Registrar "        Windows avisado para nao suspender enquanto o script roda"
}

# ---- fase 0: preparar os dados e conferir a carga dos pesos (so o que ainda nao foi feito)
foreach ($cfg in $configs) {
    if ($Simular -or -not (Test-Path (Join-Path (Join-Path $D $cfg.c) "resumo.txt"))) {
        $ok = Etapa "preparar dados $($cfg.c)" $PY_CV @("preparar_dados.py", "--config", $cfg.c,
            "--dados", "$Raiz\dados", "--saida", $D)
        if (-not $ok) { Registrar "PARE: a preparacao da $($cfg.c) falhou (veja o log acima)"; Sair 1 }
    }
}
$validos = @()
foreach ($m in $modelos) {
    $marca = Join-Path $R "carga_ok_$($m.nome).txt"
    if (-not $Simular -and (Test-Path $marca)) { $validos += $m; continue }
    New-Item -ItemType Directory -Force $R | Out-Null
    $ok = Etapa "conferir carga $($m.nome)" $m.py @("verificar_carga.py", "--modelo", $m.nome,
        "--repo", $m.repo, "--pesos", $m.pesos)
    if ($ok) {
        if (-not $Simular) { Set-Content -Path $marca -Value (Get-Date -Format s) -Encoding UTF8 }
        $validos += $m
    } else {
        Registrar "AVISO   $($m.nome) fica de fora desta rodada: a carga dos pesos falhou"
    }
}
if ($validos.Count -eq 0) { Registrar "PARE: nenhum modelo carregou; nada para treinar"; Sair 1 }
$modelos = $validos

foreach ($cfg in $configs) {
    $c = $cfg.c; $lam = $cfg.teste; $dados = Join-Path $D $c
    if (-not $Simular -and -not (Test-Path (Join-Path $dados "resumo.txt"))) {
        Registrar "PARE: $dados nao esta preparado (secao 2 do roteiro: preparar_dados.py --config $c)"
        Sair 1
    }

    # ---- treinos
    foreach ($m in $modelos) {
        $argsTreino = @("treinar.py", "--modelo", $m.nome, "--repo", $m.repo,
            "--pesos", $m.pesos, "--dados", $dados, "--saida", $R, "--retomar")
        if ($m.epocas -gt 0) { $argsTreino += @("--epocas", "$($m.epocas)") }
        $ok = Etapa "$c treino $($m.nome)" $m.py $argsTreino
        if (-not $ok -and -not $Simular) {
            # "PARE: GPU sem memoria ... Rode o mesmo comando com --retomar --lote X --acumulacao Y"
            $sug = $script:ultimaSaida | Select-String -Pattern "--lote (\d+) --acumulacao (\d+)" | Select-Object -Last 1
            if ($sug) {
                $lt = $sug.Matches[0].Groups[1].Value; $ac = $sug.Matches[0].Groups[2].Value
                Registrar "        GPU sem memoria: de novo, uma vez, com --lote $lt --acumulacao $ac (mesmo lote efetivo)"
                if (Etapa "$c treino $($m.nome) (lote $lt x $ac)" $m.py ($argsTreino + @("--lote", $lt, "--acumulacao", $ac))) {
                    $falhas.Remove("$c treino $($m.nome)")
                }
            }
        }
    }

    # ---- validacao -> modo -> teste -> classificacao, por modelo
    foreach ($m in $modelos) {
        $E = Join-Path $R "$($c)_$($m.nome)"
        if (-not $Simular -and -not ((Treino-Concluido $E) -and (Test-Path (Join-Path $E "checkpoints\model_best.pth")))) {
            Registrar "PULO    $c avaliacao $($m.nome): o treino nao terminou (meta.json sem concluido=true)"
            continue
        }
        $ok = Inferir "$c $($m.nome) inferencia validacao" $m.py @("inferir_teste.py", "--execucao", $E,
            "--repo", $m.repo, "--dados", $dados, "--conjunto", "val")
        if ($ok) {
            $ok = Etapa "$c $($m.nome) escolha do modo (validacao)" $m.py @("avaliar_classificacao.py",
                "--pred", "$E\inferencia_val\geojson", "--dados", $dados, "--conjunto", "val",
                "--out", "$E\avaliacao_val", "--escolher-modo", "--meta", "$E\meta.json")
        }
        if (-not $ok) { Registrar "PULO    $c $($m.nome) teste: o modo precisa ser escolhido na validacao antes"; continue }
        $ok = Inferir "$c $($m.nome) inferencia teste ($lam)" $m.py @("inferir_teste.py", "--execucao", $E,
            "--repo", $m.repo, "--dados", $dados, "--conjunto", "teste")
        if ($ok) {
            [void](Etapa "$c $($m.nome) classificacao teste ($lam)" $m.py @("avaliar_classificacao.py",
                "--pred", "$E\inferencia_teste\geojson", "--dados", $dados, "--conjunto", "teste",
                "--out", "$E\avaliacao_teste", "--meta", "$E\meta.json"))
        }
    }

    # ---- estagio A (zero-shot) na lamina de teste
    foreach ($m in $modelos) {
        [void](Inferir "estagio A $($m.nome) $lam" $m.py @("inferir_teste.py", "--zero-shot", "--familia", $m.familia,
            "--pesos", $m.pesos, "--repo", $m.repo, "--dados", $dados, "--conjunto", "teste",
            "--out", "$A\$($m.nome)_$lam"))
    }

    # ---- segmentacao (09) com todas as previsoes que existirem para a lamina de teste
    $preds = @()
    $rotulos = @{ "cellvit_sam_h" = "CellViT"; "nulite_h" = "NuLite" }
    foreach ($m in $modelos) {
        $ft = "$R\$($c)_$($m.nome)\inferencia_teste\geojson"
        $zs = "$A\$($m.nome)_$lam\geojson"
        if ($Simular -or (Test-Path $ft)) { $preds += @("--pred", "$($rotulos[$m.nome])_ft=$ft") }
        if ($Simular -or (Test-Path $zs)) { $preds += @("--pred", "$($rotulos[$m.nome])_zs=$zs") }
    }
    if ($preds.Count -gt 0) {
        [void](Etapa "segmentacao (09) na $lam" $PY_CV (@("$Scripts\09_avaliar_segmentacao.py",
            "--gt", "$Raiz\dados\patches_$lam", "--lista", "$dados\teste\lista.txt") + $preds +
            @("--out", "$Raiz\resultados\avaliacao_$lam")))
    } else {
        Registrar "PULO    segmentacao (09) na ${lam}: nenhuma previsao"
    }
}

# ---- empacotar os resultados: metricas e registros (sem geojson, png ou checkpoint) e,
# separado, as previsoes (geojson). Os checkpoints ficam onde estao.
if (-not $Simular) {
    $carimbo = Get-Date -Format "yyyyMMdd_HHmm"
    $saidaNb = Join-Path $Raiz "resultados_empacotados"
    $palco = Join-Path $env:TEMP "tcc_pacote_$carimbo"
    New-Item -ItemType Directory -Force $saidaNb, "$palco\metricas", "$palco\previsoes" | Out-Null
    $origens = @($R, $A, "$Raiz\resultados\avaliacao_5L", "$Raiz\resultados\avaliacao_13NF")
    foreach ($o in $origens) {
        if (-not (Test-Path $o)) { continue }
        $base = Split-Path $o -Leaf
        Get-ChildItem $o -Recurse -File | Where-Object { $_.FullName -notmatch "\\checkpoints\\" } | ForEach-Object {
            $rel = $_.FullName.Substring($o.Length).TrimStart("\")
            $ext = $_.Extension.ToLower()
            if ($ext -in @(".pth", ".pt", ".png", ".jpg", ".jpeg", ".npy")) { return }
            $seg1 = ($rel -split "\\")[0]
            $destino = if ($ext -eq ".geojson") { "$palco\previsoes\$base-$seg1\$rel" } else { "$palco\metricas\$base\$rel" }
            New-Item -ItemType Directory -Force (Split-Path $destino) | Out-Null
            Copy-Item $_.FullName $destino
        }
    }
    foreach ($c in @("c1", "c2")) {
        foreach ($f in @("resumo.txt", "contagens.json", "divisao.json", "dataset_config.yaml", "teste\conjunto.json", "val\conjunto.json")) {
            $src = Join-Path (Join-Path $D $c) $f
            if (Test-Path $src) {
                $destino = "$palco\metricas\dados_$c\$f"
                New-Item -ItemType Directory -Force (Split-Path $destino) | Out-Null
                Copy-Item $src $destino
            }
        }
    }
    Copy-Item $Log "$palco\metricas\rodar_tudo.log"
    $zipM = Join-Path $saidaNb "resultados_metricas_$carimbo.zip"
    Compress-Archive -Path "$palco\metricas\*" -DestinationPath $zipM -Force
    Get-ChildItem "$palco\previsoes" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
        $zipP = Join-Path $saidaNb ("resultados_previsoes_{0}_{1}.zip" -f $carimbo, $_.Name)
        Compress-Archive -Path $_.FullName -DestinationPath $zipP -Force
    }
    Remove-Item $palco -Recurse -Force
    Registrar "        pacotes em $saidaNb"
    Get-ChildItem $saidaNb -Filter "*_$carimbo*.zip" | ForEach-Object {
        Registrar ("          {0}  {1:N1} MB" -f $_.Name, ($_.Length / 1MB))
    }
    [void][TccEnergia.Estado]::SetThreadExecutionState([uint32]"0x80000000")   # devolve o normal
}

if ($falhas.Count -eq 0) { Registrar "===== rodar_tudo.ps1: fim, sem falhas =====" }
else { Registrar ("===== rodar_tudo.ps1: fim, com falhas: " + ($falhas -join "; ") + " =====") }
Sair 0
