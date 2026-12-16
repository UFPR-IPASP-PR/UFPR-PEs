#!/usr/bin/env bash
set -u

# Sobe toda a infra do pipeline v2 no peixoto apos reboot. NAO inicia busca/download/verificacao.
# Uso: ./subir_infra.sh
# Pre-requisito manual (casaos): ~/vpn.sh rodando em tmux (ponte reversa porta 9060).
# Os containers gluetun do casaos sobem sozinhos com o docker.

PIPELINE_DIR="$HOME/pipelineV2"
BGUTIL_DIR="$HOME/bgutil-ytdlp-pot-provider"
CONDA_ENV="ufpr_pes"
PORTA_PONTE=9060
PORTA_BGUTIL=4416

ok()   { echo "[OK]   $1"; }
falha(){ echo "[ERRO] $1"; }
info() { echo "[....] $1"; }

tmux_garante() {
    local sessao="$1"; shift
    if tmux has-session -t "$sessao" 2>/dev/null; then
        ok "tmux '$sessao' ja rodando"
    else
        tmux new-session -d -s "$sessao" "$*"
        ok "tmux '$sessao' iniciado: $*"
    fi
}

echo "=== 1. Ponte reversa do casaos (porta $PORTA_PONTE) ==="
if nc -z 127.0.0.1 "$PORTA_PONTE" 2>/dev/null; then
    ok "porta $PORTA_PONTE aberta (vpn.sh do casaos ativo)"
else
    falha "porta $PORTA_PONTE fechada. Rode no casaos: tmux new -s vpn '~/vpn.sh'"
    echo "Abortando: sem a ponte nada funciona."
    exit 1
fi

echo ""
echo "=== 2. Tunel dos proxies (8001-8020) ==="
tmux_garante "tunnel" "$PIPELINE_DIR/tunnel_vpn.sh"
sleep 3

echo ""
echo "=== 3. Servidor bgutil POT (porta $PORTA_BGUTIL) ==="
if nc -z 127.0.0.1 "$PORTA_BGUTIL" 2>/dev/null; then
    ok "bgutil ja respondendo na porta $PORTA_BGUTIL"
else
    tmux_garante "bgutil" "cd $BGUTIL_DIR/server && deno run -A src/main.ts"
    info "aguardando bgutil subir..."
    for i in $(seq 1 15); do
        sleep 2
        if nc -z 127.0.0.1 "$PORTA_BGUTIL" 2>/dev/null; then
            ok "bgutil no ar"
            break
        fi
        if [ "$i" -eq 15 ]; then
            falha "bgutil nao subiu em 30s. Verifique: tmux attach -t bgutil"
        fi
    done
fi

echo ""
echo "=== 4. Saude dos proxies (gera proxies.conf) ==="
info "aguardando tuneis estabilizarem..."
sleep 5
cd "$PIPELINE_DIR" || { falha "diretorio $PIPELINE_DIR nao existe"; exit 1; }
if command -v conda >/dev/null 2>&1; then
    conda run -n "$CONDA_ENV" python infra/check_proxies.py
else
    source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null
    conda activate "$CONDA_ENV"
    python infra/check_proxies.py
fi

echo ""
echo "=== Resumo ==="
VIVOS=$(grep -c '|' infra/proxies.conf 2>/dev/null || echo 0)
echo "Proxies vivos em proxies.conf: $VIVOS"
tmux ls 2>/dev/null || true
echo ""
echo "Infra pronta. Pipeline NAO iniciado (rode manualmente quando quiser)."
