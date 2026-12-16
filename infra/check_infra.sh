#!/bin/bash
cd ~/pipelineV2
mkdir -p /tmp/diag && rm -f /tmp/diag/*.log

PC_CONF=$(ls -t ~/.proxychains/*.conf ~/pipelineV2/**/*.conf 2>/dev/null | head -1)
echo "conf usado: $PC_CONF"

BASE=(yt-dlp --no-playlist --no-progress
  -f "bv*[height<=720]+ba/b[height<=720]/b"
  --merge-output-format mp4
  --extractor-args "youtubepot-bgutilhttp:base_url=http://127.0.0.1:4416")

LONGO="9BPwRL2gOjw"
CURTO="Qp7sYb0jHeA"

for VID in $LONGO $CURTO; do
  echo "=== $VID DIRETO ==="
  "${BASE[@]}" --download-sections "*300-330" \
    -o /tmp/diag/${VID}_direto.mp4 \
    "https://www.youtube.com/watch?v=$VID" \
    > /tmp/diag/${VID}_direto.log 2>&1
  echo "rc=$?"; tail -8 /tmp/diag/${VID}_direto.log

  echo "=== $VID VIA VPN ==="
  proxychains4 -f "$PC_CONF" "${BASE[@]}" --download-sections "*300-330" \
    -o /tmp/diag/${VID}_vpn.mp4 \
    "https://www.youtube.com/watch?v=$VID" \
    > /tmp/diag/${VID}_vpn.log 2>&1
  echo "rc=$?"; tail -8 /tmp/diag/${VID}_vpn.log
done

echo "=== saude dos containers ==="
docker ps --filter "name=vpn-" --format "{{.Names}}\t{{.Status}}" | head -25
curl -s --max-time 5 http://127.0.0.1:4416/ping

echo "=== IP de saida por proxy (amostra) ==="
for P in 8010 8018; do
  echo -n "porta $P -> "
  curl -s --max-time 8 -x http://127.0.0.1:$P https://api.ipify.org || echo "SEM RESPOSTA"
  echo
done

ls -la /tmp/diag/*.mp4 2>/dev/null
