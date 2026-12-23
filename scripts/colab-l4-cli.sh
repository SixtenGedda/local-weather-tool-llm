#!/bin/bash
# Prova L4 och därefter T4 över befintlig nätverksanslutning. Rör aldrig VPN.
set -u

export COLAB_CLI_REQUEST_TIMEOUT=15
export COLAB_CLI_ASSIGN_RETRIES=0

for gpu in L4 T4; do
  name="${gpu,,}-direct"
  printf '\n=== %s %s ===\n' "$gpu" "$(date -u +%H:%M:%S)"
  out=$(timeout 25s colab new -s "$name" --gpu "$gpu" 2>&1) || true
  echo "$out" | grep -E 'Session READY|Service Unavailable|timed out|Allocation refused|Precondition' | head -3 || true
  if echo "$out" | grep -q 'Session READY'; then
    echo "LYCKADES: $gpu via befintlig anslutning"
    colab sessions
    exit 0
  fi
  colab sessions >/dev/null 2>&1 || true
done

echo "Klart: ingen L4 eller T4 kunde allokeras via befintlig anslutning"
