#!/bin/bash
# Byt Windscribe-exit via CLI. Användning: bash ws-location.sh NL
# Landkoder: NL, CH, NO, RO, DE, FR, US, CA, GB, HK. "best" = snabbaste servern.
set -u
loc="${1:-best}"

# Ett nystartat Windscribe-service återställer sessionen i ca 10 s ("Logging in").
for i in $(seq 1 30); do
  if windscribe-cli status 2>/dev/null | grep -q '^Login:.*Logged in'; then break; fi
  sleep 1
done

windscribe-cli disconnect >/dev/null 2>&1 || true
windscribe-cli connect "$loc" || exit 1

printf 'status: '
windscribe-cli status 2>/dev/null | grep -iE 'connection|city|country' | head -3 | tr '\n' ' '
printf '\negress: '
curl -s --max-time 10 https://ipinfo.io 2>/dev/null | grep -oE '"(ip|country)": *"[^"]+"' | tr '\n' ' '
echo
