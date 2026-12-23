# AGENTS.md — Colab CLI (direct connection)

Läs den här filen först. Kör Google Colab CLI direkt utan att starta, stoppa eller byta VPN. VPN-anslutning har avbrutit agentkörningar; försök inte lösa Colab-allokering genom att ändra nätverksanslutningen.

**Mål: L4. T4 är acceptabel fallback. Jaga inte A100/H100/G4 just nu** (Pro+/Ultra + kapacitet; A100 har redan failat upprepade gånger).

## Miljö (redan installerat)

- Arch Linux. Aktiv `colab` är **0.8.1**, installerad som uv-tool: `~/.local/bin/colab` → `~/.local/share/uv/tools/google-colab-cli/bin/colab`. State i `~/.config/colab-cli/`.
  - **Använd alltid `colab` från `$PATH`.** Systemets `/usr/bin/colab` är en gammal 0.8.0-installation — kör den inte och patcha den inte.
- Konto: `sixten.gedda@gmail.com` — bekräfta med `colab whoami`.

## Timeout-regler (viktigaste delen)

Använd **aldrig** CLI:ens default 30-sekunders "no message from the kernel" som bevis på allokeringsfel — det är *exec*-tystnad, inte allokering.

| Situation | Timeout |
|---|---|
| `colab new` (allokering) | `COLAB_CLI_REQUEST_TIMEOUT=15`, `COLAB_CLI_ASSIGN_RETRIES=0`, `timeout 25s` |
| `colab exec` (träning/lång körning) | `--timeout 0` |
| Korta probe-kommandon på VM:n | 10–15 s |
| Efter 25 s på `new` | betrakta som fail, kontrollera sessioner och prova T4 |

Tolka svaret direkt:

| Output | Betydelse | Åtgärd |
|---|---|---|
| `Session READY` | Klart | Använd sessionen |
| `Service Unavailable` / `503` | Kapacitet i Colab | Rapportera utfallet eller prova T4; ändra inte nätverksanslutningen |
| `Read timed out` / hänger | Allokeringen misslyckades eller tog för lång tid | Kontrollera sessionlistan; ändra inte nätverksanslutningen |
| `Allocation refused (precondition failed)` / `412` | Nästan alltid en aktiv session | `colab sessions`, stoppa den |
| `TooManyAssignmentsError` | Samma som 412 | Stoppa aktiv session |

## Om POST-body-fixen (redan löst)

Den aktiva 0.8.1-bygget **innehåller redan** fixen som skickar `data=b"{}"` på body-lösa POST:er (`client.py` rad ~306). Använd därför vanliga `colab new` — ingen wrapper behövs.

Den gamla wrappern i `/tmp/opencode/` kördes med systemets `/usr/bin/python3` och patchade i själva verket en **annan, äldre 0.8.0-installation**. Den är därför inte med i det här projektet. Kontrollera alltid med:

```bash
command -v colab        # ska vara ~/.local/bin/colab
colab version           # 0.8.1
```

`X-Colab-Client-Agent` spelar ingen roll (testat: `colab-web` gav samma resultat).

## Bara en aktiv session per konto

En pågående browser-session ger `412` för CLI:n. Innan allokering:

```bash
colab sessions
colab stop -s <namn>      # eller avsluta/ta bort runtime i browsern
```

Efter stopp kan en orphan CPU-session dyka upp (`[?] m-s-...`) — stoppa den också. CLI:n **kan inte adoptera** en browser-session (0.8.1 har inget adopt-kommando; `colab url -s` går bara CLI → browser). Om L4 redan finns i browsern: kör experimentet i notebook-celler där.

## Standardflöde — direktanslutning

```bash
cd ~/projects/colab
bash scripts/colab-l4-cli.sh
```

Skriptet provar L4 en gång över den befintliga anslutningen och provar T4 om L4 inte kan allokeras. Det ska aldrig starta eller ändra VPN.

Manuellt:

```bash
colab sessions
```

## Efter allokering

```bash
colab status -s l4-NL
colab install -s l4-NL trl
colab exec -s l4-NL --timeout 0 -f experiments/grpo_train.py
colab exec -s l4-NL 'import torch; print(torch.cuda.get_device_name(0))'
colab usage        # L4 ~1,6 CU/h, T4 ~1,2, A100 ~5,3
colab stop -s l4-NL        # alltid när du är klar
```

Långa träningar **måste** köras med `--timeout 0`, annars dör jobbet på 30-sekundersgränsen. Saldo ligger runt 83 CU — håll koll med `colab usage`.

## Experimentet i korthet

`experiments/grpo_train.py`: Qwen2.5-0.5B-Instruct + GRPO med verifierbar reward — `<code>`/`<done>`-format, körbar Python-kod, rätt Fibonacci-tal. Baseline: **0 % korrekt avslut, 100 % loop**. För L4 är skriptet redan anpassat: 16 generationer, 512 tokens, 100 steg, checkpoint var 10:e steg.

Reward-funktionerna är vanlig Python (`exec`), vilket är varför TPU:er inte passar här. Byt reward mot en JSON-schema-validator om du vill forska om små, specialiserade tool-call-agenter.

## Säkerhet

- Lämna aldrig OAuth-token eller lösenord i filer, loggar eller chat.
- Ändra inte VPN- eller nätverksinställningar under agentkörning.
- Avsluta alltid Colab-sessionen när jobbet är klart — CU:er bränns även när inget körs.
