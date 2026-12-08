#!/usr/bin/env bash
# Takes screenshots of both interfaces with headless Chrome/Edge (both apps must be running).
cd "$(dirname "$0")/.."
OUT="$(pwd)/docs/screenshots"; mkdir -p "$OUT"
B="/c/Program Files/Google/Chrome/Application/chrome.exe"
[ -x "$B" ] || B="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
PROFILE="$(mktemp -d)"
shot () { # name url height
  "$B" --headless=new --disable-gpu --hide-scrollbars --user-data-dir="$PROFILE" --window-size=1400,$3 \
       --virtual-time-budget=25000 --screenshot="$(cygpath -w "$OUT/$1.png" 2>/dev/null || echo "$OUT/$1.png")" "$2" >/dev/null 2>&1
  echo "saved $1.png"
}
shot original_dashboard      "http://127.0.0.1:8050/"            900
shot enhanced_1_overview     "http://127.0.0.1:8051/?tab=overview" 1700
shot enhanced_2_paper        "http://127.0.0.1:8051/?tab=paper"    1900
shot enhanced_3_reproduced   "http://127.0.0.1:8051/?tab=repro"    2600
shot enhanced_4_compare      "http://127.0.0.1:8051/?tab=compare"  2200
shot enhanced_5_cv           "http://127.0.0.1:8051/?tab=cv"       2300
shot enhanced_6_live         "http://127.0.0.1:8051/?tab=live"     1300
rm -rf "$PROFILE"
