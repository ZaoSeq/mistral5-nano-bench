#!/usr/bin/env bash
set -u
S=${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}
M=${GGUF_DIR:-$HOME/models}/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
D=${GGUF_DIR:-$HOME/models}/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
mkdir -p ~/t/results && cd "$(dirname "$0")"
serve() {
  $S -m $M -ngl 999 -fa on -c 262144 -np 8 --jinja --host 127.0.0.1 --port 8080 "$@" > ~/t/serve-$TAG.log 2>&1 &
  SPID=$!
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 5; kill -0 $SPID || { echo SERVE_FAILED; tail -40 ~/t/serve-$TAG.log; exit 1; }; done
  export MODEL=$(curl -s http://127.0.0.1:8080/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  echo "serving $TAG $MODEL"
}
stop() { kill $SPID; wait $SPID 2>/dev/null; sleep 5; }
{ $S --version 2>&1 | tail -2; sha256sum $M $D; } > ~/t/env-llama.txt 2>&1
MTP="-md $D --spec-type draft-mtp"
TAG=llama-mtp; serve $MTP --reasoning-budget 512
curl -s http://127.0.0.1:8080/props > ~/t/props-llama.json
EFFORT=low python3 bench.py llama-mtp
stop
TAG=llama-nomtp; serve --reasoning-budget 512
EFFORT=low python3 bench.py llama-nomtp
stop
TAG=llama-quality; serve $MTP --reasoning-budget 3072
REPEAT=2 PARALLEL=8 python3 lang_test.py llama-mtbench mtbench-tw-turn1.json
python3 tmmlu_test.py llama-tmmlu tmmluplus-670.json
stop
TAG=llama-code; serve $MTP --reasoning-budget 6144
python3 humaneval_test.py llama-humaneval humanevalplus-163.json
stop
echo ALL_DONE
