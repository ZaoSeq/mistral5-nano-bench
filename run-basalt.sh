#!/usr/bin/env bash
set -u
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$PATH
B=${BASALT:-$HOME/basalt/bin/basalt}
PACK=${PACK:-$HOME/models/Mistral-5-Nano-Preview-MXFP4.basalt}
mkdir -p ~/t/results && cd "$(dirname "$0")"
serve() {
  $B serve $PACK --port 8080 --max-context 32768 --max-running 8 "$@" > ~/t/serve-$TAG.log 2>&1 &
  SPID=$!
  until curl -sf http://127.0.0.1:8080/v1/models > /dev/null; do sleep 5; kill -0 $SPID || { echo SERVE_FAILED; tail -30 ~/t/serve-$TAG.log; exit 1; }; done
  curl -s http://127.0.0.1:8080/v1/models > ~/t/models-$TAG.json
  export MODEL=$(python3 -c "import json;print(json.load(open('$HOME/t/models-$TAG.json'))['data'][0]['id'])")
  echo "serving $MODEL"
}
stop() { kill $SPID; wait $SPID 2>/dev/null; sleep 5; }
{
nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total --format=csv
$B --version 2>&1 | head -3; sha256sum $PACK
} > ~/t/env-basalt.txt 2>&1
TAG=basalt-mtp; serve
EFFORT=low python3 bench.py basalt-mtp
REPEAT=2 PARALLEL=8 python3 lang_test.py basalt-mtbench mtbench-tw-turn1.json
python3 tmmlu_test.py basalt-tmmlu tmmluplus-670.json
python3 humaneval_test.py basalt-humaneval humanevalplus-163.json
stop
TAG=basalt-spec0; serve --spec 0
EFFORT=low python3 bench.py basalt-spec0
stop
echo ALL_DONE
