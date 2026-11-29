#!/usr/bin/env bash
# Load a generated datapack in a throwaway Minecraft 26.3 dedicated server and
# run its functions from the console, to check the pack loads and parses.
# usage: tools/test_server.sh <datapack.zip> <song> [server_dir]
set -euo pipefail
PACK="$1"; SONG="$2"; DIR="${3:-/tmp/mcaudio-server}"
JAVA="$HOME/Library/Application Support/minecraft/runtime/java-runtime-epsilon/mac-os-arm64/java-runtime-epsilon/jre.bundle/Contents/Home/bin/java"
cd "$DIR"
rm -rf world logs server.out
mkdir -p world/datapacks
cp "$PACK" world/datapacks/

{
  # wait for the server to finish starting
  for _ in $(seq 1 180); do grep -q 'Done (' server.out 2>/dev/null && break; sleep 1; done
  echo "datapack list"
  echo "function mcaudio:$SONG/t/0"
  echo "function mcaudio:$SONG/play"
  sleep 3
  echo "scoreboard players get #$SONG mcaudio"
  echo "function mcaudio:$SONG/stop"
  sleep 1
  echo "stop"
} | "$JAVA" -Xmx2G -jar server.jar nogui > server.out 2>&1 || true

grep -iE "mcaudio|error|warn|exception|fail|Unknown|incorrect|expected|datapack|Done \(" server.out | grep -v "Can't keep up" || true
