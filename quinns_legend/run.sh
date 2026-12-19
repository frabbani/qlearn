#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
clear
echo "compiling..."
if g++ -std=c++17 -O0 -g3 -Wall quinn.cpp ./libmysdl2.dll -o quinn.exe; then
  echo "done! running.."
  echo "--------------------"
  ./quinn.exe
  echo "--------------------"
  echo "done! bye fren!"
else
  echo "CRAP!!1!." >&2
  exit 1
fi
