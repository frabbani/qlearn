#!/bin/bash
clear
echo "compiling 'test_rl.c'..."
if ! gcc -std=c11 test_rl.c reinforce.c neural.c mtwister.c -lm -o test_rl.exe; then
  echo "failed!"
  exit 1
fi
echo "success! running 'test_rl.exe'..."
./test_rl.exe
