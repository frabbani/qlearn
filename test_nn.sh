#!/bin/bash
clear
echo "compiling 'test_nn.c'..."
if ! gcc -std=c11 test_nn.c mtwister.c neural.c -o test_nn.exe; then
  echo "failed!!!"
  exit 1
fi
echo "success! running 'test_nn.exe'..."
./test_nn.exe
echo "done."
