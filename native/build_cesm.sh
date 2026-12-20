#!/bin/sh
# Build the shared library that each VIC worker loads at startup.
# Compile the bridge and driver against the same VIC headers so their structs agree.
set -eu

source_dir=${1:?Usage: sh native/build_cesm.sh VIC_SOURCE OUTPUT_LIBRARY}
output=${2:?Provide the output library path}
bridge=$(dirname "$0")/vic_cesm_bridge.c
cflags=$(nc-config --cflags)
libs=$(nc-config --libs)

set --
for group in vic_run drivers/shared_all drivers/shared_image drivers/cesm extensions/rout_stub; do
    set -- "$@" "-I$source_dir/$group/include" "$source_dir/$group/src/"*.c
done

mkdir -p "$(dirname "$output")"
# nc-config emits whitespace-separated compiler and linker arguments.
set -f
mpicc -O2 -fopenmp -std=c99 -shared -fPIC -Wall -Wextra \
    -DLOG_LVL=30 '-DGIT_VERSION="vicmf6-cesm"' \
    '-DUSERNAME="vicmf6"' '-DHOSTNAME="native"' \
    $cflags "$@" "$bridge" -Wl,--no-undefined -o "$output" -lm $libs
printf 'Built %s\n' "$output"
