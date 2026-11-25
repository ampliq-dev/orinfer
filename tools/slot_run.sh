#!/bin/bash
# Timing runs that load a model: take one of the two model slots of /data/locks/gpu-run (memory), but not the
# GPU lock itself; the command must manage gpu.lock on its own (orinfer bench --lock /data/locks/gpu.lock holds it
# shared while loading/filling and exclusive only while timing).  usage: tools/slot_run.sh <cmd> [args...]
L=/data/locks
while :; do
    for s in 1 2; do
        exec 9>$L/model.slot$s
        if flock -n 9; then "$@"; exit $?; fi
    done
    sleep 2
done
