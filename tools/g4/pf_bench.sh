#!/bin/bash
# Chunk-path timings. Run under: GPU_RUN_GB=27 gpu-run bench bash <this> <set>   (each set stays within ~5 minutes)
# sets: d0r (depth 0, random), d0t (depth 0, text), d8k (depth 8192, random + text), d32r, d32t (depth 32768)
set -u
cd /data/orinfer-g4p
G=${G4PF:-build/g4/g4pf}
TXT=/data/orinfer-g4p-out/text.i32
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != 2201600 ]; then sudo jetson_clocks; fi
echo "scaling_min_freq $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)"
case ${1:-d0r} in
  d0r) $G bench --pp 39,256,1024,2048 --reps 3 2>&1 | grep -E "^pp|depth fill" ;;
  d0t) $G bench --pp 39,256,1024,2048 --reps 3 --text $TXT 2>&1 | grep -E "^pp|depth fill" ;;
  d8k) $G bench --pp 256,2048 --depth 8192 --reps 2 2>&1 | grep -E "^pp|depth fill"
       $G bench --pp 256,2048 --depth 8192 --reps 2 --text $TXT 2>&1 | grep -E "^pp|depth fill" ;;
  d32r) $G bench --pp 256,2048 --depth 32768 --reps 2 2>&1 | grep -E "^pp|depth fill" ;;
  d32t) $G bench --pp 256,2048 --depth 32768 --reps 2 --text $TXT 2>&1 | grep -E "^pp|depth fill" ;;
  tail) for v in "G4PF_TAIL=0" "G4PF_TAIL=16" "G4PF_TAIL=32" "G4PF_TAIL=16 G4PF_BNX=32"; do echo "$v"; env $v $G bench --pp 256,1024,2048 --reps 2 --text $TXT 2>&1 | grep -E "^pp"; done ;;
  sweep) for v in "G4PF_BNX=32" "G4PF_BNX=16" "G4PF_FD=0" "G4PF_BN=32"; do echo "$v"; env $v $G bench --pp 256,2048 --reps 2 --text $TXT 2>&1 | grep -E "^pp"; done ;;
esac
