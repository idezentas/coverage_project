#!/bin/sh
# Tüm modelleri sırayla eğitir. Tek çekirdekte ~20 dk.
cd "$(dirname "$0")"
python3 -u -m planners.rl_train --algo ppo  --env pure   --steps 2000000 > results/train_ppo.log 2>&1
python3 -u -m planners.rl_train --algo a2c  --env pure   --steps 2000000 > results/train_a2c.log 2>&1
python3 -u -m planners.rl_train --algo ddqn --env hybrid --steps 300000  > results/train_hybrid_ddqn.log 2>&1
python3 -u -m planners.rl_train --algo ddqn --env pure   --steps 600000  > results/train_ddqn.log 2>&1
python3 -u -m planners.rl_train --algo dqn  --env pure   --steps 600000  > results/train_dqn.log 2>&1
