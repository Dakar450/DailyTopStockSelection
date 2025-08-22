#!/bin/bash

# 启动时间
cd "$(dirname "$0")"
echo "Start time: $(date)"

# 日志文件按时间命名
LOGFILE="SecondStagemain_$(date +%Y%m%d_%H%M%S).log"

# 启动 SecondStageTrainMain.py
echo "Running: $(realpath SecondStageTrainMain.py)"
nohup /project/python_env/anaconda3/envs/base1/bin/python -u SecondStageTrainMain.py > $LOGFILE 2>&1 &
echo $! > SecondStageTrainMain.pid
echo "SecondStageTrainMain.py running in background. Log: $LOGFILE"