#!/bin/bash
# 训练进度监控脚本
# Usage: bash monitor_training.sh [--loop SECONDS]

BOLD="\033[1m"
GREEN="\033[32m"
YELLOW="\033[33m"
RED="\033[31m"
CYAN="\033[36m"
RESET="\033[0m"

# 训练任务配置: IP|任务名|日志路径|max_steps
# 统一配置: grad_accum=32, max_steps=1200, lr=8e-6, warmup=0.1, rope_theta=16M, seq_parallel=8
TASKS=(
    "10.52.100.15|finepdf_packed|/root/paddlejob/workspace/env_run/prolong/checkpoints/lcft_finepdf_packed_128K_4Mstep/log.out|1200"
    "10.52.100.75|finepdfs_edu_packed|/root/checkpoints/lcft_finepdfs_edu_packed_128K_4Mstep/log.out|1200"
    "10.52.99.15|paper_with_codes|/root/paddlejob/workspace/env_run/prolong/prolong/checkpoints/lcft_paper_with_codes_packed_128K_4Mstep/log.out|1200"
    "10.52.100.142|ultrafineweb|/root/paddlejob/workspace/env_run/prolong/prolong/checkpoints/lcft_ultrafineweb_128K_4Mstep/log.out|1200"
    "10.52.100.140|nextlong_opensource|/root/paddlejob/workspace/env_run/prolong/prolong/checkpoints/lcft_nextlong_opensource_128K_4Mstep/log.out|1200"
    "10.52.101.18|longmit|/root/paddlejob/workspace/env_run/prolong/prolong/checkpoints/lcft_longmit_128K_4Mstep/log.out|1200"
    "10.52.100.151|entropylong|/root/paddlejob/workspace/env_run/prolong/prolong/checkpoints/lcft_entropylong_128K_4Mstep/log.out|1200"
    "10.52.99.143|self_build_nextlong|/root/paddlejob/workspace/env_run/prolong/prolong/checkpoints/lcft_self_build_nextlong_128K_4Mstep/log.out|1200"
)

SELF_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[ -z "$SELF_IP" ] && SELF_IP=$(cat /etc/hostname 2>/dev/null)

print_header() {
    echo ""
    echo -e "${BOLD}═══════════════════════════════════════════════════════════════════════════════════════${RESET}"
    printf "${BOLD}%-15s %-22s %8s %8s %7s %10s %12s %10s${RESET}\n" \
        "机器" "任务" "Step" "Max" "进度" "Loss" "剩余时间" "吞吐"
    echo -e "${BOLD}═══════════════════════════════════════════════════════════════════════════════════════${RESET}"
}

get_progress() {
    local ip="$1"
    local name="$2"
    local log="$3"
    local max_steps="$4"

    local last_line
    if [[ "$ip" == "$SELF_IP" ]] || [[ "$ip" == "10.52.100.15" && "$SELF_IP" =~ "100.15" ]]; then
        last_line=$(grep "'completed'" "$log" 2>/dev/null | tail -1)
    else
        last_line=$(ssh -o ConnectTimeout=3 -o StrictHostKeyChecking=no "$ip" \
            "grep \"'completed'\" '$log' 2>/dev/null | tail -1" 2>/dev/null)
    fi

    if [ -z "$last_line" ]; then
        printf "${RED}%-15s %-22s %8s %8s %7s %10s %12s %10s${RESET}\n" \
            "$ip" "$name" "-" "$max_steps" "-" "-" "-" "未启动/无日志"
        return
    fi

    local step=$(echo "$last_line" | grep -oP "completed.*?\(\K[0-9_]+" | tr -d '_')
    local loss=$(echo "$last_line" | grep -oP "'loss': \K[0-9.]+")
    local remaining=$(echo "$last_line" | grep -oP "'remaining time': '\K[^']+")
    local throughput=$(echo "$last_line" | grep -oP "'throughput': '\K[0-9.]+")

    local pct=0
    if [ -n "$step" ] && [ "$max_steps" -gt 0 ]; then
        pct=$(awk "BEGIN {printf \"%.1f\", $step/$max_steps*100}")
    fi

    # 颜色：>80%绿色，>50%黄色，其他白色
    local color="$RESET"
    if (( $(echo "$pct > 80" | bc -l 2>/dev/null || echo 0) )); then
        color="$GREEN"
    elif (( $(echo "$pct > 50" | bc -l 2>/dev/null || echo 0) )); then
        color="$YELLOW"
    fi

    printf "${color}%-15s %-22s %8s %8s %6s%% %10s %12s %10s${RESET}\n" \
        "$ip" "$name" "${step:-?}" "$max_steps" "$pct" "${loss:-?}" "${remaining:-?}" "${throughput:+${throughput} tok/s}"
}

run_monitor() {
    echo -e "${CYAN}${BOLD}[$(date '+%Y-%m-%d %H:%M:%S')] Prolong 训练进度监控${RESET}"

    print_header

    for task in "${TASKS[@]}"; do
        IFS='|' read -r ip name log max_steps <<< "$task"
        get_progress "$ip" "$name" "$log" "$max_steps"
    done

    echo -e "${BOLD}═══════════════════════════════════════════════════════════════════════════════════════${RESET}"

    # GPU使用率概览
    echo ""
    echo -e "${BOLD}GPU 使用率概览:${RESET}"
    for task in "${TASKS[@]}"; do
        IFS='|' read -r ip name log max_steps <<< "$task"
        local gpu_info
        if [[ "$ip" == "10.52.100.15" ]]; then
            gpu_info=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1)
        else
            gpu_info=$(ssh -o ConnectTimeout=3 -o StrictHostKeyChecking=no "$ip" \
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1" 2>/dev/null)
        fi
        printf "  %-15s %s\n" "$ip" "${gpu_info:-连接失败}"
    done
    echo ""
}

# 主逻辑
if [[ "$1" == "--loop" ]]; then
    INTERVAL=${2:-300}
    echo -e "${CYAN}循环监控模式，每 ${INTERVAL}s 刷新一次 (Ctrl+C 退出)${RESET}"
    while true; do
        clear
        run_monitor
        sleep "$INTERVAL"
    done
else
    run_monitor
fi
