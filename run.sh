#!/bin/bash
# ToothGenNet Alignment - Main Launcher
#
# Usage:
#   Interactive mode: ./run.sh
#   Argument mode:    ./run.sh webapp
#                     ./run.sh train [--model pointnet]
#                     ./run.sh analyze [--method pointnet]

set -e

# Activate conda environment (use conda shell hook for portability)
eval "$(conda shell.bash hook)"
conda activate gen3d

# Project root
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

show_menu() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}   ToothGenNet Alignment Launcher${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
    echo -e "${GREEN}1)${NC} Start webapp server"
    echo -e "${GREEN}2)${NC} Train model"
    echo -e "${GREEN}3)${NC} Evaluate session (generate eval pkls)"
    echo -e "${GREEN}4)${NC} Run analysis (compute CD)"
    echo -e "${GREEN}5)${NC} Inspect dataset"
    echo -e "${GREEN}6)${NC} Exit"
    echo ""
    echo -n "Select option [1-6]: "
}

run_webapp() {
    echo -e "${GREEN}Starting webapp server...${NC}"
    python -m alignment.app.server "$@"
}

run_train() {
    echo -e "${GREEN}Starting training...${NC}"
    python alignment/scripts/experiments/train_model.py "$@"
}

run_evaluate() {
    echo -e "${GREEN}Evaluating session...${NC}"
    python -m alignment.scripts.analysis_model.evaluate_session "$@"
}

run_analyze() {
    echo -e "${GREEN}Running analysis...${NC}"
    python -m alignment.scripts.analysis_model.analyze "$@"
}

run_inspect() {
    echo -e "${GREEN}Starting dataset inspector...${NC}"
    python -m alignment.app.inspection.inspector "$@"
}

# Argument mode
if [ $# -gt 0 ]; then
    case "$1" in
        webapp|server|web)
            shift
            run_webapp "$@"
            ;;
        train)
            shift
            run_train "$@"
            ;;
        evaluate|eval)
            shift
            run_evaluate "$@"
            ;;
        analyze|analysis|cd)
            shift
            run_analyze "$@"
            ;;
        inspect|inspector)
            shift
            run_inspect "$@"
            ;;
        help|--help|-h)
            echo "ToothGenNet Alignment Launcher"
            echo ""
            echo "Usage:"
            echo "  ./run.sh                    Interactive menu"
            echo "  ./run.sh webapp [args]      Start Flask server"
            echo "  ./run.sh train [args]       Train model"
            echo "  ./run.sh evaluate [args]    Evaluate session (eval pkls)"
            echo "  ./run.sh analyze [args]     Run CD analysis"
            echo "  ./run.sh inspect [args]     Inspect dataset"
            echo ""
            echo "Examples:"
            echo "  ./run.sh webapp --port 5001"
            echo "  ./run.sh train --model pointnet --steps 50000"
            echo "  ./run.sh analyze --method pointnet --dataset training"
            ;;
        *)
            echo -e "${RED}Unknown command: $1${NC}"
            echo "Use './run.sh help' for usage"
            exit 1
            ;;
    esac
    exit 0
fi

# Interactive mode
while true; do
    show_menu
    read choice

    case $choice in
        1)
            echo ""
            echo -n "Port (default 5001): "
            read port
            port=${port:-5001}
            run_webapp --port "$port"
            ;;
        2)
            echo ""
            echo "Available: pointnet, pointnet2, pointnetvae, pointnetlk, pointnet_icppca, pcaicp_pointnet_refine"
            echo -n "Model (default: pointnet): "
            read model
            model=${model:-pointnet}
            echo -n "Training steps (default: 50000): "
            read steps
            steps=${steps:-50000}
            run_train --model "$model" --steps "$steps"
            ;;
        3)
            echo ""
            echo -n "Session (or 'all'): "
            read session
            session=${session:-all}
            echo -n "Datasets (train,val,fdi16 default: val): "
            read datasets
            datasets=${datasets:-val}
            if [ "$session" = "all" ]; then
                run_evaluate --datasets "$datasets" --force
            else
                run_evaluate --session "$session" --datasets "$datasets" --force
            fi
            ;;
        4)
            echo ""
            echo "Available methods: icp, icppca, pointnet, pointnetlk, pointnet_icppca, pcaicp_pointnet, pcaicp_pointnet_refine"
            echo -n "Method: "
            read method
            if [ -z "$method" ]; then
                echo -e "${RED}Method is required${NC}"
                continue
            fi
            echo -n "Dataset (training/fdi16/both, default: training): "
            read dataset
            dataset=${dataset:-training}
            run_analyze --method "$method" --dataset "$dataset"
            ;;
        5)
            echo ""
            echo -n "HDF5 file path: "
            read hdf5_path
            if [ -z "$hdf5_path" ]; then
                echo -e "${RED}Path is required${NC}"
                continue
            fi
            run_inspect "$hdf5_path"
            ;;
        6)
            echo -e "${GREEN}Goodbye!${NC}"
            exit 0
            ;;
        *)
            echo -e "${RED}Invalid option${NC}"
            ;;
    esac
done
