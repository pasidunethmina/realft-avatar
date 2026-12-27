#!/bin/bash
# Start RealFT Call.  ./run.sh            -> http://localhost:8790 (open it through an SSH tunnel / VS Code port forward)
#                     ./run.sh --public   -> https on all interfaces with a self-signed certificate and an access key
cd "$(dirname "$0")/.."
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
EXTRA=()
if [ "$1" = "--public" ]; then
  C=$HOME/callapp_cert; mkdir -p $C
  [ -f $C/cert.pem ] || /mnt/pasindu_drive/miniconda3/bin/openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
      -keyout $C/key.pem -out $C/cert.pem -subj "/CN=realft-call" 2>/dev/null
  EXTRA=(--host 0.0.0.0 --tls $C)
fi
echo "GPU $GPU"
exec env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I callapp/server.py --port 8790 "${EXTRA[@]}"
