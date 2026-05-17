#!/usr/bin/env bash
# Descarga los pesos de MedSAM (formato Hugging Face transformers).
# Resultado: ./checkpoints/medsam-vit-base/{config.json,preprocessor_config.json,pytorch_model.bin}
set -euo pipefail

DEST="${1:-checkpoints/medsam-vit-base}"
BASE_URL="https://huggingface.co/wanglab/medsam-vit-base/resolve/main"

mkdir -p "$DEST"
for f in config.json preprocessor_config.json pytorch_model.bin; do
    if [[ -f "$DEST/$f" ]]; then
        echo "✓ $f ya existe en $DEST, saltando"
        continue
    fi
    echo "→ Descargando $f …"
    curl -L -fS --retry 3 -o "$DEST/$f" "$BASE_URL/$f"
done

echo
echo "✅ Pesos en $DEST"
ls -lh "$DEST"
