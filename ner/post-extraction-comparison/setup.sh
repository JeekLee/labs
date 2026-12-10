#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base_python="${BASE_PYTHON:-../ner-gliner2/.venv/bin/python}"
if [[ -e .venv ]]; then
  echo '.venv already exists; leaving it unchanged.'
  exit 0
fi
base_site="$($base_python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
uv venv --python "$base_python" .venv
.venv/bin/python - "$base_site" <<'PY'
import pathlib, site, sys
pathlib.Path(site.getsitepackages()[0], 'labs-gliner2.pth').write_text(sys.argv[1]+'\n')
PY
uv pip install --python .venv/bin/python --no-deps \
  gliner==0.2.30 glirel==1.2.1 loguru==0.8.0 seqeval==1.2.2
uv pip install --python .venv/bin/python scikit-learn==1.10.0
echo 'Environment ready. Inherited dependencies follow ../ner-gliner2/.venv; see results/environment.json.'
