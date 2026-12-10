#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -e .venv ]]; then
  echo '.venv exists; leaving it unchanged.'
  exit 0
fi
base_python='../ner-gliner2/.venv/bin/python'
base_site="$("$base_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
uv venv --python "$base_python" .venv
.venv/bin/python - "$base_site" <<'PY'
import pathlib,site,sys
pathlib.Path(site.getsitepackages()[0],'inherited.pth').write_text(sys.argv[1]+'\n')
PY
uv pip install --python .venv/bin/python splink==5.0.0 duckdb==2.0.1 psutil==7.2.2 numpy==2.5.5 pyarrow==26.0.1
