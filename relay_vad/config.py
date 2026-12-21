import json
from pathlib import Path
from types import SimpleNamespace

import yaml


def load_config(recipe, data, seed):
    config = json.loads(Path(recipe).read_text())
    path = Path(data).resolve()
    for key, value in yaml.safe_load(path.read_text()).items():
        config[key] = str((path.parent / value.format(seed=seed)).resolve())
    return SimpleNamespace(seed=seed, **config)
