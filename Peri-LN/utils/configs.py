import yaml

from types import SimpleNamespace


def load_config(yaml_path):
    with open(yaml_path, "r") as f:
        return SimpleNamespace(**yaml.safe_load(f))
