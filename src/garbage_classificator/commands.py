import sys
from io import TextIOWrapper

import fire
from hydra import compose, initialize_config_module

from garbage_classificator.predict import export, predict, tensorrt, triton_prepare
from garbage_classificator.train import train


def run(*overrides):
    """Run training, prediction or export with Hydra configuration overrides."""
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    with initialize_config_module(
        version_base=None, config_module="garbage_classificator.configs"
    ):
        config = compose(config_name="config", overrides=list(overrides))
    actions = {
        "train": train,
        "predict": predict,
        "export": export,
        "tensorrt": tensorrt,
        "triton_prepare": triton_prepare,
    }
    actions[config.action](config)


def main():
    fire.Fire(run)


if __name__ == "__main__":
    main()
