"""OmegaConf resolvers used by the Hydra configs. Importing this module registers them."""

from omegaconf import OmegaConf


def replace_slash(value: str) -> str:
    return value.replace("/", "_")


def replace_substring(value: str, old: str, new: str) -> str:
    return str(value).replace(str(old), str(new))


OmegaConf.register_new_resolver("replace_slash", replace_slash, replace=True)
OmegaConf.register_new_resolver("replace_substring", replace_substring, replace=True)
