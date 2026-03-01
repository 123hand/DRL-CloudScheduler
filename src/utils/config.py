"""
配置工具

提供配置加载和合并功能
"""

from typing import Any, Dict, Optional, Union
from pathlib import Path
import yaml

try:
    from omegaconf import DictConfig, OmegaConf
    OMEGACONF_AVAILABLE = True
except ImportError:
    OMEGACONF_AVAILABLE = False


def load_config(
    config_path: Union[str, Path],
    default_config: Optional[Dict] = None
) -> Union[Dict, "DictConfig"]:
    """加载配置文件

    Args:
        config_path: 配置文件路径
        default_config: 默认配置

    Returns:
        配置字典或DictConfig
    """
    config_path = Path(config_path)

    if not config_path.exists():
        if default_config:
            return default_config
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        if OMEGACONF_AVAILABLE:
            config = OmegaConf.load(f)
            if default_config:
                default = OmegaConf.create(default_config)
                config = OmegaConf.merge(default, config)
        else:
            config = yaml.safe_load(f)
            if default_config:
                merged = default_config.copy()
                merged.update(config or {})
                config = merged

    return config


def merge_configs(
    *configs: Union[Dict, "DictConfig"]
) -> Union[Dict, "DictConfig"]:
    """合并多个配置

    Args:
        *configs: 配置对象

    Returns:
        合并后的配置
    """
    if OMEGACONF_AVAILABLE:
        merged = OmegaConf.create()
        for config in configs:
            if config is not None:
                merged = OmegaConf.merge(merged, config)
        return merged
    else:
        merged = {}
        for config in configs:
            if config is not None:
                merged.update(config)
        return merged


def save_config(
    config: Union[Dict, "DictConfig"],
    output_path: Union[str, Path]
) -> None:
    """保存配置到文件

    Args:
        config: 配置对象
        output_path: 输出路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        if OMEGACONF_AVAILABLE and isinstance(config, DictConfig):
            OmegaConf.save(config, f)
        else:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def config_to_dict(config: Any) -> Dict:
    """将配置转换为字典

    Args:
        config: 配置对象

    Returns:
        字典形式的配置
    """
    if OMEGACONF_AVAILABLE and isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    elif isinstance(config, dict):
        return config
    else:
        return dict(config)
