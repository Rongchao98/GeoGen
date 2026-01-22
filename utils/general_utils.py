import yaml
from types import SimpleNamespace

def load_config_from_yaml(yaml_path):
    """
    Load configuration from a YAML file and convert it to SimpleNamespace
    Args:
        yaml_path: Path to the YAML configuration file
    Returns:
        config: Configuration as SimpleNamespace
    """

    with open(yaml_path, 'r') as f:
        args = yaml.safe_load(f)

    temp = {}
    for k, v in args.items():
        if isinstance(v, dict):
            temp[k] = SimpleNamespace(**v)
        else:
            temp[k] = v
    return SimpleNamespace(**temp)

def load_config_from_json(json_path):
    """
    Load configuration from a JSON file and convert it to SimpleNamespace
    Args:
        json_path: Path to the JSON configuration file
    Returns:
        config: Configuration as SimpleNamespace
    """
    import json

    with open(json_path, 'r') as f:
        args = json.load(f)

    temp = {}
    for k, v in args.items():
        if isinstance(v, dict):
            temp[k] = SimpleNamespace(**v)
        else:
            temp[k] = v
    return SimpleNamespace(**temp)

if __name__ == '__main__':
    # Example usage
    yaml_path = '/Users/rongchaoxu/Dev/codebase/checkin_TrajGen/GeoGen/configs/base.yaml'
    config = load_config_from_yaml(yaml_path)
    print(config.model.ch_mult)


