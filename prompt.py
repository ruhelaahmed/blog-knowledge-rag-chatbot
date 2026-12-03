# prompt.py

import logging
import yaml
from langchain_core.prompts import ChatPromptTemplate

# Setup logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# Load prompt from YAML
def load_prompt(yaml_path: str, key: str) -> ChatPromptTemplate:
    try:
        with open(yaml_path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
            if key not in data:
                raise KeyError(f"Prompt key '{key}' not found in {yaml_path}")
            prompt_str = data[key]
            logger.info(f"Loaded prompt: {key} from {yaml_path}")
            return ChatPromptTemplate.from_template(prompt_str)
    except Exception as e:
        logger.error(f"Error loading prompt: {e}")
        raise

# Example usage
prompt_template = load_prompt("prompt.yaml", "blog_assistant_prompt")
