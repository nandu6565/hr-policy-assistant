"""Print the Groq models your API key can access: python -m app.llm.list_models"""
from groq import Groq

from app.core import get_settings


def main() -> None:
    client = Groq(api_key=get_settings().groq_api_key.get_secret_value())
    for model in sorted(client.models.list().data, key=lambda m: m.id):
        print(model.id)


if __name__ == "__main__":
    main()