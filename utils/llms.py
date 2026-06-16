from config.settings import *
from openai import OpenAI

from openai import OpenAI


class ModelRouter:

    def __init__(self):

        self.vision_client = OpenAI(
            api_key="irc-qwen-123",
            base_url=VISION_URL
        )

        self.text_client = OpenAI(
            api_key="irc-qwen-123",
            base_url=TEXT_URL
        )

        self.vision_model = VISION_MODEL
        self.text_model = TEXT_MODEL

    def get_vision(self):
        return self.vision_client, self.vision_model

    def get_text(self):
        return self.text_client, self.text_model

router = ModelRouter()
