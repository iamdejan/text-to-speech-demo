import os
from huggingface_hub import InferenceClient


PROMPT = "Which type of cuisine would you like to cook? Is it Malaysian, Chinese, Indian, or Western?"


def main():
    client = InferenceClient(
        provider="fal-ai",
        api_key=os.environ["HF_TOKEN"],
    )

    # audio is returned as bytes
    audio = client.text_to_speech(
        PROMPT,
        model="hexgrad/Kokoro-82M",
    )
    print(type(audio)) # <class 'bytes'>


if __name__ == "__main__":
    main()
