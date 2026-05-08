import os
import subprocess
import tempfile
from huggingface_hub import InferenceClient


PROMPT = "Which type of cuisine would you like to cook? Is it Malaysian, Chinese, Indian, or Western?"


def play_audio(audio_bytes: bytes) -> None:
    """Play audio bytes using system audio player."""
    # Write bytes to a temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        temp_path = f.name

    try:
        # Try paplay first (PulseAudio), then fall back to ffplay
        if subprocess.run(["which", "paplay"], capture_output=True).returncode == 0:
            subprocess.run(["paplay", temp_path], check=True)
        elif subprocess.run(["which", "ffplay"], capture_output=True).returncode == 0:
            subprocess.run(
                ["ffplay", "-nodisp", "-autoexit", temp_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            print("No audio player found. Audio saved to:", temp_path)
            return
    except subprocess.CalledProcessError as e:
        print(f"Error playing audio: {e}")
    finally:
        os.remove(temp_path)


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
    print(type(audio))  # <class 'bytes'>

    # Play the generated audio
    play_audio(audio)


if __name__ == "__main__":
    main()
