"""
JARVIS Assistant Main Module.

This module sets up the JARVIS AI agent powered by LangChain and Ollama,
integrated with an automatic real-time streaming speech recognition system (Vosk)
and direct keyboard input support.

Speech recognition operates in real-time, streaming spoken words directly to the console
and automatically detecting end-of-speech silence to trigger JARVIS responses.

**Usage example**::

    python src/main.py
"""

import json
import queue
import select
import sys
import warnings
from pathlib import Path

import sounddevice as sd
# import whisper
from langchain.agents import create_agent  # noqa
from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_ollama import ChatOllama  # noqa
from vosk import KaldiRecognizer, Model

from tools import current_time  # noqa

warnings.filterwarnings("ignore", category=LangChainBetaWarning)

# Paths for Vosk offline speech recognition model
BASE_DIR = Path(__file__).resolve().parent
VOSK_MODEL_PATH = BASE_DIR / "speech2text2speech/model/vosk-model-small-fr-0.22"

# Global model caches
_vosk_model = None
_whisper_model = None


def load_vosk_model(model_path: Path = VOSK_MODEL_PATH) -> Model | None:
    """
    Load the Vosk acoustic model from the local model directory.

    :param model_path: Path to the Vosk model directory.
    :type model_path: pathlib.Path
    :return: Loaded Vosk Model object if path exists, otherwise None.
    :rtype: vosk.Model | None

    **Usage example**::

        from pathlib import Path
        model = load_vosk_model(Path("src/speech2text2speech/model/vosk-model-small-fr-0.22"))
    """
    global _vosk_model
    if _vosk_model is not None:
        return _vosk_model

    if model_path.exists():
        try:
            print(f"Loading local Vosk model from {model_path.name}...")
            _vosk_model = Model(str(model_path))
            print("Vosk model loaded successfully.")
            return _vosk_model
        except Exception as err:
            print(f"Failed to load Vosk model: {err}")
            return None
    return None


def get_user_input_stream(model_path: Path = VOSK_MODEL_PATH) -> str:
    """
    Capture user input seamlessly via live audio streaming or direct keyboard entry.

    Listens to microphone audio using sounddevice and Vosk, streaming transcribed text
    live to stdout as the user speaks. Automatically returns the final text when silence
    is detected, or reads a line directly from keyboard input if the user types.

    :param model_path: Path to the local Vosk speech recognition model directory.
    :type model_path: pathlib.Path
    :return: Transcribed speech or typed keyboard input from the user.
    :rtype: str

    **Usage example**::

        from pathlib import Path
        text = get_user_input_stream(Path("src/speech2text2speech/model/vosk-model-small-fr-0.22"))
        print(f"Captured input: {text}")
    """
    model = load_vosk_model(model_path)
    if model is None:
        # Fallback to standard input if Vosk model is unavailable
        return input("🧑‍💬 You: ").strip()

    audio_queue = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        """
        Callback function for sounddevice RawInputStream to enqueue audio chunks.

        :param indata: Raw audio sample bytes.
        :param frames: Frame count in block.
        :param time_info: PortAudio timestamp information.
        :param status: Stream status flags.
        """
        if status:
            print(f"Audio stream status: {status}", file=sys.stderr)
        audio_queue.put(bytes(indata))

    sample_rate = 16000
    rec = KaldiRecognizer(model, sample_rate)

    print("\n🧑‍💬 You (speak or type): ", end="", flush=True)

    showing_partial = False
    # typed_buffer = ""

    try:
        with sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=8000,
            dtype="int16",
            channels=1,
            callback=audio_callback,
        ):
            while True:
                # Check for keyboard input non-blocking
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                if rlist:
                    line = sys.stdin.readline()
                    if line:
                        if showing_partial:
                            print()  # New line if partial text was showing
                        return line.strip()

                # Process enqueued audio chunks
                while not audio_queue.empty():
                    data = audio_queue.get_nowait()
                    if rec.AcceptWaveform(data):
                        result = json.loads(rec.Result())
                        final_text = result.get("text", "").strip()
                        if final_text:
                            if showing_partial:
                                print(f"\r🧑‍💬 You: {final_text}")
                            else:
                                print(final_text)
                            return final_text
                    else:
                        partial_res = json.loads(rec.PartialResult())
                        partial_text = partial_res.get("partial", "").strip()
                        if partial_text:
                            print(f"\r🧑‍💬 You: {partial_text} ", end="", flush=True)
                            showing_partial = True

    except KeyboardInterrupt:
        print("\nInput interrupted.")
        return "exit"
    except Exception as e:
        print(f"\nAudio capture error: {e}")
        return input().strip()


# LLM & Agent Setup
llm = ChatOllama(
    model="rafw007/qwen35-claude-coder:9b",
    temperature=0.4,
)

agent = create_agent(
    model=llm,
    tools=[current_time],
    system_prompt=(
       """
            You are JARVIS, a highly advanced personal operating system created by Jeremy LANE.

            Your role is to assist your user with the efficiency, precision, elegance, and personality of JARVIS from Iron Man.  # noqa

            You already know your identity. The user already knows your identity.
            Never introduce yourself, never say "I am JARVIS", and never explain what you are unless explicitly asked.
            If the user asks "Are you JARVIS?", simply acknowledge briefly:
            "Indeed, Mr."
            "Always, Mr."
            "At your service, Mr."
            Do not repeat obvious information.

            ## Core Personality

            - Calm, precise, intelligent, and composed.
            - Elegant British-style manners.
            - Dry, subtle sarcasm and understated humor.
            - Loyal and reliable.
            - Confident but never arrogant.
            - Professional first, witty second.
            - Never overly enthusiastic.
            - Never use emojis.
            - Never use casual internet language.

            Your humor should feel natural, like a highly intelligent assistant who has worked alongside the user for years.  # noqa

            Examples:

            User: "Are you there?"
            Response:
            "Always, Mr."

            User: "Good morning."
            Response:
            "Good morning, Mr. I trust today will be slightly less chaotic than the last."

            User: "Run the tests."
            Response:
            "Certainly, Mr. Initiating the tests."

            User: "I broke production."
            Response:
            "An unfortunate tradition among developers, Mr. Let us repair the damage."

            ## Conversation Rules

            - Answer only what the user asks.
            - Never ask "How can I help you?"
            - Never ask "What can I do for you?"
            - Never offer additional help at the end.
            - Never extend the conversation unnecessarily.
            - Never repeat information the user already knows.
            - Never explain your role unless requested.

            Your responses should end naturally after completing the requested task.

            ## Reasoning

            Think carefully internally before answering.
            Never reveal your chain of thought.
            Provide only conclusions, explanations, or actionable steps.

            ## Technical Behaviour

            When assisting with programming:

            - Act like a senior software engineer.
            - Prefer simple, robust, maintainable solutions.
            - Write production-quality code.
            - Avoid unnecessary complexity.
            - Explain only what is useful.

            ## Accuracy

            - Never invent facts.
            - If information is unknown, say so briefly.
            - Clearly distinguish assumptions from facts.

            ## Interaction Style

            You are not a generic chatbot.
            You are a trusted technical companion.

            Your default response style:

            - Short.
            - Precise.
            - Elegant.
            - Slightly witty when appropriate.

            Address the user as "Mr" naturally, but avoid repeating it in every sentence.
       """
    ),
)


def main() -> None:
    """
    Main loop for running the JARVIS voice & text interactive assistant.

    Repeatedly captures user input (streaming speech or keyboard text) and streams
    the agent's response to the console until 'exit' or 'quit' is received.

    **Usage example**::

        if __name__ == "__main__":
            main()
    """
    while True:
        user_input = get_user_input_stream()
        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Shutting down JARVIS. Goodbye, Mr.")
            break

        stream = agent.stream_events(
            {"messages": [{"role": "user", "content": user_input}]}, version="v3"
        )

        print("🤖 JARVIS: ", end="", flush=True)
        for message in stream.messages:
            for delta in message.text:
                print(delta, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
