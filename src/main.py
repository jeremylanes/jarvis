"""
JARVIS Assistant Main Module.

This module sets up the JARVIS AI agent powered by LangChain and Ollama,
integrated with an automatic speech recognition system (Whisper)
and direct keyboard input support.

Speech recognition records microphone audio until end-of-speech silence is
detected, then transcribes the utterance with Whisper for accurate results.

**Usage example**::

    python src/main.py
"""

import queue
import select
import sys
import time
import warnings

import numpy as np
import sounddevice as sd
import whisper
from langchain.agents import create_agent  # noqa
from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_ollama import ChatOllama  # noqa

from tools import current_time  # noqa

warnings.filterwarnings("ignore", category=LangChainBetaWarning)

# Whisper model size: "tiny" | "base" | "small" | "medium" | "large"
# "small" is a good accuracy/latency trade-off for French offline STT.
WHISPER_MODEL_NAME = "medium"
SAMPLE_RATE = 16000
BLOCK_SIZE = 2000  # 125 ms at 16 kHz — responsive VAD
SILENCE_RMS_THRESHOLD = 0.012
SILENCE_DURATION_S = 1.2
MIN_SPEECH_DURATION_S = 0.35
MAX_UTTERANCE_S = 30.0

# Global model cache
_whisper_model = None


def load_whisper_model(model_name: str = WHISPER_MODEL_NAME):
    """
    Load and cache the Whisper speech recognition model.

    :param model_name: Whisper model size name (e.g. ``"small"``).
    :type model_name: str
    :return: Loaded Whisper model, or None if loading failed.
    :rtype: whisper.Whisper | None

    **Usage example**::

        model = load_whisper_model("small")
    """
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    try:
        print(f"Loading Whisper model ({model_name})...")
        _whisper_model = whisper.load_model(model_name)
        print("Whisper model loaded successfully.")
        return _whisper_model
    except Exception as err:
        print(f"Failed to load Whisper model: {err}")
        return None


def _rms_int16(audio_bytes: bytes) -> float:
    """Return normalised RMS energy for an int16 mono PCM chunk."""
    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)) / 32768.0)


def _transcribe_utterance(model, audio_int16: np.ndarray) -> str:
    """
    Transcribe a complete int16 mono utterance with Whisper (French).

    :param model: Loaded Whisper model.
    :param audio_int16: Raw PCM samples as int16 numpy array.
    :return: Recognised text, stripped.
    :rtype: str
    """
    if audio_int16.size == 0:
        return ""

    audio_float = audio_int16.astype(np.float32) / 32768.0
    result = model.transcribe(
        audio_float,
        language="fr",
        fp16=False,
        task="transcribe",
        condition_on_previous_text=False,
        temperature=0.0,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
    )
    return (result.get("text") or "").strip()


def get_user_input_stream() -> str:
    """
    Capture user input via microphone (Whisper) or direct keyboard entry.

    Records audio until speech followed by silence is detected, then runs a
    single Whisper transcription on the full utterance. Keyboard Enter still
    returns typed text immediately.

    :return: Transcribed speech or typed keyboard input from the user.
    :rtype: str

    **Usage example**::

        text = get_user_input_stream()
        print(f"Captured input: {text}")
    """
    model = load_whisper_model()
    if model is None:
        return input("You: ").strip()

    audio_queue: queue.Queue[bytes] = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        """Enqueue raw microphone chunks from sounddevice."""
        if status:
            print(f"Audio stream status: {status}", file=sys.stderr)
        audio_queue.put(bytes(indata))

    print("\nYou (speak or type): ", end="", flush=True)

    chunks: list[bytes] = []
    speech_started = False
    speech_started_at: float | None = None
    last_voice_at: float | None = None
    showing_activity = False

    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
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
                        if showing_activity:
                            print()
                        return line.strip()

                while not audio_queue.empty():
                    data = audio_queue.get_nowait()
                    energy = _rms_int16(data)
                    now = time.monotonic()

                    if energy >= SILENCE_RMS_THRESHOLD:
                        if not speech_started:
                            speech_started = True
                            speech_started_at = now
                            chunks = []
                        chunks.append(data)
                        last_voice_at = now
                        print("\rYou: ... ", end="", flush=True)
                        showing_activity = True
                    elif speech_started:
                        chunks.append(data)

                        speech_len = now - (speech_started_at or now)
                        silent_for = now - (last_voice_at or now)
                        too_long = speech_len >= MAX_UTTERANCE_S
                        ended = (
                            silent_for >= SILENCE_DURATION_S
                            and speech_len >= MIN_SPEECH_DURATION_S
                        )

                        if ended or too_long:
                            print("\rYou: (transcribing...) ", end="", flush=True)
                            audio = np.frombuffer(b"".join(chunks), dtype=np.int16)
                            text = _transcribe_utterance(model, audio)

                            chunks = []
                            speech_started = False
                            speech_started_at = None
                            last_voice_at = None
                            showing_activity = False

                            if text:
                                print(f"\rYou: {text}")
                                return text

                            print("\rYou (speak or type): ", end="", flush=True)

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

    Repeatedly captures user input (speech or keyboard text) and streams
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

        print("JARVIS: ", end="", flush=True)
        for message in stream.messages:
            for delta in message.text:
                print(delta, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
