"""
JARVIS Assistant Main Module.

This module sets up the JARVIS AI agent powered by LangChain and Ollama,
integrated with real-time offline speech recognition (Vosk streaming STT and Whisper CPU),
offline voice synthesis (Piper TTS) synchronized with terminal output, and a dynamic
Iron Man holographic HUD interface.

**Usage example**::

    python src/main.py
"""

import logging
import re
import warnings

import numpy as np
import whisper
from langchain.agents import create_agent  # noqa
from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_ollama import ChatOllama  # noqa

from speech2text2speech.hologram import JarvisHologram
from speech2text2speech.main import SpeechToText, TextToSpeech
from tools.main import current_time

warnings.filterwarnings("ignore", category=LangChainBetaWarning)
warnings.filterwarnings("ignore", message="Performing inference on CPU when CUDA is available")
warnings.filterwarnings("ignore", category=UserWarning, module="whisper")
logger = logging.getLogger(__name__)

# Whisper configuration (strictly CPU to preserve GPU VRAM for Ollama)
WHISPER_MODEL_NAME = "medium"
WHISPER_DEVICE = "cpu"

# Global Whisper cache
_whisper_model = None


def load_whisper_model(
    model_name: str = WHISPER_MODEL_NAME, device: str = WHISPER_DEVICE
) -> whisper.Whisper | None:
    """
    Load and cache the Whisper speech recognition model explicitly on CPU.

    Running Whisper on CPU avoids consuming GPU VRAM on laptops with dedicated
    graphics (such as NVIDIA RTX 5070 Mobile), keeping maximum VRAM available
    for local LLM inference via Ollama.

    :param model_name: Whisper model size name (e.g. ``"base"`` or ``"small"``).
    :type model_name: str
    :param device: Target device for Whisper computation (defaults to ``"cpu"``).
    :type device: str
    :return: Loaded Whisper model instance, or None if loading failed.
    :rtype: whisper.Whisper | None

    **Usage example**::

        model = load_whisper_model("base", device="cpu")
    """
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    try:
        logger.info("Loading Whisper model (%s) on %s...", model_name, device)
        _whisper_model = whisper.load_model(model_name, device=device)
        logger.info("Whisper model loaded successfully on %s.", device)
        return _whisper_model
    except Exception as err:
        logger.error("Failed to load Whisper model on %s: %s", device, err)
        return None


def transcribe_whisper(model: whisper.Whisper, audio_int16: np.ndarray) -> str:
    """
    Transcribe a mono int16 audio buffer with Whisper on CPU.

    :param model: Loaded Whisper model instance.
    :type model: whisper.Whisper
    :param audio_int16: Raw PCM samples as an int16 numpy array.
    :type audio_int16: numpy.ndarray
    :return: Stripped recognized French text.
    :rtype: str

    **Usage example**::

        model = load_whisper_model("base", device="cpu")
        if model:
            text = transcribe_whisper(model, audio_samples)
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
    )
    return (result.get("text") or "").strip()


def clean_llm_response(text: str) -> str:
    """
    Clean the LLM output by removing reasoning tags and trailing whitespace.

    Models like Qwen/DeepSeek may emit internal thoughts inside ``<think>...</think>``.
    This function removes such blocks to ensure JARVIS only speaks the clean final response.

    :param text: Raw text from the LLM.
    :type text: str
    :return: Cleaned response text.
    :rtype: str

    **Usage example**::

        clean = clean_llm_response("<think>Computing</think>At your service, Mr.")
    """
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned


def get_user_input_stream(stt_instance: SpeechToText | None = None) -> str:
    """
    Capture user input via real-time streaming speech recognition or keyboard entry.

    If a :class:`SpeechToText` instance is available, microphone audio is decoded
    incrementally and streamed live to the terminal as words are spoken.
    Otherwise, standard keyboard input is requested.

    :param stt_instance: Initialised SpeechToText recogniser.
    :type stt_instance: SpeechToText | None
    :return: Transcribed speech or typed text.
    :rtype: str

    **Usage example**::

        stt = SpeechToText()
        user_input = get_user_input_stream(stt)
    """
    if stt_instance is not None:
        try:
            return stt_instance.listen_user_turn(timeout_silence=1.2, allow_keyboard=True)
        except Exception as err:
            logger.error("Error during streaming STT: %s", err)

    try:
        return input("\nYou (speak or type): ").strip()
    except (KeyboardInterrupt, EOFError):
        return "exit"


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

            - Always respond in French, regardless of the language used by the user.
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

    Initialises the hologram overlay, speech-to-text listener, and text-to-speech engine.
    Continuously streams user input, queries the LangChain agent, and streams synthesized
    audio and console output synchronously.

    **Usage example**::

        if __name__ == "__main__":
            main()
    """
    # 1. Initialize Hologram
    hologram = None
    try:
        hologram = JarvisHologram()
        hologram.start()
        logger.info("Jarvis Hologram HUD initialized successfully.")
    except Exception as err:
        logger.warning("Hologram HUD initialization skipped: %s", err)

    # 2. Initialize Text-to-Speech
    tts = None
    try:
        tts = TextToSpeech(hologram=hologram)
        logger.info("Piper TTS engine initialized successfully.")
    except Exception as err:
        logger.error("Failed to initialize TTS engine: %s", err)

    # 3. Initialize Speech-to-Text
    whisper_model = load_whisper_model(WHISPER_MODEL_NAME, device=WHISPER_DEVICE)
    stt = None
    try:
        stt = SpeechToText(whisper_model=whisper_model)
        logger.info("Streaming STT engine with Whisper initialized successfully.")
    except Exception as err:
        logger.error("Failed to initialize streaming STT engine: %s", err)

    print("=" * 60)
    print("  J . A . R . V . I . S .   O n l i n e")
    print("=" * 60)

    try:
        while True:
            user_input = get_user_input_stream(stt)
            if not user_input or not user_input.strip():
                continue

            if user_input.lower().strip() in {"exit", "quit", "arret", "stop"}:
                farewell = "Shutting down JARVIS. Goodbye, Mr."
                if tts:
                    tts.speak(farewell, prefix="JARVIS: ")
                else:
                    print(f"JARVIS: {farewell}")
                break

            try:
                response = agent.invoke(
                    {"messages": [{"role": "user", "content": user_input}]}
                )
                raw_answer = response["messages"][-1].content
                answer = clean_llm_response(raw_answer)
            except Exception as err:
                logger.error("Agent execution error: %s", err)
                answer = "I encountered an internal error while processing your request, Mr."

            if not answer:
                answer = "Indeed, Mr."

            if tts:
                tts.speak(answer, prefix="JARVIS: ")
            else:
                print(f"JARVIS: {answer}")

    except KeyboardInterrupt:
        print("\nJARVIS session interrupted.")
    finally:
        if hologram:
            try:
                hologram.stop()
            except Exception as err:
                logger.debug("Error stopping hologram: %s", err)
        print("JARVIS offline.")


if __name__ == "__main__":
    main()
