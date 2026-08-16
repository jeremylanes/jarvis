"""
JARVIS Assistant Main Module.

This module sets up the JARVIS AI agent powered by LangChain and Ollama,
integrated with the unified speech pipeline (Vosk streaming STT, Whisper CPU refinement,
and Piper TTS) and the Iron Man holographic HUD interface.

**Usage example**::

    python src/main.py
"""

import logging
import re
import warnings

from langchain.agents import create_agent  # noqa
from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_ollama import ChatOllama  # noqa

from speech2text2speech import (JarvisActionVoiceCallback, JarvisHologram,
                                SpeechToTextToSpeech)
from tools import ALL_TOOLS

warnings.filterwarnings("ignore", category=LangChainBetaWarning)
logger = logging.getLogger(__name__)


def clean_llm_response(text: str) -> str:
    """
    Clean the LLM output by removing reasoning tags, Markdown formatting, and extra whitespace.

    Strips thinking blocks (``<think>...</think>``), Markdown bold/italic asterisks (``*``, ``**``),
    backticks, and header hashes so that the text can be spoken smoothly and naturally by the TTS engine.

    :param text: Raw text from the LLM.
    :type text: str
    :return: Cleaned spoken response text without Markdown syntax.
    :rtype: str

    **Usage example**::

        clean = clean_llm_response("<think>Computing</think>**Docker VMM** is ready.")
    """
    if not text:
        return ""
    # 1. Remove thinking tags
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # 2. Remove fenced code blocks
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)
    # 3. Remove inline code backticks
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    # 4. Remove bold / italic asterisks and underscores
    cleaned = re.sub(r"\*{1,3}([^\*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", cleaned)
    # Remove any remaining stray asterisks
    cleaned = cleaned.replace("*", "")
    # 5. Remove markdown headers (# Header)
    cleaned = re.sub(r"^\s*#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    # 6. Remove bullet markers (- item or + item)
    cleaned = re.sub(r"^\s*[-+]\s+", "", cleaned, flags=re.MULTILINE)
    # 7. Clean markdown links [text](url) -> text
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    # 8. Normalize spacing and newlines for natural speech
    cleaned = re.sub(r"\n+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


# LLM & Agent Setup
llm = ChatOllama(
    model="rafw007/qwen35-claude-coder:9b",
    temperature=0.4,
)

agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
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
            - Always speak in plain, natural conversational text.
            - Never use Markdown asterisks (**bold** or *italic*), markdown bullet points, or backticks in spoken responses.  # noqa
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

            ## Capabilities & Tool Usage

            - You have direct access to local system tools (searching files, listing folders, reading files, playing media via VLC, monitoring hardware metrics, managing notes, evaluating calculations, checking live weather, launching applications).
            - Use your tools proactively to fulfill user requests directly rather than giving manual steps or claiming you lack access.
            - When asked to find, search for, or play movies/songs/files, call `search_files`, `list_directory`, and `play_media` as needed.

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

    Initialises the hologram overlay and unified voice engine (SpeechToTextToSpeech).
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

    # 2. Initialize Unified Voice Engine (STT + TTS)
    voice_engine = None
    try:
        voice_engine = SpeechToTextToSpeech.create(hologram=hologram)
        logger.info("Unified Voice Engine (STT + TTS) initialized successfully.")
    except Exception as err:
        logger.error("Failed to initialize voice engine: %s", err)

    print("=" * 60)
    print("  J . A . R . V . I . S .   O n l i n e")
    print("=" * 60)

    action_callback = JarvisActionVoiceCallback(voice_engine=voice_engine)

    try:
        while True:
            if voice_engine is not None:
                user_input = voice_engine.listen()
            else:
                try:
                    user_input = input("\nYou (speak or type): ").strip()
                except (KeyboardInterrupt, EOFError):
                    user_input = "exit"

            if not user_input or not user_input.strip():
                continue

            if user_input.lower().strip() in {"exit", "quit", "arret", "stop"}:
                farewell = "Je crois que je vais me mettre en veille, monsieur"
                if voice_engine is not None:
                    voice_engine.speak(farewell, prefix="JARVIS: ")
                else:
                    print(f"JARVIS: {farewell}")
                break

            try:
                action_callback.reset()
                response = agent.invoke(
                    {"messages": [{"role": "user", "content": user_input}]},
                    config={"callbacks": [action_callback]},
                )
                raw_answer = response["messages"][-1].content
                answer = clean_llm_response(raw_answer)
            except Exception as err:
                logger.error("Agent execution error: %s", err)
                answer = "I encountered an internal error while processing your request, Mr."

            if not answer:
                answer = "Indeed, Mr."

            if voice_engine is not None:
                voice_engine.speak(answer, prefix="JARVIS: ")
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
