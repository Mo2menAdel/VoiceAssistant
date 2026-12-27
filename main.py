import os
from dotenv import load_dotenv
import os
import tempfile
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write, read
from openai import OpenAI

# Loads variables from a .env file into the environment
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Initialize the OpenAI client (automatically uses OPENAI_API_KEY env var)
client = OpenAI()

# Audio recording settings
SAMPLE_RATE = 44100  # CD quality

# Keep conversation history so the AI remembers context
messages = [
    {"role": "system", "content": "You are a helpful, concise voice assistant. Keep answers brief and conversational."}
]


def record_audio(filename, fs=SAMPLE_RATE):
    """Records audio from the microphone and saves it as a WAV file."""
    print("\n🎙️  Listening...")
    chunks = []

    def capture_audio(indata, frames, time, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=fs, channels=1, dtype='int16', callback=capture_audio):
        input("Press ENTER to stop recording...")

    if not chunks:
        raise RuntimeError("No audio was captured.")

    recording = np.concatenate(chunks, axis=0)
    write(filename, fs, recording)
    print("✅ Done listening.")


def speech_to_text(filename):
    """Transcribes audio file to text using OpenAI Whisper."""
    with open(filename, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file
        )
    return transcript.text


def get_ai_response(user_text):
    """Sends text to GPT and returns the text reply."""
    messages.append({"role": "user", "content": user_text})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})
    return reply


def text_to_speech(text, output_filename):
    """Converts text to speech and plays it through the speakers."""
    response = client.audio.speech.create(
        model="tts-1",
        voice="nova",  # Options: alloy, echo, fable, onyx, nova, shimmer
        input=text,
        response_format="wav"
    )
    response.stream_to_file(output_filename)

    # Play the audio
    fs, data = read(output_filename)
    sd.play(data, fs)
    sd.wait()


def main():
    print("🤖 Voice Assistant Ready! Press ENTER to speak, then ENTER again to stop recording, or type 'q' to quit.")

    with tempfile.TemporaryDirectory() as tmpdir:
        input_wav = os.path.join(tmpdir, "input.wav")
        output_wav = os.path.join(tmpdir, "output.wav")

        while True:
            cmd = input("\nPress [Enter] to talk (or 'q' to quit): ")
            if cmd.strip().lower() == 'q':
                print("Goodbye!")
                break

            # 1. Record user's voice
            record_audio(input_wav)

            # 2. Convert speech to text
            user_text = speech_to_text(input_wav)
            print(f"🧑 You: {user_text}")

            if not user_text.strip():
                print("⚠️  Didn't catch that. Try again.")
                continue

            # 3. Get AI response
            ai_reply = get_ai_response(user_text)
            print(f"🤖 AI: {ai_reply}")

            # 4. Speak the response
            text_to_speech(ai_reply, output_wav)


if __name__ == "__main__":
    main()
