import speech_recognition as sr
import pyttsx3

# Initialize text-to-speech engine
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        audio = recognizer.listen(source)
    try:
        query = recognizer.recognize_google(audio)
        print(f"You said: {query}")
        return query
    except sr.UnknownValueError:
        print("Sorry, I didn't catch that.")
        return ""


import openai
import os
from dotenv import load_dotenv

# Loads variables from a .env file into the environment
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
openai.api_key = api_key

def ask_openai(question):
    response = openai.Completion.create(
        engine="text-davinci-003",
        prompt=question,
        max_tokens=100
    )
    return response['choices'][0]['text'].strip()

def assistant():
    speak("Hello! How can I assist you today?")
    while True:
        command = listen()
        if "exit" in command or "quit" in command:
            speak("Goodbye!")
            break
        elif command:
            # Use OpenAI for response
            response = ask_openai(command)
            print(f"Assistant: {response}")
            speak(response)


if __name__ == "__main__":
    assistant()