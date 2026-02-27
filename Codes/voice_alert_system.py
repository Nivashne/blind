import os
import time
from gtts import gTTS
import pygame

from english_alerts import english_alerts
from marathi_alerts import marathi_alerts
from hindi_alerts import hindi_alerts

# Initialize pygame mixer once
pygame.mixer.init()

voice_alerts = [
    {"en": english_alerts},
    {"mr": marathi_alerts},
    {"hi": hindi_alerts}
]

_last_alert = None
_last_time = 0
COOLDOWN = 3   # seconds between same alerts


def generate_voice_alert(language_index, sign_name):
    global _last_alert, _last_time

    language_dict = voice_alerts[language_index]
    language_name = list(language_dict.keys())[0]
    language_alerts = language_dict[language_name]

    # Skip if sign not present
    if sign_name not in language_alerts:
        return

    # Avoid repeating same alert too fast
    current_time = time.time()
    if sign_name == _last_alert and current_time - _last_time < COOLDOWN:
        return

    _last_alert = sign_name
    _last_time = current_time

    alert_message = language_alerts[sign_name]

    try:
        filename = "speech.mp3"

        # Generate speech file
        speech = gTTS(text=alert_message, lang=language_name, slow=False)
        speech.save(filename)

        # Play audio
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()

        # Wait until playback finishes
        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)

        # 🔥 IMPORTANT FIX FOR WINDOWS FILE LOCK
        pygame.mixer.music.stop()
        pygame.mixer.music.unload()

        # Delete file safely
        try:
            os.remove(filename)
        except PermissionError:
            pass

    except Exception as e:
        print("Voice alert error:", e)


def display_alert_menu():
    print("Select language:")
    for i, language_dict in enumerate(voice_alerts, start=1):
        language_name = list(language_dict.keys())[0]
        print(f"{i}. {language_name}")


def get_language_name(index):
    return list(voice_alerts[index - 1].keys())[0]