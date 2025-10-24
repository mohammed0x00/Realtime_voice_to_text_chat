import pyttsx3

engine = pyttsx3.init()
engine.setProperty("rate", 185)      # words per minute
engine.setProperty("volume", 1.0)    # 0.0 to 1.0
engine.say("Hello! This is real-time text to speech in Python.")
engine.runAndWait()
