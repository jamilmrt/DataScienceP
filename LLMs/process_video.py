# Convert the video to text
import os
import subprocess

audio_dir = "LLMs/audio"

# 1. Create the output directory if it doesn't exist
os.makedirs(audio_dir, exist_ok=True) 

files = os.listdir("LLMs/videos")
for file in files:
    print(file)
    tutorial_number = file.split("_")[0].split(" #")[0]
    file_name = file.split(" ")[0]
    # Convert the video to audio
    # audio_file = f"LLMs/audio/{tutorial_number}.wav"
    subprocess.run(["ffmpeg", "-i", f"LLMs/videos/{file}", f"LLMs/audio/{tutorial_number}_{file_name}.mp3"])