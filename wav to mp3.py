# -*- coding: utf-8 -*-
"""
Created on Thu Dec  5 01:49:28 2024

@author: aidan kim
"""

import os
from pydub import AudioSegment

# Path to the directory containing WAV files
processed_folder = 'processed_data'

# Output directory for MP3 files
output_folder = 'processed_data2'
os.makedirs(output_folder, exist_ok=True)  # Create the output folder if it doesn't exist

# Convert WAV to MP3
for file_name in os.listdir(processed_folder):
    if file_name.endswith(".wav"):
        wav_path = os.path.join(processed_folder, file_name)
        mp3_path = os.path.join(output_folder, file_name.replace(".wav", ".mp3"))

        try:
            # Load the WAV file
            audio = AudioSegment.from_wav(wav_path)

            # Export as MP3
            audio.export(mp3_path, format="mp3")
            print(f"Converted: {file_name} -> {mp3_path}")
        except Exception as e:
            print(f"Error converting {file_name}: {e}")

print("All WAV files have been converted to MP3 format.")
