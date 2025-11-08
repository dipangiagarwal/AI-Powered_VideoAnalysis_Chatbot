#convert videos to mp3
import os
import subprocess

files= os.listdir("videos")
#print(files)
os.makedirs("audios", exist_ok=True)
for file in files:
    tutorial_number= file.split(".")[0].split(" #")[1]
    file_name= file.split(" #")[0]
    print(tutorial_number, file_name)
    # the above lines are needed when we have the number for the video
    subprocess.run(["ffmpeg","-i", f"VIDEOS/{file}", f"audios/{tutorial_number}_{file_name}.mp3"])