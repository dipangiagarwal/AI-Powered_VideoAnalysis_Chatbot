#speech to text
import whisper
import json
model= whisper.load_model("large-v2")
#the lower code is to convert the text from hindi to english
result = model.transcribe(audio= "audios/output.mp3", language="hi", 
                          task = "translate",
                          word_timestamps= False)
#print(result["segments"])

chunks=[]
for segment in result["segments"]:
    chunks.append({"start": segment["start"], "end": segment["end"], "text": segment["text"]})

with open("output.json", "w") as f:
    json.dump(chunks,f)