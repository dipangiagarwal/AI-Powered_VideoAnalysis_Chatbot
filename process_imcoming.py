import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import requests
import numpy as np
import joblib

def  create_embedding(text_list):
    r= requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input":  text_list
        # model is which we are using from ollama            
        # prompt is that sentence which we want to convert into vector
    })
    #print(r.json())
    embedding= r.json()["embeddings"]     #embeddings are basically vectors 
    #print(embedding[0:5])
    return embedding

def inference(prompt):
    r= requests.post("http://localhost:11434/api/generate", json={
        #"model": "deepseek-r1",
        "model": "llama3.2",
        "prompt":  prompt,
        "stream": False
        # model is which we are using from ollama            
        # prompt is that sentence which we want to convert into vector
    })

    response= r.json()
    print(response)
    return response

df= joblib.load("embeddings.joblib")

incoming_query= input("ask a question: ")
question_embedding = create_embedding([incoming_query])[0]
#rint(question_embedding)

# find similarities of question_embeddings with other embeddings

print(np.vstack(df["embedding"].values)) #when we do ".values" we get the data in the form of numpy array , when we do "np.vstack" it will create a 2D vector
print(np.vstack(df["embedding"]).shape)
similarity= cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()
#print(similarity)
top_results= 5
max_indx= similarity.argsort()[::-1][0:top_results]
print(max_indx)
new_df= df.loc[max_indx]
#print(new_df[["title", "video_no","text"]])
# np.argmax : basically it gives the index for the maxmimum value
#similarity.argsort()

prompt = f'''
here are video subtitle chunks containing video_titile, video_no, start time in seconds,end time in seconds, the text at that time :

{new_df[["title", "video_no", "start", "end", "text"]].to_json(orient="records")} 

#to_json is a python method which help to create json file
------------------------------------------------------------------------------------------

"{incoming_query}"
User asked this question related to the video chunks, you have to answer in human way(don't mention the above format, its just for you) where snd how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user ask any unrelevant question, tell him that you can only answer the questions related to the course
'''
with open("prompt.txt", "w") as f:
    f.write(prompt)

response=  inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item["title"], item["video_no"], item["text"], item["start"], item["end"])

