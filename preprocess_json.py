# ollama is a free, open-source tool for running llm models locally on your computer

import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib  #used for parallel processing

#we are using ollama batch embeddings (taken from ollama api)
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

jsons = os.listdir("jsons")  #list all the jsons 
#print(jsons)
my_dict=[]
chunk_id=0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content= json.load(f)
    print(f" create embeddings for{json_file}")
    embeddings= create_embedding([c["text"] for c in content["chunks"]])  #list comprehension(creating a new list by applying some operation on the existing list) 
    # so in the above code we are creating list of strings(text) from the chunks dictionary
    for i, chunk in enumerate (content["chunks"]):
        chunk["chunk_id"]= chunk_id
        chunk["embedding"]= embeddings[i]
        chunk_id += 1
        my_dict.append(chunk)
        #if (i==5):  #read 5 chunks for now
        #   break
    #break    
# print(my_dict)

df= pd.DataFrame.from_records(my_dict)
# save this dataframe  , joblib.dump is used to save the model
joblib.dump(df, "embeddings.joblib")
#print(df)
