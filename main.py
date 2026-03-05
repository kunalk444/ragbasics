from sentence_transformers import SentenceTransformer
import numpy as np

def cosine_similarity(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))



model = SentenceTransformer("all-MiniLM-L6-v2")

vector_list = []

text = "My name is kunal.I have completed my bca.I am eager in building fullstack projects. i love dsa too.heehe have a nice day"

splittxt = text.split(".")

for i in range(0,len(splittxt)):
    embedding = model.encode(splittxt[i])
    vector_list.append(embedding)

qs = "What is kunal excited about?"
qsembed = model.encode(qs)

scores = []

for vc in vector_list:
    scores.append(cosine_similarity(qsembed,vc))

print(splittxt[scores.index(max(scores))])

