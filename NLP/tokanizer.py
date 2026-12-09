import pandas as pd
import string
df = pd.read_csv("english_dictionary.csv")
df = df.drop(columns=["definition"])
#df = df.drop(columns=["ID","Name","InChI","InChIKey", "Ocurrences","Group", "SMILES"])

def Tokanize_string(text:str):
    words = text.lower().rsplit(" ")
    clean_words = [word.strip(string.punctuation) for word in words]
    tokens=[]
    for words in clean_words:
        tokens.append(df.loc[df['word'] == words, 'index'].values)
        print (df.loc[df['word'] == words, 'word'])
    print (tokens)



Tokanize_string("tried")