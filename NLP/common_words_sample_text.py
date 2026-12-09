
import pandas as pd
import string
import time

file_path = 'sample_text2.txt'

with open(file_path, 'r', encoding="utf-8") as file:
    text = file.read()

print(text)
df = pd.read_csv("vocabulary_with_usage.csv", index_col=0)

df = df.reset_index(drop=True)
def word_in_dict(text:str):
    words = text.lower().rsplit(" ")
    clean_words = [word.strip(string.punctuation) for word in words]
    counts = pd.Series(clean_words).value_counts()
    #df["usage"] += df["word"].map(counts).fillna(0).astype(int)
    clean_words = [s for s in clean_words if s.isascii()]
    clean_words = [s for s in clean_words if s.isalpha()]
    for word in clean_words:
        mask = df["word"] == word
        if mask.any():
            df.loc[mask, "usage"] += 1
        else:
            df.loc[len(df)] = {"word": word, "usage": 1}
          
word_in_dict(text)
df.to_csv("vocabulary_with_usage.csv", index=True)