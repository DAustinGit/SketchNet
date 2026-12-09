
import pandas as pd
from collections import Counter

df = pd.read_csv("vocabulary_with_usage.csv")
def get_pair_counts(words):
    pairs = Counter()

    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge_pair(pair, words):
    new_words = {}
    for word, freq in words.items():
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        new_words[tuple(out)] = freq
    return new_words

def is_common(w, f):
    return (len(w) < 4 and f > 100) or f > 400

def train_bpe(word_counts, num_merges):
    common_words_list = [w for w,f in word_counts.items() if is_common(w,f)]
    print(common_words_list)
    charachters = {tuple(w) + ("</w>",): f for w, f in word_counts.items() if not is_common(w,f)}
    vocab = {sym: None for charchters in charachters for sym in charachters}
    merges = []

    for _ in range(num_merges):
        pairs = get_pair_counts(charachters)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        charachters = merge_pair(best, charachters)
        new_token = best[0] + best[1]
        vocab.setdefault(new_token, None)
        merges.append (new_token)

    #merges.append(common_words_list)        
    tokens = [t.replace("</w>", "") for t in merges]
     # strip the marker
    subwords = list(dict.fromkeys(t for t in tokens if t))
    return subwords+common_words_list

def process_data(df):
    df_subwords = pd.DataFrame({'subwords':[], 'index':[]})
    df = df.drop(columns=['index'])
    print(df.head)
    df_common_words = df[df["usage"]>=1]
    common_words = dict(zip(df_common_words['word'], df_common_words['usage']))
    print (common_words)
    merges = train_bpe(common_words, 2000)
    #for subwords in merges:
        #df_subwords.loc[len(df)] = {"subwordword": word, "usage": 1}
    print ("subwords")
    print(merges)
    return merges

subwords = process_data(df)
df_subwords = pd.DataFrame({'subwords':subwords})
print(df_subwords.head)
df_subwords.to_csv("subwords.csv", index=True)
