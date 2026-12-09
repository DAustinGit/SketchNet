import requests
import pandas as pd
import string
import time
url = "https://en.wikipedia.org/w/api.php"
df = pd.read_csv("vocabulary_with_usage.csv", index_col=0)

#df = df.drop(columns=["definition"])
#df["usage"] = 0
num_requests = 400
#df = pd.DataFrame({ "word":[], "usage":[]})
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
          
headers = {
    "User-Agent": "TestSampleCollector/1.0 (daniel_austin1996@hotmail.com)"
}

params = {
    "action": "query",
    "format": "json",
    "generator": "random",
    "grnnamespace": 0,       # 0 = main articles only
    "grnlimit": 5,           # Number of samples (up to 500 for bots/logged-in, 20 for extracts)
    "prop": "extracts",
    "explaintext": True,     # Plain text instead of HTML
    "exintro": False          # Set to False if you want the full article text
}
for i in range(num_requests):
    response = requests.get(url, headers=headers, params=params)
    response.raise_for_status()
    data = response.json()
    pages = data.get("query", {}).get("pages", {})
    for page_id, page in pages.items():
        print(f"Title: {page['title']}")
        page = page.get('extract', '')[:250]
        print(page)
        word_in_dict(page)
    time.sleep(3)

df.to_csv("vocabulary_with_usage.csv", index=True)

