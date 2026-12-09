import pandas as pd

df = pd.read_csv("hf://datasets/npvinHnivqn/EnglishDictionary/ee.csv")
df.to_csv("english_dicitonary")