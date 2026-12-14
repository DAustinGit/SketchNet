import requests

url = "https://en.wikipedia.org/w/api.php"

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
    "exintro": True          # Set to False if you want the full article text
}

response = requests.get(url, headers=headers, params=params)
response.raise_for_status()
data = response.json()

pages = data.get("query", {}).get("pages", {})

for page_id, page in pages.items():
    print(f"Title: {page['title']}")
    print(f"Sample: {page.get('extract', '')[:250]}...\n")

    