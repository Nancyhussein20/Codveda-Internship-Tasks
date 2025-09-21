"""
Web Scraping Script
-------------------
Scrapes book data (title, price, availability, rating, link) 
and saves it into a CSV file.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd

BASE_URL = "http://books.toscrape.com/catalogue/page-{}.html"
books_data = []

for page_num in range(1, 51):
    url = BASE_URL.format(page_num)
    response = requests.get(url)

    if response.status_code != 200:
        break

    soup = BeautifulSoup(response.text, "html.parser")
    books = soup.find_all("article", class_="product_pod")

    for book in books:
        title = book.h3.a["title"]
        price = book.find("p", class_="price_color").get_text()
        availability = book.find("p", class_="instock availability").get_text(strip=True)
        rating = book.p["class"][1]
        link = "http://books.toscrape.com/catalogue/" + book.h3.a["href"]

        books_data.append({
            "Title": title,
            "Price": price,
            "Availability": availability,
            "Rating": rating,
            "Link": link
        })

df = pd.DataFrame(books_data)
df.to_csv("all_books.csv", index=False)

print(f"✅ Scraping complete! {len(books_data)} books saved to all_books.csv")
