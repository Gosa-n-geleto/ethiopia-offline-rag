import fitz

doc = fitz.open("data/raw/grade12_physics.pdf")
print("Total pages:", len(doc))

empty_pages = sum(1 for page in doc if len(page.get_text("text").strip()) < 30)
print("Pages with almost no text:", empty_pages)

print("\n=== PDF TABLE OF CONTENTS ===")
for item in doc.get_toc()[:25]:
    print(item)

print("\n=== SAMPLE PAGE (PDF Page 30) ===")
if len(doc) >= 30:
    print(doc[29].get_text("text")[:1500])
