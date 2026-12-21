from app.services.text_splitter import split_text

sample_text = """
Artificial Intelligence is transforming modern industries.
Machine learning allows computers to learn from data.

Natural Language Processing helps computers understand human language.
Retrieval Augmented Generation combines retrieval systems with language models.

Vector databases store numerical representations of information.
These representations are called embeddings.
""" * 30

chunks = split_text(sample_text)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {index} ---")
    print(chunk[:150])
    print("Characters:", len(chunk))