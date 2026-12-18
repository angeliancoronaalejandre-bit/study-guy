from pypdf import PdfReader
import anthropic

client = anthropic.Anthropic()


def read_pdf(path):
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text())
    return pages


def make_chunks(pages):
    chunks = []
    page_number = 1
    for text in pages:
        chunks.append({"page": page_number, "text": text})
        page_number = page_number + 1
    return chunks


def score(question, text):
    count = 0
    for word in question.lower().split():
        word = word.strip("¿?¡!.,")
        if len(word) >= 3 and word in text.lower():
            count = count + 1
    return count


def find_best_chunk(question, chunks):
    best = None
    for chunk in chunks:
        if best is None or score(question, chunk["text"]) > score(question, best["text"]):
            best = chunk
    return best


def ask(question, chunks):
    best = find_best_chunk(question, chunks)
    if score(question, best["text"]) == 0:
        return "No encontré eso en tu PDF."

    prompt = f"""Responde la pregunta usando SOLO este texto de la página {best["page"]}.
Si la respuesta no está en el texto, di que no lo sabes.
Empieza con "Según la página {best["page"]}, ...".

Texto:
{best["text"]}

Pregunta: {question}"""

    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

def summarize(chunk):
    prompt = f"""Act as an expert teacher whose only goal is to help a student understand and remember this text.

Write a summary in Spanish:
- Use 3 to 5 short bullet points.
- Explain the ideas in simple words.
- End with one everyday example or comparison that makes the main idea easy to remember.

Texto de la página {chunk["page"]}:
{chunk["text"]}"""


    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
pages = read_pdf("clase.pdf")
chunks = make_chunks(pages)
# print(ask("¿Qué es RAG?", chunks))
# print()
# print(ask("¿Qué hace un agente de IA?", chunks))
# print()
# print(ask("¿Cuál es la capital de Francia?", chunks))

print(summarize(chunks[1]))   # page 2: aprendizaje automático