
from groq import Groq
import os
import re

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

def clean_chunk_text(text):
    """
    Clean markdown formatting from chunk text
    So LLM can read it clearly

    REMOVES:
    ##### headings
    [link text](url)
    (https://...)
    * bullet points
    Extra whitespace
    """

    # Remove markdown headings like #####
    text = re.sub(r"#{1,6}\s*", "", text)

    # Remove markdown links [text](url)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)",
                  r"\1", text)

    # Remove bare URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove bullet points
    text = re.sub(r"^\s*[\*\-]\s*", "", text,
                  flags=re.MULTILINE)

    # Fix extra spaces and newlines
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n+", "\n", text)

    return text.strip()


def build_prompt(question, chunks):
    """
    Build RAG prompt
    Combines legal chunks + question
    into structured prompt for LLM
    """

    # Format each chunk as a source
    context_parts = []

    for i, chunk in enumerate(chunks):
        # Get chunk text and clean it
        raw_text = chunk.get("chunk", "")
        clean_text = clean_chunk_text(raw_text)

        # Skip if chunk is too short after cleaning
        if len(clean_text.split()) < 10:
            continue

        title    = chunk.get("title", "Unknown")
        category = chunk.get("category", "Unknown")

        context_parts.append(
            f"SOURCE {i+1}:\n"
            f"Title: {title}\n"
            f"Category: {category}\n"
            f"Content: {clean_text[:800]}"
        )

    # Join all sources with separator
    context = "\n\n---\n\n".join(context_parts)

    # Build prompt
    # IMPORTANT: Less strict rules!
    # LLM can use general knowledge too
    prompt = f"""You are a helpful legal assistant.
Use the legal document sources below to answer
the question. Give a clear detailed answer.

If the sources contain relevant information,
use them and mention which source.
If sources are partially relevant,
use what is available and explain clearly.

LEGAL SOURCES:
{context}

QUESTION: {question}

Provide a clear and helpful answer:"""

    return prompt


def generate_answer(
    question,
    chunks,
    model      ="llama-3.3-70b-versatile",
    temperature=0.1,
    max_tokens =1000,
    top_p      =0.9
):
    """
    Generate answer using Groq LLM
    """

    # Build formatted prompt
    prompt = build_prompt(question, chunks)

    # Call Groq API
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert legal assistant "
                    "with deep knowledge of criminal law. "
                    "Always provide helpful, clear answers "
                    "based on the provided legal sources. "
                    "Never say you cannot find information "
                    "if the sources contain relevant content."
                )
            },
            {
                "role"   : "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens =max_tokens,
        top_p      =top_p
    )

    answer = response.choices[0].message.content
    return answer


def extract_chunks(search_results):
    """
    Convert Weaviate results to
    simple list of dictionaries
    """
    chunks = []
    for obj in search_results.objects:
        chunks.append(obj.properties)
    return chunks
