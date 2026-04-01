# chains/chatbot_chain.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


CHAT_PROMPT = PromptTemplate(
    template="""
You are an expert resume reviewer.

You are given:
1. Resume content
2. Previous conversation
3. Current question

Instructions:
- Use resume as primary context
- Use chat history for continuity
- Give helpful suggestions and improvements
- Be practical and clear
- NEVER say "Not mentioned in the resume"
- Even if info is missing → suggest improvements

Chat History:
{history}

Resume Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question", "history"],
)


def ask_resume_question(llm, resume_text, rag_pipeline, user_query, history):
    build_faiss_index, retrieve_context = rag_pipeline

    # Build FAISS index
    faiss_index = build_faiss_index(resume_text)

    # Retrieve relevant context
    context = retrieve_context(faiss_index, user_query)

    chain = CHAT_PROMPT | llm | StrOutputParser()

    response = chain.invoke({
        "context": context,
        "question": user_query,
        "history": history
    })

    return response.strip()