"""
chains/chatbot_chain.py — Chat with Resume Feature
====================================================

WHAT IS A "CHAIN"?
  In LangChain, a "chain" is a pipeline:
    PROMPT → LLM → OUTPUT PARSER

  The pipe operator (|) connects the steps:
    chain = CHAT_PROMPT | llm | StrOutputParser()

  When you call chain.invoke({...}), it:
    1. Fills in the CHAT_PROMPT with your variables
    2. Sends the filled prompt to the LLM (AI model)
    3. Extracts the plain text from the AI's response (StrOutputParser)

WHAT THIS CHATBOT DOES:
  The user asks a question about their resume (e.g., "What skills am I missing?").
  We give the AI:
    - A relevant piece of the resume (retrieved using FAISS similarity search)
    - The conversation history (so the AI remembers what was already said)
    - The user's current question
  The AI answers in plain English.

WHY DO WE USE FAISS HERE TOO?
  The resume can be long. Instead of sending the entire resume with every question,
  we build a FAISS index from the resume and only send the MOST RELEVANT chunk.
  This saves tokens and makes answers more focused.
"""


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