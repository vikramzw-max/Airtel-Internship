from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model="llama3.2") 

vectorstore = Chroma(
    persist_directory="cricket_embeddings",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 15, "lambda_mult": 0.5}
)


contextualize_q_system_prompt = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

# SYSTEM PROMPT 2: Answers the question using the retrieved context
qa_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI cricket assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context, say: "I could not find the answer in the document."
""",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)

print("Cricket Chatbot Ready! (Press 0 to exit)")
chat_history = []

while True:
    query = input("\nYou: ")
    if query == "0":
        break
    if not query.strip():
        continue

    # Step 1: Contextualize the query if there is history
    if chat_history:
        condense_prompt = contextualize_q_prompt.invoke({
            "chat_history": chat_history,
            "question": query
        })
        search_query = llm.invoke(condense_prompt).strip()
    else:
        search_query = query

    # Step 2: Retrieve documents using the rephrased search query
    docs = retriever.invoke(search_query)
    context = "\n\n".join([d.page_content for d in docs])

    # Step 3: Generate the final answer
    final_prompt = qa_prompt.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": query
    })

    response = llm.invoke(final_prompt)
    print(f"\nAI: {response}")

    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response))