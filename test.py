from dotenv import load_dotenv
import os
from langchain_community.utilities import SerpAPIWrapper
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
# from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage,ToolMessage
import json
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

messages = []

# ✅ Load API key
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
if not SERPAPI_API_KEY:
    raise ValueError("❌ SERPAPI_API_KEY not found. Please check your .env file.")

# ✅ Load and process PDF
pdf_path = "scholarship_info.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(pages)

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vectorstore = FAISS.from_documents(docs, embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# ✅ Set up LLM and RAG chain
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

# ✅ Define tools using modern `@tool` decorator
@tool
def pdf_scholarship_search(query: str) -> str:
    """Answer scholarship-related questions using the loaded PDF."""
    return rag_chain.invoke(query)["result"]

# @tool
# def web_search(query: str) -> str:
#     """Search the web using SerpAPI for up-to-date information."""
#     search = SerpAPIWrapper(serpapi_api_key=SERPAPI_API_KEY)
#     return search.run(query)
@tool
def web_search(query: str) -> str:
    """Search the web using SerpAPI for up-to-date information."""
    try:
        search = SerpAPIWrapper(serpapi_api_key=SERPAPI_API_KEY)
        return search.run(query)
    except Exception as e:
        return f"❌ Failed to search the web: {str(e)}"


# ✅ Bind tools to LLM
llm_with_tools = llm.bind_tools([pdf_scholarship_search, web_search])

# ✅ Interactive loop
print("\n🎓 Welcome to the Scholarship Assistant!")
print("Type your question below (or type 'exit' to quit):")

messages = []

while True:
    user_input = input("\n🧠 Your question: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("👋 Exiting. Good luck with your scholarships!")
        break

    # 1. Add user input
    messages.append(HumanMessage(content=user_input))

    # 2. LLM decides what to do
    ai_message = llm_with_tools.invoke(messages)
    messages.append(ai_message)

    # 3. If tool call, run tool and append result
    if ai_message.tool_calls:
        for call in ai_message.tool_calls:
            tool_name = call["name"]
            tool_args = call["args"]

            if tool_name == "web_search":
                tool_output = web_search.invoke(tool_args)
            elif tool_name == "pdf_scholarship_search":
                tool_output = pdf_scholarship_search.invoke(tool_args)
            else:
                tool_output = f"Unknown tool: {tool_name}"

            # 4. Append tool result as a message
            messages.append(ToolMessage(tool_call_id=call["id"], content=tool_output))

        # 5. Ask LLM to give final answer using tool result
        final_response = llm_with_tools.invoke(messages)
        print("\n📌 Answer:")
        print(final_response.content)
        messages.append(final_response)

    else:
        # No tool needed — just print answer
        print("\n📌 Answer:")
        print(ai_message.content)