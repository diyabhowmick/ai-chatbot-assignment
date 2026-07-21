from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain


class PDFChatbot:
    def __init__(self, pdf_text: str):
        print("🤖 Initializing chatbot...")

        chunks = self._split_text(pdf_text)
        documents = [Document(page_content=chunk) for chunk in chunks]

        embeddings = OpenAIEmbeddings()

        # Vector store
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=embeddings
        )

        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0
        )

        # ✅ REQUIRED prompt (new LangChain)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions using the provided document context."),
            ("human", "Context:\n{context}\n\nQuestion:\n{input}")
        ])

        document_chain = create_stuff_documents_chain(
            llm=llm,
            prompt=prompt
        )

        self.qa_chain = create_retrieval_chain(
            retriever=retriever,
            combine_docs_chain=document_chain
        )

        print("✓ Chatbot ready!")

    def _split_text(self, text: str, chunk_size: int = 1000):
        words = text.split()
        chunks, current_chunk, current_size = [], [], 0

        for word in words:
            current_chunk.append(word)
            current_size += len(word) + 1
            if current_size >= chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk, current_size = [], 0

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def ask(self, question: str) -> str:
        response = self.qa_chain.invoke({"input": question})
        return response["answer"]
