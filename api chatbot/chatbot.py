from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline



class OfflineHFAPIChatbot:
    def __init__(self, api_response: dict):
        print("🤖 Initializing Hugging Face Offline Chatbot...")

        # Convert API JSON → text
        text = str(api_response)
        documents = [Document(page_content=text)]

        # Embeddings (offline)
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectorstore = FAISS.from_documents(documents, embeddings)
        retriever = vectorstore.as_retriever()

        # Load Hugging Face model
        model_name = "google/flan-t5-base"

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        hf_pipeline = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256
        )

        llm = HuggingFacePipeline(pipeline=hf_pipeline)

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You answer questions strictly using the provided API data."),
            ("human", "Context:\n{context}\n\nQuestion:\n{input}")
        ])

        doc_chain = create_stuff_documents_chain(llm, prompt)

        self.chain = create_retrieval_chain(
            retriever=retriever,
            combine_docs_chain=doc_chain
        )

        print("✓ Hugging Face chatbot ready")

    def ask(self, question: str) -> str:
        response = self.chain.invoke({"input": question})
        return response["answer"]
