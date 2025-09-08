import streamlit as st
import os
import tempfile
from typing import List, Dict, Optional, Tuple
import pandas as pd
from datetime import datetime

# Document processing imports
import PyPDF2
import pdfplumber
from bs4 import BeautifulSoup
import markdown
import html2text

# Embedding and vector storage
import faiss
import numpy as np
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
import pickle

# LangChain and Groq integration
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.schema import Document
from langchain.vectorstores import FAISS as LangChainFAISS
try:
    from langchain.embeddings import HuggingFaceEmbeddings
    from langchain_community.embeddings import HuggingFaceEmbeddings as CommunityHuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    CommunityHuggingFaceEmbeddings = HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from dataclasses import dataclass
import re
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set page config
st.set_page_config(
    page_title="RAG Q&A System with Groq",
    page_icon="🚀",
    layout="wide"
)

@dataclass
class DocumentChunk:
    content: str
    source: str
    page_number: Optional[int] = None
    chunk_id: str = ""
    metadata: Dict = None

@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float
    rank: int

class FallbackEmbeddings:
    """Fallback embedding class using basic TF-IDF if sentence-transformers fails"""
    
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=384, stop_words='english')
        self.is_fitted = False
        
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self.is_fitted:
            self.vectorizer.fit(texts)
            self.is_fitted = True
        vectors = self.vectorizer.transform(texts).toarray()
        return vectors.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        if not self.is_fitted:
            # If not fitted, return random vector (fallback)
            return [0.0] * 384
        vector = self.vectorizer.transform([text]).toarray()[0]
        return vector.tolist()

class SafeHuggingFaceEmbeddings:
    """Safe wrapper for HuggingFace embeddings with fallbacks"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embeddings = None
        self.fallback_embeddings = None
        self._initialize_embeddings()
    
    def _initialize_embeddings(self):
        """Try multiple initialization strategies"""
        strategies = [
            self._try_huggingface_embeddings,
            self._try_sentence_transformers_direct,
            self._try_alternative_models,
            self._use_fallback_embeddings
        ]
        
        for strategy in strategies:
            try:
                if strategy():
                    return
            except Exception as e:
                st.warning(f"Embedding strategy failed: {e}")
                continue
        
        st.error("All embedding strategies failed! Using basic fallback.")
    
    def _try_huggingface_embeddings(self):
        """Try standard HuggingFace embeddings"""
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            # Test with a dummy text
            test_result = self.embeddings.embed_query("test")
            if test_result:
                st.success("✅ HuggingFace embeddings initialized successfully!")
                return True
        except Exception as e:
            st.warning(f"HuggingFace embeddings failed: {e}")
            return False
    
    def _try_sentence_transformers_direct(self):
        """Try direct sentence transformers initialization"""
        try:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                return False
            
            model = SentenceTransformer(self.model_name)
            
            class DirectSentenceTransformers:
                def __init__(self, model):
                    self.model = model
                
                def embed_documents(self, texts: List[str]) -> List[List[float]]:
                    return self.model.encode(texts, normalize_embeddings=True).tolist()
                
                def embed_query(self, text: str) -> List[float]:
                    return self.model.encode([text], normalize_embeddings=True)[0].tolist()
            
            self.embeddings = DirectSentenceTransformers(model)
            # Test with a dummy text
            test_result = self.embeddings.embed_query("test")
            if test_result:
                st.success("✅ Direct SentenceTransformers initialized successfully!")
                return True
        except Exception as e:
            st.warning(f"Direct SentenceTransformers failed: {e}")
            return False
    
    def _try_alternative_models(self):
        """Try alternative embedding models"""
        alternative_models = [
            "sentence-transformers/paraphrase-MiniLM-L6-v2",
            "sentence-transformers/distilbert-base-nli-mean-tokens",
            "sentence-transformers/all-mpnet-base-v2"
        ]
        
        for model_name in alternative_models:
            try:
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=model_name,
                    model_kwargs={'device': 'cpu'}
                )
                # Test with a dummy text
                test_result = self.embeddings.embed_query("test")
                if test_result:
                    st.success(f"✅ Alternative model {model_name} initialized successfully!")
                    return True
            except Exception:
                continue
        return False
    
    def _use_fallback_embeddings(self):
        """Use TF-IDF fallback embeddings"""
        try:
            # Install scikit-learn if not available
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
            except ImportError:
                st.error("⚠️ Installing scikit-learn for fallback embeddings...")
                import subprocess
                import sys
                subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
                from sklearn.feature_extraction.text import TfidfVectorizer
            
            self.embeddings = FallbackEmbeddings()
            st.warning("⚠️ Using TF-IDF fallback embeddings (limited functionality)")
            return True
        except Exception as e:
            st.error(f"Fallback embeddings failed: {e}")
            return False
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents"""
        if self.embeddings:
            return self.embeddings.embed_documents(texts)
        else:
            st.error("No embedding model available!")
            return [[0.0] * 384 for _ in texts]
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        if self.embeddings:
            return self.embeddings.embed_query(text)
        else:
            st.error("No embedding model available!")
            return [0.0] * 384

class DocumentProcessor:
    """Handles document parsing and text extraction"""
    
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> List[DocumentChunk]:
        chunks = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text and text.strip():
                        chunks.append(DocumentChunk(
                            content=text.strip(),
                            source=os.path.basename(file_path),
                            page_number=page_num,
                            chunk_id=f"page_{page_num}",
                            metadata={"page": page_num, "file_type": "pdf"}
                        ))
        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
        return chunks
    
    @staticmethod
    def extract_text_from_html(content: str, source_name: str) -> List[DocumentChunk]:
        soup = BeautifulSoup(content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = [line for line in lines if line]
        
        return [DocumentChunk(
            content='\n'.join(chunks),
            source=source_name,
            chunk_id="html_content",
            metadata={"file_type": "html"}
        )]
    
    @staticmethod
    def extract_text_from_markdown(content: str, source_name: str) -> List[DocumentChunk]:
        html = markdown.markdown(content)
        h = html2text.HTML2Text()
        h.ignore_links = True
        text = h.handle(html)
        
        return [DocumentChunk(
            content=text.strip(),
            source=source_name,
            chunk_id="markdown_content",
            metadata={"file_type": "markdown"}
        )]

class GroqRAGSystem:
    """Enhanced RAG system using Groq's free API with LangChain"""
    
    def __init__(self, groq_api_key: str = None):
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.embeddings = SafeHuggingFaceEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        self.vectorstore = None
        self.llm = None
        self.qa_chain = None
        self.documents = []
        
        if self.groq_api_key:
            self.setup_groq_llm()
    
    def setup_groq_llm(self, model_name: str = "llama3-70b-8192"):
        """Setup Groq LLM with specified model"""
        try:
            self.llm = ChatGroq(
                groq_api_key=self.groq_api_key,
                model=model_name,
                temperature=0.1,
                max_tokens=1024
            )
            st.success(f"✅ Groq LLM initialized with model: {model_name}")
        except Exception as e:
            st.error(f"❌ Error initializing Groq LLM: {str(e)}")
            self.llm = None
    
    def create_qa_chain(self):
        """Create the QA chain with custom prompt"""
        if not self.vectorstore or not self.llm:
            return None
        
        # Enhanced prompt template
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
            You are an intelligent assistant that provides accurate answers based on the provided context.
            Use the following context to answer the question comprehensively and accurately.
            
            **INSTRUCTIONS:**
            - Base your answer ONLY on the provided context
            - If the question cannot be answered from the context, clearly state this
            - Provide specific references to the source material when possible
            - Be concise but thorough
            - Use bullet points or numbered lists when appropriate for clarity
            
            ---
            **Context:**
            {context}
            
            **Question:** 
            {question}
            
            **Answer:**
            """
        )
        
        try:
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                ),
                return_source_documents=True,
                chain_type_kwargs={"prompt": prompt}
            )
            return self.qa_chain
        except Exception as e:
            st.error(f"Error creating QA chain: {str(e)}")
            return None
    
    def add_documents(self, uploaded_files):
        """Process and add uploaded documents"""
        all_chunks = []
        processed_files = []
        
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                file_extension = uploaded_file.name.lower().split('.')[-1]
                
                if file_extension == 'pdf':
                    doc_chunks = DocumentProcessor.extract_text_from_pdf(tmp_file_path)
                elif file_extension in ['html', 'htm']:
                    content = uploaded_file.getvalue().decode('utf-8')
                    doc_chunks = DocumentProcessor.extract_text_from_html(content, uploaded_file.name)
                elif file_extension in ['md', 'markdown']:
                    content = uploaded_file.getvalue().decode('utf-8')
                    doc_chunks = DocumentProcessor.extract_text_from_markdown(content, uploaded_file.name)
                elif file_extension == 'txt':
                    content = uploaded_file.getvalue().decode('utf-8')
                    doc_chunks = [DocumentChunk(
                        content=content,
                        source=uploaded_file.name,
                        chunk_id="text_content",
                        metadata={"file_type": "text"}
                    )]
                else:
                    st.warning(f"Unsupported file type: {file_extension}")
                    continue
                
                all_chunks.extend(doc_chunks)
                processed_files.append(uploaded_file.name)
                
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {str(e)}")
            finally:
                os.unlink(tmp_file_path)
        
        # Convert to LangChain documents
        if all_chunks:
            langchain_docs = []
            for chunk in all_chunks:
                doc = Document(
                    page_content=chunk.content,
                    metadata={
                        "source": chunk.source,
                        "page": chunk.page_number,
                        "chunk_id": chunk.chunk_id,
                        **(chunk.metadata or {})
                    }
                )
                langchain_docs.append(doc)
            
            # Split documents into smaller chunks
            split_docs = self.text_splitter.split_documents(langchain_docs)
            
            # Create or update vectorstore
            try:
                if self.vectorstore is None:
                    self.vectorstore = LangChainFAISS.from_documents(
                        split_docs, 
                        self.embeddings
                    )
                else:
                    # Add new documents to existing vectorstore
                    new_vectorstore = LangChainFAISS.from_documents(
                        split_docs, 
                        self.embeddings
                    )
                    self.vectorstore.merge_from(new_vectorstore)
                
                # Update documents list
                self.documents.extend(split_docs)
                
                # Recreate QA chain
                self.create_qa_chain()
                
                return len(split_docs), processed_files
                
            except Exception as e:
                st.error(f"Error creating vector store: {str(e)}")
                st.error("This might be due to embedding model issues. Try restarting the application.")
                return 0, []
        
        return 0, []
    
    def ask_question(self, query: str) -> Dict:
        """Ask a question and get an answer with sources"""
        if not self.qa_chain:
            return {
                "answer": "Please upload documents and ensure Groq API key is provided to start asking questions.",
                "sources": [],
                "source_documents": [],
                "error": "QA chain not initialized"
            }
        
        try:
            # Get response from QA chain
            response = self.qa_chain({"query": query})
            
            # Extract source information
            sources = []
            source_docs = []
            
            if "source_documents" in response:
                for i, doc in enumerate(response["source_documents"]):
                    source_info = f"Document: {doc.metadata.get('source', 'Unknown')}"
                    if doc.metadata.get('page'):
                        source_info += f" (Page {doc.metadata['page']})"
                    sources.append(source_info)
                    source_docs.append({
                        "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                        "metadata": doc.metadata
                    })
            
            return {
                "answer": response.get("result", "No answer generated"),
                "sources": sources,
                "source_documents": source_docs,
                "query": query
            }
            
        except Exception as e:
            st.error(f"Error generating answer: {str(e)}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": [],
                "source_documents": [],
                "error": str(e)
            }

# Available Groq models
GROQ_MODELS = {
    "Llama 3 70B": "llama3-70b-8192",
    "Llama 3 8B": "llama3-8b-8192", 
    "Mixtral 8x7B": "mixtral-8x7b-32768",
    "Gemma 7B": "gemma-7b-it",
    "Gemma 2 9B": "gemma2-9b-it"
}

# Initialize RAG system
@st.cache_resource
def get_rag_system(groq_api_key):
    return GroqRAGSystem(groq_api_key)

def main():
    st.title("🚀 Enhanced RAG Q&A System with Groq")
    st.markdown("Upload documents and ask questions using powerful free LLM models!")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Groq API Key
        groq_api_key = st.text_input(
            "Groq API Key", 
            type="password",
            help="Get your free API key from https://console.groq.com/keys"
        )
        
        # Model selection
        selected_model_name = st.selectbox(
            "Choose Groq Model",
            options=list(GROQ_MODELS.keys()),
            index=0,
            help="Different models have different capabilities and speed"
        )
        selected_model = GROQ_MODELS[selected_model_name]
        
        # API Key validation
        if groq_api_key:
            if st.button("🔥 Initialize Groq LLM"):
                try:
                    rag_system = get_rag_system(groq_api_key)
                    rag_system.setup_groq_llm(selected_model)
                    st.success("✅ Groq LLM initialized successfully!")
                except Exception as e:
                    st.error(f"❌ Failed to initialize: {str(e)}")
        else:
            st.warning("🔑 Please enter your Groq API key to continue")
            st.markdown("""
            **Get your free Groq API key:**
            1. Visit [console.groq.com](https://console.groq.com/keys)
            2. Sign up for a free account
            3. Generate an API key
            4. Paste it above
            """)
        
        st.markdown("---")
        
        # System status
        if groq_api_key:
            rag_system = get_rag_system(groq_api_key)
            st.header("📊 System Status")
            
            total_docs = len(rag_system.documents)
            st.metric("Documents Loaded", total_docs)
            
            if rag_system.vectorstore:
                st.metric("Vector Store", "✅ Ready")
            else:
                st.metric("Vector Store", "❌ Empty")
            
            if rag_system.qa_chain:
                st.metric("QA Chain", "✅ Active")
            else:
                st.metric("QA Chain", "❌ Inactive")
            
            # Show loaded sources
            if total_docs > 0:
                sources = list(set(doc.metadata.get('source', 'Unknown') for doc in rag_system.documents))
                st.markdown("**📄 Loaded Documents:**")
                for source in sources:
                    st.markdown(f"• {source}")
    
    # Main content area
    if not groq_api_key:
        st.info("👈 Please provide your Groq API key in the sidebar to get started!")
        st.markdown("""
        ## About This System
        
        This RAG (Retrieval-Augmented Generation) Q&A system uses:
        
        - **🤖 Groq's Free API** - Lightning-fast inference with Llama 3, Mixtral, and Gemma models
        - **📊 Advanced Vector Search** - Semantic search through your documents
        - **🔗 LangChain Integration** - Professional-grade RAG pipeline
        - **📝 Multiple Formats** - Support for PDF, TXT, MD, and HTML files
        
        ### Features:
        - ✅ **Completely Free** - No hidden costs, uses Groq's free tier
        - ✅ **High Performance** - Sub-second response times
        - ✅ **Source Attribution** - Always shows which documents were used
        - ✅ **Multiple Models** - Choose from various LLM options
        - ✅ **Smart Chunking** - Optimized text processing
        - ✅ **Robust Error Handling** - Fallback systems for reliability
        """)
        return
    
    rag_system = get_rag_system(groq_api_key)
    
    # Document upload section
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("📎 Document Upload")
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'md', 'html', 'htm'],
            help="Upload documents to create your knowledge base"
        )
        
        if uploaded_files:
            if st.button("📤 Process Documents", type="primary"):
                with st.spinner("🔄 Processing documents..."):
                    try:
                        num_chunks, processed_files = rag_system.add_documents(uploaded_files)
                        if num_chunks > 0:
                            st.success(f"""
                            ✅ **Successfully processed {len(processed_files)} files!**
                            
                            - Created {num_chunks} text chunks
                            - Vector embeddings generated
                            - Ready for questions!
                            
                            **Processed files:**
                            {', '.join(processed_files)}
                            """)
                            st.rerun()
                        else:
                            st.error("❌ No content could be extracted from the files.")
                    except Exception as e:
                        st.error(f"❌ Error processing documents: {str(e)}")
    
    with col2:
        st.header("❓ Ask Questions")
        
        if not rag_system.documents:
            st.info("👈 Please upload and process documents first!")
        elif not rag_system.qa_chain:
            st.warning("⚠️ QA system not ready. Please check your API key and try reinitializing.")
        else:
            # Question input
            query = st.text_area(
                "Enter your question:",
                placeholder="What is the main topic discussed in the documents?",
                height=100
            )
            
            col_ask, col_clear = st.columns([3, 1])
            with col_ask:
                ask_button = st.button("🔍 Get Answer", type="primary", disabled=not query.strip())
            with col_clear:
                if st.button("🗑️ Clear"):
                    st.rerun()
            
            if ask_button and query.strip():
                with st.spinner("🤔 Thinking..."):
                    result = rag_system.ask_question(query.strip())
                    
                    # Display results
                    if "error" not in result:
                        # Answer
                        st.markdown("### 🎯 Answer")
                        st.markdown(result["answer"])
                        
                        # Sources
                        if result["sources"]:
                            st.markdown("### 📚 Sources")
                            for i, source in enumerate(result["sources"], 1):
                                st.markdown(f"**{i}.** {source}")
                        
                        # Source documents preview
                        if result["source_documents"]:
                            with st.expander("📖 View Source Content"):
                                for i, doc in enumerate(result["source_documents"], 1):
                                    st.markdown(f"**Source {i}:**")
                                    st.text(doc["content"])
                                    st.json(doc["metadata"])
                                    st.markdown("---")
                    else:
                        st.error(f"❌ {result['answer']}")
    
    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Add to history if we have a valid result
    if 'result' in locals() and query and "error" not in result:
        st.session_state.chat_history.append({
            "question": query,
            "answer": result["answer"],
            "sources": result["sources"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    
    # Display recent chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.header("💬 Recent Questions")
        
        # Show last 3 Q&As
        for i, chat in enumerate(reversed(st.session_state.chat_history[-3:]), 1):
            with st.expander(f"Q: {chat['question'][:60]}... ({chat['timestamp']})"):
                st.markdown(f"**❓ Question:** {chat['question']}")
                st.markdown(f"**💡 Answer:** {chat['answer']}")
                if chat['sources']:
                    st.markdown("**📚 Sources:**")
                    for source in chat['sources']:
                        st.markdown(f"• {source}")
        
        if len(st.session_state.chat_history) > 3:
            st.info(f"Showing last 3 of {len(st.session_state.chat_history)} questions")
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Powered by <strong>Groq's Free API</strong> 🚀 | Built with <strong>LangChain</strong> 🦜 | <strong>Streamlit</strong> ⚡</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()