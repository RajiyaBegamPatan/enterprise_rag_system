# Secure Offline AI-Based Enterprise Knowledge System Using RAG

## 📌 Project Overview

The **Secure Offline AI-Based Enterprise Knowledge System Using RAG** is an AI-powered enterprise knowledge retrieval system designed to help users obtain relevant information from internal enterprise documents.

The system allows users to upload enterprise PDF documents, process and index their content, and ask questions based on the uploaded knowledge.

The project uses a **Retrieval-Augmented Generation (RAG)** approach to retrieve relevant information from enterprise documents and generate context-based answers using a local Large Language Model through **Ollama**.

The system is designed to operate completely offline, helping keep enterprise information within the local environment.

---

## 🎯 Objectives

- To provide an AI-based system for enterprise knowledge retrieval.
- To allow users to upload internal enterprise documents in PDF format.
- To extract and process document text.
- To divide extracted text into smaller chunks.
- To generate vector embeddings for semantic search.
- To store embeddings using FAISS.
- To retrieve relevant document content based on natural-language queries.
- To generate context-based answers using a local LLM through Ollama.
- To provide secure username/password authentication.
- To support offline enterprise knowledge retrieval.

---

## ✨ Key Features

- Secure user authentication
- Admin and Employee role-based access
- PDF document upload
- Automatic text extraction
- Text chunking
- Sentence-Transformer embeddings
- FAISS vector similarity search
- Retrieval-Augmented Generation (RAG)
- Local LLM using Ollama
- Natural-language question answering
- Multiple document support
- Chat-based interaction
- Offline operation

---

## 🛠️ Technologies Used

- **Python**
- **Streamlit**
- **Sentence-Transformers**
- **FAISS**
- **PyPDF**
- **Ollama**
- **NumPy**
- **JSON**
- **SHA-256**
- **Visual Studio Code**

---

## 🔄 System Workflow

```text
User
  |
  v
Login / Authentication
  |
  v
Upload Enterprise PDF
  |
  v
Extract Text
  |
  v
Text Chunking
  |
  v
Generate Embeddings
  |
  v
FAISS Vector Database
  |
  v
Semantic Retrieval
  |
  v
Local Ollama LLM
  |
  v
Context-Based Answer

🧠 RAG Process
The user uploads an enterprise PDF document.
Text is extracted from the PDF.
The extracted text is divided into smaller chunks.
Sentence-Transformers converts the text chunks into vector embeddings.
The embeddings are stored in FAISS.
The user enters a natural-language query.
The query is converted into an embedding.
FAISS retrieves relevant document chunks.
The retrieved content is provided as context to the local LLM.
Ollama generates the context-based response.

🔐 Security and Privacy

The system provides username/password-based authentication.

User credentials are handled using SHA-256 hashing and stored locally in a JSON file.

The system is designed to operate completely offline and uses a local Large Language Model through Ollama instead of relying on external AI APIs.

This approach helps keep enterprise document information within the local environment.

📂 Project Structure
enterprise_rag_system/
│
├── app.py
├── download_model.py
├── users.json
├── README.md
│
├── afterlogin.png
├── answering.png
├── chating.png
├── questioning.png
├── userinterface.png
└── wronginformation.png

📸 Screenshots
1. User Interface

2. After Login

3. Questioning

4. Answer Generation

5. Chat Interface

6. Wrong Information Handling

🧪 Testing

The system was tested for the following major functionalities:

User registration and login
Invalid login handling
PDF upload
Text chunking
Embedding generation
Vector search
AI response generation
No-data query handling
Multiple document handling
Logout

How to Run
1. Clone the Repository
git clone https://github.com/RajiyaBegamPatan/enterprise_rag_system.git
cd enterprise_rag_system
2. Install Required Dependencies

Install the required Python packages used by the project.

pip install streamlit
pip install sentence-transformers
pip install faiss-cpu
pip install pypdf
pip install numpy

3. Run the Local Ollama Model

Make sure Ollama is installed and run the required local model.

ollama run llama3
4. Start the Streamlit Application
streamlit run app.py

The application will open in the browser through the Streamlit local server.

🎯 Use Cases

The system can be used for retrieving information from enterprise documents such as:

HR policies
IT security policies
Company rules and regulations
Employee guidelines
Work-from-home policies
Internal manuals
Enterprise reports

🔮 Future Enhancements

Possible future enhancements include:

Support for additional document formats
More advanced AI models
Voice-based query input
Multilingual support
Improved performance for large-scale enterprise data
Enhanced role-based access control
Improved user interface
Real-time collaboration

👩‍💻 Author

Patan Rajiya Begam

MCA
Aditya University

📌 Conclusion

The Secure Offline AI-Based Enterprise Knowledge System Using RAG provides an AI-powered approach for retrieving information from enterprise documents.

By combining document processing, vector embeddings, FAISS-based semantic search, Retrieval-Augmented Generation, and a local Ollama LLM, the system enables users to interact with enterprise knowledge through natural-language queries while keeping the processing environment local and offline.
# Secure Offline AI-Based Knowledge System

## About the Project

This project is an AI-based knowledge management system that allows employees to upload PDF documents and ask questions about their content.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information and generate answers based on uploaded documents.

The system runs locally using Ollama, helping protect company data and maintain privacy.

## Key Features

- Secure user authentication (Login and Signup)
- PDF document upload
- AI-powered question answering
- Retrieval-Augmented Generation (RAG)
- Local AI processing using Ollama
- Offline knowledge management
- Privacy-focused architecture

## Technologies Used

- Python
- Streamlit
- Sentence Transformers
- FAISS
- Ollama
- PyPDF

## Installation

1. Clone or download the project.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Install and start Ollama.
4. Run the application:

```bash
streamlit run app.py
```

## Project Goal

To provide a secure, private, and offline AI-powered knowledge management system for enterprise organizations.