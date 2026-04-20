# AI Research Assistant

A powerful Streamlit web application that transforms your documents into an intelligent research companion. Upload PDFs and text files, then ask questions or generate professional consulting outputs grounded in evidence from your documents.

## Features

### 🔍 Document Intelligence
- **Multi-format support**: Process PDF and TXT files
- **Smart chunking**: Overlapping text chunks with configurable sizes
- **OpenAI embeddings**: State-of-the-art text embeddings for semantic search
- **Vector search**: Fast similarity search using cosine similarity

### 💡 Question Answering
- Ask natural language questions about your documents
- Get answers grounded in specific text chunks
- View supporting evidence with source citations
- Download comprehensive markdown reports

### 🏢 Consulting Tools
Generate professional outputs for:
- **Executive Summary**: Concise overviews of key topics
- **Company Comparison**: Side-by-side analysis with comparison tables
- **Assumptions & Evidence**: Identify key assumptions backed by data
- **Hypotheses**: Generate testable hypotheses from your research
- **Workflow Mapping**: Visualize processes and workflows

### 🎨 Polished UX
- Clean, professional Streamlit interface
- Real-time status updates and loading indicators
- Session state caching for performance
- Responsive design with organized tabs
- Downloadable markdown reports for all outputs

## Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API key

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   cd ai-research-assistant
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** to `http://localhost:8505`

## Usage

1. **Upload Documents**: Use the sidebar to upload PDF or TXT files
2. **Process Documents**: Click "Process documents" to create embeddings
3. **Ask Questions**: Use the Question Answering tab for direct queries
4. **Generate Reports**: Use Consulting Tools for structured outputs
5. **Download Reports**: Get markdown reports with citations for all outputs

## Configuration

### Chunking Parameters
- **Chunk Size**: Maximum characters per text chunk (default: 1000)
- **Overlap**: Characters overlapping between chunks (default: 200)
- **Top K**: Number of most relevant chunks to retrieve (default: 5)

### Models
- **Embedding Model**: `text-embedding-3-large` (OpenAI)
- **Chat Model**: `gpt-3.5-turbo` (OpenAI)

## Project Structure

```
ai-research-assistant/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.example          # Environment template
├── .gitignore           # Git ignore rules
└── utils/
    ├── chunking.py      # Text chunking utilities
    ├── file_parser.py   # PDF/TXT parsing
    ├── generators.py    # AI content generation
    ├── prompts.py       # Consulting tool prompts
    ├── qa.py           # Question answering logic
    ├── reporting.py    # Markdown report generation
    └── vectorstore.py  # Vector search and embeddings
```

## API Keys

This application requires an OpenAI API key. Get one at [platform.openai.com](https://platform.openai.com/api-keys) and add it to your `.env` file:

```
OPENAI_API_KEY=your_api_key_here
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Powered by [OpenAI](https://openai.com/)
- Text processing with [PyPDF2](https://pypi.org/project/PyPDF2/)