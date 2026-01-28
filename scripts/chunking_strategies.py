from abc import ABC, abstractmethod
from typing import List, Dict, Type, Optional, Callable
from dataclasses import dataclass, field
import re
import json
import xml.etree.ElementTree as ET

# Optional dependencies - install with: 
# pip install nltk tiktoken numpy scikit-learn
try:
    import nltk
    from nltk.tokenize import sent_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    sent_tokenize = None

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

try:
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


@dataclass
class Document:
    """Represents a document to be chunked."""
    content: str
    metadata: Dict = field(default_factory=dict)
    content_type: Optional[str] = None  # e.g., 'markdown', 'json', 'code', 'text'


@dataclass
class Chunk:
    """Represents a chunk of text."""
    content: str
    index: int
    metadata: Dict = field(default_factory=dict)
    parent_strategy: str = ""


class ChunkingStrategy(ABC):
    """Abstract base class for all chunking strategies."""
    
    @abstractmethod
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        """Split document into chunks."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the strategy name for registry."""
        pass


class ChunkingRegistry:
    """
    Registry to store and retrieve chunking strategies.
    Eliminates the need for if/elif chains.
    """
    _strategies: Dict[str, Type[ChunkingStrategy]] = {}
    
    @classmethod
    def register(cls, strategy_class: Type[ChunkingStrategy]) -> Type[ChunkingStrategy]:
        """Decorator to register a strategy."""
        instance = strategy_class()
        cls._strategies[instance.name] = strategy_class
        return strategy_class
    
    @classmethod
    def get(cls, name: str) -> ChunkingStrategy:
        """Get a strategy instance by name."""
        if name not in cls._strategies:
            available = ", ".join(cls._strategies.keys())
            raise ValueError(f"Strategy '{name}' not found. Available: {available}")
        return cls._strategies[name]()
    
    @classmethod
    def list_strategies(cls) -> List[str]:
        """List all registered strategies."""
        return list(cls._strategies.keys())


# ============================================================================
# CONCRETE STRATEGY IMPLEMENTATIONS (15 Strategies)
# ============================================================================

@ChunkingRegistry.register
class SentenceBasedChunking(ChunkingStrategy):
    """Groups sentences into chunks of specified size."""
    
    @property
    def name(self) -> str:
        return "sentence-based"
    
    def chunk(self, document: Document, sentences_per_chunk: int = 5, **kwargs) -> List[Chunk]:
        if not NLTK_AVAILABLE:
            raise ImportError("Install nltk: pip install nltk")
        
        sentences = sent_tokenize(document.content)
        chunks = []
        
        for i in range(0, len(sentences), sentences_per_chunk):
            group = sentences[i:i + sentences_per_chunk]
            chunks.append(Chunk(
                content=" ".join(group),
                index=len(chunks),
                metadata={"sentence_range": (i, min(i + sentences_per_chunk, len(sentences)))},
                parent_strategy=self.name
            ))
        return chunks


@ChunkingRegistry.register
class ParagraphChunking(ChunkingStrategy):
    """Splits by paragraphs (double newlines)."""
    
    @property
    def name(self) -> str:
        return "paragraph"
    
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', document.content) if p.strip()]
        return [
            Chunk(content=p, index=i, parent_strategy=self.name)
            for i, p in enumerate(paragraphs)
        ]


@ChunkingRegistry.register
class PageBasedChunking(ChunkingStrategy):
    """Splits by form feed characters or page markers."""
    
    @property
    def name(self) -> str:
        return "page-based"
    
    def chunk(self, document: Document, page_marker: str = "\f", **kwargs) -> List[Chunk]:
        pages = document.content.split(page_marker)
        return [
            Chunk(content=page.strip(), index=i, metadata={"page_number": i+1}, parent_strategy=self.name)
            for i, page in enumerate(pages) if page.strip()
        ]


@ChunkingRegistry.register
class FixedSizeChunking(ChunkingStrategy):
    """Fixed character size with optional overlap."""
    
    @property
    def name(self) -> str:
        return "fixed-size"
    
    def chunk(self, document: Document, chunk_size: int = 1000, overlap: int = 0, **kwargs) -> List[Chunk]:
        text = document.content
        chunks = []
        step = chunk_size - overlap
        
        for i in range(0, len(text), step):
            chunk_text = text[i:i + chunk_size]
            if chunk_text.strip():
                chunks.append(Chunk(
                    content=chunk_text,
                    index=len(chunks),
                    metadata={"char_range": (i, i + len(chunk_text))},
                    parent_strategy=self.name
                ))
        return chunks


@ChunkingRegistry.register
class SlidingWindowChunking(ChunkingStrategy):
    """Sliding window with specified stride (overlap)."""
    
    @property
    def name(self) -> str:
        return "sliding-window"
    
    def chunk(self, document: Document, window_size: int = 1000, stride: int = 500, **kwargs) -> List[Chunk]:
        # This is essentially fixed-size with mandatory overlap
        return FixedSizeChunking().chunk(
            document, chunk_size=window_size, overlap=window_size - stride
        )


@ChunkingRegistry.register
class TokenBasedChunking(ChunkingStrategy):
    """Splits based on token count using tiktoken."""
    
    @property
    def name(self) -> str:
        return "token-based"
    
    def chunk(self, document: Document, max_tokens: int = 256, model: str = "cl100k_base", **kwargs) -> List[Chunk]:
        if not TIKTOKEN_AVAILABLE:
            raise ImportError("Install tiktoken: pip install tiktoken")
        
        encoding = tiktoken.get_encoding(model)
        tokens = encoding.encode(document.content)
        chunks = []
        
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i:i + max_tokens]
            chunk_text = encoding.decode(chunk_tokens)
            chunks.append(Chunk(
                content=chunk_text,
                index=len(chunks),
                metadata={"token_range": (i, i + len(chunk_tokens))},
                parent_strategy=self.name
            ))
        return chunks


@ChunkingRegistry.register
class RecursiveChunking(ChunkingStrategy):
    """
    Recursively splits text using different separators in order of priority.
    Tries paragraphs first, then sentences, then words.
    """
    
    @property
    def name(self) -> str:
        return "recursive"
    
    def chunk(self, document: Document, max_size: int = 1000, **kwargs) -> List[Chunk]:
        separators = [r'\n\s*\n', r'(?<=[.!?])\s+', r'\s+']  # Paragraph, Sentence, Word
        
        def recursive_split(text: str, sep_index: int) -> List[str]:
            if len(text) <= max_size or sep_index >= len(separators):
                return [text] if text else []
            
            parts = re.split(separators[sep_index], text)
            result = []
            
            for part in parts:
                if len(part) <= max_size:
                    if part.strip():
                        result.append(part)
                else:
                    result.extend(recursive_split(part, sep_index + 1))
            return result
        
        pieces = recursive_split(document.content, 0)
        return [Chunk(content=p, index=i, parent_strategy=self.name) 
                for i, p in enumerate(pieces)]


@ChunkingRegistry.register
class KeywordBasedChunking(ChunkingStrategy):
    """Splits when encountering specific keywords or headers."""
    
    @property
    def name(self) -> str:
        return "keyword-based"
    
    def chunk(self, document: Document, keywords: Optional[List[str]] = None, **kwargs) -> List[Chunk]:
        if not keywords:
            keywords = ["Chapter", "Section", "Introduction", "Conclusion"]
        
        # Create regex pattern for keywords
        pattern = '|'.join(re.escape(kw) for kw in keywords)
        # Split keeping the delimiters
        parts = re.split(f'({pattern})', document.content)
        
        # Merge delimiters with following content
        merged = []
        current = ""
        for part in parts:
            if part in keywords:
                if current:
                    merged.append(current)
                current = part
            else:
                current += part
        if current:
            merged.append(current)
            
        return [Chunk(content=m.strip(), index=i, parent_strategy=self.name) 
                for i, m in enumerate(merged) if m.strip()]


@ChunkingRegistry.register
class StructuredChunking(ChunkingStrategy):
    """Preserves structure for JSON/XML/Code."""
    
    @property
    def name(self) -> str:
        return "structured"
    
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        content_type = document.content_type or self._detect_type(document.content)
        
        if content_type == 'json':
            return self._chunk_json(document)
        elif content_type == 'xml':
            return self._chunk_xml(document)
        else:
            # Fallback to paragraph
            return ParagraphChunking().chunk(document)
    
    def _detect_type(self, content: str) -> str:
        if content.strip().startswith(('<', '<?xml')):
            return 'xml'
        elif content.strip().startswith('{'):
            return 'json'
        return 'text'
    
    def _chunk_json(self, doc: Document) -> List[Chunk]:
        try:
            data = json.loads(doc.content)
            if isinstance(data, list):
                return [Chunk(content=json.dumps(item), index=i, parent_strategy=self.name) 
                        for i, item in enumerate(data)]
            elif isinstance(data, dict):
                return [Chunk(content=f"{k}: {json.dumps(v)}", index=i, parent_strategy=self.name) 
                        for i, (k, v) in enumerate(data.items())]
        except json.JSONDecodeError:
            return ParagraphChunking().chunk(doc)
    
    def _chunk_xml(self, doc: Document) -> List[Chunk]:
        try:
            root = ET.fromstring(doc.content)
            return [Chunk(content=ET.tostring(child, encoding='unicode'), 
                         index=i, parent_strategy=self.name)
                    for i, child in enumerate(root)]
        except ET.ParseError:
            return ParagraphChunking().chunk(doc)


@ChunkingRegistry.register
class SemanticChunking(ChunkingStrategy):
    """
    Groups sentences by semantic similarity using embeddings.
    Sentences with high cosine similarity stay together.
    """
    
    @property
    def name(self) -> str:
        return "semantic"
    
    def chunk(self, document: Document, 
              max_chunk_size: int = 5, 
              similarity_threshold: float = 0.7,
              **kwargs) -> List[Chunk]:
        if not SKLEARN_AVAILABLE or not NLTK_AVAILABLE:
            raise ImportError("Install sklearn and nltk for semantic chunking")
        
        sentences = sent_tokenize(document.content)
        if len(sentences) <= max_chunk_size:
            return [Chunk(content=document.content, index=0, parent_strategy=self.name)]
        
        # Simple embedding simulation (in production, use sentence-transformers)
        # Here we use a simple bag-of-words vectorization for demonstration
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        vectorizer = TfidfVectorizer()
        embeddings = vectorizer.fit_transform(sentences).toarray()
        
        chunks = []
        current_chunk = [sentences[0]]
        current_vectors = [embeddings[0]]
        
        for i in range(1, len(sentences)):
            # Compare current sentence with average of current chunk
            current_sent_vec = embeddings[i].reshape(1, -1)
            chunk_centroid = np.mean(current_vectors, axis=0).reshape(1, -1)
            
            similarity = cosine_similarity(current_sent_vec, chunk_centroid)[0][0]
            
            if similarity >= similarity_threshold and len(current_chunk) < max_chunk_size:
                current_chunk.append(sentences[i])
                current_vectors.append(embeddings[i])
            else:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]
                current_vectors = [embeddings[i]]
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return [Chunk(content=c, index=i, parent_strategy=self.name) 
                for i, c in enumerate(chunks)]


@ChunkingRegistry.register
class HierarchicalChunking(ChunkingStrategy):
    """
    Multi-level chunking: Creates parent chunks (sections) and child chunks (paragraphs).
    Preserves hierarchy in metadata.
    """
    
    @property
    def name(self) -> str:
        return "hierarchical"
    
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        # First level: Split by major headers (## or Chapter)
        header_pattern = r'(?=^#{2,3}\s|\nChapter\s)'
        sections = re.split(header_pattern, document.content, flags=re.MULTILINE)
        
        all_chunks = []
        for section_idx, section in enumerate(sections):
            if not section.strip():
                continue
                
            # Second level: paragraphs within section
            paragraphs = [p.strip() for p in re.split(r'\n\s*\n', section) if p.strip()]
            
            for para_idx, para in enumerate(paragraphs):
                all_chunks.append(Chunk(
                    content=para,
                    index=len(all_chunks),
                    metadata={
                        "section_index": section_idx,
                        "paragraph_index": para_idx,
                        "hierarchy": f"{section_idx}.{para_idx}"
                    },
                    parent_strategy=self.name
                ))
        return all_chunks


@ChunkingRegistry.register
class ContentTypeAwareChunking(ChunkingStrategy):
    """
    Detects content type and delegates to the appropriate specialized strategy.
    """
    
    @property
    def name(self) -> str:
        return "content-type-aware"
    
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        content = document.content.strip()
        
        # Detection heuristics
        if content.startswith('#') or '##' in content[:500]:
            strategy = MarkdownChunking()
        elif content.startswith('<?xml') or content.startswith('<'):
            strategy = StructuredChunking()
        elif content.startswith('{') or content.startswith('['):
            strategy = StructuredChunking()
        elif 'def ' in content or 'class ' in content or 'import ' in content:
            strategy = CodeChunking()
        else:
            strategy = RecursiveChunking()
        
        # Set content type for metadata
        doc.content_type = strategy.name
        chunks = strategy.chunk(document, **kwargs)
        
        # Mark as processed by content-type-aware
        for chunk in chunks:
            chunk.parent_strategy = f"{self.name}->{strategy.name}"
        return chunks


@ChunkingRegistry.register
class MarkdownChunking(ChunkingStrategy):
    """Specifically handles Markdown headers."""
    
    @property
    def name(self) -> str:
        return "markdown"
    
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        # Split by headers (##, ###) but keep the header with the content
        pattern = r'(?=^#{1,3}\s)'
        parts = re.split(pattern, document.content, flags=re.MULTILINE)
        
        chunks = []
        current_header = ""
        
        for part in parts:
            if not part.strip():
                continue
            
            lines = part.strip().split('\n')
            if lines[0].startswith('#'):
                current_header = lines[0]
                content = '\n'.join(lines[1:])
            else:
                content = part
            
            if content.strip():
                chunks.append(Chunk(
                    content=f"{current_header}\n{content}".strip(),
                    index=len(chunks),
                    metadata={"header": current_header},
                    parent_strategy=self.name
                ))
        return chunks


@ChunkingRegistry.register
class CodeChunking(ChunkingStrategy):
    """Chunks code by functions/classes or logical blocks."""
    
    @property
    def name(self) -> str:
        return "code"
    
    def chunk(self, document: Document, language: str = "python", **kwargs) -> List[Chunk]:
        # Simple regex-based function extraction for Python
        if language == "python":
            # Match function and class definitions
            pattern = r'((?:def|class)\s+\w+\([^)]*\):(?:\s*(?:[ \t]*\n)?(?:\s+[^\n]*\n)*)+)'
            matches = re.findall(pattern, document.content, re.MULTILINE)
            
            if matches:
                return [Chunk(content=m, index=i, parent_strategy=self.name) 
                        for i, m in enumerate(matches) if m.strip()]
        
        # Fallback to fixed size for code
        return FixedSizeChunking().chunk(document, chunk_size=500, **kwargs)


@ChunkingRegistry.register
class AgenticChunking(ChunkingStrategy):
    """
    Simulates 'Agentic' chunking where an LLM would decide boundaries.
    Here we simulate with intelligent boundaries (questions, topic shifts).
    """
    
    @property
    def name(self) -> str:
        return "agentic"
    
    def chunk(self, document: Document, **kwargs) -> List[Chunk]:
        # Simulated agentic logic: split on topic shifts or questions
        # In real implementation, this would call an LLM API
        indicators = r'(?<=[.!?])\s+(?=[A-Z][a-z]+(?:\s+is\s+|\s+are\s+|\s+was\s+|:\s*))'
        parts = re.split(indicators, document.content)
        
        return [Chunk(content=p.strip(), index=i, 
                     metadata={"agentic_boundary": True}, 
                     parent_strategy=self.name)
                for i, p in enumerate(parts) if p.strip()]


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def main():
    # Sample document
    sample_text = """
    # Introduction to RAG Systems
    
    Retrieval-Augmented Generation (RAG) is a powerful architecture.
    It combines retrieval mechanisms with generation capabilities.
    
    ## Chunking Strategies
    
    Chunking is essential for RAG performance. There are many approaches.
    Fixed-size chunking is simple but may break semantics.
    
    ## Advanced Methods
    
    Semantic chunking preserves meaning better.
    Hierarchical chunking maintains document structure.
    
    Recursive chunking tries multiple separators intelligently.
    """
    
    doc = Document(content=sample_text, content_type="markdown")
    
    print("Available Strategies:", ChunkingRegistry.list_strategies())
    print(f"\nTotal: {len(ChunkingRegistry.list_strategies())} strategies\n")
    
    # Demonstrate different strategies
    strategies_to_demo = [
        "markdown",
        "sentence-based", 
        "semantic",
        "hierarchical",
        "content-type-aware"
    ]
    
    for strategy_name in strategies_to_demo:
        print(f"\n{'='*50}")
        print(f"Strategy: {strategy_name}")
        print(f"{'='*50}")
        
        try:
            chunker = ChunkingRegistry.get(strategy_name)
            
            if strategy_name == "sentence-based":
                chunks = chunker.chunk(doc, sentences_per_chunk=2)
            elif strategy_name == "semantic":
                chunks = chunker.chunk(doc, max_chunk_size=3)
            else:
                chunks = chunker.chunk(doc)
            
            for chunk in chunks:
                preview = chunk.content[:80].replace('\n', ' ')
                print(f"  Chunk {chunk.index}: {preview}...")
                if chunk.metadata:
                    print(f"    Metadata: {chunk.metadata}")
                    
        except Exception as e:
            print(f"  Error: {e}")
            print(f"  (May need to install dependencies: pip install nltk tiktoken sklearn)")


if __name__ == "__main__":
    main()
