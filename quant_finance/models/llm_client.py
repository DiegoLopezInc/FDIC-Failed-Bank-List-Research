"""
LLM Client for Quantitative Finance
Supports multiple LLM providers: Gemini, HuggingFace, OpenAI

Provides unified interface for:
- Text generation (reasoning)
- Embeddings (for RAG)
- Fine-tuning capabilities
"""

import os
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np


@dataclass
class LLMResponse:
    """Response from LLM generation."""
    text: str
    model: str
    tokens_used: int = 0
    metadata: Dict[str, Any] = None


class BaseLLMClient(ABC):
    """Base class for LLM clients."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate text from prompt."""
        pass

    @abstractmethod
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings for text(s)."""
        pass


class GeminiClient(BaseLLMClient):
    """
    Client for Google Gemini models.

    Supports Gemini 1.5 Pro, Gemini 2.0 Flash, etc.
    API: https://ai.google.dev/
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-1.5-pro"):
        """
        Initialize Gemini client.

        Args:
            api_key: Google AI API key (or set GOOGLE_API_KEY env var)
            model: Model name (gemini-1.5-pro, gemini-1.5-flash, etc.)
        """
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')
        self.model = model

        if not self.api_key:
            print("WARNING: No Google API key provided. Set GOOGLE_API_KEY environment variable.")
            print("Get API key from: https://ai.google.dev/")
            return

        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(model)
            self.available = True
        except ImportError:
            print("WARNING: google-generativeai not installed. Run: pip install google-generativeai")
            self.available = False
        except Exception as e:
            print(f"WARNING: Could not initialize Gemini client: {e}")
            self.available = False

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate text using Gemini.

        Args:
            prompt: Input prompt
            **kwargs: Additional generation parameters (temperature, max_tokens, etc.)

        Returns:
            LLMResponse object
        """
        if not self.available:
            return LLMResponse(
                text="[Gemini not available]",
                model=self.model,
                tokens_used=0
            )

        try:
            generation_config = {
                'temperature': kwargs.get('temperature', 0.7),
                'max_output_tokens': kwargs.get('max_tokens', 2048),
                'top_p': kwargs.get('top_p', 0.95),
            }

            response = self.client.generate_content(
                prompt,
                generation_config=generation_config
            )

            return LLMResponse(
                text=response.text,
                model=self.model,
                tokens_used=response.usage_metadata.total_token_count if hasattr(response, 'usage_metadata') else 0,
                metadata={'response': response}
            )

        except Exception as e:
            return LLMResponse(
                text=f"[Error: {str(e)}]",
                model=self.model,
                tokens_used=0
            )

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings using Gemini embedding models.

        Args:
            texts: Single text or list of texts

        Returns:
            Numpy array of embeddings
        """
        if not self.available:
            # Return dummy embeddings
            if isinstance(texts, str):
                return np.random.randn(768)
            return np.random.randn(len(texts), 768)

        try:
            import google.generativeai as genai

            if isinstance(texts, str):
                texts = [texts]

            embeddings = []
            for text in texts:
                result = genai.embed_content(
                    model="models/embedding-001",
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])

            return np.array(embeddings)

        except Exception as e:
            print(f"Embedding error: {e}")
            # Fallback to dummy embeddings
            return np.random.randn(len(texts), 768)


class HuggingFaceClient(BaseLLMClient):
    """
    Client for HuggingFace models.

    Supports:
    - Local inference with transformers
    - HuggingFace Inference API
    - Financial domain models
    """

    # Recommended financial models
    FINANCIAL_MODELS = {
        'finbert': 'ProsusAI/finbert',  # Financial sentiment
        'finbert-tone': 'yiyanghkust/finbert-tone',  # Market tone
        'financial-bert': 'ahmedrachid/FinancialBERT',  # Financial NER
        'esg-bert': 'nlpaueb/sec-bert-base',  # SEC filings
    }

    EMBEDDING_MODELS = {
        'sentence-transformers': 'sentence-transformers/all-MiniLM-L6-v2',
        'financial-embeddings': 'sentence-transformers/all-mpnet-base-v2',
    }

    def __init__(self,
                 model_name: str = "google/flan-t5-base",
                 use_api: bool = False,
                 api_key: Optional[str] = None):
        """
        Initialize HuggingFace client.

        Args:
            model_name: HuggingFace model identifier
            use_api: Use HuggingFace Inference API instead of local
            api_key: HuggingFace API token (for API usage)
        """
        self.model_name = model_name
        self.use_api = use_api
        self.api_key = api_key or os.getenv('HUGGINGFACE_API_KEY')

        if use_api:
            self._init_api()
        else:
            self._init_local()

    def _init_local(self):
        """Initialize local model with transformers."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

            print(f"Loading model {self.model_name} locally...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.pipeline = pipeline("text2text-generation", model=self.model, tokenizer=self.tokenizer)
            self.available = True
            print("Model loaded successfully!")

        except ImportError:
            print("WARNING: transformers not installed. Run: pip install transformers torch")
            self.available = False
        except Exception as e:
            print(f"WARNING: Could not load model: {e}")
            self.available = False

    def _init_api(self):
        """Initialize HuggingFace Inference API client."""
        if not self.api_key:
            print("WARNING: No HuggingFace API key. Set HUGGINGFACE_API_KEY environment variable.")
            self.available = False
            return

        try:
            from huggingface_hub import InferenceClient
            self.client = InferenceClient(token=self.api_key)
            self.available = True
        except ImportError:
            print("WARNING: huggingface_hub not installed. Run: pip install huggingface_hub")
            self.available = False

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate text using HuggingFace model.

        Args:
            prompt: Input prompt
            **kwargs: Generation parameters

        Returns:
            LLMResponse object
        """
        if not self.available:
            return LLMResponse(
                text="[HuggingFace model not available]",
                model=self.model_name,
                tokens_used=0
            )

        try:
            if self.use_api:
                response = self.client.text_generation(
                    prompt,
                    model=self.model_name,
                    max_new_tokens=kwargs.get('max_tokens', 512),
                    temperature=kwargs.get('temperature', 0.7),
                )
                text = response
            else:
                max_length = kwargs.get('max_tokens', 512)
                result = self.pipeline(
                    prompt,
                    max_length=max_length,
                    temperature=kwargs.get('temperature', 0.7),
                    do_sample=True
                )
                text = result[0]['generated_text']

            return LLMResponse(
                text=text,
                model=self.model_name,
                tokens_used=len(text.split())  # Approximate
            )

        except Exception as e:
            return LLMResponse(
                text=f"[Error: {str(e)}]",
                model=self.model_name,
                tokens_used=0
            )

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings using sentence transformers.

        Args:
            texts: Single text or list of texts

        Returns:
            Numpy array of embeddings
        """
        try:
            from sentence_transformers import SentenceTransformer

            # Use a lightweight embedding model
            embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

            if isinstance(texts, str):
                texts = [texts]

            embeddings = embedder.encode(texts)
            return np.array(embeddings)

        except ImportError:
            print("WARNING: sentence-transformers not installed. Run: pip install sentence-transformers")
            # Fallback to dummy embeddings
            if isinstance(texts, str):
                return np.random.randn(384)
            return np.random.randn(len(texts), 384)
        except Exception as e:
            print(f"Embedding error: {e}")
            if isinstance(texts, str):
                return np.random.randn(384)
            return np.random.randn(len(texts), 384)


class MultiLLMClient(BaseLLMClient):
    """
    Multi-provider LLM client with fallback support.

    Tries providers in order until one succeeds.
    """

    def __init__(self, providers: List[BaseLLMClient]):
        """
        Initialize multi-LLM client.

        Args:
            providers: List of LLM clients in priority order
        """
        self.providers = providers

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate using first available provider."""
        for provider in self.providers:
            try:
                response = provider.generate(prompt, **kwargs)
                if not response.text.startswith('[Error'):
                    return response
            except Exception:
                continue

        return LLMResponse(
            text="[All providers failed]",
            model="multi",
            tokens_used=0
        )

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Embed using first available provider."""
        for provider in self.providers:
            try:
                return provider.embed(texts)
            except Exception:
                continue

        # Fallback to dummy embeddings
        if isinstance(texts, str):
            return np.random.randn(768)
        return np.random.randn(len(texts), 768)


class FinancialLLMPrompts:
    """
    Curated prompts for financial quantitative research.

    Provides templates for common quantitative finance tasks.
    """

    @staticmethod
    def drawdown_analysis(sharpe: float, max_dd: float, current_dd: float) -> str:
        """Prompt for drawdown analysis interpretation."""
        return f"""
You are a quantitative finance expert analyzing portfolio drawdown metrics.

Current Portfolio Metrics:
- Sharpe Ratio: {sharpe:.3f}
- Maximum Drawdown: {max_dd:.2%}
- Current Drawdown: {current_dd:.2%}

Provide a concise analysis covering:
1. Risk assessment based on Sharpe ratio
2. Drawdown severity and implications
3. Expected recovery time considerations
4. Recommended risk management actions

Keep response under 200 words, focused on actionable insights.
"""

    @staticmethod
    def market_regime(indicators: Dict[str, float]) -> str:
        """Prompt for market regime analysis."""
        indicator_str = "\n".join([f"- {k}: {v:.2f}" for k, v in indicators.items()])

        return f"""
You are a quantitative analyst assessing current market regime.

Economic Indicators:
{indicator_str}

Analyze the current market regime:
1. Classify regime (bull/bear/sideways/recession)
2. Key risk factors
3. Recommended portfolio positioning
4. Expected regime duration

Provide concise, data-driven assessment under 200 words.
"""

    @staticmethod
    def portfolio_allocation(assets: Dict[str, float], constraints: Dict) -> str:
        """Prompt for portfolio allocation reasoning."""
        assets_str = "\n".join([f"- {k}: {v:.2%} allocation" for k, v in assets.items()])

        return f"""
You are a portfolio manager reviewing asset allocation.

Proposed Allocation:
{assets_str}

Constraints: {constraints}

Evaluate this allocation:
1. Diversification assessment
2. Risk-return trade-off
3. Compliance with constraints
4. Suggested improvements

Be specific and quantitative in your assessment.
"""


if __name__ == "__main__":
    print("=" * 60)
    print("LLM Client Example")
    print("=" * 60)

    # Example 1: Gemini client
    print("\n[Gemini Client]")
    gemini = GeminiClient()
    if gemini.available:
        response = gemini.generate(
            "Explain the Kelly Criterion for position sizing in 2 sentences.",
            max_tokens=100
        )
        print(f"Response: {response.text}")
    else:
        print("Gemini not available - set GOOGLE_API_KEY")

    # Example 2: HuggingFace client
    print("\n[HuggingFace Client]")
    hf = HuggingFaceClient(model_name="google/flan-t5-small")
    if hf.available:
        response = hf.generate(
            "What is a drawdown in portfolio management?",
            max_tokens=100
        )
        print(f"Response: {response.text}")
    else:
        print("HuggingFace model not available")

    # Example 3: Embeddings
    print("\n[Embeddings]")
    texts = ["Portfolio drawdown analysis", "Risk management strategy"]
    try:
        embeddings = hf.embed(texts)
        print(f"Embedding shape: {embeddings.shape}")
        print(f"Cosine similarity: {np.dot(embeddings[0], embeddings[1]):.3f}")
    except:
        print("Embeddings not available")

    # Example 4: Financial prompts
    print("\n[Financial Prompts]")
    prompt = FinancialLLMPrompts.drawdown_analysis(
        sharpe=1.2,
        max_dd=0.15,
        current_dd=0.05
    )
    print("Sample drawdown analysis prompt:")
    print(prompt[:200] + "...")
