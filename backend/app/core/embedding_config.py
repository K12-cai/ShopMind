"""Resolve online embedding configuration for intent matching and retrieval."""
import os


def embedding_config(prefix: str, local_provider: str) -> dict:
    provider = os.getenv(f'{prefix}_EMBEDDING_PROVIDER', 'auto').strip().lower()
    if provider not in {'auto', local_provider, 'siliconflow', 'dashscope'}:
        raise ValueError(f'Unsupported {prefix}_EMBEDDING_PROVIDER: {provider}')
    dashscope_key = os.getenv('DASHSCOPE_API_KEY', '').strip()
    siliconflow_key = os.getenv('SILICONFLOW_API_KEY', '').strip()
    selected = provider
    if provider == 'auto':
        selected = 'dashscope' if dashscope_key else ('siliconflow' if siliconflow_key else local_provider)
    if selected == 'dashscope':
        key = dashscope_key
        model = os.getenv('EMBEDDING_MODEL', 'qwen3.7-text-embedding-flash').strip()
        base_url = os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
        batch_size = 10
    else:
        key = siliconflow_key
        model = os.getenv('SILICONFLOW_EMBEDDING_MODEL', 'BAAI/bge-m3').strip()
        base_url = os.getenv('SILICONFLOW_BASE_URL', 'https://api.siliconflow.cn/v1')
        batch_size = 32
    enabled = selected != local_provider and bool(key)
    if prefix == 'RAG' and provider in {'dashscope', 'siliconflow'} and not key:
        raise ValueError(f'{provider} Embedding requires its API key')
    return {
        'provider': selected, 'api_key': key, 'model': model,
        'url': base_url.strip().rstrip('/') + '/embeddings',
        'batch_size': batch_size, 'enabled': enabled,
    }
