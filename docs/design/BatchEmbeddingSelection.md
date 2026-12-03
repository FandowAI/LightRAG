# Batch embedding selection

Add these entries under the deployment workspace profile's existing `profiles`
mapping. Keep its server embedding and default RAG references in place.

```yaml
  windows-embedding-v1:
    binding: openai
    model_name: qwen3-embedding-0.6b
    api_url: http://10.17.84.16:18081/v1/embedding
    full_endpoint: true
    dimensions: 1024
    batch_size: 4
    max_async: 2
    max_tokens: 4096
  windows-reranker-v1:
    binding: cohere
    model_name: bce-reranker-base_v1
    api_url: http://10.17.84.16:18082/v1/rerank
```

Grant authorized batch creators use of those profile IDs. Open the batch manager,
connect with existing credentials, and select the embedding and optional reranker
when creating a batch. The API accepts `embedding_profile` and
`reranker_profile` as optional IDs on `POST /data-batches`. Use versioned profile
IDs when changing model settings. For an indexed batch, use the index rebuild
workflow before changing its embedding space.
