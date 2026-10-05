import cohere, os

cohere_reranker = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

def re_ranke_docs(documents, query, top_k = 3):
    result = cohere_reranker.rerank(
      query=query,
      documents=[d.page_content for d in documents],
      model="rerank-english-v3.0",
      top_n=top_k
    )

    orderedDocuments = []
    for index in result.results:
        orderedDocuments.append(documents[index.index])
    return orderedDocuments
