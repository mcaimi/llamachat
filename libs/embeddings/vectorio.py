#!/usr/local/env python

try:
    from ogx_client import OgxClient
except Exception as e:
    print(f"Caught fatal exception: {e}") 

# create or register a collection in the vector db
def registerVectorCollection(
    embedClient: OgxClient,
    vectorDbId: str,
    embeddingModel: str,
    embeddingDim: int,
    providerId: str,
) -> None:
    embedClient.vector_stores.create(
        name=vectorDbId,
        metadata={
            "embedding_model": embeddingModel,
            "embedding_dimension": embeddingDim,
        },
        extra_body={
            "embedding_model": embeddingModel,
            "embedding_dimension": embeddingDim,
            "provider_id": providerId,
        },
    )

# get vdb id by name
def getVdbIdByName(embedClient: OgxClient, vdb_name: str) -> str:
    dbs: list = [v.id for v in embedClient.vector_stores.list() if v.name == vdb_name]

    # check...
    if len(dbs) > 1:
        raise Exception(f"{vdb_name} is declared in multiple entries: Alias Error")
    else:
        return dbs[0]

# compute embeddings from a list of string inputs
def computeEmbeddings(embedClient: OgxClient, inputList: list, vdb_name: str):
    if len(inputList) == 0:
        return []

    vector_db = [v for v in embedClient.vector_stores.list() if v.name == vdb_name]
    output_list = []

    if len(vector_db) > 1:
        raise Exception(f"{vdb_name} is declared in multiple entries")
    else:
        vdb_metadata = vector_db[0].metadata or {}
        embedding_model = vdb_metadata.get("embedding_model")
        embedding_dimension = vdb_metadata.get("embedding_dimension")

    if not embedding_model:
        raise Exception(
            f"Vector store '{vdb_name}' has no embedding_model in metadata. "
            "Re-create the collection to fix this."
        )

    # vector store metadata values are returned as strings (e.g. "768")
    if embedding_dimension is not None:
        embedding_dimension = int(embedding_dimension)

    # compute embeddings
    for item in inputList:
        # call embeddings api from llama stack
        chunk_embeddings = embedClient.embeddings.create(
            input=[item.get("content")],
            model=embedding_model,
            dimensions=embedding_dimension
        )
        
        # insert computed embedding into chunk object
        item["embedding"] = chunk_embeddings.data[0].embedding
        item["embedding_model"] = embedding_model
        item["embedding_dimension"] = embedding_dimension

        # fill object list
        output_list.append(item)

    # return objects
    return output_list

