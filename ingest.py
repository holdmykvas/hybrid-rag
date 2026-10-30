from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
import rag_setup

rag_setup.configure_models()


documents = SimpleDirectoryReader("data").load_data()
print(f"Loaded {len(documents)} document(s)")
print(documents[0].text[:100])


vector_store = rag_setup.get_hybrid_vector_store()
context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(documents, storage_context=context, show_progress=True)
print("Success!")