from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
import rag_setup
from llama_index.core.node_parser import SentenceSplitter

rag_setup.configure_models()


documents = SimpleDirectoryReader("data").load_data()
print(f"Loaded {len(documents)} document(s)")
print(documents[0].text[:100])

sentence_splitter = SentenceSplitter(chunk_size=256,chunk_overlap=30)
vector_store = rag_setup.get_hybrid_vector_store( )#table_name="documents_hybrid_256"
context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(documents, storage_context=context, show_progress=True, )#transformations= [sentence_splitter]
print("Success!")