import pandas as pd
import torch
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def main():
    tmp_data = pd.read_json("ori_pqal.json").T
    # some labels have been defined as "maybe", only keep the yes/no answers
    tmp_data = tmp_data[tmp_data.final_decision.isin(["yes", "no"])]

    documents = pd.DataFrame(
        {
            "abstract": tmp_data.apply(
                lambda row: (" ").join(row.CONTEXTS + [row.LONG_ANSWER]), axis=1
            ),
            "year": tmp_data.YEAR,
        }
    )
    questions = pd.DataFrame(
        {
            "question": tmp_data.QUESTION,
            "year": tmp_data.YEAR,
            "gold_label": tmp_data.final_decision,
            "gold_context": tmp_data.LONG_ANSWER,
            "gold_document_id": documents.index,
        }
    )

    # print(questions.iloc[0].question)
    model = HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen3-1.7B",
        task="text-generation",
        device=0,
        pipeline_kwargs={"return_full_text": False},
    )
    embedding_kwargs = {"device": 0}
    embedder = HuggingFaceEmbeddings(
        model_name="Qwen/Qwen3-Embedding-0.6B", model_kwargs=embedding_kwargs
    )
    embedded_text = torch.tensor(embedder.embed_query(documents.iloc[0].abstract))

    # print(embedded_text.shape)
    q = questions.iloc[0].question

    text_splitter = RecursiveCharacterTextSplitter()
    metadatas = [{"id": idx} for idx in documents.index]
    documents = text_splitter.create_documents(
        documents.abstract.to_list(), metadatas=metadatas
    )

    vector_store = Chroma.from_documents(documents, embedding=embedder)
    # results = vector_store.similarity_search_with_score(promt, k=3)

    # for res, score in results:
    # print(f"* [DIST={score:3f}] {res.page_content} [{res.metadata}]")
    reteriver = vector_store.as_retriever(search_kwargs={"k": 3})
    prompt = ChatPromptTemplate.from_template(
        "Answer the question using the Context. Start your answer with yes or no.\n\n"
        "Context: {context} \n\n Question: {question}"
    )
    chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt
        | model
        | StrOutputParser()
    )
    rag_chain = RunnableParallel(
        context=reteriver, question=RunnablePassthrough()
    ).assign(answer=chain)

    out = rag_chain.invoke(q)
    print(out["answer"])


if __name__ == "__main__":
    main()
