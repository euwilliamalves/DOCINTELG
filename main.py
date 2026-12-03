import json
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
    RunnableWithMessageHistory,
)
from langchain_docling.loader import DoclingLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. CONFIGURAÇÃO
load_dotenv()
key = os.getenv("OPENAI_KEY")

if not key:
    raise ValueError("Chave OPENAI_KEY não encontrada no ambiente.")

EXTENSOES_DOCLING = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".md"}
EXTENSOES_TEXTO = {".txt", ".csv"}

PROMPT_SISTEMA = """
Você é um assistente especializado em análise de documentos.

Responda às perguntas utilizando somente as informações
presentes no contexto.

Regras:
1. Não invente informações.
2. Se não encontrar a resposta no contexto, informe isso.
3. Organize as respostas de forma clara e objetiva.
4. Quando possível, identifique a fonte da informação.
5. Caso for pedido, forneça informações anteriores no histórico da conversa.

CONTEXTO:
{contexto}
"""


# 2. LEITURA DE DOCUMENTOS
def leitura_documentos(arquivos_info):
    if not arquivos_info:
        raise ValueError("Nenhum documento foi informado.")

    documentos = []

    for item in arquivos_info:
        nome_original = item["nome"]
        caminho = Path(item["caminho"])
        extensao = Path(nome_original).suffix.lower()

        if not caminho.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

        try:
            if extensao == ".pdf":
                loader = DoclingLoader(file_path=str(caminho))
                docs = loader.load()

            elif extensao == ".docx":
                loader = Docx2txtLoader(file_path=str(caminho))
                docs = loader.load()

            elif extensao == ".xlsx":
                wb = openpyxl.load_workbook(str(caminho), data_only=True)
                docs = []
                for aba in wb.sheetnames:
                    ws = wb[aba]
                    linhas = [
                        " | ".join(str(c) if c is not None else "" for c in row)
                        for row in ws.iter_rows(values_only=True)
                        if any(row)
                    ]
                    if linhas:
                        docs.append(
                            Document(
                                page_content=f"Aba: {aba}\n" + "\n".join(linhas),
                                metadata={"source": nome_original},
                            )
                        )

            elif extensao in {".txt", ".csv", ".md", ".html"}:
                loader = TextLoader(file_path=str(caminho), encoding="utf-8")
                docs = loader.load()

            else:
                raise ValueError(f"Formato não suportado: {extensao}")

            if not docs:
                raise ValueError(f"Nenhum conteúdo extraído: {nome_original}")

            for doc in docs:
                doc.metadata["source"] = nome_original

            documentos.extend(docs)

        except Exception as erro:
            raise RuntimeError(
                f"Erro ao processar '{nome_original}': {erro}"
            ) from erro

    if not documentos:
        raise ValueError("Nenhum conteúdo foi extraído dos arquivos.")

    return documentos


# 3. CHUNKING
def chunkenizer(documentos):
    if not documentos:
        raise ValueError("Nenhum documento para dividir.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", ",", " ", ""],
        add_start_index=True,
    )

    chunks = splitter.split_documents(documentos)
    chunks = [doc for doc in chunks if doc.page_content.strip()]

    if not chunks:
        raise ValueError("Nenhum chunk válido foi gerado.")

    for indice, doc in enumerate(chunks):
        doc.metadata["source"] = doc.metadata.get(
            "source", "Origem não identificada"
        )
        doc.metadata["chunk_id"] = indice

    return chunks


# 4. BANCO VETORIAL E RETRIEVER
def banco_vetorial(arquivos_info, session_id="default"):
    """Cria ou atualiza o índice FAISS isolado por sessão."""
    if not arquivos_info:
        raise ValueError("Nenhum arquivo foi informado para indexação.")

    caminho_indice = Path(f"faiss-index-{session_id}")
    arquivo_registro = caminho_indice / "registro_arquivos.json"
    embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=key)

    arquivos_atuais = {}
    for item in arquivos_info:
        caminho = Path(item["caminho"])
        if not caminho.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
        arquivos_atuais[item["nome"]] = {
            "caminho": str(caminho),
            "hash": item["hash"],
        }

    indice_existe = caminho_indice.is_dir() and arquivo_registro.is_file()
    registro_salvo = (
        json.loads(arquivo_registro.read_text(encoding="utf-8"))
        if indice_existe
        else {}
    )

    removidos = set(registro_salvo.keys()) - set(arquivos_atuais.keys())
    para_indexar = [
        nome
        for nome, info in arquivos_atuais.items()
        if nome not in registro_salvo
        or registro_salvo[nome].get("hash") != info["hash"]
    ]

    banco = None
    alterou_banco = False

    if indice_existe:
        banco = FAISS.load_local(
            folder_path=str(caminho_indice),
            embeddings=embedding,
            allow_dangerous_deserialization=True,
        )

        ids_para_deletar = []
        for nome in removidos | set(para_indexar):
            if nome in registro_salvo:
                ids_para_deletar.extend(registro_salvo.pop(nome)["ids"])

        if ids_para_deletar:
            banco.delete(ids_para_deletar)
            alterou_banco = True

    if para_indexar:
        for nome in para_indexar:
            info = arquivos_atuais[nome]
            docs = leitura_documentos(
                [{"nome": nome, "caminho": info["caminho"]}]
            )
            chunks = chunkenizer(docs)

            if banco is None:
                banco = FAISS.from_documents(
                    documents=chunks, embedding=embedding
                )
                ids_gerados = list(banco.index_to_docstore_id.values())
            else:
                ids_gerados = banco.add_documents(chunks)

            registro_salvo[nome] = {
                "hash": info["hash"],
                "ids": ids_gerados,
            }
            alterou_banco = True

    if banco is None:
        raise RuntimeError("Nenhum arquivo pôde ser indexado com sucesso.")

    if alterou_banco:
        banco.save_local(str(caminho_indice))
        arquivo_registro.write_text(
            json.dumps(registro_salvo, indent=2), encoding="utf-8"
        )

    return banco.as_retriever(
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5},
        search_type="mmr",
    )


# 5. CONSTRUÇÃO DA CHAIN
def resposta_chat(retriever):
    store = {}

    def memoria(session_id):
        if not session_id:
            raise ValueError("Identificador da sessão não informado.")
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    def formatacao(documentos):
        if not documentos:
            return "Nenhum conteúdo relevante foi encontrado nos documentos."

        textos = []
        for doc in documentos:
            origem = doc.metadata.get("source", "Origem não identificada.")
            textos.append(f"Fonte: {origem}\nConteúdo: {doc.page_content}")

        return "\n\n".join(textos)

    recuperar_contexto = (
        RunnableLambda(lambda x: x["input"])
        | retriever
        | RunnableLambda(formatacao)
    )
    contexto = RunnablePassthrough.assign(contexto=recuperar_contexto)

    template = ChatPromptTemplate.from_messages([
        ("system", PROMPT_SISTEMA),
        MessagesPlaceholder(variable_name="historico"),
        ("user", "{input}"),
    ])

    chat = ChatOpenAI(model="gpt-4o-mini", api_key=key, temperature=0)
    chain = contexto | template | chat | StrOutputParser()

    return RunnableWithMessageHistory(
        chain,
        memoria,
        input_messages_key="input",
        history_messages_key="historico",
    )


# 6. EXECUÇÃO EM STREAMING PARA O STREAMLIT
def executar_chat(pergunta, rag_chain, session_id):
    config = {"configurable": {"session_id": session_id}}
    for pedaco in rag_chain.stream({"input": pergunta}, config=config):
        yield pedaco
