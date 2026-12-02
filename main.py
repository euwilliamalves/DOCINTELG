import os
import json
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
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
    raise ValueError("API indisponível.")

EXTENSOES_DOCLING = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".md"}
EXTENSOES_TEXTO = {".txt", ".csv"}

# CARREGAMENTO DOS DOCUMENTOS
def leitura_documentos(arquivos):

    if not arquivos:
        raise ValueError("Nenhum documento foi encontrado.")

    documentos = []

    for arquivo in arquivos:

        # Caso 1: arquivo enviado pelo Streamlit
        if hasattr(arquivo, "getvalue"):

            nome_arquivo = arquivo.name
            extensao = Path(nome_arquivo).suffix.lower()

            if extensao not in EXTENSOES_DOCLING:
                raise ValueError(
                    f"Formato não suportado: {nome_arquivo}"
                )

            # Cria um arquivo temporário no sistema
            with tempfile.NamedTemporaryFile(
                suffix=extensao,
                delete=False
            ) as arquivo_temp:

                arquivo_temp.write(arquivo.getvalue())
                caminho = Path(arquivo_temp.name)

            try:
                docs = DoclingLoader(
                    file_path=str(caminho)
                ).load()

                for doc in docs:
                    doc.metadata["source"] = nome_arquivo

                documentos.extend(docs)

            finally:
                # Remove o arquivo temporário
                caminho.unlink(missing_ok=True)

        # Caso 2: arquivo recebido como caminho local
        else:

            caminho = Path(arquivo)
            extensao = caminho.suffix.lower()

            if extensao not in EXTENSOES_DOCLING:
                raise ValueError(
                    f"Formato não suportado: {caminho.name}"
                )

            docs = DoclingLoader(
                file_path=str(caminho)
            ).load()

            for doc in docs:
                doc.metadata["source"] = caminho.name

            documentos.extend(docs)

    return documentos

# CHUNKING
def chunkenizer(documentos):
    if not documento:
        raise ValueError("Nenhum documento foi encontrado.")

    chunk = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", ",", " ", ""],
        add_start_index=True,
    )

    documento = chunk.split_documents(documento)
    documento = [doc for doc in documento if doc.page_content.strip()]

    if not documento:
        raise ValueError("Nenhum chunk válido foi gerado.")

    for indice, doc in enumerate(documento):
        doc.metadata["source"] = doc.metadata.get(
            "source", "Origem não identificada"
        )
        doc.metadata["chunk_id"] = indice

    return documento

# BANCO VETORIAL
def banco_vetorial(documentos):
    if not arquivos:
        raise ValueError("Nenhum arquivo foi informado para indexação.")

    caminho_indice = Path("faiss-index")
    arquivo_registro = caminho_indice / "registro_arquivos.json"
    embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=key)

    # 1. Mapeia e valida os arquivos atuais
    arquivos_atuais = {}
    for doc in arquivos:
        caminho = Path(doc)
        if not caminho.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
        arquivos_atuais[caminho.name] = {
            "caminho": doc,
            "mtime": caminho.stat().st_mtime,
        }

    # 2. Carrega o registro salvo (se o índice já existir)
    indice_existe = caminho_indice.is_dir() and arquivo_registro.is_file()
    registro_salvo = (
        json.loads(arquivo_registro.read_text(encoding="utf-8"))
        if indice_existe
        else {}
    )

    # 3. Identifica removidos e novos/modificados
    removidos = set(registro_salvo.keys()) - set(arquivos_atuais.keys())
    para_indexar = [
        nome
        for nome, info in arquivos_atuais.items()
        if nome not in registro_salvo
        or registro_salvo[nome]["mtime"] != info["mtime"]
    ]

    # 4. Carrega o banco existente e remove vetores obsoletos
    banco = None
    alterou_banco = False

    if indice_existe:
        print("Carregando banco vetorial existente...")
        banco = FAISS.load_local(
            folder_path=str(caminho_indice),
            embeddings=embedding,
            allow_dangerous_deserialization=True,
        )

        ids_para_deletar = []
        for nome in removidos | set(para_indexar):
            if nome in registro_salvo:
                print(f"Removendo versão anterior do índice: {nome}")
                ids_para_deletar.extend(registro_salvo.pop(nome)["ids"])

        if ids_para_deletar:
            banco.delete(ids_para_deletar)
            alterou_banco = True

    # 5. Processa e adiciona arquivos novos ou modificados (sem duplicar código)
    if para_indexar:
        print(f"Indexando {len(para_indexar)} arquivo(s)...")
        for nome in para_indexar:
            try:
                info = arquivos_atuais[nome]
                docs = leitura_documento([info["caminho"]])
                chunks = chunkenizer(docs)

                if banco is None:
                    banco = FAISS.from_documents(
                        documents=chunks, embedding=embedding
                    )
                    ids_gerados = list(banco.index_to_docstore_id.values())
                else:
                    ids_gerados = banco.add_documents(chunks)

                registro_salvo[nome] = {
                    "mtime": info["mtime"],
                    "ids": ids_gerados,
                }
                alterou_banco = True

            except Exception as erro:
                print(f"[AVISO] Falha ao processar '{nome}': {erro}")
                continue

    if banco is None:
        raise RuntimeError("Nenhum arquivo pôde ser indexado com sucesso.")

    # 6. Salva no disco apenas se houve alteração
    if alterou_banco:
        banco.save_local(str(caminho_indice))
        arquivo_registro.write_text(
            json.dumps(registro_salvo, indent=2), encoding="utf-8"
        )

    return banco.as_retriever(
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5},
        search_type="mmr",
    )



# CONSTRUÇÃO DO RAG
def resposta_chat(arquivos):
    store = {}

    ## 5.1 MEMÓRIA POR SESSÃO
    def memoria(session_id):
        if not session_id:
            raise ValueError("Identificador da sessão não informado.")

        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    ## 5.2 FORMATAÇÃO DO CONTEXTO
    def formatacao(documento):
        if not documento:
            return "Nenhum conteúdo relevante foi encontrado nos documentos."

        textos = []
        for doc in documento:
            origem = doc.metadata.get("source", "Origem não identificada.")
            textos.append(f"Fonte: {origem}\nConteúdo: {doc.page_content}")

        return "\n\n".join(textos)

    banco = banco_vetorial(arquivos)

    # RECUPERAÇÃO DOS DOCUMENTOS / PRESERVA A ENTRADA ORIGINAL E ADICIONA CONTEXTO
    recuperar_contexto = (
        RunnableLambda(lambda x: x["input"])
        | banco
        | RunnableLambda(formatacao)
    )
    contexto = RunnablePassthrough.assign(contexto=recuperar_contexto)

    # PROMPT
    template = ChatPromptTemplate.from_messages([
        ("system", prompt),
        MessagesPlaceholder(variable_name="historico"),
        ("user", "{input}"),
    ])

    # MODELO / LCEL
    chat = ChatOpenAI(model="gpt-4o-mini", api_key=key, temperature=0)
    chain = contexto | template | chat | StrOutputParser()

    # MEMÓRIA DE CONVERSA
    memory = RunnableWithMessageHistory(
        chain,
        memoria,
        input_messages_key="input",
        history_messages_key="historico",
    )

    return memory


# EXECUÇÃO DO CHAT
def executar_chat(pergunta, rag, session_id):
    config = {"configurable": { "session_id": session_id }}
    for chunk in rag.stream( {"input": pergunta}, config = config ):
        yield chunk
